import argparse, json, os, glob, re
from typing import Any, Dict, List, Tuple
from ..core.types import (HardwareConfig, PEArrayConfig, PortBandwidth, MemoryConfig, NoCConfig,
                         Conv2DWorkload, GEMMWorkload, MHAWorkload, EstimationResult)
from ..mapping.generator import MappingGenerator
from ..cost.performance import PerformanceModel
from ..ir.exporter import dump_ir_file, mapping_to_ir
from ..ir import exporter as ir_exporter
from ..core.log import enable_debug, debug, is_debug
try:
    from ..plot import scatter_mappings, scatter_best_across_dirs
    from ..plot import scatter_util_latency_across_dirs, boxplot_latency_across_dirs
except Exception:
    scatter_mappings = None  # 允許未安裝繪圖相依時仍可使用其他子指令
    scatter_best_across_dirs = None
    scatter_util_latency_across_dirs = None
    boxplot_latency_across_dirs = None

WL_TYPES = { 'CONV2D': Conv2DWorkload, 'GEMM': GEMMWorkload, 'MHA': MHAWorkload }

def load_hw(d: Dict[str,Any]) -> HardwareConfig:
    pa = d['pe_array']; mem = d['memory']; noc = d['noc']; ports = d.get('ports', {'in_act':0,'weight':0,'out_act':0})
    # 僅保留 NoCConfig 支援的欄位，忽略 support_broadcast 等舊欄位
    noc_filtered = {k: noc[k] for k in ('bandwidth_bytes_per_cycle','latency_cycles','support_multicast') if k in noc}
    return HardwareConfig(
        pe_array=PEArrayConfig(**pa),
        ports=PortBandwidth(**ports),
        memory=MemoryConfig(**mem),
        noc=NoCConfig(**noc_filtered)
    )

def load_workload(d: Dict[str,Any]):
    t = d['type']
    if t == 'CONV2D':
        allowed = ['N','C','H','W','K','R','S','stride','padding','dtype_bytes']
        params = {k: d[k] for k in allowed if k in d}
        return Conv2DWorkload(**params)
    if t == 'GEMM':
        allowed = ['M','N','K','dtype_bytes']
        params = {k: d[k] for k in allowed if k in d}
        return GEMMWorkload(**params)
    if t == 'MHA':
        allowed = ['B','H','S','D','dtype_bytes','include_proj']
        params = {k: d[k] for k in allowed if k in d}
        return MHAWorkload(**params)
    raise ValueError(f"Unknown workload type {t}")

def load_workload_set(path: str) -> List[Tuple[str, Any]]:
    """
    載入 workload set JSON，格式：
    { "name": "ResNet50_800x800x3", "workloads": [ {"id":"conv1","type":"CONV2D",...}, ... ] }
    回傳 [(id, workload_obj), ...]
    """
    with open(path, 'r') as f:
        cfg = json.load(f)
    wls = []
    for i, item in enumerate(cfg.get('workloads', [])):
        wid = item.get('id') or f'w{i}'
        wl = load_workload(item)
        wls.append((wid, wl))
    if not wls:
        raise ValueError(f"No workloads found in set: {path}")
    return wls

def cmd_gen_mapping(args):
    debug(f"讀取輸入組態檔: {args.input}")
    with open(args.input, 'r') as f:
        cfg = json.load(f)
    hw = load_hw(cfg['hardware'])
    wl = load_workload(cfg['workload'])
    debug(f"Hardware: PEs={hw.pe_array.total_pes()} (rows={hw.pe_array.rows}, cols={hw.pe_array.cols}, arrays={hw.pe_array.arrays}), onchip={hw.memory.onchip_bytes}B, BW={hw.memory.bandwidth_bytes_per_cycle}B/cycle")
    debug(f"Workload type={cfg['workload']['type']} raw={cfg['workload']}")
    gen = MappingGenerator()
    perf = PerformanceModel()
    mappings = gen.generate(wl, hw)
    debug(f"產生候選 mapping 數量: {len(mappings)}")
    os.makedirs(args.out_dir, exist_ok=True)
    results: List[Dict[str,Any]] = []
    double_buffer = not args.no_double_buffer
    overlap = args.overlap_ratio
    debug(f"double_buffer={double_buffer} overlap_ratio={overlap}")
    # 驗證 / clamp overlap ratio
    if overlap < 0.0 or overlap > 1.0:
        original = overlap
        overlap = max(0.0, min(1.0, overlap))
        print(f"[warn] overlap-ratio {original} 超出 [0,1] 範圍，已自動 clamp 為 {overlap}")
    for m in mappings:
        debug(f"Estimating mapping {m.id} tiling={[(d.name,d.tile) for d in m.tiling.dims]} pe_util={m.spatial.pe_utilization:.3f}")
        est = perf.estimate(hw, m, double_buffer=double_buffer, overlap_load_store=overlap)
        path = os.path.join(args.out_dir, f"{m.id}.json")
        dump_ir_file(path, m, hw, est)
        debug(f" -> latency={est.latency_cycles} cycles energy={est.energy_pJ:.2f} pJ thr={est.throughput_ops_per_cycle:.4f} ops/cycle")
        rec = {
            'mapping_id': m.id,
            'latency': est.latency_cycles,
            'energy_pJ': est.energy_pJ,
            'throughput': est.throughput_ops_per_cycle,
            'double_buffer': double_buffer,
            'overlap_ratio': overlap
        }
        if isinstance(m.workload, Conv2DWorkload) and m.metadata:
            if 'num_ci_t' in m.metadata: rec['num_ci_t'] = m.metadata['num_ci_t']
            if 'ho_t' in m.metadata: rec['ho_t'] = m.metadata['ho_t']
            if 'row_pe_sets' in m.metadata: rec['row_pe_sets'] = m.metadata['row_pe_sets']
        results.append(rec)
    summary_path = os.path.join(args.out_dir, 'summary.json')
    with open(summary_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Generated {len(mappings)} mappings -> {args.out_dir}")


def load_ir(path: str) -> Dict[str,Any]:
    with open(path,'r') as f: return json.load(f)


def cmd_pick_best(args):
    files = glob.glob(os.path.join(args.ir_dir, '*.json'))
    best = None; best_val = None
    for fp in files:
        if fp.endswith('summary.json'): continue
        ir = load_ir(fp)
        perf = ir['performance']
        if args.objective == 'latency':
            val = perf['latency_cycles']
            better = best_val is None or val < best_val
        elif args.objective == 'energy':
            val = perf['energy_pJ']
            better = best_val is None or val < best_val
        else: # throughput
            val = perf['throughput_ops_per_cycle']
            better = best_val is None or val > best_val
        if better:
            best = ir; best_val = val
    if not best:
        print("No IR files found")
        return
    out = {'chosen_mapping': best['mapping_id'], 'objective': args.objective, 'value': best_val}
    if best['workload']['type'] == 'CONV2D':
        meta = best.get('mapping_metadata', {}) or {}
        if 'num_ci_t' in meta: out['num_ci_t'] = meta['num_ci_t']
        if 'ho_t' in meta: out['ho_t'] = meta['ho_t']
        if 'row_pe_sets' in meta: out['row_pe_sets'] = meta['row_pe_sets']
    print(json.dumps(out, indent=2))


def emit_c_runtime(ir_obj: Dict[str,Any]) -> str:
    wl_type = ir_obj['workload']['type']
    dims = ir_obj['tiling']['dimensions']
    lines = ["// Auto-generated mapping runtime config","#pragma once","#include <stdint.h>"]
    if wl_type == 'GEMM':
        lines.append("typedef struct { int tile_M; int tile_N; int tile_K; int num_M; int num_N; int num_K; } GEMMMappingConfig;\n")
        dM = dims.get('M',{}); dN = dims.get('N',{}); dK = dims.get('K',{})
        lines.append("static const GEMMMappingConfig g_gemm_cfg = { %d, %d, %d, %d, %d, %d };" % (
            dM.get('tile',1), dN.get('tile',1), dK.get('tile',1), dM.get('num_tiles',1), dN.get('num_tiles',1), dK.get('num_tiles',1)))
    elif wl_type == 'CONV2D':
        lines.append("typedef struct { int tile_C; int tile_K; int tile_Ho; int tile_Wo; int num_C; int num_K; int num_Ho; int num_Wo; int num_ci_t; int ho_t; int row_pe_sets; } Conv2DMappingConfig;\n")
        d = dims
        meta = ir_obj.get('mapping_metadata', {}) or {}
        num_ci_t = meta.get('num_ci_t', 0)
        ho_t_meta = meta.get('ho_t', d.get('Ho', {}).get('tile', 0))
        row_pe_sets = meta.get('row_pe_sets', 0)
        lines.append("static const Conv2DMappingConfig g_conv_cfg = { %d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d };" % (
            d.get('C',{}).get('tile',1), d.get('K',{}).get('tile',1), d.get('Ho',{}).get('tile',1), d.get('Wo',{}).get('tile',1),
            d.get('C',{}).get('num_tiles',1), d.get('K',{}).get('num_tiles',1), d.get('Ho',{}).get('num_tiles',1), d.get('Wo',{}).get('num_tiles',1),
            num_ci_t, ho_t_meta, row_pe_sets))
    elif wl_type == 'MHA':
        lines.append("typedef struct { int tile_S; int tile_D; int tile_H; int num_S; int num_D; int num_H; } MHAMappingConfig;\n")
        dS=dims.get('S',{}); dD=dims.get('D',{}); dH=dims.get('H',{})
        lines.append("static const MHAMappingConfig g_mha_cfg = { %d,%d,%d,%d,%d,%d };" % (
            dS.get('tile',1), dD.get('tile',1), dH.get('tile',1), dS.get('num_tiles',1), dD.get('num_tiles',1), dH.get('num_tiles',1)))
    else:
        lines.append("// Unknown workload type")
    return '\n'.join(lines)+"\n"

def cmd_dump_c_runtime(args):
    ir_obj = load_ir(args.ir_file)
    hdr = emit_c_runtime(ir_obj)
    if args.out:
        with open(args.out,'w') as f: f.write(hdr)
    else:
        print(hdr)

def cmd_plot_scatter(args):
    if scatter_mappings is None:
        print("matplotlib 未安裝或繪圖模組載入失敗，請先安裝 `matplotlib` 再試一次。")
        return
    title = args.title or f"HybridAcc mappings scatter ({os.path.basename(os.path.normpath(args.ir_dir))})"
    res = scatter_mappings(
        ir_dir=args.ir_dir,
        out=args.out,
        title=title,
        cmap=args.cmap,
        annotate=args.annotate,
        use_summary=not args.no_summary,
        show=args.show,
        pickbest=args.pickbest,
        objective=args.objective,
        annotate_leader=args.leader_lines,
        label_dx_frac=args.label_dx_frac,
        label_dy_frac=args.label_dy_frac,
        label_fontsize=args.label_fontsize,
    )
    if res.get('saved'):
        print(f"Saved plot -> {res.get('path')}")
    else:
        print(f"Plotted {res.get('count')} points")


def cmd_dse_pe_array(args):
    # 讀取 base 組態
    with open(args.input, 'r') as f:
        cfg = json.load(f)
    base_hw = cfg['hardware']

    produced_dirs: List[str] = []

    # plot-only: 僅掃描既有結果並繪圖
    if getattr(args, 'plot_only', False):
        if not os.path.isdir(args.out_root):
            raise FileNotFoundError(f"out-root not found: {args.out_root}")
        pat = re.compile(r'^r\d+c\d+a\d+$')
        for name in sorted(os.listdir(args.out_root)):
            p = os.path.join(args.out_root, name)
            if os.path.isdir(p) and pat.match(name):
                produced_dirs.append(p)
        if not produced_dirs:
            raise FileNotFoundError(f"No existing DSE case dirs under {args.out_root}")
    else:
        # 判斷單一 workload 或 workload set
        workload_set: List[Tuple[str, Any]] = []
        if getattr(args, 'workload_set', None):
            workload_set = load_workload_set(args.workload_set)
            debug(f"載入 workload set，共 {len(workload_set)} 個 workloads")
        else:
            wl = load_workload(cfg['workload'])
            workload_set = [('single', wl)]

        rows_list = args.rows if args.rows else [base_hw['pe_array']['rows']]
        cols_list = args.cols if args.cols else [base_hw['pe_array']['cols']]
        arrays_list = args.arrays if args.arrays else [base_hw['pe_array']['arrays']]

        os.makedirs(args.out_root, exist_ok=True)

        gen = MappingGenerator()
        perf = PerformanceModel()

        for r in rows_list:
            for c in cols_list:
                for a in arrays_list:
                    hw_cfg = dict(base_hw)
                    hw_cfg['pe_array'] = {'rows': int(r), 'cols': int(c), 'arrays': int(a)}
                    hw = load_hw(hw_cfg)
                    out_dir = os.path.join(args.out_root, f"r{r}c{c}a{a}")
                    os.makedirs(out_dir, exist_ok=True)
                    debug(f"[DSE] Generating for PE rows={r} cols={c} arrays={a} -> {out_dir}")

                    # 多 workload：在各自子資料夾下產生 IR 與 summary
                    agg_records: List[Dict[str, Any]] = []
                    for wid, wl in workload_set:
                        wl_dir = os.path.join(out_dir, wid)
                        os.makedirs(wl_dir, exist_ok=True)
                        mappings = gen.generate(wl, hw)
                        results: List[Dict[str,Any]] = []
                        for m in mappings:
                            est = perf.estimate(hw, m, double_buffer=not args.no_double_buffer, overlap_load_store=args.overlap_ratio)
                            path = os.path.join(wl_dir, f"{m.id}.json")
                            dump_ir_file(path, m, hw, est)
                            rec = {
                                'mapping_id': m.id,
                                'latency': est.latency_cycles,
                                'energy_pJ': est.energy_pJ,
                                'throughput': est.throughput_ops_per_cycle,
                                'double_buffer': not args.no_double_buffer,
                                'overlap_ratio': args.overlap_ratio
                            }
                            if isinstance(m.workload, Conv2DWorkload) and m.metadata:
                                if 'num_ci_t' in m.metadata: rec['num_ci_t'] = m.metadata['num_ci_t']
                                if 'ho_t' in m.metadata: rec['ho_t'] = m.metadata['ho_t']
                                if 'row_pe_sets' in m.metadata: rec['row_pe_sets'] = m.metadata['row_pe_sets']
                            results.append(rec)
                        with open(os.path.join(wl_dir, 'summary.json'), 'w') as f:
                            json.dump(results, f, indent=2)

                    # 針對此硬體彙總最佳結果（每個 workload 選一個最佳 mapping）
                    def _find_best_for_wl_dir(dir_path: str, objective: str) -> Dict[str, Any]:
                        best = None; best_val = None; best_ir = None
                        for fp in glob.glob(os.path.join(dir_path, '*.json')):
                            if fp.endswith('summary.json'): continue
                            ir = load_ir(fp)
                            perfm = ir['performance']
                            if objective == 'latency':
                                val = perfm['latency_cycles']; better = (best_val is None) or (val < best_val)
                            elif objective == 'throughput':
                                val = perfm['throughput_ops_per_cycle']; better = (best_val is None) or (val > best_val)
                            else:
                                val = perfm['energy_pJ']; better = (best_val is None) or (val < best_val)
                            if better:
                                best = {
                                    'mapping_id': ir['mapping_id'],
                                    'latency': perfm['latency_cycles'],
                                    'throughput': perfm['throughput_ops_per_cycle'],
                                    'util': perfm.get('mac_util', ir.get('spatial',{}).get('pe_utilization', 0.0)),
                                    'energy_pJ': perfm.get('energy_pJ', None),
                                }
                                best_val = val; best_ir = ir
                        return best or {}

                    # 聚合每個 workload 的最佳結果
                    for wid, _ in workload_set:
                        wl_dir = os.path.join(out_dir, wid)
                        b = _find_best_for_wl_dir(wl_dir, args.objective)
                        if b:
                            b['workload_id'] = wid
                            agg_records.append(b)

                    # 計算彙總統計
                    def _safe_var(values: List[float]) -> float:
                        n = len(values)
                        if n <= 1: return 0.0
                        mean = sum(values) / n
                        return sum((v - mean)**2 for v in values) / (n - 1)

                    latencies = [r['latency'] for r in agg_records] or [0.0]
                    utils = [r.get('util', 0.0) for r in agg_records] or [0.0]
                    lat_mean = float(sum(latencies) / len(latencies))
                    lat_var = float(_safe_var(latencies))
                    util_mean = float(sum(utils) / len(utils))
                    util_var = float(_safe_var(utils))

                    agg = {
                        'hardware': {'rows': int(r), 'cols': int(c), 'arrays': int(a)},
                        'objective': args.objective,
                        'per_workload_best': agg_records,
                        'stats': {
                            'latency_mean': lat_mean,
                            'latency_var': lat_var,
                            'util_mean': util_mean,
                            'util_var': util_var
                        }
                    }
                    with open(os.path.join(out_dir, 'agg_summary.json'), 'w') as f:
                        json.dump(agg, f, indent=2)

                    produced_dirs.append(out_dir)

    # 聚合繪圖
    if args.plot_mode == 'throughput-latency':
        if scatter_best_across_dirs is None:
            print("已完成 DSE 產生，但未安裝 matplotlib，無法繪圖。")
            return
        labels = [os.path.basename(d) for d in produced_dirs]
        title = args.title or f"PE-array DSE ({os.path.basename(os.path.normpath(args.out_root))})"
        res = scatter_best_across_dirs(
            ir_dirs=produced_dirs,
            labels=labels,
            out=args.plot_out,
            title=title,
            cmap=args.cmap,
            objective=args.objective,
            annotate=not args.no_annotate,
            show=args.show,
            annotate_leader=args.leader_lines,
            label_dx_frac=args.label_dx_frac,
            label_dy_frac=args.label_dy_frac,
            label_fontsize=args.label_fontsize,
        )
        if res.get('saved'):
            print(f"Saved DSE plot -> {res.get('path')}")
        else:
            print(f"Plotted {res.get('count')} best points")
    elif args.plot_mode == 'util-latency':
        if scatter_util_latency_across_dirs is None:
            print("已完成 DSE 產生，但未安裝 matplotlib，無法繪圖。")
            return
        labels = [os.path.basename(d) for d in produced_dirs]
        title = args.title or f"PE-array DSE (util vs latency)"
        res = scatter_util_latency_across_dirs(
            ir_dirs=produced_dirs,
            labels=labels,
            out=args.plot_out,
            title=title,
            cmap=args.cmap,
            show=args.show,
            annotate=not args.no_annotate,
            annotate_leader=args.leader_lines,
            label_dx_frac=args.label_dx_frac,
            label_dy_frac=args.label_dy_frac,
            label_fontsize=args.label_fontsize,
        )
        if res.get('saved'):
            print(f"Saved DSE plot -> {res.get('path')}")
        else:
            print(f"Plotted {res.get('count')} aggregated points")
    elif args.plot_mode == 'box':
        if boxplot_latency_across_dirs is None:
            print("已完成 DSE 產生，但未安裝 matplotlib，無法繪圖。")
            return
        labels = [os.path.basename(d) for d in produced_dirs]
        title = args.title or f"PE-array DSE (latency distribution across workloads)"
        res = boxplot_latency_across_dirs(
            ir_dirs=produced_dirs,
            labels=labels,
            out=args.plot_out,
            title=title,
            cmap=args.cmap,
            show=args.show,
        )
        if res.get('saved'):
            print(f"Saved DSE plot -> {res.get('path')}")
        else:
            print(f"Plotted {res.get('count')} boxes")

def build_parser():
    p = argparse.ArgumentParser(prog='hybridacc')
    p.add_argument('--debug', action='store_true', help='啟用 debug 訊息 (也可用環境變數 HYBRIDACC_DEBUG=1)')
    sp = p.add_subparsers(dest='cmd')

    g = sp.add_parser('gen-mapping')
    g.add_argument('-i','--input', required=True)
    g.add_argument('-o','--out-dir', required=True)
    g.add_argument('--no-double-buffer', action='store_true', help='停用 double buffering (預設啟用)')
    g.add_argument('--overlap-ratio', type=float, default=0.8, help='0~1 之間的 load/store 與 compute 重疊比例 (預設 0.8)')
    g.set_defaults(func=cmd_gen_mapping)

    b = sp.add_parser('pick-best')
    b.add_argument('-d','--ir-dir', required=True)
    b.add_argument('-obj','--objective', choices=['latency','energy','throughput'], default='latency')
    b.set_defaults(func=cmd_pick_best)

    c = sp.add_parser('dump-c-runtime')
    c.add_argument('-f','--ir-file', required=True)
    c.add_argument('-o','--out')
    c.set_defaults(func=cmd_dump_c_runtime)

    # 新增繪圖子指令
    ps = sp.add_parser('plot-scatter', help='繪製 mapping 結果散佈圖 (x=throughput, y=latency, 色彩=utilization)')
    ps.add_argument('-d','--ir-dir', required=True, help='IR 與 summary.json 所在資料夾')
    ps.add_argument('-o','--out', help='輸出影像路徑，例如 outputs/scatter.png')
    ps.add_argument('--title', help='自訂圖表標題')
    ps.add_argument('--cmap', default='viridis', help='matplotlib 顏色表')
    ps.add_argument('--annotate', action='store_true', help='顯示 mapping_id 標籤')
    ps.add_argument('--leader-lines', action='store_true', help='標籤使用導線避開資料點')
    ps.add_argument('--label-dx-frac', type=float, default=0.06, help='標籤水平方向位移比例（搭配 --leader-lines）')
    ps.add_argument('--label-dy-frac', type=float, default=0.035, help='標籤之間的最小垂直間距比例（搭配 --leader-lines）')
    ps.add_argument('--label-fontsize', type=int, default=8, help='標籤字體大小（搭配 --leader-lines）')
    ps.add_argument('--no-summary', action='store_true', help='忽略 summary.json，直接從 IR 讀取')
    ps.add_argument('--show', action='store_true', help='顯示圖像 (不另存檔)')
    ps.add_argument('--pickbest', action='store_true', help='只繪製最佳 mapping')
    ps.add_argument('-obj','--objective', choices=['latency','energy','throughput'], default='latency', help='擇優目標 (搭配 --pickbest)')
    ps.set_defaults(func=cmd_plot_scatter)

    # 硬體 DSE：掃描 PE 陣列參數（支援多 workload 聚合）
    dse = sp.add_parser('dse-pe-array', help='針對 pe_array 參數 (rows/cols/arrays) 做 DSE，支援工作負載集合聚合分析與繪圖')
    dse.add_argument('-i','--input', required=True, help='輸入組態檔（內含 base hardware 與可選單一 workload）')
    dse.add_argument('--workload-set', help='工作負載集合 JSON（如 examples/workload_sets/resnet50_800x800x3.json）')
    dse.add_argument('-o','--out-root', required=True, help='輸出根目錄，會在底下建立 r{rows}c{cols}a{arrays} 子資料夾')
    dse.add_argument('--rows', type=int, nargs='*', help='欲掃描的 rows 列表，如 4 8 16')
    dse.add_argument('--cols', type=int, nargs='*', help='欲掃描的 cols 列表，如 4 8 16')
    dse.add_argument('--arrays', type=int, nargs='*', help='欲掃描的 arrays 列表，如 1 2 4')
    dse.add_argument('--no-double-buffer', action='store_true', help='停用 double buffering (預設啟用)')
    dse.add_argument('--overlap-ratio', type=float, default=0.8, help='0~1 之間的 load/store 與 compute 重疊比例 (預設 0.8)')
    dse.add_argument('--plot-out', required=True, help='彙整繪圖輸出影像路徑，例如 outputs/dse_scatter.png')
    dse.add_argument('--title', help='自訂 DSE 圖表標題')
    dse.add_argument('--cmap', default='viridis', help='matplotlib 顏色表')
    dse.add_argument('--objective', choices=['latency','energy','throughput'], default='latency', help='各硬體擇優目標')
    dse.add_argument('--plot-mode', choices=['throughput-latency','util-latency','box'], default='throughput-latency', help='圖表模式：thr-lat(舊)、util-lat(新)、box(新)')
    dse.add_argument('--no-annotate', action='store_true', help='關閉點標籤（預設顯示 rXcYaZ）')
    dse.add_argument('--leader-lines', action='store_true', help='標籤使用導線避開資料點')
    dse.add_argument('--label-dx-frac', type=float, default=0.06, help='標籤水平方向位移比例（搭配 --leader-lines）')
    dse.add_argument('--label-dy-frac', type=float, default=0.035, help='標籤之間的最小垂直間距比例（搭配 --leader-lines）')
    dse.add_argument('--label-fontsize', type=int, default=8, help='標籤字體大小（搭配 --leader-lines）')
    dse.add_argument('--show', action='store_true', help='顯示圖像 (不另存檔)')
    dse.add_argument('--plot-only', action='store_true', help='只繪圖，不重新產生/估算（從 out-root 既有結果）')
    dse.set_defaults(func=cmd_dse_pe_array)

    return p

def main():
    parser = build_parser()
    args = parser.parse_args()
    if getattr(args, 'debug', False):
        enable_debug()
        debug('Debug mode 啟用')
    if not hasattr(args, 'func'):
        parser.print_help(); return
    args.func(args)

if __name__ == '__main__':
    main()
