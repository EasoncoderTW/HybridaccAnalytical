import argparse, json, os, glob, re, csv, math, random
from typing import Any, Dict, List, Tuple
from ..core.types import (HardwareConfig, PEArrayConfig, PortBandwidth, MemoryConfig, NoCConfig,
                         Conv2DWorkload, GEMMWorkload, MHAWorkload, EstimationResult, PerfTuningConfig)
from ..mapping.generator import MappingGenerator
from ..cost.performance import PerformanceModel
from ..ir.exporter import dump_ir_file, mapping_to_ir
from ..ir import exporter as ir_exporter
from ..core.log import enable_debug, debug, is_debug
try:
    from ..plot import scatter_mappings, scatter_best_across_dirs
    from ..plot import scatter_util_latency_across_dirs, boxplot_latency_across_dirs
    from ..plot import roofline_across_dirs
    from ..plot import roofline_multilevel_across_dirs
except Exception:
    scatter_mappings = None  # 允許未安裝繪圖相依時仍可使用其他子指令
    scatter_best_across_dirs = None
    scatter_util_latency_across_dirs = None
    boxplot_latency_across_dirs = None
    roofline_across_dirs = None
    roofline_multilevel_across_dirs = None

WL_TYPES = { 'CONV2D': Conv2DWorkload, 'GEMM': GEMMWorkload, 'MHA': MHAWorkload }

# Phase A: helper for deprecation warnings
def _warn(msg: str):
    print(f"[WARN] {msg}")

# Phase B/C constants
INDEX_FILENAME = 'index.json'

# Phase D: overlap policy 映射表 (新別名 -> 舊值)
OVERLAP_ALIAS = {
    'serial': 'serial_all',
    'dram_overlap': 'dram_plus_max',
    'full_overlap': 'max_all'
}

def _save_index(root: str, entries: List[Dict[str, Any]]):
    path = os.path.join(root, INDEX_FILENAME)
    with open(path, 'w') as f:
        json.dump({'version': 1, 'hardwares': entries}, f, indent=2)

def _load_index(root: str) -> List[Dict[str, Any]]:
    path = os.path.join(root, INDEX_FILENAME)
    if not os.path.isfile(path):
        return []
    with open(path,'r') as f:
        data = json.load(f)
    return data.get('hardwares', [])

def load_hw(d: Dict[str,Any]) -> HardwareConfig:
    pa = d['pe_array']; mem = d['memory']; noc = d['noc']; ports = d.get('ports', {'in_act':0,'weight':0,'out_act':0})
    # 僅保留 NoCConfig 支援的欄位（移除 support_multicast，預設視為支援 multicast）
    noc_filtered = {k: noc[k] for k in ('bandwidth_bytes_per_cycle','latency_cycles') if k in noc}
    perf_cfg_raw = d.get('perf') or {}
    perf_cfg = PerfTuningConfig(**{k: perf_cfg_raw[k] for k in ['eta_noc_parallel','eta_sram_parallel','overlap_policy','include_transfer_energy'] if k in perf_cfg_raw}) if perf_cfg_raw else None
    return HardwareConfig(
        pe_array=PEArrayConfig(**pa),
        ports=PortBandwidth(**ports),
        memory=MemoryConfig(**mem),
        noc=NoCConfig(**noc_filtered),
        perf=perf_cfg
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
        # 新版支援 S_q/S_k；相容舊欄位 S -> S_q=S_k=S
        params: Dict[str, Any] = {}
        params['B'] = int(d['B'])
        params['H'] = int(d['H'])
        if 'S_q' in d or 'S_k' in d:
            Sq = int(d.get('S_q', d.get('S') or d.get('S_k')))
            Sk = int(d.get('S_k', d.get('S') or Sq))
        else:
            Sq = Sk = int(d['S'])
        params['S_q'] = Sq
        params['S_k'] = Sk
        params['D'] = int(d['D'])
        if 'dtype_bytes' in d: params['dtype_bytes'] = int(d['dtype_bytes'])
        if 'include_proj' in d: params['include_proj'] = bool(d['include_proj'])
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

# 新增：通用載入 workload(s) 檔案，可與單一格式相容
def load_workloads_file(path: str) -> List[Tuple[str, Any]]:
    """支援兩種格式:
    1) 單一: { "workload": { "type": "CONV2D", ... } }
    2) 多筆: { "workloads": [ {"id":"w1", "type":"GEMM", ...}, ... ] }
    回傳 [(id, workload_obj)]
    """
    with open(path, 'r') as f:
        data = json.load(f)
    if 'workload' in data:  # 單一
        wl_obj = load_workload(data['workload'])
        return [(data.get('id') or 'single', wl_obj)]
    if 'workloads' in data:  # 多筆
        out: List[Tuple[str, Any]] = []
        for i, item in enumerate(data['workloads']):
            wid = item.get('id') or f'w{i}'
            out.append((wid, load_workload(item)))
        if not out:
            raise ValueError(f"No workloads in workloads file: {path}")
        return out
    raise ValueError(f"Unsupported workloads file format (expect 'workload' or 'workloads'): {path}")

# 新增：通用載入 hardware(s) 檔案，可與單一格式相容
def load_hardware_list(path: str) -> List[Tuple[str, Dict[str, Any]]]:
    """支援格式:
    1) 單一: { "hardware": { ... } }
    2) 多筆: { "hardwares": [ {"id":"h1", "hardware":{...}}, { ...直接 hardware 欄位... } ] }
       若元素沒有 'hardware' 包裹，視其本身為 hardware config。
    回傳 [(hid, hardware_dict)]
    """
    with open(path, 'r') as f:
        data = json.load(f)
    items: List[Tuple[str, Dict[str, Any]]] = []
    if 'hardware' in data:  # 單一
        hw_cfg = data['hardware']
        pa = hw_cfg.get('pe_array', {})
        hid = data.get('id') or f"r{pa.get('rows','?')}c{pa.get('cols','?')}a{pa.get('arrays','?')}"
        items.append((hid, hw_cfg))
        return items
    if 'hardwares' in data:
        for i, entry in enumerate(data['hardwares']):
            if 'hardware' in entry:
                hw_cfg = entry['hardware']
                hid = entry.get('id')
            else:
                hw_cfg = entry
                hid = entry.get('id')
            pa = hw_cfg.get('pe_array', {})
            if not hid:
                hid = f"r{pa.get('rows','?')}c{pa.get('cols','?')}a{pa.get('arrays','?')}"
            items.append((hid, hw_cfg))
        if not items:
            raise ValueError(f"No hardware entries in file: {path}")
        return items
    raise ValueError(f"Unsupported hardware file format (expect 'hardware' or 'hardwares'): {path}")

def cmd_gen_mapping(args):
    debug(f"讀取輸入組態檔: {args.input}")
    with open(args.input, 'r') as f:
        base_cfg = json.load(f)
    # Phase B: 支援多 workloads / hardwares
    workloads: List[Tuple[str, Any]] = []
    hardwares: List[Tuple[str, Dict[str, Any]]] = []
    # 工作負載決策
    if getattr(args,'workloads',None):
        workloads = load_workloads_file(args.workloads)
    else:
        wl_raw = base_cfg.get('workload')
        if not wl_raw:
            raise ValueError('input 缺少 workload，且未提供 --workloads')
        workloads = [(base_cfg.get('id') or 'single', load_workload(wl_raw))]
    # 硬體決策
    if getattr(args,'hardwares',None):
        hardwares = load_hardware_list(args.hardwares)
    else:
        hw_raw = base_cfg.get('hardware')
        if not hw_raw:
            raise ValueError('input 缺少 hardware，且未提供 --hardwares')
        pa = hw_raw.get('pe_array', {})
        hid = f"r{pa.get('rows')}c{pa.get('cols')}a{pa.get('arrays')}"
        hardwares = [(hid, hw_raw)]

    os.makedirs(args.out_dir, exist_ok=True)
    gen = MappingGenerator()
    perf = PerformanceModel()
    total_cases = len(workloads) * len(hardwares)
    case_idx = 0

    # 解析 overlap 新別名
    if getattr(args,'overlap_policy',None) in OVERLAP_ALIAS:
        args.overlap_policy = OVERLAP_ALIAS[args.overlap_policy]

    for hid, hw_cfg in hardwares:
        hw = load_hw(hw_cfg)
        if hw.perf is None:
            hw.perf = PerfTuningConfig()
        if getattr(args, 'eta_noc', None) is not None: hw.perf.eta_noc_parallel = args.eta_noc
        if getattr(args, 'eta_sram', None) is not None: hw.perf.eta_sram_parallel = args.eta_sram
        if getattr(args, 'overlap_policy', None): hw.perf.overlap_policy = args.overlap_policy
        if hasattr(args,'include_transfer_energy'):
            hw.perf.include_transfer_energy = args.include_transfer_energy
        hw_dir = os.path.join(args.out_dir, hid) if len(hardwares)>1 else args.out_dir
        os.makedirs(hw_dir, exist_ok=True)
        for wid, wl in workloads:
            case_idx += 1
            if getattr(args,'progress',False):
                print(f"[Progress] {case_idx}/{total_cases} HW={hid} WL={wid}")
            wl_dir = os.path.join(hw_dir, wid) if len(workloads)>1 else hw_dir
            os.makedirs(wl_dir, exist_ok=True)
            mappings = gen.generate(wl, hw)
            if getattr(args,'limit_mappings',None):
                mappings = mappings[:args.limit_mappings]
            debug(f"產生候選 mapping 數量: {len(mappings)} (HW={hid} WL={wid})")
            results: List[Dict[str,Any]] = []
            for m in mappings:
                est = perf.estimate(hw, m)
                path = os.path.join(wl_dir, f"{m.id}.json")
                dump_ir_file(path, m, hw, est)
                rec = {
                    'mapping_id': m.id,
                    'latency': est.latency_cycles,
                    'energy_pJ': est.energy_pJ,
                    'throughput': est.throughput_ops_per_cycle
                }
                if isinstance(m.workload, Conv2DWorkload) and m.metadata:
                    if 'num_ci_t' in m.metadata: rec['num_ci_t'] = m.metadata['num_ci_t']
                    if 'ho_t' in m.metadata: rec['ho_t'] = m.metadata['ho_t']
                    if 'row_pe_sets' in m.metadata: rec['row_pe_sets'] = m.metadata['row_pe_sets']
                results.append(rec)
            with open(os.path.join(wl_dir, 'summary.json'), 'w') as f:
                json.dump(results, f, indent=2)
    print(f"完成 {total_cases} 組 (硬體 x 工作負載) 映射生成 -> {args.out_dir}")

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

def cmd_expand_module(args):
    # 延遲載入，避免未用到時產生不必要相依
    mod_type = args.type
    with open(args.spec, 'r') as f:
        spec = json.load(f)
    if mod_type == 'detr':
        try:
            from ..modules import expand_detr_module
        except Exception as e:
            raise ImportError(f"modules.expand_detr_module 載入失敗: {e}")
        out_obj = expand_detr_module(spec)
    else:
        raise ValueError(f"Unsupported module type: {mod_type}")
    if getattr(args, 'only_workloads', False):
        out_data = { 'workloads': out_obj.get('workloads', []) }
    else:
        out_data = out_obj
    js = json.dumps(out_data, indent=2)
    if getattr(args, 'out', None):
        os.makedirs(os.path.dirname(args.out), exist_ok=True) if os.path.dirname(args.out) else None
        with open(args.out, 'w') as f:
            f.write(js + "\n")
        print(f"Saved expanded workloads -> {args.out}")
    else:
        print(js)

def cmd_dse_pe_array(args):
    if getattr(args, 'plot_out', None) is None and not getattr(args, 'show', False):
        _warn("未提供 --plot-output，且未使用 --show，將不輸出圖檔。")
    with open(args.input, 'r') as f:
        cfg = json.load(f)
    base_hw = cfg['hardware']

    produced_dirs: List[str] = []

    if getattr(args, 'plot_only', False):
        if not os.path.isdir(args.out_root):
            raise FileNotFoundError(f"out-root not found: {args.out_root}")
        index_entries = _load_index(args.out_root)
        if index_entries:
            for ent in index_entries:
                p = os.path.join(args.out_root, ent['id'])
                if os.path.isfile(os.path.join(p,'agg_summary.json')):
                    produced_dirs.append(p)
        else:
            for name in sorted(os.listdir(args.out_root)):
                p = os.path.join(args.out_root, name)
                if os.path.isdir(p) and os.path.isfile(os.path.join(p, 'agg_summary.json')):
                    produced_dirs.append(p)
        if not produced_dirs:
            raise FileNotFoundError(f"No existing DSE case dirs (with agg_summary.json) under {args.out_root}")
    else:
        if getattr(args,'workloads',None):
            workload_set = load_workloads_file(args.workloads)
        else:
            wl = load_workload(cfg['workload'])
            workload_set = [('single', wl)]

        if getattr(args,'hardwares',None):
            hardware_list = load_hardware_list(args.hardwares)
        else:
            rows_list = args.rows if args.rows else [base_hw['pe_array']['rows']]
            cols_list = args.cols if args.cols else [base_hw['pe_array']['cols']]
            arrays_list = args.arrays if args.arrays else [base_hw['pe_array']['arrays']]
            hardware_list: List[Tuple[str, Dict[str, Any]]] = []
            for r in rows_list:
                for c in cols_list:
                    for a in arrays_list:
                        hw_cfg = dict(base_hw)
                        hw_cfg['pe_array'] = {'rows': int(r), 'cols': int(c), 'arrays': int(a)}
                        hid = f"r{r}c{c}a{a}"
                        hardware_list.append((hid, hw_cfg))
        debug(f"[DSE] 總硬體組態數: {len(hardware_list)}")

        os.makedirs(args.out_root, exist_ok=True)
        gen = MappingGenerator()
        perf = PerformanceModel()
        total_cases = len(hardware_list) * len(workload_set)
        case_idx = 0

        if getattr(args,'overlap_policy',None) in OVERLAP_ALIAS:
            args.overlap_policy = OVERLAP_ALIAS[args.overlap_policy]

        for hid, hw_cfg in hardware_list:
            pa = hw_cfg['pe_array']
            r, c, a = pa['rows'], pa['cols'], pa['arrays']
            if getattr(args, 'max_pes', None):
                pes = r * c * a
                if pes > args.max_pes:
                    debug(f"[DSE] Skip {hid} (PEs={pes} > max {args.max_pes})")
                    continue
            hw = load_hw(hw_cfg)
            if hw.perf is None:
                hw.perf = PerfTuningConfig()
            if getattr(args, 'eta_noc', None) is not None: hw.perf.eta_noc_parallel = args.eta_noc
            if getattr(args, 'eta_sram', None) is not None: hw.perf.eta_sram_parallel = args.eta_sram
            if getattr(args, 'overlap_policy', None): hw.perf.overlap_policy = args.overlap_policy
            if hasattr(args,'include_transfer_energy'):
                hw.perf.include_transfer_energy = args.include_transfer_energy
            out_dir = os.path.join(args.out_root, hid)
            os.makedirs(out_dir, exist_ok=True)
            debug(f"[DSE] Generating for {hid} -> {out_dir}")

            agg_records: List[Dict[str, Any]] = []
            for wid, wl in workload_set:
                case_idx += 1
                if getattr(args,'progress',False):
                    print(f"[Progress] {case_idx}/{total_cases} HW={hid} WL={wid}")
                wl_dir = os.path.join(out_dir, wid)
                os.makedirs(wl_dir, exist_ok=True)
                mappings = gen.generate(wl, hw)
                if getattr(args,'limit_mappings',None):
                    mappings = mappings[:args.limit_mappings]
                results: List[Dict[str,Any]] = []
                for m in mappings:
                    est = perf.estimate(hw, m)
                    path = os.path.join(wl_dir, f"{m.id}.json")
                    dump_ir_file(path, m, hw, est)
                    rec = {
                        'mapping_id': m.id,
                        'latency': est.latency_cycles,
                        'energy_pJ': est.energy_pJ,
                        'throughput': est.throughput_ops_per_cycle
                    }
                    if isinstance(m.workload, Conv2DWorkload) and m.metadata:
                        if 'num_ci_t' in m.metadata: rec['num_ci_t'] = m.metadata['num_ci_t']
                        if 'ho_t' in m.metadata: rec['ho_t'] = m.metadata['ho_t']
                        if 'row_pe_sets' in m.metadata: rec['row_pe_sets'] = m.metadata['row_pe_sets']
                    results.append(rec)
                with open(os.path.join(wl_dir, 'summary.json'), 'w') as f:
                    json.dump(results, f, indent=2)

            def _find_best_for_wl_dir(dir_path: str, objective: str) -> Dict[str, Any]:
                best = None; best_val = None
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
                        best_val = val
                return best or {}

            for wid, _ in workload_set:
                wl_dir = os.path.join(out_dir, wid)
                b = _find_best_for_wl_dir(wl_dir, args.objective)
                if b:
                    b['workload_id'] = wid
                    agg_records.append(b)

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
                'hardware': {'id': hid, 'rows': int(r), 'cols': int(c), 'arrays': int(a), 'raw': hw_cfg},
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

        index_entries = []
        for d in produced_dirs:
            hid = os.path.basename(d)
            index_entries.append({'id': hid, 'agg_summary': os.path.join(hid, 'agg_summary.json')})
        _save_index(args.out_root, index_entries)

    if not getattr(args,'plot_only',False) and (getattr(args,'export_csv',None) or getattr(args,'export_json',None)):
        rows_out = []
        for d in produced_dirs:
            agg_path = os.path.join(d,'agg_summary.json')
            with open(agg_path,'r') as f: agg = json.load(f)
            hw = agg['hardware']
            stats = agg['stats']
            for rec in agg['per_workload_best']:
                rows_out.append({
                    'hardware_id': hw['id'],
                    'rows': hw['rows'], 'cols': hw['cols'], 'arrays': hw['arrays'],
                    'workload_id': rec['workload_id'],
                    'latency': rec['latency'],
                    'throughput': rec['throughput'],
                    'util': rec.get('util'),
                    'energy_pJ': rec.get('energy_pJ'),
                    'latency_mean': stats['latency_mean'],
                    'latency_var': stats['latency_var'],
                    'util_mean': stats['util_mean'],
                    'util_var': stats['util_var']
                })
        if getattr(args,'export_csv',None):
            csv_path = args.export_csv
            with open(csv_path,'w',newline='') as f:
                if rows_out:
                    writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
                    writer.writeheader(); writer.writerows(rows_out)
            print(f"Exported CSV -> {csv_path} ({len(rows_out)} rows)")
        if getattr(args,'export_json',None):
            js_path = args.export_json
            with open(js_path,'w') as f: json.dump(rows_out, f, indent=2)
            print(f"Exported JSON -> {js_path} ({len(rows_out)} rows)")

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
    elif args.plot_mode == 'roofline':
        if roofline_across_dirs is None:
            print("已完成 DSE 產生，但未安裝 matplotlib/numpy，無法繪 Roofline 圖。")
            return
        labels = [os.path.basename(d) for d in produced_dirs]
        title = args.title or f"PE-array DSE (roofline)"
        res = roofline_across_dirs(
            ir_dirs=produced_dirs,
            labels=labels,
            out=args.plot_out,
            title=title,
            show=args.show,
            annotate=not args.no_annotate,
        )
        if res.get('saved'):
            print(f"Saved DSE plot -> {res.get('path')}")
        else:
            print(f"Plotted {res.get('count')} roofline points")
    elif args.plot_mode in ('roofline-multilevel','roofline-multi'):
        if roofline_multilevel_across_dirs is None:
            print("已完成 DSE 產生，但未安裝 matplotlib/numpy，無法繪多層 Roofline 圖。")
            return
        labels = [os.path.basename(d) for d in produced_dirs]
        title = args.title or f"PE-array DSE (roofline-multilevel)"
        res = roofline_multilevel_across_dirs(
            ir_dirs=produced_dirs,
            labels=labels,
            out=args.plot_out,
            title=title,
            show=args.show,
            annotate=not args.no_annotate,
            clamp_points=getattr(args,'clamp_points', False),
            mark_exceed=(not getattr(args,'no_mark_exceed', False)),
            x_oi_source=getattr(args,'x_oi_source','dram'),
            ncols=getattr(args,'ncols', 3),
            use_effective_bw=(not getattr(args,'no_effective_bw', False)),
        )
        if res.get('saved'):
            print(f"Saved DSE plot -> {res.get('path')}")
        else:
            print(f"Plotted {res.get('count')} roofline points")

def cmd_show_traffic(args):
    ir_obj = load_ir(args.ir_file)
    traffic = ir_obj.get('traffic', {})
    if not traffic:
        print('traffic 區塊不存在'); return
    total = traffic.get('total_DRAM_bytes', 0.0)
    fields = [
        'DRAM_weight_read_bytes','DRAM_weight_write_bytes',
        'DRAM_input_read_bytes','DRAM_input_write_bytes',
        'DRAM_output_read_bytes','DRAM_output_write_bytes'
    ]
    if args.format == 'json':
        out = {
            'mapping_id': ir_obj.get('mapping_id'),
            'total_DRAM_bytes': total,
            'breakdown': {f: traffic.get(f,0) for f in fields if traffic.get(f,0)>0},
            'agg': {
                'weight': traffic.get('DRAM_weight_bytes',0),
                'input': traffic.get('DRAM_input_bytes',0),
                'output': traffic.get('DRAM_output_bytes',0)
            },
            'memory_cycles_breakdown': ir_obj.get('performance',{}).get('memory_cycles_breakdown')
        }
        print(json.dumps(out, indent=2)); return
    if args.format == 'csv':
        hdr = ['mapping_id','total_DRAM_bytes'] + fields + ['agg_weight','agg_input','agg_output']
        rows = []
        row = [ir_obj.get('mapping_id'), int(total)]
        for f in fields: row.append(int(traffic.get(f,0)))
        row += [int(traffic.get('DRAM_weight_bytes',0)), int(traffic.get('DRAM_input_bytes',0)), int(traffic.get('DRAM_output_bytes',0))]
        rows.append(row)
        print(','.join(hdr))
        for r in rows:
            print(','.join(str(v) for v in r))
        return
    print(f"IR: {ir_obj.get('mapping_id')}  total_DRAM_bytes={total:,.0f}")
    for f in fields:
        val = traffic.get(f, 0.0)
        if val <= 0: continue
        if args.percent and total > 0:
            pct = val / total * 100
            print(f"  {f}: {val:,.0f} ({pct:.2f}%)")
        else:
            print(f"  {f}: {val:,.0f}")
    agg_w = traffic.get('DRAM_weight_bytes', 0.0)
    agg_i = traffic.get('DRAM_input_bytes', 0.0)
    agg_o = traffic.get('DRAM_output_bytes', 0.0)
    print(f"  Aggregated weight/input/output: {agg_w:,.0f} / {agg_i:,.0f} / {agg_o:,.0f}")
    if total and (agg_w + agg_i + agg_o) and abs((agg_w + agg_i + agg_o) - total) > 1e-6:
        print("  [WARN] aggregated sums != total_DRAM_bytes")
    perf = ir_obj.get('performance', {})
    mc_bd = perf.get('memory_cycles_breakdown')
    if mc_bd:
        mc_total = perf.get('memory_cycles', 0) or sum(mc_bd.values()) or 1
        print(f"  memory_cycles={perf.get('memory_cycles')} breakdown:")
        for k,v in mc_bd.items():
            pct = v / mc_total * 100
            print(f"    {k}: {v} ({pct:.1f}%)")

def cmd_run_job(args):
    with open(args.file,'r') as f:
        job = json.load(f)
    cmd = job.get('command') or job.get('cmd') or job.get('type')
    if cmd not in ('dse-pe-array','gen-mapping'):
        raise ValueError(f"Unsupported job command: {cmd}")
    if cmd == 'dse-pe-array':
        required = ['input','output_root']
        for k in required:
            if k not in job:
                raise ValueError(f"Job 缺少必要欄位: {k}")
        merged = {**job}
        if merged.get('overlap_policy') in OVERLAP_ALIAS:
            merged['overlap_policy'] = OVERLAP_ALIAS[merged['overlap_policy']]
        ns = argparse.Namespace(**{
            'input': merged['input'],
            'workloads': merged.get('workloads'),
            'hardwares': merged.get('hardwares'),
            'out_root': merged['output_root'],
            'rows': merged.get('rows'),
            'cols': merged.get('cols'),
            'arrays': merged.get('arrays'),
            'max_pes': merged.get('max_pes'),
            'plot_out': merged.get('plot_output'),
            'title': merged.get('title'),
            'cmap': merged.get('cmap','viridis'),
            'objective': merged.get('objective','latency'),
            'plot_mode': merged.get('plot_mode','throughput-latency'),
            # roofline-specific
            'x_oi_source': merged.get('x_oi_source','dram'),
            'ncols': merged.get('ncols', 3),
            'clamp_points': merged.get('clamp_points', False),
            'no_mark_exceed': merged.get('no_mark_exceed', False),
            'no_effective_bw': merged.get('no_effective_bw', False),
            'no_annotate': merged.get('no_annotate', True),
            'leader_lines': merged.get('leader_lines', False),
            'label_dx_frac': merged.get('label_dx_frac', 0.06),
            'label_dy_frac': merged.get('label_dy_frac', 0.035),
            'label_fontsize': merged.get('label_fontsize', 8),
            'show': merged.get('show', False),
            'plot_only': merged.get('plot_only', False),
            'eta_noc': merged.get('eta_noc'),
            'eta_sram': merged.get('eta_sram'),
            'overlap_policy': merged.get('overlap_policy'),
            'include_transfer_energy': merged.get('include_transfer_energy'),
            'export_csv': merged.get('export_csv'),
            'export_json': merged.get('export_json'),
            'limit_mappings': merged.get('limit_mappings'),
            'progress': merged.get('progress', False),
            'seed': merged.get('seed'),
        })
        cmd_dse_pe_array(ns)
    else:  # gen-mapping
        required = ['input','output_dir']
        for k in required:
            if k not in job:
                raise ValueError(f"Job 缺少必要欄位: {k}")
        merged = {**job}
        if merged.get('overlap_policy') in OVERLAP_ALIAS:
            merged['overlap_policy'] = OVERLAP_ALIAS[merged['overlap_policy']]
        ns = argparse.Namespace(**{
            'input': merged['input'],
            'out_dir': merged['output_dir'],
            'workloads': merged.get('workloads'),
            'hardwares': merged.get('hardwares'),
            'eta_noc': merged.get('eta_noc'),
            'eta_sram': merged.get('eta_sram'),
            'overlap_policy': merged.get('overlap_policy'),
            'include_transfer_energy': merged.get('include_transfer_energy'),
            'print_traffic_breakdown': merged.get('print_traffic_breakdown', False),
            'limit_mappings': merged.get('limit_mappings'),
            'progress': merged.get('progress', False),
            'seed': merged.get('seed'),
        })
        cmd_gen_mapping(ns)

def cmd_plot_roofline_multilevel(args):
    if roofline_multilevel_across_dirs is None:
        print("matplotlib/numpy 未安裝或繪圖模組載入失敗，無法繪多層 Roofline。")
        return
    title = args.title or "HybridAcc multi-level roofline"
    labels = args.labels if getattr(args, 'labels', None) else None
    res = roofline_multilevel_across_dirs(
        ir_dirs=args.dirs,
        labels=labels,
        out=args.out,
        title=title,
        show=args.show,
        annotate=args.annotate,
        clamp_points=args.clamp_points,
        mark_exceed=(not args.no_mark_exceed),
        x_oi_source=args.x_oi_source,
        ncols=args.ncols,
        use_effective_bw=(not args.no_effective_bw),
    )
    if res.get('saved'):
        print(f"Saved plot -> {res.get('path')}")
    else:
        print(f"Plotted {res.get('count')} points")

def build_parser():
    p = argparse.ArgumentParser(prog='hybridacc')
    p.add_argument('--debug', action='store_true', help='啟用 debug 訊息 (也可用環境變數 HYBRIDACC_DEBUG=1)')
    sp = p.add_subparsers(dest='cmd')

    g = sp.add_parser('gen-mapping')
    g.add_argument('-i','--input', required=True)
    g.add_argument('--output-dir', dest='out_dir', required=True, help='輸出目錄')
    g.add_argument('--print-traffic-breakdown', action='store_true', help='每個 mapping 額外列印 DRAM 細分與記憶體週期分解')
    g.add_argument('--eta-noc', type=float, help='覆寫 NoC 併行效率 (預設 0.9)')
    g.add_argument('--eta-sram', type=float, help='覆寫 SRAM 併行效率 (預設 0.9)')
    g.add_argument('--overlap-policy', choices=['serial_all','dram_plus_max','max_all','serial','dram_overlap','full_overlap'], help='記憶體重疊策略 (含新別名 serial/dram_overlap/full_overlap)')
    g.add_argument('--workloads', help='多工作負載 JSON 檔')
    g.add_argument('--hardwares', help='多硬體 JSON 檔')
    g.add_argument('--limit-mappings', type=int, help='限制每個 workload 生成的 mapping 數量')
    g.add_argument('--progress', action='store_true', help='顯示進度')
    g.add_argument('--seed', type=int, help='亂數種子 (預留)')
    grp = g.add_mutually_exclusive_group()
    grp.add_argument('--include-transfer-energy', dest='include_transfer_energy', action='store_true', help='計入 transfer energy (預設)')
    grp.add_argument('--no-include-transfer-energy', dest='include_transfer_energy', action='store_false', help='不計入 transfer energy')
    g.set_defaults(func=cmd_gen_mapping)

    b = sp.add_parser('pick-best')
    b.add_argument('-d','--ir-dir', required=True)
    b.add_argument('-obj','--objective', choices=['latency','energy','throughput'], default='latency')
    b.set_defaults(func=cmd_pick_best)

    c = sp.add_parser('dump-c-runtime')
    c.add_argument('-f','--ir-file', required=True)
    c.add_argument('-o','--out')
    c.set_defaults(func=cmd_dump_c_runtime)

    ps = sp.add_parser('plot-scatter', help='繪製 mapping 結果散佈圖 (x=throughput, y=latency, 色彩=utilization)')
    ps.add_argument('-d','--ir-dir', required=True, help='IR 與 summary.json 所在資料夾')
    ps.add_argument('--plot-output', dest='out', help='繪圖輸出影像路徑，例如 outputs/scatter.png')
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

    dse = sp.add_parser('dse-pe-array', help='針對 pe_array 參數做 DSE，支援工作負載集合聚合分析與繪圖；僅支援 --workloads 或 --hardwares')
    dse.add_argument('-i','--input', required=True, help='輸入組態檔（內含 base hardware 與可選單一 workload）')
    dse.add_argument('--workloads', help='多工作負載 JSON 檔')
    dse.add_argument('--hardwares', help='多硬體 JSON 檔')
    # 新增短參數 -o 與腳本/usage 對齊
    dse.add_argument('-o','--output-root', dest='out_root', required=True, help='輸出根目錄，會在底下建立 r{rows}c{cols}a{arrays} 或自訂 id 子資料夾')
    dse.add_argument('--rows', type=int, nargs='*', help='欲掃描的 rows 列表，如 4 8 16 (若使用 --hardwares 則忽略)')
    dse.add_argument('--cols', type=int, nargs='*', help='欲掃描的 cols 列表，如 4 8 16 (若使用 --hardwares 則忽略)')
    dse.add_argument('--arrays', type=int, nargs='*', help='欲掃描的 arrays 列表，如 1 2 4 (若使用 --hardwares 則忽略)')
    dse.add_argument('--max-pes', type=int, help='最大允許 PE 數量 (rows*cols*arrays 超過則跳過)')
    dse.add_argument('--plot-output', dest='plot_out', help='彙整繪圖輸出影像路徑，例如 outputs/dse_scatter.png')
    dse.add_argument('--title', help='自訂 DSE 圖表標題')
    dse.add_argument('--cmap', default='viridis', help='matplotlib 顏色表')
    dse.add_argument('--objective', choices=['latency','energy','throughput'], default='latency', help='各硬體擇優目標')
    dse.add_argument('--plot-mode', choices=['throughput-latency','util-latency','box','roofline','roofline-multilevel','roofline-multi'], default='throughput-latency', help='圖表模式')
    dse.add_argument('--no-annotate', action='store_true', help='關閉點標籤（預設顯示 rXcYaZ）')
    dse.add_argument('--leader-lines', action='store_true', help='標籤使用導線避開資料點')
    dse.add_argument('--label-dx-frac', type=float, default=0.06, help='標籤水平方向位移比例（搭配 --leader-lines）')
    dse.add_argument('--label-dy-frac', type=float, default=0.035, help='標籤之間的最小垂直間距比例（搭配 --leader-lines）')
    dse.add_argument('--label-fontsize', type=int, default=8, help='標籤字體大小（搭配 --leader-lines）')
    dse.add_argument('--show', action='store_true', help='顯示圖像 (不另存檔)')
    dse.add_argument('--plot-only', action='store_true', help='只繪圖，不重新產生/估算（從 output-root 既有結果）')
    dse.add_argument('--eta-noc', type=float, help='覆寫 NoC 併行效率 (預設 0.9)')
    dse.add_argument('--eta-sram', type=float, help='覆寫 SRAM 併行效率 (預設 0.9)')
    dse.add_argument('--overlap-policy', choices=['serial_all','dram_plus_max','max_all','serial','dram_overlap','full_overlap'], help='記憶體重疊策略')
    dse.add_argument('--export-csv', help='匯出彙整 CSV 路徑')
    dse.add_argument('--export-json', help='匯出彙整 JSON 路徑')
    dse.add_argument('--limit-mappings', type=int, help='限制每個 workload 生成的 mapping 數量')
    dse.add_argument('--progress', action='store_true', help='顯示進度')
    dse.add_argument('--seed', type=int, help='亂數種子 (預留)')
    # Roofline options (for roofline / roofline-multilevel)
    dse.add_argument('--x-oi-source', choices=['dram','noc','sram','auto'], default='dram', help='roofline x 軸 OI 來源（多層 roofline 使用）')
    dse.add_argument('--ncols', type=int, default=3, help='多層 roofline 子圖欄數')
    dse.add_argument('--clamp-points', action='store_true', help='將點夾在 roofline 下方（預設不夾）')
    dse.add_argument('--no-mark-exceed', action='store_true', help='不要以紅框三角標示超出 roofline 的點（預設會標示）')
    dse.add_argument('--no-effective-bw', action='store_true', help='停用有效頻寬回退（僅使用峰值帶寬，若無則不畫）')
    grp2 = dse.add_mutually_exclusive_group()
    grp2.add_argument('--include-transfer-energy', dest='include_transfer_energy', action='store_true', help='計入 transfer energy (預設)')
    grp2.add_argument('--no-include-transfer-energy', dest='include_transfer_energy', action='store_false', help='不計入 transfer energy')
    dse.set_defaults(func=cmd_dse_pe_array)

    st = sp.add_parser('show-traffic', help='顯示單一 IR 檔案 DRAM 細分流量與記憶體週期分解')
    st.add_argument('-f','--ir-file', required=True)
    st.add_argument('--percent', action='store_true', help='顯示相對 total_DRAM_bytes 百分比')
    st.add_argument('--format', choices=['text','csv','json'], default='text', help='輸出格式')
    st.set_defaults(func=cmd_show_traffic)

    rj = sp.add_parser('run-job', help='讀取 job JSON 執行 gen-mapping 或 dse-pe-array (僅接受新欄位 output_dir/output_root)')
    rj.add_argument('-f','--file', required=True, help='job JSON 檔案')
    rj.set_defaults(func=cmd_run_job)

    # 新增：expand-module 子指令
    em = sp.add_parser('expand-module', help='展開高階模組規格為 workloads JSON（目前支援 --type detr）')
    em.add_argument('-t','--type', choices=['detr'], required=True, help='模組型別')
    em.add_argument('-f','--spec', required=True, help='高階模組規格 JSON 檔（例如 DETR）')
    em.add_argument('-o','--out', help='輸出 JSON 路徑（缺省則印到 stdout）')
    em.add_argument('--only-workloads', action='store_true', help='僅輸出 workloads 陣列')
    em.set_defaults(func=cmd_expand_module)

    pr = sp.add_parser('plot-roofline', help='繪製多層 Roofline（每個硬體一個子圖），支援 DRAM/NoC/SRAM 三條記憶體上限')
    pr.add_argument('-d','--dirs', nargs='+', required=True, help='包含 IR 的多個硬體資料夾（每個資料夾底下再有 workload 子資料夾）')
    pr.add_argument('--labels', nargs='*', help='各硬體標籤（缺省則自動）')
    pr.add_argument('--plot-output', dest='out', help='繪圖輸出影像路徑，例如 outputs/roofline_multi.png')
    pr.add_argument('--title', help='自訂圖表標題')
    pr.add_argument('--annotate', action='store_true', help='顯示 workload 標籤')
    pr.add_argument('--x-oi-source', choices=['dram','noc','sram','auto'], default='dram', help='x 軸 OI 來源')
    pr.add_argument('--ncols', type=int, default=3, help='子圖欄數')
    pr.add_argument('--clamp-points', action='store_true', help='將點夾在 roofline 下方（預設不夾）')
    pr.add_argument('--no-mark-exceed', action='store_true', help='不要以紅框三角標示超出 roofline 的點')
    pr.add_argument('--no-effective-bw', action='store_true', help='停用有效頻寬回退（僅使用峰值帶寬）')
    pr.add_argument('--show', action='store_true', help='顯示圖像 (不另存檔)')
    pr.set_defaults(func=cmd_plot_roofline_multilevel)

    return p

def main():
    parser = build_parser()
    args = parser.parse_args()
    if getattr(args, 'debug', False):
        enable_debug(); debug('Debug mode 啟用')
    if getattr(args,'seed',None) is not None:
        random.seed(args.seed)
    if not hasattr(args, 'func'):
        parser.print_help(); return
    if 'include_transfer_energy' in args.__dict__ and args.include_transfer_energy is None:
        args.include_transfer_energy = True
    args.func(args)

if __name__ == '__main__':
    main()
