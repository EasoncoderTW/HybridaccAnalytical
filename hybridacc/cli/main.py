import argparse, json, os, glob
from typing import Any, Dict, List
from ..core.types import (HardwareConfig, PEArrayConfig, PortBandwidth, MemoryConfig, NoCConfig,
                         Conv2DWorkload, GEMMWorkload, MHAWorkload, EstimationResult)
from ..mapping.generator import MappingGenerator
from ..cost.performance import PerformanceModel
from ..ir.exporter import dump_ir_file, mapping_to_ir
from ..ir import exporter as ir_exporter

WL_TYPES = { 'CONV2D': Conv2DWorkload, 'GEMM': GEMMWorkload, 'MHA': MHAWorkload }

def load_hw(d: Dict[str,Any]) -> HardwareConfig:
    pa = d['pe_array']; mem = d['memory']; noc = d['noc']; ports = d.get('ports', {'in_act':0,'weight':0,'out_act':0})
    return HardwareConfig(
        pe_array=PEArrayConfig(**pa),
        ports=PortBandwidth(**ports),
        memory=MemoryConfig(**mem),
        noc=NoCConfig(**noc)
    )

def load_workload(d: Dict[str,Any]):
    t = d['type']
    if t == 'CONV2D':
        return Conv2DWorkload(**{k:v for k,v in d.items() if k != 'type'})
    if t == 'GEMM':
        return GEMMWorkload(**{k:v for k,v in d.items() if k != 'type'})
    if t == 'MHA':
        return MHAWorkload(**{k:v for k,v in d.items() if k != 'type'})
    raise ValueError(f"Unknown workload type {t}")

def cmd_gen_mapping(args):
    with open(args.input, 'r') as f:
        cfg = json.load(f)
    hw = load_hw(cfg['hardware'])
    wl = load_workload(cfg['workload'])
    gen = MappingGenerator()
    perf = PerformanceModel()
    mappings = gen.generate(wl, hw)
    os.makedirs(args.out_dir, exist_ok=True)
    results: List[Dict[str,Any]] = []
    double_buffer = not args.no_double_buffer
    overlap = args.overlap_ratio
    # 驗證 / clamp overlap ratio
    if overlap < 0.0 or overlap > 1.0:
        original = overlap
        overlap = max(0.0, min(1.0, overlap))
        print(f"[warn] overlap-ratio {original} 超出 [0,1] 範圍，已自動 clamp 為 {overlap}")
    for m in mappings:
        est = perf.estimate(hw, m, double_buffer=double_buffer, overlap_load_store=overlap)
        path = os.path.join(args.out_dir, f"{m.id}.json")
        dump_ir_file(path, m, hw, est)
        results.append({
            'mapping_id': m.id,
            'latency': est.latency_cycles,
            'energy_pJ': est.energy_pJ,
            'throughput': est.throughput_ops_per_cycle,
            'double_buffer': double_buffer,
            'overlap_ratio': overlap
        })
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
        lines.append("typedef struct { int tile_C; int tile_K; int tile_Ho; int tile_Wo; int num_C; int num_K; int num_Ho; int num_Wo; } Conv2DMappingConfig;\n")
        d = dims
        lines.append("static const Conv2DMappingConfig g_conv_cfg = { %d,%d,%d,%d,%d,%d,%d,%d };" % (
            d.get('C',{}).get('tile',1), d.get('K',{}).get('tile',1), d.get('Ho',{}).get('tile',1), d.get('Wo',{}).get('tile',1),
            d.get('C',{}).get('num_tiles',1), d.get('K',{}).get('num_tiles',1), d.get('Ho',{}).get('num_tiles',1), d.get('Wo',{}).get('num_tiles',1)))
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


def build_parser():
    p = argparse.ArgumentParser(prog='hybridacc')
    sp = p.add_subparsers(dest='cmd')
    g = sp.add_parser('gen-mapping'); g.add_argument('-i','--input', required=True); g.add_argument('-o','--out-dir', required=True);
    g.add_argument('--no-double-buffer', action='store_true', help='停用 double buffering (預設啟用)')
    g.add_argument('--overlap-ratio', type=float, default=0.8, help='0~1 之間的 load/store 與 compute 重疊比例 (預設 0.8)')
    g.set_defaults(func=cmd_gen_mapping)
    b = sp.add_parser('pick-best'); b.add_argument('-d','--ir-dir', required=True); b.add_argument('-obj','--objective', choices=['latency','energy','throughput'], default='latency'); b.set_defaults(func=cmd_pick_best)
    c = sp.add_parser('dump-c-runtime'); c.add_argument('-f','--ir-file', required=True); c.add_argument('-o','--out'); c.set_defaults(func=cmd_dump_c_runtime)
    return p

def main():
    parser = build_parser()
    args = parser.parse_args()
    if not hasattr(args, 'func'):
        parser.print_help(); return
    args.func(args)

if __name__ == '__main__':
    main()
