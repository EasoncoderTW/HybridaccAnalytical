import json, hashlib, time, math
from typing import Dict, Any
from ..core.types import MappingStrategy, HardwareConfig, EstimationResult, WorkloadType, Conv2DWorkload, GEMMWorkload, MHAWorkload
from ..analysis.memory_traffic import MemoryTrafficEstimator

IR_VERSION = "0.3"

def workload_section(mapping: MappingStrategy) -> Dict[str, Any]:
    wl = mapping.workload
    base = {
        'type': wl.workload_type.name,
        'ops': wl.ops(),
        'dtype_bytes': getattr(wl, 'dtype_bytes', 2)
    }
    if isinstance(wl, Conv2DWorkload):
        N,K,Ho,Wo = wl.out_shape()
        base['shape'] = {
            'N': wl.N, 'C': wl.C, 'H': wl.H, 'W': wl.W,
            'K': wl.K, 'R': wl.R, 'S': wl.S, 'Ho': Ho, 'Wo': Wo,
            'stride': wl.stride, 'padding': wl.padding
        }
    elif isinstance(wl, GEMMWorkload):
        base['shape'] = {'M': wl.M, 'N': wl.N, 'K': wl.K}
    elif isinstance(wl, MHAWorkload):
        # 同時輸出 S_q 與 S_k，並保留相容欄位 S（=S_q）
        base['shape'] = {
            'B': wl.B, 'H': wl.H,
            'S_q': wl.S_q, 'S_k': wl.S_k, 'S': wl.S,
            'D': wl.D,
            'include_proj': wl.include_proj
        }
    else:
        base['shape'] = {}
    return base

def hardware_section(hw: HardwareConfig) -> Dict[str, Any]:
    base = {
        'pe_array': {
            'rows': hw.pe_array.rows,
            'cols': hw.pe_array.cols,
            'arrays': hw.pe_array.arrays,
            'total_pes': hw.pe_array.total_pes()
        },
        'memory': {
            'onchip_bytes': hw.memory.onchip_bytes,
            'offchip_bytes': hw.memory.offchip_bytes,
            'bandwidth_bytes_per_cycle': hw.memory.bandwidth_bytes_per_cycle
        },
        'noc': {
            'bandwidth_bytes_per_cycle': hw.noc.bandwidth_bytes_per_cycle,
            'latency_cycles': hw.noc.latency_cycles
        }
    }
    if getattr(hw, 'perf', None):
        base['perf'] = {
            'eta_noc_parallel': hw.perf.eta_noc_parallel,
            'eta_sram_parallel': hw.perf.eta_sram_parallel,
            'overlap_policy': hw.perf.overlap_policy,
            'include_transfer_energy': hw.perf.include_transfer_energy
        }
    return base

def tiling_section(mapping: MappingStrategy) -> Dict[str, Any]:
    dims_detail = {d.name: {'full': d.full, 'tile': d.tile, 'num_tiles': d.num_tiles} for d in mapping.tiling.dims}
    factors = {k: v['tile'] for k,v in dims_detail.items()}  # backward compat
    extra: Dict[str,Any] = {}
    # 嘗試解析 mapping id (新 conv2D) 中的 CiMul 與 Ho tile
    if mapping.workload.workload_type == WorkloadType.CONV2D:
        # CiMul pattern
        mid = mapping.id
        ci_mul = None
        if 'CiMul' in mid:
            try:
                ci_mul = int(mid.split('CiMul')[-1].split('_')[0])
            except Exception:
                ci_mul = None
        ho_t = factors.get('Ho')
        if ci_mul is not None:
            extra['conv2d_decomp'] = {
                'num_ci_t': ci_mul,
                'ho_t': ho_t
            }
    return {
        'dimensions': dims_detail,
        'factors': factors,  # deprecated
        'tile_volume': mapping.tiling.tile_volume(),
        'total_tiles_product': mapping.tiling.total_tiles() if hasattr(mapping.tiling, 'total_tiles') else None,
        **extra
    }

def spatial_section(mapping: MappingStrategy) -> Dict[str, Any]:
    spatial = mapping.spatial
    hd = spatial.hierarchical
    return {
        'pe_utilization': spatial.pe_utilization,
        'assignment': {k: {'rows':v[0],'cols':v[1],'arrays':v[2]} for k,v in spatial.pe_assignment.items()},
        'hierarchical_dataflow': None if not hd else {
            'pe': hd.pe_level.name,
            'array': [d.name for d in hd.array_level]
        }
    }

def schedule_section(mapping: MappingStrategy) -> Dict[str, Any]:
    sched = mapping.schedule
    return {
        'total_cycles': sched.total_cycles(),
        'total_waves': len(sched.steps),
        'steps': [
            str({
                'id': s.id,
                'cycles': s.cycles,
                'loop_indices': {k: {'start':v[0],'end':v[1]} for k,v in s.loop_indices.items()}
            }) for s in sched.steps
        ]
    }

# 更新：優先使用 EstimationResult 中已有的 traffic

def traffic_section(mapping: MappingStrategy, est: EstimationResult) -> Dict[str, Any]:
    pre = est.details.get('traffic') if hasattr(est, 'details') else None
    if isinstance(pre, dict) and pre:
        return pre
    return MemoryTrafficEstimator.estimate(mapping)

def performance_section(est: EstimationResult) -> Dict[str, Any]:
    perf = {
        'latency_cycles': est.latency_cycles,
        'throughput_ops_per_cycle': est.throughput_ops_per_cycle,
        'energy_pJ': est.energy_pJ,
        'area_mm2': est.area_mm2,
        'mac_util': est.utilization,
        'compute_cycles': est.compute_cycles,
        'memory_cycles': est.memory_cycles,
    }
    d = est.details
    # 新增: 記憶體子元件週期 & 重疊策略
    if 'dram_cycles' in d: perf['dram_cycles'] = d['dram_cycles']
    if 'noc_cycles' in d: perf['noc_cycles'] = d['noc_cycles']
    if 'sram_cycles' in d: perf['sram_cycles'] = d['sram_cycles']
    if 'memory_overlap_policy' in d: perf['memory_overlap_policy'] = d['memory_overlap_policy']
    # 新增: 有效頻寬資訊
    bw_info = {}
    if 'effective_noc_bw_bytes_per_cycle' in d: bw_info['noc_effective_bytes_per_cycle'] = d['effective_noc_bw_bytes_per_cycle']
    if 'effective_sram_bw_bytes_per_cycle' in d: bw_info['sram_effective_bytes_per_cycle'] = d['effective_sram_bw_bytes_per_cycle']
    if 'per_array_noc_bw' in d: bw_info['noc_per_array_bytes_per_cycle'] = d['per_array_noc_bw']
    if 'per_array_sram_bw' in d: bw_info['sram_per_array_bytes_per_cycle'] = d['per_array_sram_bw']
    if bw_info: perf['effective_bandwidth'] = bw_info
    # 新增: 平行效率
    if 'eta_noc_parallel' in d or 'eta_sram_parallel' in d:
        perf['parallel_efficiency'] = {
            'eta_noc_parallel': d.get('eta_noc_parallel'),
            'eta_sram_parallel': d.get('eta_sram_parallel'),
            'noc_parallel_arrays_used': d.get('noc_parallel_arrays_used')
        }
    # 新增: 能量細分（NOC transfer）
    energy_info = {}
    if 'energy_mac_pJ' in d: energy_info['mac'] = d['energy_mac_pJ']
    if 'energy_dram_pJ' in d: energy_info['dram'] = d['energy_dram_pJ']
    if 'energy_sram_pJ' in d: energy_info['sram'] = d['energy_sram_pJ']
    if 'energy_noc_pJ' in d: energy_info['noc_total'] = d['energy_noc_pJ']
    if 'energy_noc_main_pJ' in d: energy_info['noc_main'] = d['energy_noc_main_pJ']
    if 'energy_noc_transfer_pJ' in d: energy_info['noc_transfer'] = d['energy_noc_transfer_pJ']
    if energy_info: perf['energy_breakdown'] = energy_info
    if 'memory_cycles_breakdown' in d:
        perf['memory_cycles_breakdown'] = d['memory_cycles_breakdown']
    return perf

# 新增: 傳入 traffic 以計算運算密度 (flops/byte)。目前以 ops 直接視為 flops (若 conv2d ops 代表 MAC, 則此值為 MAC/byte)。

def derived_section(est: EstimationResult, ops: int, traffic: Dict[str,Any]) -> Dict[str, Any]:
    energy_per_op = est.energy_pJ / ops if ops else 0.0
    ops_per_mm2 = ops / est.area_mm2 if est.area_mm2 else 0.0
    total_dram = traffic.get('total_DRAM_bytes', 0.0) or 0.0
    flops_per_byte = ops / total_dram if total_dram else 0.0
    return {
        'energy_per_op_pJ': energy_per_op,
        'ops_per_mm2': ops_per_mm2,
        'flops_per_byte': flops_per_byte
    }

def compute_checksum(ir_obj: Dict[str,Any]) -> str:
    # Exclude meta placeholder if present
    filtered = {k: v for k,v in ir_obj.items() if k != 'meta'}
    raw = json.dumps(filtered, sort_keys=True)
    return hashlib.sha1(raw.encode()).hexdigest()

def pe_binding_summary(mapping: MappingStrategy):
    sm = mapping.spatial
    rows = sum(v[0] for v in sm.pe_assignment.values()) or 1
    cols = sum(v[1] for v in sm.pe_assignment.values()) or 1
    arrays = sum(v[2] for v in sm.pe_assignment.values()) or 1
    tile = mapping.tiling.tile_size_dict()
    wl = mapping.workload
    if wl.workload_type == WorkloadType.CONV2D:
        assert isinstance(wl, Conv2DWorkload)
        Wt = (tile.get('K',1) * tile.get('C',1) * wl.R * wl.S)
        It = (tile.get('C',1) * tile.get('Ho',1) * tile.get('Wo',1))
        Ot = (tile.get('K',1) * tile.get('Ho',1) * tile.get('Wo',1))
        summary = f"r{rows}_c{cols}_a{arrays}_W{Wt}_I{It}_O{Ot}"
        tiles_detail = {'weight_elems': Wt, 'input_elems': It, 'output_elems': Ot}
    elif wl.workload_type == WorkloadType.GEMM:
        Mt = tile.get('M',1); Nt = tile.get('N',1); Kt = tile.get('K',1)
        summary = f"r{rows}_c{cols}_a{arrays}_M{Mt}_N{Nt}_K{Kt}"
        tiles_detail = {'M_tile': Mt, 'N_tile': Nt, 'K_tile': Kt}
    elif wl.workload_type == WorkloadType.MHA:
        # 新版：支援 S_q/S_k/D_h；若不存在則回退到舊 S/D/H
        Sq_t = tile.get('S_q') or tile.get('S') or 1
        Sk_t = tile.get('S_k') or tile.get('S') or 1
        Dh_t = tile.get('D_h') or tile.get('D') or 1
        Ht = tile.get('H', 1)
        summary = f"r{rows}_c{cols}_a{arrays}_Sq{Sq_t}_Sk{Sk_t}_Dh{Dh_t}_H{Ht}"
        tiles_detail = {'S_q_tile': Sq_t, 'S_k_tile': Sk_t, 'D_h_tile': Dh_t, 'H_tile': Ht}
    else:
        summary = f"r{rows}_c{cols}_a{arrays}"
        tiles_detail = {}
    return {
        'summary': summary,
        'rows': rows,
        'cols': cols,
        'arrays': arrays,
        'tiles': tiles_detail
    }

def mapping_to_ir(mapping: MappingStrategy, hw: HardwareConfig, est: EstimationResult) -> Dict[str, Any]:
    ops = mapping.workload.ops()
    tsec = traffic_section(mapping, est)
    ir: Dict[str, Any] = {
        'ir_version': IR_VERSION,
        'mapping_id': mapping.id,
        'workload': workload_section(mapping),
        'hardware': hardware_section(hw),
        'tiling': tiling_section(mapping),
        'mapping_metadata': mapping.metadata,
        'spatial': spatial_section(mapping),
        'schedule': schedule_section(mapping),
        'traffic': tsec,
        'performance': performance_section(est),
        'derived': derived_section(est, ops, tsec),
        'pe_bindings_summary': pe_binding_summary(mapping)
    }
    checksum = compute_checksum(ir)
    ir['meta'] = {
        'generated_at_unix': int(time.time()),
        'producer': 'HybridAccAnalytical',
        'schema_version': IR_VERSION,
        'compatible_min': IR_VERSION,
        'compatible_max': IR_VERSION,
        'checksum_sha1': checksum
    }
    return ir

def dumps_ir(mapping: MappingStrategy, hw: HardwareConfig, est: EstimationResult, indent: int = 2) -> str:
    return json.dumps(mapping_to_ir(mapping, hw, est), indent=indent)

def dump_ir_file(path: str, mapping: MappingStrategy, hw: HardwareConfig, est: EstimationResult, indent: int = 2):
    with open(path, 'w') as f:
        f.write(dumps_ir(mapping, hw, est, indent=indent))
