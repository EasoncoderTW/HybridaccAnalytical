import json, hashlib, time, math
from typing import Dict, Any
from ..core.types import MappingStrategy, HardwareConfig, EstimationResult, WorkloadType, Conv2DWorkload, GEMMWorkload, MHAWorkload
from ..analysis.memory_traffic import MemoryTrafficEstimator

IR_VERSION = "0.2"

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
        base['shape'] = {'B': wl.B, 'H': wl.H, 'S': wl.S, 'D': wl.D, 'include_proj': wl.include_proj}
    else:
        base['shape'] = {}
    return base

def hardware_section(hw: HardwareConfig) -> Dict[str, Any]:
    return {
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
            'latency_cycles': hw.noc.latency_cycles,
            'multicast': hw.noc.support_multicast
        }
    }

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
        'steps': [
            {
                'id': s.id,
                'cycles': s.cycles,
                'loop_indices': {k: {'start':v[0],'end':v[1]} for k,v in s.loop_indices.items()}
            } for s in sched.steps
        ]
    }

def traffic_sections(mapping: MappingStrategy) -> Dict[str, Any]:
    t = MemoryTrafficEstimator.estimate(mapping)
    return {
        'memory_tiles': {
            'input_bytes': t['input_tile_bytes'],
            'weight_bytes': t['weight_tile_bytes'],
            'output_bytes': t['output_tile_bytes'],
            'psum_bytes': t['psum_tile_bytes']
        },
        'traffic': {
            'offchip_bytes': t['bytes_offchip'],
            'noc_bytes': t['bytes_noc'],
            'sram_read_bytes': t['bytes_sram_read'],
            'sram_write_bytes': t['bytes_sram_write'],
            'weight_broadcast_factor': t['weight_broadcast_factor'],
            'total_offchip_bytes': t.get('total_offchip_bytes', t['bytes_offchip']),
            'total_noc_bytes': t.get('total_noc_bytes', t['bytes_noc']),
            'total_sram_read_bytes': t.get('total_sram_read_bytes', t['bytes_sram_read']),
            'total_sram_write_bytes': t.get('total_sram_write_bytes', t['bytes_sram_write']),
            'double_buffer': t.get('double_buffer', True),
            'overlap_load_store_ratio': t.get('overlap_load_store_ratio', 0.8),
            'reuse_pe': t.get('reuse_pe'),
            'reuse_array': t.get('reuse_array'),
            'reuse_effective': t.get('reuse_effective')
        }
    }

def performance_section(est: EstimationResult) -> Dict[str, Any]:
    return {
        'latency_cycles': est.latency_cycles,
        'throughput_ops_per_cycle': est.throughput_ops_per_cycle,
        'energy_pJ': est.energy_pJ,
        'area_mm2': est.area_mm2,
        'mac_util': est.utilization
    }

def derived_section(est: EstimationResult, ops: int) -> Dict[str, Any]:
    energy_per_op = est.energy_pJ / ops if ops else 0.0
    ops_per_mm2 = ops / est.area_mm2 if est.area_mm2 else 0.0
    return {
        'energy_per_op_pJ': energy_per_op,
        'ops_per_mm2': ops_per_mm2
    }

def compute_checksum(ir_obj: Dict[str,Any]) -> str:
    # Exclude meta placeholder if present
    filtered = {k: v for k,v in ir_obj.items() if k != 'meta'}
    raw = json.dumps(filtered, sort_keys=True)
    return hashlib.sha1(raw.encode()).hexdigest()

def pe_binding_summary(mapping: MappingStrategy):
    """
    Generate a summary of PE (Processing Element) bindings based on the given mapping strategy.

    Args:
        mapping (MappingStrategy): The mapping strategy object containing spatial and tiling information.

    Returns:
        dict: A dictionary containing the following keys:
            - 'total_pe_rows' (int): Total number of PE rows derived from the spatial mapping.
            - 'total_pe_cols' (int): Total number of PE columns derived from the spatial mapping.
            - 'total_pe_arrays' (int): Total number of PE arrays derived from the spatial mapping.
            - 'listed' (list): A list of compact strings, each encoding one PE binding as
              "r{r}_c{c}_a{a}:{Wid},{Iid},{Oid}".
            - 'truncated' (bool): Always False (no limit applied).

    Notes:
        - The function supports different workload types ('GEMM', 'CONV2D', 'MHA') and derives heuristic IDs
          for weight, input, and output references based on the workload type and tile sizes.
        - If the workload type is not recognized, default identifiers ('W', 'I', 'O') are used.
        - No truncation is applied.
    """
    sm = mapping.spatial
    pe_rows = sum(v[0] for v in sm.pe_assignment.values()) or 1
    pe_cols = sum(v[1] for v in sm.pe_assignment.values()) or 1
    pe_arrays = sum(v[2] for v in sm.pe_assignment.values()) or 1
    entries = []
    # Derive tile sizes
    tile_sizes = mapping.tiling.tile_size_dict()
    wl_type = mapping.workload.workload_type.name
    for a in range(pe_arrays):
        for r in range(pe_rows):
            for c in range(pe_cols):
                # Heuristic IDs
                if wl_type == 'GEMM':
                    m_tile = tile_sizes.get('M')
                    n_tile = tile_sizes.get('N')
                    k_tile = tile_sizes.get('K')
                    weight_id = f"B_Nblk{c}" if n_tile else 'B'
                    input_id = f"A_Mblk{r}" if m_tile else 'A'
                    output_id = f"C_M{r}_N{c}"
                elif wl_type == 'CONV2D':
                    # Refined labeling per mapper Ho/K arrays parallel
                    wl = mapping.workload
                    Kt = tile_sizes.get('K', 0) or 0
                    Ho_t = tile_sizes.get('Ho', 0) or 0
                    # Compute number of K tiles to decide if K grouping applies
                    K_tiles = math.ceil(wl.K / Kt) if Kt else 1
                    rows_used = pe_rows
                    cols_used = pe_cols
                    apar = (mapping.metadata or {}).get('arrays_parallel', None)
                    # Spatial input height index with stride
                    stride = (mapping.metadata or {}).get('i_sp_stride', 1)
                    sp_idx = (r % max(1, wl.R)) + c * stride + (r // max(1, wl.R)) * cols_used * stride
                    # 若 arrays 沿 Ho 並行，跨 array 累計 I_sp（不從 0 開始）
                    row_sets = (rows_used // max(1, wl.R))
                    if apar == 'Ho':
                        sp_idx += a * stride * (row_sets * cols_used)
                    # K group index: constant within an array
                    if apar == 'K':
                        kgrp = a
                    else:
                        kgrp = 0
                    # Build labels
                    rmod = r % max(1, wl.R)
                    weight_id = f"W{rmod}_Kgrp{kgrp}" if K_tiles > 1 else f"W{rmod}"
                    input_id = f"I_sp{sp_idx}" if Ho_t else 'I'
                    # O_sp 在 pe_set 中累加成同一個 Ho -> 垂直 R 個 PE 應相同
                    o_sp_idx = (r // max(1, wl.R)) * cols_used + c
                    # 若 arrays 沿 Ho 並行，跨 array 累計 O_sp
                    if apar == 'Ho':
                        o_sp_idx += a * (row_sets * cols_used)
                    output_id = f"O_sp{o_sp_idx}" + (f"_K{kgrp}" if K_tiles > 1 else "")
                elif wl_type == 'MHA':
                    s_tile = tile_sizes.get('S')
                    d_tile = tile_sizes.get('D')
                    h_tile = tile_sizes.get('H')
                    weight_id = f"K_head{a}" if h_tile else 'K'
                    input_id = f"Q_row{r}" if s_tile else 'Q'
                    output_id = f"O_row{r}_col{c}"
                else:
                    weight_id = 'W'; input_id='I'; output_id='O'
                entries.append(f"r{r}_c{c}_a{a}:{weight_id},{input_id},{output_id}")
    return {
        'total_pe_rows': pe_rows,
        'total_pe_cols': pe_cols,
        'total_pe_arrays': pe_arrays,
        'listed': entries,
        'truncated': False
    }

def mapping_to_ir(mapping: MappingStrategy, hw: HardwareConfig, est: EstimationResult) -> Dict[str, Any]:
    ops = mapping.workload.ops()
    tsec = traffic_sections(mapping)
    ir: Dict[str, Any] = {
        'ir_version': IR_VERSION,
        'mapping_id': mapping.id,
        'workload': workload_section(mapping),
        'hardware': hardware_section(hw),
        'tiling': tiling_section(mapping),
        'mapping_metadata': mapping.metadata,  # 新增 metadata 直接暴露
        'spatial': spatial_section(mapping),
        'schedule': schedule_section(mapping),
        **tsec,
        'performance': performance_section(est),
        'derived': derived_section(est, ops),
        'pe_bindings_summary': pe_binding_summary(mapping)
    }
    checksum = compute_checksum(ir)
    ir['meta'] = {
        'generated_at_unix': int(time.time()),
        'producer': 'HybridAccAnalytical',
        'schema_version': IR_VERSION,
        'compatible_min': '0.2',
        'compatible_max': '0.2',
        'checksum_sha1': checksum
    }
    return ir

def dumps_ir(mapping: MappingStrategy, hw: HardwareConfig, est: EstimationResult, indent: int = 2) -> str:
    return json.dumps(mapping_to_ir(mapping, hw, est), indent=indent)

def dump_ir_file(path: str, mapping: MappingStrategy, hw: HardwareConfig, est: EstimationResult, indent: int = 2):
    with open(path, 'w') as f:
        f.write(dumps_ir(mapping, hw, est, indent=indent))
