from typing import List, Tuple
from ..core.types import MappingStrategy, HardwareConfig, Conv2DWorkload, GEMMWorkload, MHAWorkload
from ..analysis.memory_traffic import MemoryTrafficEstimator

class ConstraintChecker:
    CONV2D_PE_TILING_RULES = {
        1: (12,16),
        3: (4,16),
        5: (2,16),
        7: (1,16)
    }

    @staticmethod
    def check(mapping: MappingStrategy, hw: HardwareConfig) -> Tuple[bool,List[str]]:
        reasons: List[str] = []
        wl = mapping.workload
        # Conv2D 專屬
        if isinstance(wl, Conv2DWorkload):
            rule = ConstraintChecker.CONV2D_PE_TILING_RULES.get(wl.R)
            if rule:
                f = mapping.tiling.tile_size_dict()
                in_ch_tile = f.get('C', wl.C)
                out_ch_tile = f.get('K', wl.K)
                if not (in_ch_tile == rule[0] and out_ch_tile == rule[1]):
                    reasons.append(f"PE tiling rule mismatch (R={wl.R} requires C={rule[0]},K={rule[1]}) but got C={in_ch_tile},K={out_ch_tile}")
        # GEMM 專屬: K tile 合法 (需整除 or 最後殘塊允許), N 分佈符合 cols*arrays 容量, M tile 符 rows
        if isinstance(wl, GEMMWorkload):
            f = mapping.tiling.tile_size_dict()
            Mt = f.get('M', wl.M)
            Nt = f.get('N', wl.N)
            Kt = f.get('K', wl.K)
            # K tile must divide K or be last partial (此處要求整除簡化)
            if wl.K % Kt != 0:
                reasons.append(f"GEMM K tile {Kt} not dividing K={wl.K}")
            # Row capacity
            if Mt > hw.pe_array.rows:
                reasons.append(f"GEMM M tile {Mt} > available rows {hw.pe_array.rows}")
            # N distribution across cols*arrays
            max_n_parallel = hw.pe_array.cols * hw.pe_array.arrays
            if Nt > max_n_parallel:
                reasons.append(f"GEMM N tile {Nt} exceeds cols*arrays capacity {max_n_parallel}")
            # Spatial assignment consistency
            pa = mapping.spatial.pe_assignment
            m_assign = pa.get('M')
            n_assign = pa.get('N')
            if m_assign and m_assign[0] != Mt:
                reasons.append(f"M rows_used {m_assign[0]} != M tile {Mt}")
            if n_assign:
                n_parallel = n_assign[1] * n_assign[2]
                if n_parallel != Nt:
                    reasons.append(f"N parallel {n_parallel} != N tile {Nt}")
        # MHA 專屬: S, D, H tile 與資源對應、assignment 一致性
        if isinstance(wl, MHAWorkload):
            f = mapping.tiling.tile_size_dict()
            St = f.get('S', wl.S)
            Dt = f.get('D', wl.D)
            Ht = f.get('H', wl.H)
            if St > hw.pe_array.rows:
                reasons.append(f"MHA S tile {St} > available rows {hw.pe_array.rows}")
            if Dt > hw.pe_array.cols:
                reasons.append(f"MHA D tile {Dt} > available cols {hw.pe_array.cols}")
            if Ht > hw.pe_array.arrays:
                reasons.append(f"MHA H tile {Ht} > available arrays {hw.pe_array.arrays}")
            pa = mapping.spatial.pe_assignment
            s_assign = pa.get('S')
            d_assign = pa.get('D')
            h_assign = pa.get('H')
            if s_assign and s_assign[0] != St:
                reasons.append(f"S rows_used {s_assign[0]} != S tile {St}")
            if d_assign and d_assign[1] != Dt:
                reasons.append(f"D cols_used {d_assign[1]} != D tile {Dt}")
            if h_assign and h_assign[2] != Ht:
                reasons.append(f"H arrays_used {h_assign[2]} != H tile {Ht}")
        # SRAM / on-chip 容量
        try:
            traffic = MemoryTrafficEstimator.estimate(mapping)
            tile_onchip = traffic['input_tile_bytes'] + traffic['weight_tile_bytes'] + traffic['psum_tile_bytes']
            if tile_onchip > hw.memory.onchip_bytes:
                reasons.append(f"On-chip capacity exceeded: tile={tile_onchip} > {hw.memory.onchip_bytes}")
        except Exception as e:
            reasons.append(f"Traffic estimation failed: {e}")
        # PE assignment bounds
        pa = mapping.spatial.pe_assignment
        rows_used = sum(v[0] for v in pa.values())
        cols_used = sum(v[1] for v in pa.values())
        arrays_used = sum(v[2] for v in pa.values())
        if rows_used > hw.pe_array.rows: reasons.append(f"rows_used {rows_used} > {hw.pe_array.rows}")
        if cols_used > hw.pe_array.cols: reasons.append(f"cols_used {cols_used} > {hw.pe_array.cols}")
        if arrays_used > hw.pe_array.arrays: reasons.append(f"arrays_used {arrays_used} > {hw.pe_array.arrays}")
        if mapping.spatial.pe_utilization <= 0:
            reasons.append("PE utilization <= 0")
        ok = len(reasons) == 0
        return ok, reasons
