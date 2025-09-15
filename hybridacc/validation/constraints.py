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
        # Conv2D 規則 (放寬版: C_tile = base * num_ci_t, K_tile ∈ {1,2,4,8,16} 且 <= rule[1])
        if isinstance(wl, Conv2DWorkload):
            rule = ConstraintChecker.CONV2D_PE_TILING_RULES.get(wl.R)
            if rule:
                f = mapping.tiling.tile_size_dict()
                C_tile = f.get('C', wl.C)
                K_tile = f.get('K', wl.K)
                base_C_tile, max_K_tile = rule
                allowed_k_set = {1,2,4,8,16}
                if C_tile < base_C_tile or C_tile % base_C_tile != 0:
                    reasons.append(f"Conv2D C_tile {C_tile} 不符合 base_C_tile={base_C_tile} 的整數倍")
                if K_tile not in allowed_k_set or K_tile > max_K_tile:
                    reasons.append(f"Conv2D K_tile {K_tile} 不在允許集合 {allowed_k_set} 或超過上限 {max_K_tile}")
            # 新增: metadata 約束 num_ci_t ≤ row_pe_sets
            meta = getattr(mapping, 'metadata', None) or {}
            num_ci_t = meta.get('num_ci_t')
            row_pe_sets = meta.get('row_pe_sets')
            if isinstance(num_ci_t, int) and isinstance(row_pe_sets, int):
                if num_ci_t > row_pe_sets:
                    reasons.append(f"Conv2D num_ci_t {num_ci_t} 不可大於 row_pe_sets {row_pe_sets}（避免跨 cols 的 Ci reduction）")
        # GEMM 專屬: K tile 合法 (需整除 or 最後殘塊允許), N 分佈符合 cols*arrays 容量, M tile 符 rows
        if isinstance(wl, GEMMWorkload):
            f = mapping.tiling.tile_size_dict()
            Mt = f.get('M', wl.M)
            Nt = f.get('N', wl.N)
            Kt = f.get('K', wl.K)
            if wl.K % Kt != 0:
                reasons.append(f"GEMM K tile {Kt} not dividing K={wl.K}")
            if Mt > hw.pe_array.rows:
                reasons.append(f"GEMM M tile {Mt} > available rows {hw.pe_array.rows}")
            max_n_parallel = hw.pe_array.cols * hw.pe_array.arrays
            if Nt > max_n_parallel:
                reasons.append(f"GEMM N tile {Nt} exceeds cols*arrays capacity {max_n_parallel}")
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
        # SRAM / on-chip 容量（DLB 每 array 獨立）：以 per-array 需求 vs onchip_bytes 檢查
        try:
            traffic = MemoryTrafficEstimator.estimate(mapping)
            per_array_onchip = traffic.get('per_array_weight_tile_bytes', 0) + \
                                traffic.get('per_array_input_tile_bytes', 0) + \
                                traffic.get('per_array_psum_tile_bytes', traffic.get('per_array_output_tile_bytes', 0))
            # 若無 per-array 欄位，退回舊邏輯（跨 arrays 聚合）
            if per_array_onchip > 0:
                if per_array_onchip > hw.memory.onchip_bytes:
                    reasons.append(f"Per-array on-chip capacity exceeded: tile={per_array_onchip} > {hw.memory.onchip_bytes}")
            else:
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
