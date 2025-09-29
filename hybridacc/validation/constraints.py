from typing import List, Tuple
import math
from ..core.types import MappingStrategy, HardwareConfig, Conv2DWorkload, GEMMWorkload, MHAWorkload
from ..analysis.memory_traffic import MemoryTrafficEstimator

class ConstraintChecker:
    CONV2D_PE_TILING_RULES = {
        1: (12,16),
        3: (4,16),
        5: (2,16),
        7: (1,16)
    }
    # 新增：GEMM micro-kernel 規則 (MK, NK, KK)
    GEMM_MICRO_KERNEL_RULE: Tuple[int, int, int] = (12, 8, 32)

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
        # GEMM 專屬: micro-kernel 規則一致性 + K tile 合法（允許 partial）+ 資源對應
        if isinstance(wl, GEMMWorkload):
            mk, nk, kk = ConstraintChecker.GEMM_MICRO_KERNEL_RULE
            # 檢查 micro-kernel metadata 是否與規則一致（強制）
            meta = getattr(mapping, 'metadata', None) or {}
            micro = meta.get('micro_kernel') if isinstance(meta, dict) else None
            if not isinstance(micro, dict) or micro.get('m') != mk or micro.get('n') != nk or micro.get('k_chunk') != kk:
                reasons.append(f"GEMM micro-kernel 不符合規則，期望 m={mk}, n={nk}, k_chunk={kk}")
            # 既有資源/一致性檢查
            f = mapping.tiling.tile_size_dict()
            Mt = f.get('M', wl.M)
            Nt = f.get('N', wl.N)
            Kt = f.get('K', wl.K)
            pa = mapping.spatial.pe_assignment
            # K 規則：以 rows 與 columns 團隊做空間累加；允許最後 partial
            k_rows, k_cols_team = 1, 1
            if 'K' in pa and isinstance(pa['K'], tuple):
                k_rows = max(1, int(pa['K'][0]))
                # 若未提供 team_size（生成器可能設為 0），視為 1
                try:
                    k_cols_team = max(1, int(pa['K'][1]))
                except Exception:
                    k_cols_team = 1
                if k_cols_team <= 0:
                    k_cols_team = 1
            k_chunks_in_tile = math.ceil(Kt / kk) if kk > 0 else 0
            max_chunks_by_space = k_rows * k_cols_team
            if k_chunks_in_tile > max_chunks_by_space:
                reasons.append(f"GEMM K_tile {Kt} 超過空間累加上限 chunks={k_chunks_in_tile} > rows*team={max_chunks_by_space}")
            if any(isinstance(k, str) and k.startswith('A:K') for k in pa.keys()):
                reasons.append("不允許 arrays 沿 K 並行，請在單一 array 內完成 K 累加或採 temporal 多輪計算")
            # N/M 規則：不同 column 可做 N 的輸出平行，arrays 以 N 優先，再 M
            # 正確推導 N 的 groups：由 'Cols' 的 cols_used 與 K 的 team_size 估算
            cols_assign = pa.get('Cols')
            cols_used = max(1, int(cols_assign[1])) if cols_assign else 1
            team_size = k_cols_team  # 若 'K' 未提供，已預設為 1
            n_groups = max(1, cols_used // max(1, team_size))
            arrays_n = 1
            n_assign = pa.get('N')
            if n_assign:
                arrays_n = max(1, int(n_assign[2]))
            # metadata 後援（當 arrays 在 N 上但未以 'A:N' 顯式標註時）
            arrays_parallel = meta.get('arrays_parallel')
            meta_arrays_used = int(meta.get('arrays_used', 1))
            if arrays_parallel == 'N' and arrays_n == 1:
                arrays_n = max(arrays_n, meta_arrays_used)
            max_N_supported = nk * n_groups * arrays_n
            if Nt > max_N_supported:
                reasons.append(f"GEMM N tile {Nt} 超過 N 並行能力 {max_N_supported} (NK={nk}, groups={n_groups}, arrays={arrays_n})")
            # M 方向 arrays（若有 'A:M' or metadata 指示）
            arrays_m = 1
            a_m = pa.get('A:M')
            if a_m:
                arrays_m = max(1, int(a_m[2]))
            elif arrays_parallel == 'M':
                arrays_m = max(1, meta_arrays_used)
            max_M_supported = mk * arrays_m
            if Mt > max_M_supported:
                reasons.append(f"GEMM M tile {Mt} 超過 M 並行能力 {max_M_supported} (MK={mk}, arrays(M)={arrays_m})")
            # M/N 對齊 micro-kernel（允許邊界 partial，不拒絕）
            _m_tiles = (wl.M + mk - 1) // mk
            _n_tiles = (wl.N + nk - 1) // nk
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
        # SRAM / on-chip 容量檢查（IR 0.3：改為直接由 tiling + workload 推估，不再依賴舊 traffic tile 鍵）
        try:
            tile = mapping.tiling.tile_size_dict()
            dtype = getattr(wl, 'dtype_bytes', 2)
            tile_total_bytes = None
            if isinstance(wl, Conv2DWorkload):
                Ct = tile.get('C', wl.C)
                Kt = tile.get('K', wl.K)
                # Ho, Wo 由 out_shape() 取得；Ho_t 若沒有 tile 則取全部
                _, _, Ho_full, Wo_full = wl.out_shape()
                Ho_t = tile.get('Ho', Ho_full)
                Wo_t = tile.get('Wo', Wo_full)
                # weight tile
                weight_bytes = Kt * Ct * wl.R * wl.S * dtype
                # input tile (含 halo)：有效輸入高寬 = Ho_t + (R-1) 與 Wo_t + (S-1)；若 padding 存在仍採此近似
                in_h_eff = Ho_t + (wl.R - 1)
                in_w_eff = Wo_t + (wl.S - 1)
                input_bytes = Ct * in_h_eff * in_w_eff * dtype
                # psum/output tile
                psum_bytes = Kt * Ho_t * Wo_t * dtype
                tile_total_bytes = weight_bytes + input_bytes + psum_bytes
            elif isinstance(wl, GEMMWorkload):
                Mt = tile.get('M', wl.M)
                Nt = tile.get('N', wl.N)
                Kt = tile.get('K', wl.K)
                a_bytes = Mt * Kt * dtype
                b_bytes = Kt * Nt * dtype
                c_bytes = Mt * Nt * dtype
                tile_total_bytes = a_bytes + b_bytes + c_bytes
            elif isinstance(wl, MHAWorkload):
                # MHA 較複雜，暫以保守估計：Q/K/V + Output 單一頭 tile。
                # 若有 H,S,D tiling，採用對應縮小後尺寸，否則取全尺寸；假設 4 個 tensor。
                St = tile.get('S', wl.S)
                Dt = tile.get('D', wl.D)
                Ht = tile.get('H', wl.H)
                # 每 head 大小 ~ S*D，Ht heads；Q,K,V,Out 共 4 份
                per_head = St * Dt * dtype
                tile_total_bytes = 4 * Ht * per_head
            # 若成功估算且超出 on-chip bytes，加入理由
            if tile_total_bytes is not None and tile_total_bytes > hw.memory.onchip_bytes:
                reasons.append(f"On-chip capacity exceeded: tile_buffers={tile_total_bytes} > {hw.memory.onchip_bytes}")
        except Exception as e:
            reasons.append(f"On-chip capacity estimation failed: {e}")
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
