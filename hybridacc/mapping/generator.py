from typing import List, Dict
import math, hashlib
from datetime import datetime
from ..core.types import (MappingStrategy, TilingStrategy, TileDimension, SpatialMapping,
                          TileDimension, TilingStrategy, HierarchicalDataflow, TemporalSchedule,
                          TemporalScheduleStep, SRAMManager, Workload, DataflowType,
                          Conv2DWorkload, GEMMWorkload, MHAWorkload, HardwareConfig, TensorInfo, TensorType)
from ..validation.constraints import ConstraintChecker
from ..core.log import debug, is_debug
from .scheduler import Scheduler, Conv2DScheduler, GEMMScheduler

class MappingGenerator:
    CONV2D_PE_TILING_RULES = ConstraintChecker.CONV2D_PE_TILING_RULES

    @staticmethod
    def divisors(n: int) -> List[int]:
        ds = []
        for i in range(1,int(math.sqrt(n))+1):
            if n % i == 0:
                ds.append(i)
                if i*i != n: ds.append(n//i)
        return sorted(ds)

    @staticmethod
    def pow2_divisors(n: int) -> List[int]:
        """Return powers-of-two less than n: [1, 2, 4, ..., 2^k], where 2^k < n."""
        res: List[int] = []
        p = 1
        while p < n:
            res.append(p)
            p <<= 1
        return res

    @staticmethod
    def encode_tiling(ts: TilingStrategy) -> str:
        parts = [f"{d.name}{d.tile}" for d in sorted(ts.dims, key=lambda x: x.name)]
        return ''.join(parts)

    @staticmethod
    def encode_spatial(sm: SpatialMapping) -> str:
        # 回復為加總：R=sum(rows), C=sum(cols), A=sum(arrays)
        rows = sum(v[0] for v in sm.pe_assignment.values())
        cols = sum(v[1] for v in sm.pe_assignment.values())
        arrays = sum(v[2] for v in sm.pe_assignment.values())
        util = int(round(sm.pe_utilization * 100))
        return f"R{rows}C{cols}A{arrays}U{util}"

    @staticmethod
    def schedule_hash(schedule: TemporalSchedule) -> str:
        base = '|'.join(f"{s.id}:{s.cycles}" for s in schedule.steps)
        return hashlib.sha1(base.encode()).hexdigest()[:8]

    @classmethod
    def compose_mapping_id(cls, wl_tag: str, ts: TilingStrategy, sm: SpatialMapping, sch: TemporalSchedule) -> str:
        tcode = cls.encode_tiling(ts)
        scode = cls.encode_spatial(sm)
        sh = cls.schedule_hash(sch)
        raw = f"{wl_tag}_{tcode}_{scode}_{sh}"
        mid_hash = hashlib.sha1(raw.encode()).hexdigest()[:6]
        return f"{wl_tag}_T{tcode}_S{scode}__SCH{mid_hash}"

    def generate_conv2d(self, wl: Conv2DWorkload, hw: HardwareConfig) -> List[MappingStrategy]:
        # 新版: 一律以 conv2D -> 多組 conv1D decomposition
        debug(f"[CONV2D] 分解 conv2D: N={wl.N} C={wl.C} H={wl.H} W={wl.W} K={wl.K} R={wl.R} S={wl.S}")
        N,K,Ho_full,Wo_full = wl.out_shape()
        rule = self.CONV2D_PE_TILING_RULES.get(wl.R)
        if not rule:
            debug(f"[CONV2D] 無 R={wl.R} 規則 -> 空")
            return []
        base_C_tile, max_K_rule = rule  # base_C_tile 為最小 C tile 單位
        allowed_K_tiles = [t for t in [1,2,4,8,16] if t <= max_K_rule and t <= K]
        if not allowed_K_tiles:
            debug(f"[CONV2D] 無合法 K_tile")
            return []
        max_row_sets = hw.pe_array.rows // wl.R  # row_pe_sets 最大
        if max_row_sets == 0:
            debug(f"[CONV2D] PE rows 不足 R={wl.R}")
            return []
        mappings: List[MappingStrategy] = []
        for row_pe_sets in range(1, max_row_sets+1):
            capacity_sets = row_pe_sets * hw.pe_array.cols  # 總 PE set 容量
            # num_ci_t 上限: 不能超過 row_pe_sets（cols 無法做 Ci reduction），且 C_tile 不超過需求
            max_num_ci_t_by_C = math.ceil(wl.C / base_C_tile)
            num_ci_t_limit = min(row_pe_sets, max_num_ci_t_by_C)
            debug(f"[CONV2D] row_pe_sets={row_pe_sets} (cols={hw.pe_array.cols}) -> num_ci_t_limit={num_ci_t_limit} (受 rows 限制)")
            for num_ci_t in range(1, num_ci_t_limit+1):
                C_tile = base_C_tile * num_ci_t
                if C_tile > wl.C:  # 若大於 C 仍允許，但可選擇跳過; 這裡保留（可開關）
                    pass
                # 取得最大 ho_t (充分使用容量)；也另外考慮 ho_t_clamped = min(Ho_full, max_ho_t)
                max_ho_t = capacity_sets // num_ci_t if num_ci_t > 0 else 0
                if max_ho_t == 0:
                    continue
                ho_t_candidates = {max_ho_t, min(Ho_full, max_ho_t)}  # set 去重
                for ho_t in sorted(ho_t_candidates):
                    for K_tile in allowed_K_tiles:
                        # 建立 tiling 維度: C, K, Ho, Wo (Wo 全幅)
                        dims = [
                            TileDimension('C', wl.C, C_tile, 0),
                            TileDimension('K', wl.K, K_tile, 0),
                            TileDimension('Ho', Ho_full, ho_t, 0),
                            TileDimension('Wo', Wo_full, Wo_full, 0)
                        ]
                        tiling = TilingStrategy(dims=dims)
                        # 空間配置: rows 使用 row_pe_sets*R, cols 全用
                        rows_used = row_pe_sets * wl.R
                        cols_used = hw.pe_array.cols
                        Ho_tiles = math.ceil(Ho_full / ho_t)
                        K_tiles = math.ceil(wl.K / K_tile)
                        C_tiles = math.ceil(wl.C / C_tile)
                        # 僅探索兩種：優先 Ho waves，其次 K tiles；不做 Ci 並行
                        for apar in ('Ho','K'):
                            if apar == 'K':
                                arrays_used = max(1, min(hw.pe_array.arrays, K_tiles))
                            elif apar == 'Ho':
                                arrays_used = max(1, min(hw.pe_array.arrays, Ho_tiles))
                            used_pes = rows_used * cols_used * arrays_used
                            total_pes = hw.pe_array.total_pes()
                            pe_util = min(1.0, used_pes / total_pes)
                            pe_assignment = {
                                'Ho': (rows_used, 0, 0),
                                'Cols': (0, cols_used, 0),
                                f'A:{apar}': (0, 0, arrays_used)
                            }
                            spatial = SpatialMapping(
                                dataflow=None,
                                pe_utilization=pe_util,
                                pe_assignment=pe_assignment,
                                hierarchical=HierarchicalDataflow(pe_level=DataflowType.WS, array_level=[DataflowType.IS, DataflowType.OS])
                            )
                            # Schedule: 完整的波形資訊，包含 Ho, K, C 的所有 tiles
                            steps = []
                            step_id = 0

                            # 計算各維度的 waves
                            Ho_waves = math.ceil(Ho_full / ho_t) if arrays_used == 1 or apar != 'Ho' else math.ceil(Ho_tiles / arrays_used)
                            K_waves = math.ceil(wl.K / K_tile) if arrays_used == 1 or apar != 'K' else math.ceil(K_tiles / arrays_used)
                            C_waves = math.ceil(wl.C / C_tile)

                            # 生成每個波形組合的調度步驟
                            for ho_wave in range(Ho_waves):
                                for k_wave in range(K_waves):
                                    for c_wave in range(C_waves):
                                        # 計算實際的範圍和大小
                                        if apar == 'Ho' and arrays_used > 1:
                                            ho_start = ho_wave * ho_t * arrays_used
                                            ho_end = min(Ho_full, ho_start + ho_t * arrays_used)
                                        else:
                                            ho_start = ho_wave * ho_t
                                            ho_end = min(Ho_full, ho_start + ho_t)

                                        if apar == 'K' and arrays_used > 1:
                                            k_start = k_wave * K_tile * arrays_used
                                            k_end = min(wl.K, k_start + K_tile * arrays_used)
                                        else:
                                            k_start = k_wave * K_tile
                                            k_end = min(wl.K, k_start + K_tile)

                                        c_start = c_wave * C_tile
                                        c_end = min(wl.C, c_start + C_tile)

                                        # 計算該步驟的實際工作量和週期
                                        actual_ho = ho_end - ho_start
                                        actual_k = k_end - k_start
                                        actual_c = c_end - c_start

                                        # 基礎週期計算（考慮實際維度大小）
                                        base_ops = actual_ho * actual_k * actual_c * Wo_full * wl.R * wl.S
                                        cycles = max(1, math.ceil(base_ops / (used_pes * 4)))  # 假設每PE每週期4個MAC

                                        hi_start = ho_start - (wl.R // 2)
                                        hi_end = ho_end + (wl.R // 2)

                                        steps.append(TemporalScheduleStep(
                                            id=step_id,
                                            loop_indices={
                                                'K': (k_start, k_end),
                                                'Ho': (ho_start, ho_end),
                                                'C': (c_start, c_end),
                                            },
                                            cycles=cycles,
                                            related_tensors=[
                                                TensorInfo(type=TensorType.INPUT, element_bytes=2, dim={"N": (0, wl.N), "C": (c_start, c_end), "H": (hi_start, hi_end), "W": (0, wl.W)}),
                                                TensorInfo(type=TensorType.WEIGHT, element_bytes=2, dim={"N": (k_start, k_end), "C": (c_start, c_end), "H": (0, wl.R), "W": (0, wl.S)}),
                                                TensorInfo(type=TensorType.OUTPUT, element_bytes=2, dim={"N": (0, wl.N), "C": (k_start, k_end), "H": (ho_start, ho_end), "W": (0, wl.W)}),
                                            ]
                                        ))
                                        step_id += 1

                            scheduler = Conv2DScheduler(schedule=TemporalSchedule(steps=steps), hw_config=hw)
                            scheduler.optimize()
                            optimized_schedule = scheduler.optimized_schedule

                            mapping_id = self.compose_mapping_id('CONV2D', tiling, spatial, optimized_schedule) + f"_CiMul{num_ci_t}_Apar{apar}"
                            m = MappingStrategy(
                                workload=wl,
                                tiling=tiling,
                                spatial=spatial,
                                schedule=optimized_schedule,
                                id=mapping_id,
                                metadata={'num_ci_t': num_ci_t, 'ho_t': ho_t, 'row_pe_sets': row_pe_sets, 'arrays_parallel': apar, 'arrays_used': arrays_used,
                                          'temporal_order': ['K','C','psum','Ho']}
                            )
                            ok, reasons = ConstraintChecker.check(m, hw)
                            if ok:
                                mappings.append(m)
                                debug(f"[CONV2D] accept {mapping_id} row_sets={row_pe_sets} num_ci_t={num_ci_t} ho_t={ho_t} Kt={K_tile} A//{apar}={arrays_used} util={pe_util:.3f}")
                            else:
                                debug(f"[CONV2D] reject {mapping_id} reasons={'; '.join(reasons)}")
        return mappings

    def generate_gemm(self, wl: GEMMWorkload, hw: HardwareConfig) -> List[MappingStrategy]:
        # GEMM: M, N, K ；固定 micro-kernel：O(MKxNK) 由 I(MKxKK) x W(KKxNK) 組成
        MK, NK, KK = ConstraintChecker.GEMM_MICRO_KERNEL_RULE
        if is_debug():
            debug(f"[GEMM] 開始生成 mappings M={wl.M} N={wl.N} K={wl.K} (micro: O{MK}x{NK}, Kc{KK})")
        M, N, Kfull = wl.M, wl.N, wl.K
        mappings: List[MappingStrategy] = []
        total_pes = hw.pe_array.total_pes()
        if Kfull < 1:
            return []
        # K 以 KK 為 micro chunk，優先讓 rows 與 columns team 共同累加：K_tile = rows * team_size * KK
        k_chunks_total = math.ceil(Kfull / KK)
        # rows 表示同 column 的 K 累加根數（num_of_rows_pe）
        row_candidates = [r for r in (self.pow2_divisors(hw.pe_array.rows) + [hw.pe_array.rows]) if r <= max(1, k_chunks_total)]
        row_candidates = sorted(set([r for r in row_candidates if r >= 1]))
        # team_size 表示每個 column-group 中參與同一輸出 tile 的 columns 數（做 K 的空間累加）
        col_team_candidates = self.pow2_divisors(hw.pe_array.cols) + [1, hw.pe_array.cols]
        col_team_candidates = sorted(set([t for t in col_team_candidates if 1 <= t <= hw.pe_array.cols]))
        # arrays 僅用於輸出 tile：N 優先，再 M
        array_candidates = self.divisors(hw.pe_array.arrays) + [hw.pe_array.arrays]
        array_candidates = sorted(set([a for a in array_candidates if 1 <= a <= hw.pe_array.arrays]))
        if is_debug():
            debug(f"[GEMM] Kfull={Kfull} -> k_chunks_total={k_chunks_total} (每 chunk {KK})")
            debug(f"[GEMM] rows(K-split)候選={row_candidates} col_team候選={col_team_candidates} arrays候選={array_candidates}")
        for k_rows in row_candidates:
            if k_rows > k_chunks_total:  # 超過可用 K-chunks 無意義
                continue
            for team_size in col_team_candidates:
                # 若僅 1 個 K-chunk，跨 columns 的 K-split 無意義
                if k_chunks_total == 1 and team_size > 1:
                    continue
                n_groups = hw.pe_array.cols // team_size  # 可提供 N 平行的 column groups 數
                if n_groups <= 0:
                    continue
                columns_used = n_groups * team_size
                # 預先計算全域 tile 數（供 reduction 週期估計）
                m_tiles_total = math.ceil(M / MK)
                n_tiles_total = math.ceil(N / NK)
                # 決定 arrays 模式：以 N 優先；若 N tiles 已被 n_groups 覆蓋，才讓 arrays 幫助 M
                if n_tiles_total > n_groups:
                    modes_order = ['N','M']
                else:
                    modes_order = ['M','N']
                for arrays_used in array_candidates:
                    if arrays_used < 1:
                        continue
                    for a_mode in modes_order:
                        # arrays 不用於 K；若 a_mode=='N' 且已覆蓋所有 N tiles，過大 arrays 略過
                        if a_mode == 'N':
                            max_arrays_for_n = max(1, math.ceil(n_tiles_total / max(1, n_groups)))
                            if arrays_used > max_arrays_for_n:
                                continue
                        # arrays->M 且 M 只有 1 個 MK tile，則 arrays_used>1 無效
                        if a_mode == 'M' and m_tiles_total <= 1 and arrays_used > 1:
                            continue
                        used_pes = k_rows * columns_used * arrays_used
                        if used_pes <= 0:
                            continue
                        pe_util = min(1.0, used_pes / total_pes) if total_pes > 0 else 0.0
                        # 依規則設定 tile：
                        # - K_tile 由 rows 與 team_size 聚合（優先在單一 array 內完成 K 累加）
                        Kt = min(Kfull, KK * k_rows * team_size)
                        # - N_tile 以 columns-groups 與 arrays(N) 覆蓋
                        if a_mode == 'N':
                            n_parallel = n_groups * arrays_used
                            Nt = min(N, NK * n_parallel)
                            Mt = min(M, MK)
                        else:  # arrays->M
                            n_parallel = n_groups
                            Nt = min(N, NK * n_parallel)
                            Mt = min(M, MK * arrays_used)
                        dims = [
                            TileDimension('M', M, Mt, 0),
                            TileDimension('N', N, Nt, 0),
                            TileDimension('K', Kfull, Kt, 0)
                        ]
                        tiling = TilingStrategy(dims=dims)
                        # 空間映射（將 columns匯總到 'Cols'，避免 C=team+groups 的加總假象）：
                        pe_assignment: Dict[str, tuple] = {
                            'K': (k_rows, 0, 0),
                            'Cols': (0, columns_used, 0)
                        }
                        if a_mode == 'N':
                            pe_assignment['N'] = (0, 0, arrays_used)
                        else:
                            pe_assignment['N'] = (0, 0, 1)
                            if arrays_used > 1:
                                pe_assignment['A:M'] = (0, 0, arrays_used)
                        spatial = SpatialMapping(
                            dataflow=None,
                            pe_utilization=pe_util,
                            pe_assignment=pe_assignment,
                            hierarchical=HierarchicalDataflow(pe_level=DataflowType.WS, array_level=[DataflowType.OS])
                        )
                        # TemporalSchedule: 包含 M, N, K 的完整波形資訊
                        steps: List[TemporalScheduleStep] = []
                        step_id = 0

                        # 計算各維度的波形數量
                        M_waves = math.ceil(M / Mt) if arrays_used == 1 or a_mode != 'M' else math.ceil(m_tiles_total / arrays_used)
                        N_waves = math.ceil(N / Nt) if arrays_used == 1 or a_mode != 'N' else math.ceil(n_tiles_total / arrays_used)
                        K_waves = math.ceil(Kfull / Kt)

                        # 計算每週期 MAC 數
                        macs_per_cycle = 4 * max(1, used_pes)

                        # Compute phase: 為每個 M, N, K tile 組合生成步驟
                        for m_wave in range(M_waves):
                            for n_wave in range(N_waves):
                                for k_wave in range(K_waves):
                                    # 計算實際範圍
                                    if a_mode == 'M' and arrays_used > 1:
                                        m_start = m_wave * Mt * arrays_used
                                        m_end = min(M, m_start + Mt * arrays_used)
                                    else:
                                        m_start = m_wave * Mt
                                        m_end = min(M, m_start + Mt)

                                    if a_mode == 'N' and arrays_used > 1:
                                        n_start = n_wave * Nt * arrays_used
                                        n_end = min(N, n_start + Nt * arrays_used)
                                    else:
                                        n_start = n_wave * Nt
                                        n_end = min(N, n_start + Nt)

                                    k_start = k_wave * Kt
                                    k_end = min(Kfull, k_start + Kt)

                                    # 計算該步驟的實際工作量
                                    actual_m = m_end - m_start
                                    actual_n = n_end - n_start
                                    actual_k = k_end - k_start

                                    tile_ops = actual_m * actual_n * actual_k
                                    cycles = max(1, math.ceil(tile_ops / macs_per_cycle))

                                    steps.append(TemporalScheduleStep(
                                        id=step_id,
                                        loop_indices={
                                            'phase': 'compute',
                                            'M': (m_start, m_end),
                                            'N': (n_start, n_end),
                                            'K': (k_start, k_end),
                                            'wave_id': (m_wave, n_wave, k_wave)
                                        },
                                        cycles=cycles
                                    ))
                                    step_id += 1

                        # Row reduction phase (如果需要)
                        if k_rows > 1:
                            per_tile_add_cycles = math.ceil((MK * NK) / 4)
                            for m_wave in range(M_waves):
                                for n_wave in range(N_waves):
                                    reduction_cycles = (k_rows - 1) * per_tile_add_cycles

                                    if a_mode == 'M' and arrays_used > 1:
                                        m_start = m_wave * Mt * arrays_used
                                        m_end = min(M, m_start + Mt * arrays_used)
                                    else:
                                        m_start = m_wave * Mt
                                        m_end = min(M, m_start + Mt)

                                    if a_mode == 'N' and arrays_used > 1:
                                        n_start = n_wave * Nt * arrays_used
                                        n_end = min(N, n_start + Nt * arrays_used)
                                    else:
                                        n_start = n_wave * Nt
                                        n_end = min(N, n_start + Nt)

                                    steps.append(TemporalScheduleStep(
                                        id=step_id,
                                        loop_indices={
                                            'phase': 'row_reduce',
                                            'M': (m_start, m_end),
                                            'N': (n_start, n_end),
                                            'wave_id': (m_wave, n_wave, -1)
                                        },
                                        cycles=reduction_cycles
                                    ))
                                    step_id += 1

                        # Column reduction phase (如果需要)
                        if team_size > 1:
                            per_tile_add_cycles = math.ceil((MK * NK) / 4)
                            for m_wave in range(M_waves):
                                for n_wave in range(N_waves):
                                    reduction_cycles = (team_size - 1) * per_tile_add_cycles

                                    if a_mode == 'M' and arrays_used > 1:
                                        m_start = m_wave * Mt * arrays_used
                                        m_end = min(M, m_start + Mt * arrays_used)
                                    else:
                                        m_start = m_wave * Mt
                                        m_end = min(M, m_start + Mt)

                                    if a_mode == 'N' and arrays_used > 1:
                                        n_start = n_wave * Nt * arrays_used
                                        n_end = min(N, n_start + Nt * arrays_used)
                                    else:
                                        n_start = n_wave * Nt
                                        n_end = min(N, n_start + Nt)

                                    steps.append(TemporalScheduleStep(
                                        id=step_id,
                                        loop_indices={
                                            'phase': 'col_reduce',
                                            'M': (m_start, m_end),
                                            'N': (n_start, n_end),
                                            'wave_id': (m_wave, n_wave, -1)
                                        },
                                        cycles=reduction_cycles
                                    ))
                                    step_id += 1
                        schedule = TemporalSchedule(steps=steps)
                        mapping_id = self.compose_mapping_id('GEMM', tiling, spatial, schedule)
                        metadata: Dict[str, object] = {
                            'micro_kernel': {'m': MK, 'n': NK, 'k_chunk': KK},
                            'k_tile': int(Kt),
                            'k_split_rows': int(k_rows),
                            'k_split_cols_team': int(team_size),
                            'col_groups': int(n_groups),
                            'arrays_parallel': a_mode,
                            'arrays_used': int(arrays_used),
                            'ws_policy': 'B-stationary',
                            'compute_model': {'mac_per_pe_per_cycle': 4, 'row_reduce_elem_per_cycle': 4, 'col_reduce_model': 'linear_tminus1'},
                            'temporal_order': ['compute'] + (['row_reduce'] if k_rows > 1 else []) + (['col_reduce'] if team_size > 1 else [])
                        }
                        mobj = MappingStrategy(
                            workload=wl,
                            tiling=tiling,
                            spatial=spatial,
                            schedule=schedule,
                            id=mapping_id,
                            metadata=metadata
                        )
                        ok, reasons = ConstraintChecker.check(mobj, hw)
                        if ok:
                            mappings.append(mobj)
                            if is_debug():
                                debug(f"[GEMM] accept {mapping_id} rows(K)={k_rows} team={team_size} groups={n_groups} arrays({a_mode})={arrays_used} util={pe_util:.3f} Kt={Kt} Mt={Mt} Nt={Nt}")
                        else:
                            if is_debug():
                                debug(f"[GEMM] reject {mapping_id} reasons={'; '.join(reasons)}")
        return mappings

    def generate_mha(self, wl: MHAWorkload, hw: HardwareConfig) -> List[MappingStrategy]:
        # 新版 MHA 產生器：符合最新規則
        if is_debug():
            debug(f"[MHA/NEW] B={wl.B} H={wl.H} S_q={wl.S_q} S_k={wl.S_k} D={wl.D} arrays={hw.pe_array.arrays}")
        mappings: List[MappingStrategy] = []
        rows_cap, cols_cap, arrays_cap = hw.pe_array.rows, hw.pe_array.cols, hw.pe_array.arrays
        if arrays_cap < 1:
            return []
        # 微核對齊
        MK, NK, KK = 8, 12, 32
        # 預先計算常用 tile 計數
        S_k_tiles_total = math.ceil(wl.S_k / NK)
        S_q_tiles = math.ceil(wl.S_q / MK)
        h_tiles = wl.H
        # Phase1： 以 S_k 為主，盡量讓單一 array 並行度最大
        # arrays 分割
        split_options = []
        if arrays_cap == 1:
            split_options.append((1, 0, False))
        else:
            for a1 in range(1, arrays_cap):
                a2 = arrays_cap - a1
                if a2 < 1: continue
                split_options.append((a1, a2, True))
        # D_h = D_total/H（可整除時），否則以 D 當作 per-head 維度
        D_h_full = wl.D // wl.H if (wl.H and wl.D % wl.H == 0) else wl.D
        for a1, a2, pipe in split_options:
            # === Phase 1（保持既有規劃，挑單一最佳 row_groups/cols_p1_actual 使單 array 並行度最大） ===
            pe_nums = rows_cap * cols_cap
            target_groups = min(pe_nums, math.ceil(S_k_tiles_total / max(1, a1)))
            best_rg, best_c, best_prod = 1, 1, 1
            for rg in range(min(rows_cap, target_groups), 0, -1):
                c = min(cols_cap, target_groups // rg)
                prod = rg * max(1, c)
                if prod <= target_groups and prod > best_prod:
                    best_rg, best_c, best_prod = rg, max(1, c), prod
                    if prod == target_groups:
                        break
            row_groups = best_rg
            cols_p1_actual = best_c
            groups_per_array = best_prod
            d_h_tiles = math.ceil(D_h_full / KK)
            S_k_spatial_tiles_total = min(S_k_tiles_total, groups_per_array * a1)
            S_k_temporal_tiles = math.ceil(S_k_tiles_total / max(1, S_k_spatial_tiles_total)) if S_k_spatial_tiles_total > 0 else S_k_tiles_total

            # === Phase 2（依 row_groups、cols_groups、array_groups 規劃） ===
            v_tiles_total = math.ceil(wl.S_k / KK)
            d_tiles_p2_total = math.ceil(D_h_full / MK)
            # 先盡量把 v_tiles 疊在 rows（同一 column）
            row_groups_p2 = min(rows_cap, v_tiles_total)
            col_required = math.ceil(v_tiles_total / max(1, row_groups_p2))
            # 若單 array 的 columns 不足，合併多個 arrays 組成一個 group
            arrays_group_size = max(1, math.ceil(col_required / max(1, cols_cap)))
            arrays_available_p2 = a2 if pipe else 0
            array_groups_parallel = arrays_available_p2 // arrays_group_size if arrays_group_size > 0 else 0
            # group 內每個 array 分擔的水平欄數；不足的部分以 temporal 完成
            col_groups_per_array = max(1, math.ceil(col_required / max(1, arrays_group_size)))
            col_groups_per_array = min(col_groups_per_array, cols_cap)
            # 一個 array 能同時承載的 d_tile 數（沿 D 方向切多個 groups）
            groups_per_array_p2 = min(d_tiles_p2_total, cols_cap // max(1, col_groups_per_array))

            # === Tiling 與 Schedule ===
            dims = [
                TileDimension('S_q', wl.S_q, MK, 0),
                TileDimension('S_k', wl.S_k, NK, 0),
                TileDimension('D_h', D_h_full, KK, 0),
                TileDimension('H', wl.H, 1, 0)
            ]
            tiling = TilingStrategy(dims=dims)

            # 計算波形數量
            S_q_waves = math.ceil(wl.S_q / MK)
            S_k_waves = math.ceil(wl.S_k / NK)
            D_h_waves = math.ceil(D_h_full / KK)
            H_waves = wl.H

            # Phase 1: QK^T + Softmax - 詳細的波形調度
            steps = []
            step_id = 0

            # Phase 1: 為每個 S_q, S_k, D_h, H tile 組合生成步驟
            for h_wave in range(H_waves):
                for sq_wave in range(S_q_waves):
                    for sk_wave in range(S_k_waves):
                        for dh_wave in range(D_h_waves):
                            # 計算實際範圍
                            sq_start = sq_wave * MK
                            sq_end = min(wl.S_q, sq_start + MK)

                            sk_start = sk_wave * NK
                            sk_end = min(wl.S_k, sk_start + NK)

                            dh_start = dh_wave * KK
                            dh_end = min(D_h_full, dh_start + KK)

                            h_start = h_wave
                            h_end = h_wave + 1

                            # 計算該步驟的實際工作量 (QK^T)
                            actual_sq = sq_end - sq_start
                            actual_sk = sk_end - sk_start
                            actual_dh = dh_end - dh_start

                            # QK^T: 2 * B * H * S_q * S_k * D
                            qkt_ops = 2 * wl.B * actual_sq * actual_sk * actual_dh

                            # 估算週期 (考慮 Phase1 的有效 PE)
                            effective_pes = groups_per_array if a1 > 0 else 1
                            cycles = max(1, math.ceil(qkt_ops / (effective_pes * 4)))

                            steps.append(TemporalScheduleStep(
                                id=step_id,
                                loop_indices={
                                    'phase': 'p1_qkt',
                                    'H': (h_start, h_end),
                                    'S_q': (sq_start, sq_end),
                                    'S_k': (sk_start, sk_end),
                                    'D_h': (dh_start, dh_end),
                                    'wave_id': (h_wave, sq_wave, sk_wave, dh_wave)
                                },
                                cycles=cycles
                            ))
                            step_id += 1

            # Softmax 步驟 - 為每個 query position 添加 softmax
            for h_wave in range(H_waves):
                for sq_wave in range(S_q_waves):
                    sq_start = sq_wave * MK
                    sq_end = min(wl.S_q, sq_start + MK)
                    actual_sq = sq_end - sq_start

                    h_start = h_wave
                    h_end = h_wave + 1

                    # Softmax: B * H * S_q * S_k operations
                    softmax_ops = wl.B * actual_sq * wl.S_k
                    # Softmax 通常有專用硬體，這裡假設固定週期
                    softmax_cycles = max(1, math.ceil(softmax_ops / 32))  # 假設 32 並行

                    steps.append(TemporalScheduleStep(
                        id=step_id,
                        loop_indices={
                            'phase': 'softmax',
                            'H': (h_start, h_end),
                            'S_q': (sq_start, sq_end),
                            'wave_id': (h_wave, sq_wave, -1, -1)
                        },
                        cycles=softmax_cycles
                    ))
                    step_id += 1

            # Phase 2: Attn*V - 如果有 pipeline 模式
            if pipe and a2 > 0:
                v_waves_p2 = math.ceil(wl.S_k / KK)  # V 的 sequence 維度切分
                d_waves_p2 = math.ceil(D_h_full / MK)  # output D 維度切分

                for h_wave in range(H_waves):
                    for sq_wave in range(S_q_waves):
                        for v_wave in range(v_waves_p2):
                            for d_wave in range(d_waves_p2):
                                # 計算實際範圍
                                sq_start = sq_wave * MK
                                sq_end = min(wl.S_q, sq_start + MK)

                                v_start = v_wave * KK
                                v_end = min(wl.S_k, v_start + KK)

                                d_start = d_wave * MK
                                d_end = min(D_h_full, d_start + MK)

                                h_start = h_wave
                                h_end = h_wave + 1

                                # 計算該步驟的實際工作量 (Attn*V)
                                actual_sq = sq_end - sq_start
                                actual_v = v_end - v_start
                                actual_d = d_end - d_start

                                # Attn*V: 2 * B * H * S_q * S_k * D
                                attn_v_ops = 2 * wl.B * actual_sq * actual_v * actual_d

                                # 估算週期 (考慮 Phase2 的有效 PE)
                                effective_pes_p2 = used_pe_phase2 if used_pe_phase2 > 0 else 1
                                cycles = max(1, math.ceil(attn_v_ops / (effective_pes_p2 * 4)))

                                steps.append(TemporalScheduleStep(
                                    id=step_id,
                                    loop_indices={
                                        'phase': 'p2_attn_v',
                                        'H': (h_start, h_end),
                                        'S_q': (sq_start, sq_end),
                                        'S_k_v': (v_start, v_end),
                                        'D_h': (d_start, d_end),
                                        'wave_id': (h_wave, sq_wave, v_wave, d_wave)
                                    },
                                    cycles=cycles
                                ))
                                step_id += 1
            else:
                # 序列模式：Phase 2 在 Phase 1 完成後執行
                # 添加一個簡化的 Phase 2 步驟
                total_p2_ops = 2 * wl.B * wl.H * wl.S_q * wl.S_k * D_h_full
                p2_cycles = max(1, math.ceil(total_p2_ops / 4))  # 沒有專用 PE 時的保守估計

                steps.append(TemporalScheduleStep(
                    id=step_id,
                    loop_indices={
                        'phase': 'p2_sequential',
                        'H': (0, wl.H),
                        'S_q': (0, wl.S_q),
                        'S_k_v': (0, wl.S_k),
                        'D_h': (0, D_h_full),
                        'wave_id': (-1, -1, -1, -1)
                    },
                    cycles=p2_cycles
                ))

            schedule = TemporalSchedule(steps=steps)

            # === Arrays assignment 與 per-array 佈局 ===
            p1_indices = list(range(0, a1))
            p2_indices = list(range(a1, a1 + (a2 if pipe else 0)))
            # Phase1 per-array 佈局（摘要：以 pe_groups 呈現）
            phase1_layout = []
            phase1_utils = []
            if a1 > 0 and groups_per_array > 0:
                base_spatial = S_k_spatial_tiles_total // a1
                rem_spatial = S_k_spatial_tiles_total % a1
            else:
                base_spatial = 0
                rem_spatial = 0
            for idx, arr in enumerate(p1_indices):
                sk_spatial_i = base_spatial + (1 if idx < rem_spatial else 0)
                pe_groups_i = groups_per_array if sk_spatial_i > 0 else 0
                util_i = pe_groups_i / float(pe_nums) if pe_nums else 0.0
                phase1_layout.append({
                    'array': int(arr),
                    'rows': 0,
                    'cols': 0,
                    'row_groups': int(row_groups if sk_spatial_i > 0 else 0),
                    'cols_p1': int(cols_p1_actual if sk_spatial_i > 0 else 0),
                    'pe_groups': int(pe_groups_i),
                    'S_k_tiles_total': int(S_k_tiles_total),
                    'S_k_spatial_tiles': int(sk_spatial_i),
                    'S_k_temporal_tiles': int(S_k_temporal_tiles),
                    'D_h_tiles': int(d_h_tiles if sk_spatial_i > 0 else 0),
                    'sticky_axis': 'cols'
                })
                phase1_utils.append(util_i)
            # Phase2 per-array 佈局
            phase2_layout = []
            phase2_utils = []
            used_pe_phase2 = 0
            for idx, arr in enumerate(p2_indices):
                group_id = idx // arrays_group_size if arrays_group_size > 0 else 0
                active = group_id < array_groups_parallel
                if active:
                    rows_i = row_groups_p2
                    cols_i = min(cols_cap, col_groups_per_array * max(1, groups_per_array_p2))
                    util_i = (rows_i * cols_i) / float(rows_cap * cols_cap) if (rows_cap * cols_cap) else 0.0
                    used_pe_phase2 += rows_i * cols_i
                    phase2_layout.append({
                        'array': int(arr),
                        'rows': int(rows_i),
                        'cols': int(cols_i),
                        'S_v_tiles_total': int(v_tiles_total),
                        'row_groups': int(row_groups_p2),
                        'col_groups_per_group': int(col_groups_per_array),
                        'groups_per_array': int(groups_per_array_p2),
                        'arrays_group_size': int(arrays_group_size),
                        'array_group_id': int(group_id),
                        'sticky_axis': 'cols'
                    })
                    phase2_utils.append(util_i)
                else:
                    phase2_layout.append({
                        'array': int(arr), 'rows': 0, 'cols': 0,
                        'S_v_tiles_total': int(v_tiles_total),
                        'row_groups': 0, 'col_groups_per_group': 0,
                        'groups_per_array': 0, 'arrays_group_size': int(arrays_group_size),
                        'array_group_id': int(group_id), 'sticky_axis': 'cols'
                    })
                    phase2_utils.append(0.0)

            # === 空間摘要與 mapping 物件 ===
            rows_used = max(1, row_groups_p2)
            cols_used = max(1, min(cols_cap, col_groups_per_array * max(1, groups_per_array_p2)))
            used_pe_phase1 = groups_per_array * a1
            used_pes = used_pe_phase1 + used_pe_phase2
            total_pes = hw.pe_array.total_pes()
            pe_util = min(1.0, used_pes / total_pes) if total_pes > 0 else 0.0
            # per-phase utilization（相對於各 phase 實際使用的 arrays）
            denom_p1 = (rows_cap * cols_cap * a1) if a1 > 0 else 0
            denom_p2 = (rows_cap * cols_cap * (a2 if pipe else 0)) if (a2 if pipe else 0) > 0 else 0
            util_p1 = (used_pe_phase1 / denom_p1) if denom_p1 > 0 else 0.0
            util_p2 = (used_pe_phase2 / denom_p2) if denom_p2 > 0 else 0.0
            pe_assignment: Dict[str, tuple] = {
                'Rows': (rows_used, 0, 0),
                'Cols': (0, cols_used, 0),
                'A:P1': (0, 0, a1)
            }
            if pipe:
                pe_assignment['A:P2'] = (0, 0, a2)
            spatial = SpatialMapping(
                dataflow=None,
                pe_utilization=pe_util,
                pe_assignment=pe_assignment,
                hierarchical=HierarchicalDataflow(pe_level=DataflowType.WS, array_level=[DataflowType.IS, DataflowType.OS])
            )
            mapping_id = self.compose_mapping_id('MHA', tiling, spatial, schedule)
            mapping_id += f"_P1A{a1}" + (f"_P2A{a2}_PIPE" if pipe else "_SEQ") + f"_P1C{cols_p1_actual}_R{row_groups}"
            meta: Dict[str, object] = {
                'arrays_split': {'phase1': int(a1), 'phase2': int(a2)},
                'pipeline': bool(pipe),
                'micro_align': {'MK': MK, 'NK': NK, 'KK': KK},
                'softmax': {'parallel': 32, 'stages': 4},
                'attn_transfer': 'DLB_to_DLB',
                'multi_head': {'mode': 'concat'},
                'phase_dataflow': {'phase1': {'WS': 'K', 'inputs': ['Q']}, 'phase2': {'WS': 'V', 'inputs': ['Attn']}},
                'phase_rows_cols': {'p1': {'rows': 0, 'cols': 0}, 'p2': {'rows': int(rows_used), 'cols': int(cols_used)}},
                'total_d_tiles': int(d_h_tiles),
                'tiles': {'S_q_tile': int(MK), 'S_k_tile': int(NK), 'D_h_tile': int(KK)},
                'tiles_counters': {'S_q_tiles': int(S_q_tiles), 'S_k_tiles': int(S_k_tiles_total), 'D_h_tiles': int(d_h_tiles)},
                'arrays_assignment': {'phase1': p1_indices, 'phase2': p2_indices},
                'arrays_layout': {'phase1': phase1_layout, 'phase2': phase2_layout},
                'per_array_pe_utilization': {'phase1': phase1_utils, 'phase2': phase2_utils},
                'phase_utilization': {'p1': float(util_p1), 'p2': float(util_p2)},
                'k_split_phase1': {
                    'row_groups': int(row_groups),
                    'cols': int(cols_p1_actual),
                    'groups_per_array': int(groups_per_array),
                    'spatial_tiles_total': int(S_k_spatial_tiles_total),
                    'temporal_tiles': int(S_k_temporal_tiles)
                },
                'k_split_phase2': {
                    'v_tiles_total': int(v_tiles_total),
                    'row_groups': int(row_groups_p2),
                    'col_groups_per_group': int(col_groups_per_array),
                    'arrays_group_size': int(arrays_group_size),
                    'array_groups_parallel': int(array_groups_parallel),
                    'groups_per_array': int(groups_per_array_p2),
                    'col_required': int(col_required),
                    'k_waves': int(math.ceil(v_tiles_total / max(1, row_groups_p2)))
                }
            }
            mobj = MappingStrategy(
                workload=wl,
                tiling=tiling,
                spatial=spatial,
                schedule=schedule,
                id=mapping_id,
                metadata=meta
            )
            ok, reasons = ConstraintChecker.check(mobj, hw)
            if ok:
                mappings.append(mobj)
                if is_debug():
                    debug(
                        f"[MHA/NEW] accept {mapping_id} "
                        f"P1(cols={cols_p1_actual},row_groups={row_groups},groups/arr={groups_per_array},util={util_p1:.3f}) "
                        f"P2(rows={rows_used},cols={cols_used},row_groups={row_groups_p2},col_groups_per_group={col_groups_per_array},"
                        f"groups_per_array={groups_per_array_p2},arrays_group_size={arrays_group_size},agp={array_groups_parallel},util={util_p2:.3f}) "
                        f"utilAll={pe_util:.3f}"
                    )
            else:
                if is_debug():
                    debug(f"[MHA/NEW] reject {mapping_id} reasons={'; '.join(reasons)}")
        return mappings

    def generate(self, workload, hw: HardwareConfig) -> List[MappingStrategy]:
        if is_debug(): debug(f"[GEN] dispatch workload type={type(workload).__name__}")
        if isinstance(workload, Conv2DWorkload):
            return self.generate_conv2d(workload, hw)
        if isinstance(workload, GEMMWorkload):
            return self.generate_gemm(workload, hw)
        if isinstance(workload, MHAWorkload):
            return self.generate_mha(workload, hw)
        debug(f"[GEN] 不支援的 workload 類別 {type(workload)} -> 空列表")
        return []
