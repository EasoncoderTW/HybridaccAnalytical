from typing import List, Dict
import math, hashlib
from datetime import datetime
from ..core.types import (MappingStrategy, TilingStrategy, TileDimension, SpatialMapping,
                          TileDimension, TilingStrategy, HierarchicalDataflow, TemporalSchedule,
                          TemporalScheduleStep, DLBManager, DLBBlock, Workload, DataflowType,
                          Conv2DWorkload, GEMMWorkload, MHAWorkload, HardwareConfig)
from ..validation.constraints import ConstraintChecker
from ..core.log import debug, is_debug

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
                            # Schedule: waves (height) 外層, K tiles 中層, C tiles 內層
                            steps = []
                            step_id = 0
                            for h_idx in range(Ho_tiles):
                                height_actual = ho_t if h_idx < Ho_tiles -1 else (Ho_full - ho_t*(Ho_tiles-1))
                                height_ratio = height_actual / ho_t
                                base_cycles = K_tiles * C_tiles
                                cycles = math.ceil(base_cycles * height_ratio)
                                steps.append(TemporalScheduleStep(id=step_id, loop_indices={'Ho': (h_idx*ho_t, h_idx*ho_t + height_actual)}, cycles=cycles))
                                step_id += 1
                            schedule = TemporalSchedule(steps=steps)
                            dlb = DLBManager(blocks={'main': DLBBlock(name='main', capacity_bytes=hw.memory.onchip_bytes)})
                            mapping_id = self.compose_mapping_id('CONV2D', tiling, spatial, schedule) + f"_CiMul{num_ci_t}_Apar{apar}"
                            m = MappingStrategy(
                                workload=wl,
                                tiling=tiling,
                                spatial=spatial,
                                schedule=schedule,
                                dlb=dlb,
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
                        # 空間映射（將 columns 匯總到 'Cols'，避免 C=team+groups 的加總假象）：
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
                        # 週期：compute + row_reduce + col_reduce
                        total_macs_per_tile = Mt * Nt * Kt
                        macs_per_cycle = 4 * max(1, used_pes)
                        compute_cycles = math.ceil(total_macs_per_tile / macs_per_cycle)
                        steps: List[TemporalScheduleStep] = [
                            TemporalScheduleStep(id=0, loop_indices={'phase': (0, 0)}, cycles=int(compute_cycles))
                        ]
                        per_tile_add_cycles = math.ceil((MK * NK) / 4)
                        step_id = 1
                        if k_rows > 1:
                            row_reduce_cycles = (k_rows - 1) * m_tiles_total * n_tiles_total * per_tile_add_cycles
                            steps.append(TemporalScheduleStep(id=step_id, loop_indices={'row_reduce': (0, 0)}, cycles=int(row_reduce_cycles)))
                            step_id += 1
                        if team_size > 1:
                            col_reduce_cycles = (team_size - 1) * m_tiles_total * n_tiles_total * per_tile_add_cycles
                            steps.append(TemporalScheduleStep(id=step_id, loop_indices={'col_reduce': (0, 0)}, cycles=int(col_reduce_cycles)))
                        schedule = TemporalSchedule(steps=steps)
                        dlb = DLBManager(blocks={'main': DLBBlock(name='main', capacity_bytes=hw.memory.onchip_bytes)})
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
                            dlb=dlb,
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
        # 新版 MHA 產生器：雙 phase、arrays 分割、可 pipeline；multi-head 以 concat（temporal）
        debug(f"[MHA] B={wl.B} H={wl.H} S_q={wl.S_q} S_k={wl.S_k} D={wl.D} arrays={hw.pe_array.arrays}")
        mappings: List[MappingStrategy] = []
        rows_cap, cols_cap, arrays_cap = hw.pe_array.rows, hw.pe_array.cols, hw.pe_array.arrays
        if arrays_cap < 1:
            return []
        # 微核對齊（依硬體說明：MK=8, NK=12, KK=32）
        MK, NK, KK = 8, 12, 32
        head_dim = wl.D // wl.H if wl.H > 0 else 0
        if head_dim < 1 or wl.D % wl.H != 0:
            debug(f"[MHA] 無效 D={wl.D} 與 H={wl.H} 組合")
            return []
        # tiles 探索空間：S_q_tile, S_k_tile, D_tile
        total_q_tiles = math.ceil(wl.S_q / NK) # S_q 以 NK 為基準
        total_k_tiles = math.ceil(wl.S_k / MK) # S_k 以 NK 為基準
        total_d_tiles = math.ceil(head_dim / KK)  # D_tile 以 KK 為基準
        debug(f"[MHA] total_q_tiles={total_q_tiles} total_k_tiles={total_k_tiles} total_d_tiles={total_d_tiles}")

        s_q_tiles = [t for t in self.pow2_divisors(rows_cap) if 1 <= t <= total_q_tiles] + ([rows_cap] if rows_cap <= total_q_tiles else [])
        s_k_tiles = [t for t in self.pow2_divisors(cols_cap) if 1 <= t <= total_k_tiles] + ([cols_cap] if cols_cap <= total_k_tiles else [])
        d_tiles = [t for t in self.pow2_divisors(cols_cap) if 1 <= t <= total_d_tiles] + ([cols_cap] if cols_cap <= total_d_tiles else [])
        if not s_q_tiles or not s_k_tiles or not d_tiles:
            debug(f"[MHA] 無有效 tiles 空間 S_q_tiles={s_q_tiles} S_k_tiles={s_k_tiles} D_tiles={d_tiles}")
            return []

        # arrays 分割選項：phase1 (QK^T) 與 phase2 (AttnV)
        # arrays 分割：每個 phase 至少 1；若 arrays=1 -> 順序
        split_options = []
        if arrays_cap == 1:
            split_options.append((1, 0, False))  # P1=1, P2=0, no pipeline; 之後在 metadata 註記順序
        else:
            for a1 in range(1, arrays_cap):
                a2 = arrays_cap - a1
                if a2 < 1: continue
                split_options.append((a1, a2, True))

        debug(f"[MHA] S_q_tiles={s_q_tiles} S_k_tiles={s_k_tiles} D_tiles={d_tiles} arrays_split_options={split_options}")
        for stq in s_q_tiles:
            for dt in d_tiles:
                for stk in s_k_tiles:
                    cols_used = max(dt, stk)
                    rows_used = stq
                    if rows_used <= 0 or cols_used <= 0:
                        continue
                    for a1, a2, pipe in split_options:
                        arrays_used_total = a1 + a2 if pipe else a1  # 順序模式只會同時使用 P1 的 arrays
                        used_pes = rows_used * cols_used * arrays_used_total
                        total_pes = hw.pe_array.total_pes()
                        pe_util = min(1.0, used_pes / total_pes) if total_pes > 0 else 0.0
                        # Tiling：沿舊接口保留 S（對應 S_q）、D 與 H（=1），另外以 metadata 帶出 S_k_tile
                        dims = [
                            TileDimension('S', wl.S_q, stq, 0),
                            TileDimension('D', wl.D, dt, 0),
                            TileDimension('H', wl.H, 1, 0)
                        ]
                        tiling = TilingStrategy(dims=dims)
                        # 空間映射：rows=S_q_tile, cols=最大(cols 用於 p1/p2)，arrays 拆為 P1/P2
                        pe_assignment: Dict[str, tuple] = {
                            'S': (rows_used, 0, 0),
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
                        # 估計 phase tile 次數（僅作為 schedule 標註，不作為性能主依據）
                        sq_tiles = math.ceil(wl.S_q / stq)
                        sk_tiles = math.ceil(wl.S_k / max(1, stk))
                        d_tiles_n = math.ceil(wl.D / max(1, dt))
                        h_tiles = wl.H  # head 以 temporal concat；此處視為外層循環
                        phase1_tiles = int(sq_tiles * sk_tiles * h_tiles)
                        phase2_tiles = int(sq_tiles * d_tiles_n * h_tiles)
                        schedule = TemporalSchedule(steps=[
                            TemporalScheduleStep(id=0, loop_indices={'phase':'QK^T'}, cycles=phase1_tiles),
                            TemporalScheduleStep(id=1, loop_indices={'phase':'AttnV'}, cycles=phase2_tiles)
                        ])
                        dlb = DLBManager(blocks={'main': DLBBlock(name='main', capacity_bytes=hw.memory.onchip_bytes)})
                        mapping_id = self.compose_mapping_id('MHA', tiling, spatial, schedule)
                        mapping_id += f"_P1A{a1}" + (f"_P2A{a2}_PIPE" if pipe else "_SEQ")
                        meta: Dict[str, object] = {
                            'arrays_split': {'phase1': int(a1), 'phase2': int(a2)},
                            'pipeline': bool(pipe),
                            'micro_align': {'MK': MK, 'NK': NK, 'KK': KK},
                            'softmax': {'parallel': 32, 'stages': 4},  # c_softmax=4
                            'attn_transfer': 'DLB_to_DLB',  # 保證單 head tile 可放入對應 DLB
                            'multi_head': {'mode': 'concat'},
                            'phase_cols': {'p1_dim': 'S_k', 'p2_dim': 'D'},
                            'tiles': {'S_q_tile': int(stq), 'S_k_tile': int(stk), 'D_tile': int(dt)}
                        }
                        mobj = MappingStrategy(
                            workload=wl,
                            tiling=tiling,
                            spatial=spatial,
                            schedule=schedule,
                            dlb=dlb,
                            id=mapping_id,
                            metadata=meta
                        )
                        ok, reasons = ConstraintChecker.check(mobj, hw)
                        if ok:
                            mappings.append(mobj)
                            if is_debug():
                                debug(f"[MHA] accept {mapping_id} Stq={stq} Stk={stk} Dt={dt} a1={a1} a2={a2} pipe={pipe} util={pe_util:.3f}")
                        else:
                            if is_debug():
                                debug(f"[MHA] reject {mapping_id} reasons={'; '.join(reasons)}")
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
