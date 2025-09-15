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
    def encode_tiling(ts: TilingStrategy) -> str:
        parts = [f"{d.name}{d.tile}" for d in sorted(ts.dims, key=lambda x: x.name)]
        return ''.join(parts)

    @staticmethod
    def encode_spatial(sm: SpatialMapping) -> str:
        rows = sum(v[0] for v in sm.pe_assignment.values())
        cols = sum(v[1] for v in sm.pe_assignment.values())
        arrays = sum(v[2] for v in sm.pe_assignment.values())
        return f"R{rows}C{cols}A{arrays}U{int(sm.pe_utilization*100)}"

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
        if is_debug():
            debug(f"[CONV2D-NEW] 分解 conv2D: N={wl.N} C={wl.C} H={wl.H} W={wl.W} K={wl.K} R={wl.R} S={wl.S}")
        N,K,Ho_full,Wo_full = wl.out_shape()
        rule = self.CONV2D_PE_TILING_RULES.get(wl.R)
        if not rule:
            debug(f"[CONV2D-NEW] 無 R={wl.R} 規則 -> 空")
            return []
        base_C_tile, max_K_rule = rule  # base_C_tile 為最小 C tile 單位
        allowed_K_tiles = [t for t in [1,2,4,8,16] if t <= max_K_rule and t <= K]
        if not allowed_K_tiles:
            debug(f"[CONV2D-NEW] 無合法 K_tile")
            return []
        max_row_sets = hw.pe_array.rows // wl.R  # row_pe_sets 最大
        if max_row_sets == 0:
            debug(f"[CONV2D-NEW] PE rows 不足 R={wl.R}")
            return []
        mappings: List[MappingStrategy] = []
        for row_pe_sets in range(1, max_row_sets+1):
            capacity_sets = row_pe_sets * hw.pe_array.cols  # 總 PE set 容量
            # num_ci_t 上限: 不能超過 row_pe_sets（cols 無法做 Ci reduction），且 C_tile 不超過需求
            max_num_ci_t_by_C = math.ceil(wl.C / base_C_tile)
            num_ci_t_limit = min(row_pe_sets, max_num_ci_t_by_C)
            if is_debug():
                debug(f"[CONV2D-NEW] row_pe_sets={row_pe_sets} (cols={hw.pe_array.cols}) -> num_ci_t_limit={num_ci_t_limit} (受 rows 限制)")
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
                                if is_debug():
                                    debug(f"[CONV2D-NEW] accept {mapping_id} row_sets={row_pe_sets} num_ci_t={num_ci_t} ho_t={ho_t} Kt={K_tile} A//{apar}={arrays_used} util={pe_util:.3f}")
                            else:
                                if is_debug():
                                    debug(f"[CONV2D-NEW] reject {mapping_id} reasons={'; '.join(reasons)}")
        return mappings

    def generate_gemm(self, wl: GEMMWorkload, hw: HardwareConfig) -> List[MappingStrategy]:
        if is_debug():
            debug(f"[GEMM] 開始生成 mappings M={wl.M} N={wl.N} K={wl.K}")
        M, N, Kfull = wl.M, wl.N, wl.K
        mappings: List[MappingStrategy] = []
        m_divs = [d for d in self.divisors(M) if d <= hw.pe_array.rows]
        n_divs = [d for d in self.divisors(N) if d <= hw.pe_array.cols * hw.pe_array.arrays]
        k_divs = [d for d in self.divisors(Kfull) if d <= Kfull]
        if is_debug(): debug(f"[GEMM] m_divs={m_divs} n_divs={n_divs} k_divs={k_divs}")
        for mt in m_divs:
            for nt in n_divs:
                for kt in k_divs:
                    cols_used = min(nt, hw.pe_array.cols)
                    arrays_used = min(max(1, (nt + cols_used - 1)//cols_used), hw.pe_array.arrays)
                    rows_used = mt
                    used_pes = rows_used * cols_used * arrays_used
                    if used_pes == 0 or rows_used > hw.pe_array.rows:
                        if is_debug(): debug(f"[GEMM] skip mt={mt} nt={nt} kt={kt} used_pes=0 or rows超出")
                        continue
                    if cols_used > hw.pe_array.cols or arrays_used > hw.pe_array.arrays:
                        if is_debug(): debug(f"[GEMM] skip mt={mt} nt={nt} kt={kt} col/array 超出")
                        continue
                    dims = [
                        TileDimension('M', M, mt, 0),
                        TileDimension('N', N, nt, 0),
                        TileDimension('K', Kfull, kt, 0)
                    ]
                    tiling = TilingStrategy(dims=dims)
                    pe_assignment = {
                        'M': (rows_used, 0, 0),
                        'N': (0, cols_used, arrays_used)
                    }
                    total_pes = hw.pe_array.total_pes()
                    pe_util = min(1.0, used_pes / total_pes)
                    spatial = SpatialMapping(
                        dataflow=None,
                        pe_utilization=pe_util,
                        pe_assignment=pe_assignment,
                        hierarchical=HierarchicalDataflow(pe_level=DataflowType.WS, array_level=[DataflowType.OS])
                    )
                    m_tiles = M / mt
                    n_tiles = N / nt
                    k_tiles = Kfull / kt
                    num_tiles = m_tiles * n_tiles * k_tiles
                    schedule = TemporalSchedule(steps=[TemporalScheduleStep(id=0, loop_indices={}, cycles=int(num_tiles))])
                    dlb = DLBManager(blocks={'main': DLBBlock(name='main', capacity_bytes=hw.memory.onchip_bytes)})
                    mapping_id = self.compose_mapping_id('GEMM', tiling, spatial, schedule)
                    mobj = MappingStrategy(workload=wl, tiling=tiling, spatial=spatial, schedule=schedule, dlb=dlb, id=mapping_id)
                    ok, reasons = ConstraintChecker.check(mobj, hw)
                    if ok:
                        mappings.append(mobj)
                        if is_debug(): debug(f"[GEMM] accept {mapping_id} mt={mt} nt={nt} kt={kt} util={pe_util:.3f} tiles={num_tiles}")
                    else:
                        if is_debug(): debug(f"[GEMM] reject {mapping_id} reasons={'; '.join(reasons)}")
        return mappings

    def generate_mha(self, wl: MHAWorkload, hw: HardwareConfig) -> List[MappingStrategy]:
        if is_debug():
            debug(f"[MHA] 開始生成 mappings B={wl.B} H={wl.H} S={wl.S} D={wl.D}")
        mappings: List[MappingStrategy] = []
        s_divs = [d for d in self.divisors(wl.S) if d <= hw.pe_array.rows]
        d_divs = [d for d in self.divisors(wl.D) if d <= hw.pe_array.cols]
        h_divs = [d for d in self.divisors(wl.H) if d <= hw.pe_array.arrays]
        if is_debug(): debug(f"[MHA] s_divs={s_divs} d_divs={d_divs} h_divs={h_divs}")
        for st in s_divs:
            for dt in d_divs:
                for ht in h_divs:
                    rows_used = st
                    cols_used = dt
                    arrays_used = ht
                    used_pes = rows_used * cols_used * arrays_used
                    if used_pes == 0:
                        if is_debug(): debug(f"[MHA] skip st={st} dt={dt} ht={ht} used_pes=0")
                        continue
                    dims = [
                        TileDimension('S', wl.S, st, 0),
                        TileDimension('D', wl.D, dt, 0),
                        TileDimension('H', wl.H, ht, 0)
                    ]
                    tiling = TilingStrategy(dims=dims)
                    pe_assignment = {
                        'S': (rows_used, 0, 0),
                        'D': (0, cols_used, 0),
                        'H': (0, 0, arrays_used)
                    }
                    total_pes = hw.pe_array.total_pes()
                    pe_util = min(1.0, used_pes / total_pes)
                    spatial = SpatialMapping(
                        dataflow=None,
                        pe_utilization=pe_util,
                        pe_assignment=pe_assignment,
                        hierarchical=HierarchicalDataflow(pe_level=DataflowType.WS, array_level=[DataflowType.IS, DataflowType.OS])
                    )
                    s_tiles = wl.S / st
                    h_tiles = wl.H / ht
                    phase0_tiles = s_tiles * s_tiles * h_tiles
                    d_tiles = wl.D / dt
                    phase1_tiles = s_tiles * d_tiles * h_tiles
                    schedule = TemporalSchedule(steps=[
                        TemporalScheduleStep(id=0, loop_indices={}, cycles=int(phase0_tiles)),
                        TemporalScheduleStep(id=1, loop_indices={}, cycles=int(phase1_tiles))
                    ])
                    dlb = DLBManager(blocks={'main': DLBBlock(name='main', capacity_bytes=hw.memory.onchip_bytes)})
                    mapping_id = self.compose_mapping_id('MHA', tiling, spatial, schedule)
                    mobj = MappingStrategy(workload=wl, tiling=tiling, spatial=spatial, schedule=schedule, dlb=dlb, id=mapping_id)
                    ok, reasons = ConstraintChecker.check(mobj, hw)
                    if ok:
                        mappings.append(mobj)
                        if is_debug(): debug(f"[MHA] accept {mapping_id} st={st} dt={dt} ht={ht} util={pe_util:.3f} phase0={phase0_tiles} phase1={phase1_tiles}")
                    else:
                        if is_debug(): debug(f"[MHA] reject {mapping_id} reasons={'; '.join(reasons)}")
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
