from typing import List, Dict
import math, hashlib
from datetime import datetime
from ..core.types import (MappingStrategy, TilingStrategy, TileDimension, SpatialMapping,
                          TileDimension, TilingStrategy, HierarchicalDataflow, TemporalSchedule,
                          TemporalScheduleStep, DLBManager, DLBBlock, Workload, DataflowType,
                          Conv2DWorkload, GEMMWorkload, MHAWorkload, HardwareConfig)
from ..validation.constraints import ConstraintChecker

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
        N,K,Ho_full,Wo_full = wl.out_shape()
        rule = self.CONV2D_PE_TILING_RULES.get(wl.R)
        if not rule:
            return []
        C_tile, K_tile = rule
        if C_tile > wl.C or K_tile > wl.K:
            return []
        conv1d_mode = (wl.H == 1)
        if conv1d_mode:
            ho_divs = [1]
            wo_divs = [Wo_full]
        else:
            ho_divs = self.divisors(Ho_full)
            wo_divs = self.divisors(Wo_full)
        mappings: List[MappingStrategy] = []
        for ho_t in ho_divs:
            for wo_t in wo_divs:
                if not conv1d_mode and ho_t * wo_t > hw.pe_array.rows: continue
                if K_tile > hw.pe_array.cols: continue
                arrays_used = min(N, hw.pe_array.arrays)
                dims = [
                    TileDimension('C', wl.C, C_tile, 0),
                    TileDimension('K', wl.K, K_tile, 0)
                ]
                if not conv1d_mode:
                    dims.append(TileDimension('Ho', Ho_full, ho_t, 0))
                    dims.append(TileDimension('Wo', Wo_full, wo_t, 0))
                tiling = TilingStrategy(dims=dims)
                rows_used = 1 if conv1d_mode else ho_t * wo_t
                cols_used = K_tile
                pe_assignment = {
                    'spatial': (rows_used, 0, arrays_used),
                    'K': (0, cols_used, 0)
                }
                used_pes = rows_used * cols_used * arrays_used
                total_pes = hw.pe_array.total_pes()
                pe_util = min(1.0, used_pes / total_pes)
                spatial = SpatialMapping(
                    dataflow=None,
                    pe_utilization=pe_util,
                    pe_assignment=pe_assignment,
                    hierarchical=HierarchicalDataflow(pe_level=DataflowType.WS, array_level=[DataflowType.IS, DataflowType.OS])
                )
                num_tiles = (N/arrays_used) if conv1d_mode else (Ho_full/ho_t)*(Wo_full/wo_t)*(N/arrays_used)
                schedule = TemporalSchedule(steps=[TemporalScheduleStep(id=0, loop_indices={}, cycles=int(num_tiles))])
                dlb = DLBManager(blocks={'main': DLBBlock(name='main', capacity_bytes=hw.memory.onchip_bytes)})
                mapping_id = self.compose_mapping_id('CONV2D', tiling, spatial, schedule)
                m = MappingStrategy(workload=wl, tiling=tiling, spatial=spatial, schedule=schedule, dlb=dlb, id=mapping_id)
                ok, _ = ConstraintChecker.check(m, hw)
                if ok:
                    mappings.append(m)
        return mappings

    def generate_gemm(self, wl: GEMMWorkload, hw: HardwareConfig) -> List[MappingStrategy]:
        M, N, Kfull = wl.M, wl.N, wl.K
        mappings: List[MappingStrategy] = []
        m_divs = [d for d in self.divisors(M) if d <= hw.pe_array.rows]
        n_divs = [d for d in self.divisors(N) if d <= hw.pe_array.cols * hw.pe_array.arrays]
        k_divs = [d for d in self.divisors(Kfull) if d <= Kfull]
        for mt in m_divs:
            for nt in n_divs:
                for kt in k_divs:
                    cols_used = min(nt, hw.pe_array.cols)
                    arrays_used = min(max(1, (nt + cols_used - 1)//cols_used), hw.pe_array.arrays)
                    rows_used = mt
                    used_pes = rows_used * cols_used * arrays_used
                    if used_pes == 0 or rows_used > hw.pe_array.rows: continue
                    if cols_used > hw.pe_array.cols or arrays_used > hw.pe_array.arrays: continue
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
                    ok, _ = ConstraintChecker.check(mobj, hw)
                    if ok:
                        mappings.append(mobj)
        return mappings

    def generate_mha(self, wl: MHAWorkload, hw: HardwareConfig) -> List[MappingStrategy]:
        # Simplified strategy: tile S across rows, D across cols, heads across arrays
        mappings: List[MappingStrategy] = []
        s_divs = [d for d in self.divisors(wl.S) if d <= hw.pe_array.rows]
        d_divs = [d for d in self.divisors(wl.D) if d <= hw.pe_array.cols]
        h_divs = [d for d in self.divisors(wl.H) if d <= hw.pe_array.arrays]
        for st in s_divs:
            for dt in d_divs:
                for ht in h_divs:
                    rows_used = st
                    cols_used = dt
                    arrays_used = ht
                    used_pes = rows_used * cols_used * arrays_used
                    if used_pes == 0: continue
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
                    # Two-phase schedule:
                    # Phase 0: QK^T => SxS per head tiles ( (S/st)^2 * (H/ht) )
                    s_tiles = wl.S / st
                    h_tiles = wl.H / ht
                    phase0_tiles = s_tiles * s_tiles * h_tiles
                    # Phase 1: (Softmax) * V => SxD ( (S/st)*(D/dt)*(H/ht) )
                    d_tiles = wl.D / dt
                    phase1_tiles = s_tiles * d_tiles * h_tiles
                    schedule = TemporalSchedule(steps=[
                        TemporalScheduleStep(id=0, loop_indices={}, cycles=int(phase0_tiles)),
                        TemporalScheduleStep(id=1, loop_indices={}, cycles=int(phase1_tiles))
                    ])
                    dlb = DLBManager(blocks={'main': DLBBlock(name='main', capacity_bytes=hw.memory.onchip_bytes)})
                    mapping_id = self.compose_mapping_id('MHA', tiling, spatial, schedule)
                    mobj = MappingStrategy(workload=wl, tiling=tiling, spatial=spatial, schedule=schedule, dlb=dlb, id=mapping_id)
                    ok, _ = ConstraintChecker.check(mobj, hw)
                    if ok:
                        mappings.append(mobj)
        return mappings

    def generate(self, workload, hw: HardwareConfig) -> List[MappingStrategy]:
        if isinstance(workload, Conv2DWorkload):
            return self.generate_conv2d(workload, hw)
        if isinstance(workload, GEMMWorkload):
            return self.generate_gemm(workload, hw)
        if isinstance(workload, MHAWorkload):
            return self.generate_mha(workload, hw)
        return []
