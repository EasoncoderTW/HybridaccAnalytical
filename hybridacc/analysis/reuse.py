from typing import Dict
from ..core.types import MappingStrategy, HierarchicalDataflow, DataflowType, Conv2DWorkload, GEMMWorkload, MHAWorkload
from ..core.log import debug, is_debug

class ReuseAnalyzer:
    # 僅保留分層 reuse 介面
    @staticmethod
    def reuse_hierarchical(mapping: MappingStrategy) -> Dict[str, Dict[str, float]]:
        hd: HierarchicalDataflow = mapping.spatial.hierarchical
        f = mapping.tiling.tile_size_dict()
        wl = mapping.workload
        pe_df = hd.pe_level if hd else None
        # 基礎量
        wo_span = f.get("Wo", 1)  # 單一 PE 內僅沿 width 展開
        ho_tile = f.get("Ho", 1)
        in_ch_tile = f.get("C", 1)
        kernel_tile = f.get("K", 1)
        # 以 workload 維度為主，若 tiling 未提供 R/S，回退至 wl.R / wl.S
        r_kernel = getattr(wl, 'R', f.get("R", 1))
        s_kernel = getattr(wl, 'S', f.get("S", 1))
        k_area = r_kernel * s_kernel
        stride = getattr(wl, 'stride', 1)
        # 從 spatial 取得 array 層拓樸資訊（啟發式）
        pa = mapping.spatial.pe_assignment or {}
        rows_used = (pa.get('Ho', (0,0,0)) or (0,0,0))[0]
        cols_used = (pa.get('Cols', (0,0,0)) or (0,0,0))[1]
        md = getattr(mapping, 'metadata', None) or {}
        arrays_used = md.get('arrays_used') or sum(v[2] for v in pa.values()) or 1
        arrays_parallel = md.get('arrays_parallel')  # 'Ho' / 'K' / None

        # if is_debug():
        #     debug(f"[Reuse][Hier] wo_span={wo_span}, ho_tile={ho_tile}, in_ch_tile={in_ch_tile}, k_area={k_area}, rows_used={rows_used}, cols_used={cols_used}, arrays_used={arrays_used}, arrays_parallel={arrays_parallel}, pe_df={pe_df}")

        # PE 層 reuse（依 pe dataflow）: 僅以 width 範圍計算像素相關 reuse
        pe_weight = pe_input = pe_psum = 1.0
        if isinstance(wl, Conv2DWorkload):
            # R 在 PE 間並行，單一 PE 內的 kernel 面積應視為 1D 的 S
            k_factor = float(s_kernel)
            if pe_df != DataflowType.WS:
                raise NotImplementedError("PE-level reuse is currently only supported for Conv2D WS dataflow.")
            pe_weight = max(1.0, float(wo_span))
            pe_input  = max(1.0, float(in_ch_tile * kernel_tile))
            pe_psum   = max(1.0, float(in_ch_tile * k_factor * kernel_tile))
        elif isinstance(wl, GEMMWorkload):
            Mt = f.get('M',1); Nt = f.get('N',1); Kt = f.get('K',1)
            pe_weight = max(1.0, float(Mt))
            pe_input  = max(1.0, float(Nt))
            pe_psum   = max(1.0, float(Kt))
        elif isinstance(wl, MHAWorkload):
            St = f.get('S',1); Dt = f.get('D',1)
            pe_weight = max(1.0, float(St))
            pe_input  = max(1.0, float(max(St, Dt)))
            pe_psum   = max(1.0, float(max(St, Dt)))

        # Array 層 reuse（列/行共享，僅限單一 array 內；跨 array 不共享，需各自 DLB 複本）
        array_weight = array_input = array_psum = 1.0
        if isinstance(wl, Conv2DWorkload):
            # R 在 PE 間並行，單一 PE 內的 kernel 面積應視為 1D 的 S
            num_ci_t = md.get('num_ci_t', 1) or 1  # 來自 metadata 的 Ci tile 數
            pe_sets_per_row = rows_used // max(1, r_kernel * num_ci_t)  # 單一 array 內同時並行的輸出高度組數
            # 僅計算單一 array 內部的共享，不再乘上 arrays_used（跨 array 不共享）
            array_weight = max(1.0, float(pe_sets_per_row * cols_used))
            # 輸入在單一 array 內共享：
            # 沿 Ho 方向的高度重疊（視窗 union）縱向共享
            #    H_count = 單一 array 內同時並行的輸出高度數（以 rows_used 近似）
            h_count = max(0, int(pe_sets_per_row * cols_used))
            if h_count <= 1:
                height_overlap_reuse = 1.0
            else:
                R = int(max(1, int(r_kernel)))
                # 若 arrays 沿 Ho 並行，單一 array 內的輸出高度索引等差間距為 A（不跨 array 共享）
                # 聯集長度 U = h_count * stride + (R-1)
                union_len =  h_count * stride + (R-1)
                total_uses = h_count * R
                height_overlap_reuse = max(1.0, float(total_uses) / float(max(1, union_len)))
                debug(f"[Reuse][Conv2D] h_count={h_count} R={R} stride={stride} union_len={union_len} total_uses={total_uses} height_overlap_reuse={height_overlap_reuse:.2f}")
            array_input = height_overlap_reuse
            # psum 在 array 內對 R 維度即時歸約；跨 array 不共享
            array_psum = max(1.0, float(r_kernel * num_ci_t))
        elif isinstance(wl, GEMMWorkload):
            rows = sum(v[0] for v in pa.values()) or 1
            cols = sum(v[1] for v in pa.values()) or 1
            # 單一 array 內部共享；跨 array 不共享
            array_weight = max(1.0, float(rows))
            array_input  = max(1.0, float(cols))
            array_psum   = 1.0
        elif isinstance(wl, MHAWorkload):
            cols = sum(v[1] for v in pa.values()) or 1
            # 單一 array 內部共享；跨 array 不共享
            array_weight = 1.0
            array_input  = max(1.0, float(cols))
            array_psum   = 1.0

        eff_weight = pe_weight * array_weight
        eff_input  = pe_input  * array_input
        eff_psum   = pe_psum   * array_psum

        if is_debug():
            debug(f"[Reuse][Hier] mapping={mapping.id} pe=(W={pe_weight:.2f},I={pe_input:.2f},P={pe_psum:.2f}) array=(W={array_weight:.2f},I={array_input:.2f},P={array_psum:.2f}) eff=(W={eff_weight:.2f},I={eff_input:.2f},P={eff_psum:.2f})")
        return {
            'pe':    {'weight_reuse': float(pe_weight),    'input_reuse': float(pe_input),   'psum_reuse': float(pe_psum)},
            'array': {'weight_reuse': float(array_weight), 'input_reuse': float(array_input),'psum_reuse': float(array_psum)},
            'effective': {'weight_reuse': float(eff_weight), 'input_reuse': float(eff_input), 'psum_reuse': float(eff_psum)}
        }
