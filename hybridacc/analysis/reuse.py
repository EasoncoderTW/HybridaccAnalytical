from typing import Dict
from ..core.types import MappingStrategy, HierarchicalDataflow, DataflowType, Conv2DWorkload, GEMMWorkload, MHAWorkload

class ReuseAnalyzer:
    @staticmethod
    def _conv2d(mapping: MappingStrategy) -> Dict[str, float]:
        hd: HierarchicalDataflow = mapping.spatial.hierarchical
        factors = mapping.tiling.tile_size_dict()
        tile_out_pixels = factors.get("Ho",1) * factors.get("Wo",1)
        in_ch_tile = factors.get("C",1)
        k_area = factors.get("R",1) * factors.get("S",1)
        weight_reuse = max(1, tile_out_pixels * k_area) if hd else 1
        k_tile = factors.get("K",1)
        input_reuse = max(1, k_tile + tile_out_pixels - 1) if hd else 1
        psum_reuse = max(1, in_ch_tile * k_area) if hd else 1
        return {"weight_reuse": float(weight_reuse),
                "input_reuse": float(input_reuse),
                "psum_reuse": float(psum_reuse)}

    @staticmethod
    def _gemm(mapping: MappingStrategy) -> Dict[str, float]:
        f = mapping.tiling.tile_size_dict()
        Mt = f.get('M',1); Nt = f.get('N',1); Kt = f.get('K',1)
        # 進階 heuristic:
        #   Weight (KxN) reuse across M rows => Mt
        #   Input A (MxK) reuse across N columns => Nt
        #   當 reduction Kt 較小時 psum reuse 高 (在同一 C 塊內累積) => Kt
        #   額外加入 blocking synergy: reuse_boost = sqrt(Mt*Nt)
        import math
        reuse_boost = max(1.0, math.sqrt(Mt*Nt))
        return {"weight_reuse": float(Mt * 1.0),
                "input_reuse": float(Nt * 1.0),
                "psum_reuse": float(Kt * reuse_boost)}

    @staticmethod
    def _mha(mapping: MappingStrategy) -> Dict[str, float]:
        # 將 MHA 分為兩個主要階段：
        # 1. Attention Scores: Q (SxD) * K^T (DxS) -> SxS  (per head)
        # 2. Context: Softmax(SxS) * V(SxD) -> SxD
        # reuse 估計：
        #   - Q 被重用 S 次 (跨所有 key 位置)
        #   - K 被重用 S 次 (跨所有 query 位置)
        #   - 在第二階段，注意力列對 V 重用 D 次
        f = mapping.tiling.tile_size_dict()
        St = f.get('S',1); Dt = f.get('D',1); Ht = f.get('H',1)
        # 第一階段 weight_reuse: K tile reuse = St, input_reuse: Q tile reuse = St
        attn_weight_reuse = St
        attn_input_reuse  = St
        # 第二階段 weight_reuse2: V tile reused across S positions, input_reuse2: attention row reused across D
        ctx_weight_reuse = St
        ctx_input_reuse  = Dt
        # 合併：取加權平均（兩階段成本相近假設）
        weight_reuse = (attn_weight_reuse + ctx_weight_reuse)/2.0
        input_reuse = (attn_input_reuse + ctx_input_reuse)/2.0
        # psum reuse: 在 attention score 累積 over D，及 context 累積 over S
        psum_reuse = (Dt + St)/2.0
        # head parallel reuse: head tile contributes broadcast across Ht
        weight_reuse *= max(1, Ht)
        input_reuse  *= max(1, Ht)
        return {"weight_reuse": float(weight_reuse), "input_reuse": float(input_reuse), "psum_reuse": float(psum_reuse)}

    @staticmethod
    def reuse_for(mapping: MappingStrategy) -> Dict[str,float]:
        wl = mapping.workload
        if isinstance(wl, Conv2DWorkload):
            return ReuseAnalyzer._conv2d(mapping)
        if isinstance(wl, GEMMWorkload):
            return ReuseAnalyzer._gemm(mapping)
        if isinstance(wl, MHAWorkload):
            return ReuseAnalyzer._mha(mapping)
        return {"weight_reuse":1.0, "input_reuse":1.0, "psum_reuse":1.0}
