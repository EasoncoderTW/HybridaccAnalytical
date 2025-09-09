from typing import Dict
from ..core.types import MappingStrategy, HierarchicalDataflow, DataflowType, Conv2DWorkload, GEMMWorkload, MHAWorkload
from ..core.log import debug, is_debug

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
        if is_debug():
            debug(f"[Reuse][CONV2D] mapping={mapping.id} tile_out_pixels={tile_out_pixels} k_area={k_area} weight_reuse={weight_reuse} input_reuse={input_reuse} psum_reuse={psum_reuse}")
        return {"weight_reuse": float(weight_reuse),
                "input_reuse": float(input_reuse),
                "psum_reuse": float(psum_reuse)}

    @staticmethod
    def _gemm(mapping: MappingStrategy) -> Dict[str, float]:
        f = mapping.tiling.tile_size_dict()
        Mt = f.get('M',1); Nt = f.get('N',1); Kt = f.get('K',1)
        import math
        reuse_boost = max(1.0, math.sqrt(Mt*Nt))
        weight_reuse = Mt * 1.0
        input_reuse = Nt * 1.0
        psum_reuse = Kt * reuse_boost
        if is_debug():
            debug(f"[Reuse][GEMM] mapping={mapping.id} Mt={Mt} Nt={Nt} Kt={Kt} boost={reuse_boost:.2f} weight={weight_reuse} input={input_reuse} psum={psum_reuse}")
        return {"weight_reuse": float(weight_reuse),
                "input_reuse": float(input_reuse),
                "psum_reuse": float(psum_reuse)}

    @staticmethod
    def _mha(mapping: MappingStrategy) -> Dict[str, float]:
        f = mapping.tiling.tile_size_dict()
        St = f.get('S',1); Dt = f.get('D',1); Ht = f.get('H',1)
        attn_weight_reuse = St
        attn_input_reuse  = St
        ctx_weight_reuse = St
        ctx_input_reuse  = Dt
        weight_reuse = (attn_weight_reuse + ctx_weight_reuse)/2.0
        input_reuse = (attn_input_reuse + ctx_input_reuse)/2.0
        psum_reuse = (Dt + St)/2.0
        weight_reuse *= max(1, Ht)
        input_reuse  *= max(1, Ht)
        if is_debug():
            debug(f"[Reuse][MHA] mapping={mapping.id} St={St} Dt={Dt} Ht={Ht} weight_reuse={weight_reuse} input_reuse={input_reuse} psum_reuse={psum_reuse}")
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
        if is_debug():
            debug(f"[Reuse] mapping={mapping.id} 未定義 workload 類型，回傳 default reuse=1")
        return {"weight_reuse":1.0, "input_reuse":1.0, "psum_reuse":1.0}
