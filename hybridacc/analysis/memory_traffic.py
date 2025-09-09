from typing import Dict
from ..core.types import MappingStrategy, Conv2DWorkload, GEMMWorkload, MHAWorkload
from .reuse import ReuseAnalyzer
from ..core.log import debug, is_debug

class MemoryTrafficEstimator:
    @staticmethod
    def estimate(mapping: MappingStrategy, double_buffer: bool = True, overlap_load_store: float = 0.8) -> Dict[str, float]:
        """估算記憶體 traffic。
        double_buffer: 啟用後代表可重疊大部分 load/store 與 compute，但此函式僅標記，不直接改寫 bytes 數值。
        overlap_load_store: 0~1 代表 load/store 可能被隱藏的比例（保留未來能量/latency 模型使用）。
        回傳: per-tile 與 total (全部 tiles) 兩組統計。
        """
        wl = mapping.workload
        factors = mapping.tiling.tile_size_dict()
        dtype = getattr(wl, 'dtype_bytes', 2)
        if is_debug():
            debug(f"[MemTraffic] start mapping={mapping.id} factors={factors} dtype={dtype} double_buffer={double_buffer} overlap={overlap_load_store}")
        if isinstance(wl, Conv2DWorkload):
            Kt = factors.get("K", wl.K)
            Ct = factors.get("C", wl.C)
            Hot = factors.get("Ho", 1)
            Wot = factors.get("Wo", 1)
            Rt = factors.get("R", wl.R)
            St = factors.get("S", wl.S)
            Hin_tile = Hot + Rt - 1  # stride 假設 1
            Win_tile = Wot + St - 1
            weight_tile_bytes = Kt * Ct * Rt * St * dtype
            input_tile_bytes = Ct * Hin_tile * Win_tile * dtype
            output_tile_bytes = Kt * Hot * Wot * dtype
            psum_tile_bytes = output_tile_bytes
            if is_debug():
                debug(f"[MemTraffic][CONV2D] Kt={Kt} Ct={Ct} Hot={Hot} Wot={Wot} Hin_tile={Hin_tile} Win_tile={Win_tile}")
        elif isinstance(wl, GEMMWorkload):
            Mt = factors.get("M", wl.M)
            Nt = factors.get("N", wl.N)
            Kt = factors.get("K", wl.K)
            input_tile_bytes = Mt * Kt * dtype   # A
            weight_tile_bytes = Kt * Nt * dtype  # B
            output_tile_bytes = Mt * Nt * dtype  # C
            psum_tile_bytes = output_tile_bytes
            if is_debug():
                debug(f"[MemTraffic][GEMM] Mt={Mt} Nt={Nt} Kt={Kt}")
        elif isinstance(wl, MHAWorkload):
            St = factors.get('S', wl.S)
            Dt = factors.get('D', wl.D)
            Ht = factors.get('H', wl.H)
            qkv_tile = wl.B * Ht * St * Dt * dtype
            weight_tile_bytes = qkv_tile
            input_tile_bytes = qkv_tile
            output_tile_bytes = qkv_tile
            psum_tile_bytes = output_tile_bytes
            if is_debug():
                debug(f"[MemTraffic][MHA] St={St} Dt={Dt} Ht={Ht} B={wl.B}")
        else:
            raise NotImplementedError("Workload not supported for memory traffic estimation")
        reuse = ReuseAnalyzer.reuse_for(mapping)
        if is_debug():
            debug(f"[MemTraffic] reuse={reuse}")
        bytes_offchip = weight_tile_bytes + input_tile_bytes + output_tile_bytes
        bytes_noc = (weight_tile_bytes / reuse['weight_reuse'] +
                     input_tile_bytes / reuse['input_reuse'] +
                     output_tile_bytes / reuse['psum_reuse'])
        sram_read = weight_tile_bytes + input_tile_bytes + psum_tile_bytes
        sram_write = output_tile_bytes + psum_tile_bytes
        k_map = mapping.spatial.pe_assignment.get("K") or mapping.spatial.pe_assignment.get("N") or mapping.spatial.pe_assignment.get("D")
        weight_broadcast_factor = k_map[1] if k_map else 1
        # 多 tile 總量
        try:
            total_tiles = mapping.tiling.total_tiles()
        except Exception:
            total_tiles = 1
        total_offchip = bytes_offchip * total_tiles
        total_noc = bytes_noc * total_tiles
        total_sram_read = sram_read * total_tiles
        total_sram_write = sram_write * total_tiles
        if is_debug():
            debug(f"[MemTraffic] per_tile offchip={bytes_offchip} noc={bytes_noc:.2f} sram_r={sram_read} sram_w={sram_write} total_tiles={total_tiles}")
        return {
            'bytes_offchip': float(bytes_offchip),
            'bytes_noc': float(bytes_noc),
            'bytes_sram_read': float(sram_read),
            'bytes_sram_write': float(sram_write),
            'weight_broadcast_factor': float(weight_broadcast_factor),
            'weight_tile_bytes': float(weight_tile_bytes),
            'input_tile_bytes': float(input_tile_bytes),
            'output_tile_bytes': float(output_tile_bytes),
            'psum_tile_bytes': float(psum_tile_bytes),
            'total_offchip_bytes': float(total_offchip),
            'total_noc_bytes': float(total_noc),
            'total_sram_read_bytes': float(total_sram_read),
            'total_sram_write_bytes': float(total_sram_write),
            'double_buffer': bool(double_buffer),
            'overlap_load_store_ratio': float(overlap_load_store)
        }
