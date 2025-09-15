from typing import Dict, Optional
from ..core.types import MappingStrategy, Conv2DWorkload, GEMMWorkload, MHAWorkload
from .reuse import ReuseAnalyzer
from ..core.log import debug, is_debug

class MemoryTrafficEstimator:
    @staticmethod
    def estimate(mapping: MappingStrategy, double_buffer: bool = True, overlap_load_store: float = 0.8,
                 override_tile: Optional[Dict[str, int]] = None) -> Dict[str, float]:
        """估算記憶體 traffic。
        double_buffer: 啟用後代表可重疊大部分 load/store 與 compute，但此函式僅標記，不直接改寫 bytes 數值。
        overlap_load_store: 0~1 代表 load/store 可能被隱藏的比例（保留未來能量/latency 模型使用）。
        override_tile: 可選，覆寫某些 tile 維度（例如 {"Ho": ho_last}），便於邊界 tile 的 bytes 精準估算。
        回傳: per-tile 與 total (全部 tiles) 兩組統計。
        """
        wl = mapping.workload
        factors = mapping.tiling.tile_size_dict()
        if override_tile:
            # 覆寫指定的 tile 因子（例如 Ho_last）
            factors = {**factors, **{k: int(v) for k, v in override_tile.items()}}
        dtype = getattr(wl, 'dtype_bytes', 2)
        # 解析 arrays 並行方向與數量（不可跨 arrays 共享）
        arrays_parallel = None
        arrays_used = 1
        for k, v in mapping.spatial.pe_assignment.items():
            if isinstance(k, str) and k.startswith('A:'):
                arrays_parallel = k.split(':', 1)[1]
                arrays_used = max(1, v[2])
                break
        md = getattr(mapping, 'metadata', None) or {}
        if not arrays_parallel:
            arrays_parallel = md.get('arrays_parallel')
        if arrays_used == 1:
            arrays_used = md.get('arrays_used', 1) or 1

        if is_debug():
            debug(f"[MemTraffic] start mapping={mapping.id} factors={factors} dtype={dtype} double_buffer={double_buffer} overlap={overlap_load_store} arrays_parallel={arrays_parallel} arrays_used={arrays_used}")

        # 初始化 per-array 與聚合量
        per_array_weight = per_array_input = per_array_output = per_array_psum = 0

        if isinstance(wl, Conv2DWorkload):
            Kt = factors.get("K", wl.K)
            Ct = factors.get("C", wl.C)
            Hot = factors.get("Ho", 1)
            Wot = factors.get("Wo", 1)
            Rt = factors.get("R", wl.R)
            St = factors.get("S", wl.S)
            s = getattr(wl, 'stride', 1)
            # 基礎（單一 array、無複製）的 tile 尺寸
            Hin_tile = (Hot - 1) * s + Rt
            Win_tile = (Wot - 1) * s + St
            base_w_bytes = Kt * Ct * Rt * St * dtype
            base_i_bytes = Ct * Hin_tile * Win_tile * dtype
            base_o_bytes = Kt * Hot * Wot * dtype
            # per-array on-chip 需求（DLB 每 array 獨立）
            per_array_weight = base_w_bytes
            per_array_input  = base_i_bytes
            per_array_output = base_o_bytes
            per_array_psum   = per_array_output
            # Off-chip（DRAM）聯集：沿 Ho 並行時，輸入為 halo 聯集；權重讀一次可多播
            off_w_bytes = base_w_bytes
            off_i_bytes = base_i_bytes
            if arrays_parallel == 'Ho' and arrays_used > 1:
                off_i_bytes = Ct * ((Hot - 1) * s + Rt + (arrays_used - 1) * max(0, Rt - s)) * Win_tile * dtype
            # 若沿 K 並行：輸入讀一次可多播；權重讀取依 tile 切分總量不變
            elif arrays_parallel == 'K' and arrays_used > 1:
                off_i_bytes = base_i_bytes
                off_w_bytes = base_w_bytes
            # 聚合（跨 arrays）供能量/總量使用
            weight_tile_bytes = per_array_weight * arrays_used
            input_tile_bytes  = per_array_input  * arrays_used
            output_tile_bytes = per_array_output * arrays_used
            psum_tile_bytes   = per_array_psum   * arrays_used
            if is_debug():
                debug(f"[MemTraffic][CONV2D] per_array W/I/O={per_array_weight}/{per_array_input}/{per_array_output} off(W/I)={off_w_bytes}/{off_i_bytes} arrays={arrays_used} A//{arrays_parallel}")
        elif isinstance(wl, GEMMWorkload):
            Mt = factors.get("M", wl.M)
            Nt = factors.get("N", wl.N)
            Kt = factors.get("K", wl.K)
            base_i_bytes = Mt * Kt * dtype   # A
            base_w_bytes = Kt * Nt * dtype  # B
            base_o_bytes = Mt * Nt * dtype  # C
            # 依 N 沿 arrays 並行時，每 array 承擔 Nt/arrays_used 之子塊
            if arrays_parallel == 'N' and arrays_used > 1:
                per_array_weight = (Kt * (Nt // arrays_used) * dtype) if Nt % arrays_used == 0 else (base_w_bytes / arrays_used)
                per_array_output = (Mt * (Nt // arrays_used) * dtype) if Nt % arrays_used == 0 else (base_o_bytes / arrays_used)
            else:
                per_array_weight = base_w_bytes
                per_array_output = base_o_bytes
            per_array_input  = base_i_bytes
            per_array_psum   = per_array_output
            off_w_bytes = base_w_bytes
            off_i_bytes = base_i_bytes
            weight_tile_bytes = per_array_weight * arrays_used
            input_tile_bytes  = per_array_input  * arrays_used
            output_tile_bytes = per_array_output * arrays_used
            psum_tile_bytes   = per_array_psum   * arrays_used
            if is_debug():
                debug(f"[MemTraffic][GEMM] per_array W/I/O={per_array_weight}/{per_array_input}/{per_array_output} arrays={arrays_used} A//{arrays_parallel}")
        elif isinstance(wl, MHAWorkload):
            St = factors.get('S', wl.S)
            Dt = factors.get('D', wl.D)
            Ht = factors.get('H', wl.H)
            qkv_tile = wl.B * Ht * St * Dt * dtype
            # Heads 沿 arrays 並行時，每 array 承擔 Ht/arrays_used 之子塊
            if arrays_parallel == 'H' and arrays_used > 1:
                per_array_weight = per_array_input = per_array_output = (wl.B * max(1, Ht // arrays_used) * St * Dt * dtype) if Ht % arrays_used == 0 else (qkv_tile / arrays_used)
            else:
                per_array_weight = per_array_input = per_array_output = qkv_tile
            per_array_psum = per_array_output
            off_w_bytes = per_array_weight  # 以每 tile 的 per-array 為基本單位，DRAM 聯集近似等於 per_array 或更小；此處保守用 per_array
            off_i_bytes = per_array_input
            weight_tile_bytes = per_array_weight * arrays_used
            input_tile_bytes  = per_array_input  * arrays_used
            output_tile_bytes = per_array_output * arrays_used
            psum_tile_bytes   = per_array_psum   * arrays_used
            if is_debug():
                debug(f"[MemTraffic][MHA] per_array W/I/O={per_array_weight}/{per_array_input}/{per_array_output} arrays={arrays_used} A//{arrays_parallel}")
        else:
            raise NotImplementedError("Workload not supported for memory traffic estimation")
        # 使用分層 reuse：NoC 僅受 array 層共享影響（但不包含跨 arrays 的共享）
        hier_reuse = ReuseAnalyzer.reuse_hierarchical(mapping)
        reuse_array = hier_reuse['array']
        reuse_pe = hier_reuse['pe']
        reuse_eff = hier_reuse['effective']
        # Offchip（DRAM）bytes：跨 arrays 的聯集
        bytes_offchip = off_w_bytes + off_i_bytes + output_tile_bytes  # 輸出為各 array 各自寫回，需聚合
        # NoC：以 per-array on-chip 需求量計算，再乘 arrays_used 得到總量
        per_array_bytes_noc = (per_array_weight / max(1.0, reuse_array['weight_reuse']) +
                               per_array_input  / max(1.0, reuse_array['input_reuse']) +
                               per_array_output / max(1.0, reuse_array['psum_reuse']))
        bytes_noc = per_array_bytes_noc * arrays_used
        # SRAM：同上，先算 per-array 再聚合
        per_array_sram_read = per_array_weight + per_array_input + per_array_psum
        per_array_sram_write = per_array_output + per_array_psum
        sram_read = per_array_sram_read * arrays_used
        sram_write = per_array_sram_write * arrays_used
        # 總量（乘總 tiles）
        try:
            total_tiles = mapping.tiling.total_tiles()
        except Exception:
            total_tiles = 1
        total_offchip = bytes_offchip * total_tiles
        total_noc = bytes_noc * total_tiles
        total_sram_read = sram_read * total_tiles
        total_sram_write = sram_write * total_tiles
        if is_debug():
            debug(f"[MemTraffic] per_tile offchip={bytes_offchip} noc_total={bytes_noc:.2f} sram_r_total={sram_read} sram_w_total={sram_write} per_array_noc={per_array_bytes_noc:.2f}")
        # 與舊欄位相容：權重廣播因子（預設為 1.0，廣播影響已體現在 offchip 聯集 bytes）
        weight_broadcast_factor = 1.0
        return {
            # 跨 arrays 的 per-tile 總量（供能量/總流量統計）
            'bytes_offchip': float(bytes_offchip),
            'bytes_noc': float(bytes_noc),
            'bytes_sram_read': float(sram_read),
            'bytes_sram_write': float(sram_write),
            # per-array on-chip 需求（供時間模型的 NoC/port 階段）
            'per_array_weight_tile_bytes': float(per_array_weight),
            'per_array_input_tile_bytes': float(per_array_input),
            'per_array_output_tile_bytes': float(per_array_output),
            'per_array_bytes_noc': float(per_array_bytes_noc),
            'per_array_sram_read_bytes': float(per_array_sram_read),
            'per_array_sram_write_bytes': float(per_array_sram_write),
            # Off-chip（DRAM）分路徑 per-tile 聯集/總寫回
            'offchip_weight_tile_bytes': float(off_w_bytes),
            'offchip_input_tile_bytes': float(off_i_bytes),
            'offchip_output_tile_bytes': float(output_tile_bytes),
            # 舊 on-chip 需求（相容保留，現為跨 arrays 的聚合量）
            'weight_tile_bytes': float(weight_tile_bytes),
            'input_tile_bytes': float(input_tile_bytes),
            'output_tile_bytes': float(output_tile_bytes),
            'psum_tile_bytes': float(psum_tile_bytes),
            'weight_broadcast_factor': float(weight_broadcast_factor),
            'total_offchip_bytes': float(total_offchip),
            'total_noc_bytes': float(total_noc),
            'total_sram_read_bytes': float(total_sram_read),
            'total_sram_write_bytes': float(total_sram_write),
            'double_buffer': bool(double_buffer),
            'overlap_load_store_ratio': float(overlap_load_store),
            # 便於除錯：輸出分層 reuse
            'reuse_pe': {k: float(v) for k,v in reuse_pe.items()},
            'reuse_array': {k: float(v) for k,v in reuse_array.items()},
            'reuse_effective': {k: float(v) for k,v in reuse_eff.items()},
            'arrays_parallel': arrays_parallel or None,
            'arrays_used': int(arrays_used)
        }
