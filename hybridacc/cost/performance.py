from ..core.types import MappingStrategy, HardwareConfig, EstimationResult, Conv2DWorkload, GEMMWorkload, MHAWorkload
from ..analysis.compute_cycles import ComputeCycleEstimator
from ..analysis.memory_traffic import MemoryTrafficEstimator
from ..cost.constants import (E_mac_pJ, E_sram_pJ_per_byte, E_offchip_pJ_per_byte,
                            E_noc_pJ_per_byte, AREA_PER_PE_mm2, AREA_PER_SRAM_BYTE_mm2)
import math
from ..core.log import debug, is_debug

class PerformanceModel:
    """性能/能耗/面積的簡易估算模型。

    透過三個面向進行估算：
    - 時間：以每 tile 的 compute 與 load/store 週期，以及是否使用 double buffer 來估計總延遲。
    - 能量：根據 MAC、SRAM、Off-chip、NoC 的傳輸/運算成本進行累加。
    - 面積：以 PE 數量與 on-chip SRAM 容量的線性模型估計。
    """

    def estimate(self, hw: HardwareConfig, mapping: MappingStrategy,
                 double_buffer: bool = True, overlap_load_store: float = 0.8) -> EstimationResult:
        """估算單一 mapping 在給定硬體組態下的效能與能耗。

        Args:
            hw: 硬體規格（PE 陣列、記憶體頻寬/容量等）。
            mapping: 對應的資料分塊/排程/空間映射策略。
            double_buffer: 是否使用雙緩衝以隱藏 load/store 與 compute 的重疊。
            overlap_load_store: 預設的 load/store 與 compute 可重疊比例（若 traffic 未提供）。
        Returns:
            EstimationResult: 包含 latency（cycle）、throughput（ops/cycle）、energy（pJ）、area（mm^2）與詳細分解。
        """
        # 計算端估算（例如有效 PE 數、MAC 使用率等）
        compute = ComputeCycleEstimator.estimate(mapping, hw)
        # 記憶體傳輸估算（以 tile 為單位的輸入/權重/輸出位元組數與重疊比例）
        traffic = MemoryTrafficEstimator.estimate(mapping, double_buffer=double_buffer, overlap_load_store=overlap_load_store)

        # 總運算量（通常為 MAC 次數）
        ops = mapping.workload.ops()

        # 取得 tile 數量：優先使用 tiling 提供的 total_tiles，否則以 schedule 近似
        if hasattr(mapping.tiling, 'total_tiles'):
            num_tiles = max(1, mapping.tiling.total_tiles())
        else:
            num_tiles = max(1, sum(s.cycles for s in mapping.schedule.steps))
        # 若為 MHA，依 schedule.steps 的兩個 phase 拆分 tiles（generator 中已用 cycles 表示 tile 數）
        mha_phases = []
        if isinstance(mapping.workload, MHAWorkload) and mapping.schedule and mapping.schedule.steps:
            try:
                if len(mapping.schedule.steps) >= 2:
                    mha_phases = [int(mapping.schedule.steps[0].cycles), int(mapping.schedule.steps[1].cycles)]
            except Exception:
                mha_phases = []

        # 以 ComputeCycleEstimator 的總 cycles 均分近似每 tile 計算週期，避免雙重模型不一致
        total_compute_cycles = max(1, int(compute.get('cycles_compute', 0) or 1))
        tile_compute_cycles = max(1, math.ceil(total_compute_cycles / max(1, num_tiles)))

        # 端到端帶寬與延遲（byte/cycle, cycles）
        # - DRAM（off-chip）頻寬：若未提供 offchip_bandwidth_bytes_per_cycle 則退回 legacy 欄位
        dram_bw = getattr(hw.memory, 'offchip_bandwidth_bytes_per_cycle', None) or (hw.memory.bandwidth_bytes_per_cycle or 1)
        dram_lat = getattr(hw.memory, 'offchip_latency_cycles', 0) or 0
        # - NoC
        noc_bw = getattr(hw.noc, 'bandwidth_bytes_per_cycle', 1) or 1
        noc_lat = getattr(hw.noc, 'latency_cycles', 0) or 0
        # - Ports（代表 DLB <-> PE 的注入/匯出能力）；若為 0 則避免除以 0
        port_w = getattr(hw.ports, 'weight', 1) or 1
        port_i = getattr(hw.ports, 'in_act', 1) or 1
        port_o = getattr(hw.ports, 'out_act', 1) or 1
        # - 可選 on-chip SRAM（DLB）延遲（若提供），未提供則視為 0 用於保守加總
        sram_lat = getattr(hw.memory, 'onchip_latency_cycles', 0) or 0

        # NoC 非多播時的序列化修正（依 arrays 並行方向）
        arrays_used = int(traffic.get('arrays_used', 1) or 1)
        arrays_parallel = traffic.get('arrays_parallel', None)
        support_mc = bool(getattr(hw.noc, 'support_multicast', True))
        serial_w = 1
        serial_i = 1
        # pe-array 內部為 multicast（以 reuse 已反映）；以下序列化僅針對跨 arrays 的重複傳送（當 NoC 不支援 multicast 時）
        if not support_mc and arrays_used > 1:
            wl = mapping.workload
            if isinstance(wl, Conv2DWorkload):
                if arrays_parallel == 'Ho':
                    serial_w = arrays_used
                    serial_i = arrays_used
                elif arrays_parallel == 'K':
                    serial_i = arrays_used
            elif isinstance(wl, GEMMWorkload):
                if arrays_parallel == 'N':
                    serial_i = arrays_used
            elif isinstance(wl, MHAWorkload):
                if arrays_parallel == 'H':
                    serial_w = arrays_used
                    serial_i = arrays_used

        # 以序列化因子縮減 NoC 有效帶寬（避免影響 DRAM/port 的限制）
        noc_w_eff = max(1.0, noc_bw / max(1, serial_w))
        noc_i_eff = max(1.0, noc_bw / max(1, serial_i))
        noc_o_eff = float(noc_bw)

        # 有效傳輸帶寬：受 DRAM、NoC 與對應 port 三者之最小值限制
        eff_bw_w = min(float(dram_bw), float(noc_w_eff), float(port_w))
        eff_bw_i = min(float(dram_bw), float(noc_i_eff), float(port_i))
        eff_bw_o = min(float(dram_bw), float(noc_o_eff), float(port_o))

        # 單 tile 的傳輸週期（分段）：DRAM 與 on-chip 各自計時，取最大
        per_w = float(traffic.get('per_array_weight_tile_bytes', traffic['weight_tile_bytes']))
        per_i = float(traffic.get('per_array_input_tile_bytes', traffic['input_tile_bytes']))
        per_o = float(traffic.get('per_array_output_tile_bytes', traffic['output_tile_bytes']))
        off_w = float(traffic.get('offchip_weight_tile_bytes', traffic['weight_tile_bytes']))
        off_i = float(traffic.get('offchip_input_tile_bytes', traffic['input_tile_bytes']))
        off_o = float(traffic.get('offchip_output_tile_bytes', traffic['output_tile_bytes']))
        # on-chip 有效帶寬（每 array）：min(NoC_eff, port)
        onchip_bw_w = min(float(noc_w_eff), float(port_w))
        onchip_bw_i = min(float(noc_i_eff), float(port_i))
        onchip_bw_o = min(float(noc_o_eff), float(port_o))
        # 分段時間
        t_off_w = (off_w / float(dram_bw)) + float(dram_lat)
        t_off_i = (off_i / float(dram_bw)) + float(dram_lat)
        t_off_o = (off_o / float(dram_bw)) + float(dram_lat)
        t_on_w = (per_w / max(1.0, onchip_bw_w)) + float(noc_lat) + float(sram_lat)
        t_on_i = (per_i / max(1.0, onchip_bw_i)) + float(noc_lat) + float(sram_lat)
        t_on_o = (per_o / max(1.0, onchip_bw_o)) + float(noc_lat) + float(sram_lat)
        tile_weight_load = t_off_w if t_off_w >= t_on_w else t_on_w
        tile_input_load  = t_off_i if t_off_i >= t_on_i else t_on_i
        tile_store       = t_off_o if t_off_o >= t_on_o else t_on_o
        # 單 tile 的載入時間取權重/輸入載入時間的較大者
        tile_load = max(tile_weight_load, tile_input_load)
        # 可與 compute 重疊的比例（traffic 若提供則覆蓋傳入參數；對於雙緩衝 steady 階段不再使用比例近似）
        overlap_ratio = float(traffic.get('overlap_load_store_ratio', overlap_load_store))

        # 區分 warm-up 與 steady wave 的載入：
        # 以 mapping.metadata['temporal_order']（例如 ['K','C','psum','Ho']）與 tiling K/C tiles 估平均載入，避免每個 wave 都整體刷新。
        tile_load_warmup = float(tile_load)
        tile_load_steady = float(tile_load)
        wl = mapping.workload
        order = (mapping.metadata or {}).get('temporal_order') if mapping.metadata else None
        if isinstance(wl, Conv2DWorkload):
            try:
                ntiles = mapping.tiling.num_tiles_dict()
                K_tiles = max(1, int(ntiles.get('K', 1)))
                C_tiles = max(1, int(ntiles.get('C', 1)))
                # 平均每一內層迴圈的載入成本
                off_w_avg = off_w / C_tiles
                off_i_avg = off_i / K_tiles
                per_w_avg = per_w / C_tiles
                per_i_avg = per_i / K_tiles
                t_off_w_avg = (off_w_avg / float(dram_bw))
                t_off_i_avg = (off_i_avg / float(dram_bw))
                t_on_w_avg  = (per_w_avg / max(1.0, onchip_bw_w))
                t_on_i_avg  = (per_i_avg / max(1.0, onchip_bw_i))
                avg_w = t_off_w_avg if t_off_w_avg >= t_on_w_avg else t_on_w_avg
                avg_i = t_off_i_avg if t_off_i_avg >= t_on_i_avg else t_on_i_avg
                if order and ('K' in order and 'C' in order):
                    # 兩個 phase 都會在一個 Ho-wave 內發生，steady 取兩者較大者
                    tile_load_steady = float(max(avg_w, avg_i))
                else:
                    # 無明確順序資訊時，退回 arrays 並行的簡化規則
                    if arrays_parallel == 'Ho':
                        tile_load_steady = float(avg_i)
                    elif arrays_parallel == 'K':
                        tile_load_steady = float(avg_w)
            except Exception:
                # 若平均化計算失敗，保留先前退回邏輯
                if arrays_parallel == 'Ho':
                    tile_load_steady = float(tile_input_load)
                elif arrays_parallel == 'K':
                    tile_load_steady = float(tile_weight_load)
        elif isinstance(wl, GEMMWorkload):
            if arrays_parallel == 'N':
                # N 跨 wave：A 可留存，steady 載入 B
                tile_load_steady = float(tile_weight_load)

        if is_debug():
            debug(f"[Perf] tile_load_warmup={tile_load_warmup:.2f} tile_load_steady={tile_load_steady:.2f} arrays_parallel={arrays_parallel}")

        # Conv2D 邊界 Ho tile 的 drain 修正（分段最大）
        drain = None
        if isinstance(mapping.workload, Conv2DWorkload):
            try:
                # 取得 full Ho 與 ho_t
                N, K, Ho_full, Wo_full = mapping.workload.out_shape()
                ho_t = int(mapping.metadata.get('ho_t') if mapping.metadata else mapping.tiling.tile_size_dict().get('Ho', 0))
                if ho_t:
                    ho_tiles = (Ho_full + ho_t - 1) // ho_t
                    ho_last = Ho_full - ho_t * (ho_tiles - 1) if ho_tiles > 0 else ho_t
                    if ho_last > 0 and ho_last != ho_t:
                        # 重算最後一 tile 的 bytes 與 store 週期
                        t_last = MemoryTrafficEstimator.estimate(mapping, double_buffer=double_buffer, overlap_load_store=overlap_load_store, override_tile={'Ho': ho_last})
                        per_o_last = float(t_last.get('per_array_output_tile_bytes', t_last['output_tile_bytes']))
                        off_o_last = float(t_last.get('offchip_output_tile_bytes', t_last['output_tile_bytes']))
                        t_off_o_last = (off_o_last / float(dram_bw)) + float(dram_lat)
                        t_on_o_last = (per_o_last / max(1.0, onchip_bw_o)) + float(noc_lat) + float(sram_lat)
                        drain = t_off_o_last if t_off_o_last >= t_on_o_last else t_on_o_last
            except Exception as _:
                pass

        # 由 tiles -> waves：一個 wave 中有 arrays_used 個 pe-array 並行，各自處理一個 tile
        tiles_per_wave = max(1, arrays_used)
        # MHA 若以多 arrays 並行，逐 phase 也需以 wave 計數
        if mha_phases:
            mha_waves = [max(1, int(math.ceil(tiles / tiles_per_wave))) for tiles in mha_phases]
        else:
            mha_waves = []
        num_waves = max(1, int(math.ceil(num_tiles / tiles_per_wave))) if not mha_waves else sum(mha_waves)

        # 時序估算：雙緩衝 vs 單緩衝（以 wave 為單位）
        if double_buffer:
            # 管線模型：warm-up / steady / drain（steady 使用 tile_load_steady）
            def pipelined_latency(tiles: int, Tload_warm: float, Tload_std: float, Tc: float, To: float, final_drain: float = None) -> float:
                if tiles <= 0:
                    return 0.0
                warmup = Tload_warm + Tc
                steady = max(Tc, Tload_std, To)
                drain_val = float(final_drain) if final_drain is not None else To
                if tiles == 1:
                    return warmup + drain_val
                if tiles == 2:
                    return warmup + drain_val
                return warmup + (tiles - 2) * steady + drain_val
            # 準備共用的單 wave 週期（off-chip 聯集 + per-array on-chip）
            Tload_warm = tile_load_warmup
            Tload_std  = tile_load_steady
            Tc    = tile_compute_cycles
            To    = tile_store
            final_drain = float(drain) if drain is not None else To
            if mha_waves:
                # 逐 phase 相加（保守：相位間不重疊）
                latency_cycles = int(sum(
                    pipelined_latency(tiles, Tload_warm, Tload_std, Tc, To, final_drain=None if i < len(mha_waves)-1 else final_drain)
                    for i, tiles in enumerate(mha_waves)
                ))
                # 報告代表性成本（第一階段 warmup、steady，最後一階段 drain）
                first_tile_cost = float(Tload_warm + Tc)
                steady_cost = float(max(Tc, Tload_std, To))
                last_tile_cost = float(final_drain)
            else:
                latency_cycles = int(pipelined_latency(num_waves, Tload_warm, Tload_std, Tc, To, final_drain))
                first_tile_cost = float(Tload_warm + Tc)
                steady_cost = float(max(Tc, Tload_std, To))
                last_tile_cost = float(final_drain)
        else:
            # 非雙緩衝：第一個 wave 用 warmup，其餘用 steady（不做跨 wave 重疊）
            Tc = tile_compute_cycles
            per_wave_warm = tile_load_warmup + Tc + tile_store
            per_wave_std  = tile_load_steady + Tc + tile_store
            if mha_waves:
                acc = 0.0
                for idx, tiles in enumerate(mha_waves):
                    if tiles <= 0: continue
                    acc += per_wave_warm
                    if tiles > 1:
                        acc += (tiles - 1) * per_wave_std
                latency_cycles = int(acc)
            else:
                latency_cycles = int(per_wave_warm + max(0, num_waves - 1) * per_wave_std)
            first_tile_cost = float(per_wave_warm)
            steady_cost = float(per_wave_std)
            last_tile_cost = float(per_wave_std)

        # 吞吐（ops/cycle）
        throughput = (ops / latency_cycles) if latency_cycles > 0 else 0.0

        # 總資料傳輸量以 wave 為單位估算（忽略 traffic 內舊 total_* 欄位，以避免以 tile 計數的總量造成重複計算）
        total_offchip = traffic['bytes_offchip'] * num_waves
        total_sram_read = traffic['bytes_sram_read'] * num_waves
        total_sram_write = traffic['bytes_sram_write'] * num_waves
        total_noc = traffic['bytes_noc'] * num_waves

        # 能量分解（pJ）
        E_mac = ops * E_mac_pJ                     # 運算能耗
        E_off = total_offchip * E_offchip_pJ_per_byte  # Off-chip 存取能耗
        E_sram = (total_sram_read + total_sram_write) * E_sram_pJ_per_byte  # On-chip SRAM 存取能耗
        E_noc = total_noc * E_noc_pJ_per_byte      # NoC 傳輸能耗
        energy = E_mac + E_off + E_sram + E_noc    # 總能量

        if is_debug():
            debug(f"[Perf][Energy] E_mac={E_mac:.2f} E_off={E_off:.2f} E_sram={E_sram:.2f} E_noc={E_noc:.2f} total={energy:.2f}")

        # 面積（mm^2）：以 PE 與 SRAM 的線性組合近似
        area = hw.pe_array.total_pes() * AREA_PER_PE_mm2 + hw.memory.onchip_bytes * AREA_PER_SRAM_BYTE_mm2

        # MAC 使用率（由 compute 估算器提供）
        util = compute['mac_util']

        # 瓶頸標籤
        bottleneck = 'compute-bound'
        if double_buffer:
            # 以 steady 階段判斷
            if steady_cost == tile_compute_cycles:
                bottleneck = 'compute-bound'
            elif steady_cost == tile_load:
                bottleneck = 'load-bound'
            elif steady_cost == tile_store:
                bottleneck = 'store-bound'
            else:
                bottleneck = 'mixed'
        else:
            # 粗略以三項的相對大小選取
            if tile_compute_cycles >= tile_load and tile_compute_cycles >= tile_store:
                bottleneck = 'compute-bound'
            elif tile_load >= tile_store:
                bottleneck = 'load-bound'
            else:
                bottleneck = 'store-bound'

        # 輸出詳細資訊，便於後續分析/除錯
        details = {
            'num_waves': float(num_waves),
            'tiles_per_wave': float(tiles_per_wave),
            # 與舊版相容（以 wave 計數）
            'num_tiles': float(num_waves),
            'tile_compute_cycles': float(tile_compute_cycles),
            'tile_load_cycles_max(w/i)': float(tile_load),
            'tile_weight_load_cycles': float(tile_weight_load),
            'tile_input_load_cycles': float(tile_input_load),
            'tile_store_cycles': float(tile_store),
            'first_tile_cycles': float(first_tile_cost),
            'steady_tile_cycles': float(steady_cost),
            'last_tile_cycles': float(last_tile_cost),
            'eff_bw_weight': float(eff_bw_w),
            'eff_bw_input': float(eff_bw_i),
            'eff_bw_output': float(eff_bw_o),
            'bw_dram': float(dram_bw),
            'bw_noc': float(noc_bw),
            'lat_dram': float(dram_lat),
            'lat_noc': float(noc_lat),
            'lat_sram': float(sram_lat),
            'noc_serial_weight': float(serial_w),
            'noc_serial_input': float(serial_i),
            'bottleneck': bottleneck,
            'energy_mac_pJ': float(E_mac),
            'energy_offchip_pJ': float(E_off),
            'energy_sram_pJ': float(E_sram),
            'energy_noc_pJ': float(E_noc),
            'double_buffer': bool(double_buffer),
            'overlap_ratio': float(overlap_load_store),
            'total_offchip_bytes_wave': float(total_offchip),
            'total_sram_read_bytes_wave': float(total_sram_read),
            'total_sram_write_bytes_wave': float(total_sram_write),
            'total_noc_bytes_wave': float(total_noc)
        }

        # 對 CONV2D 額外輸出分解資訊（若 mapping.metadata 提供）
        if isinstance(mapping.workload, Conv2DWorkload):
            if mapping.metadata:
                if 'num_ci_t' in mapping.metadata:
                    details['num_ci_t'] = float(mapping.metadata['num_ci_t'])
                if 'ho_t' in mapping.metadata:
                    details['ho_t'] = float(mapping.metadata['ho_t'])
                if 'row_pe_sets' in mapping.metadata:
                    details['row_pe_sets'] = float(mapping.metadata['row_pe_sets'])
                if 'arrays_parallel' in mapping.metadata:
                    details['arrays_parallel'] = mapping.metadata['arrays_parallel']
                if 'arrays_used' in mapping.metadata:
                    details['arrays_used'] = float(mapping.metadata['arrays_used'])
                else:
                    details['arrays_used'] = float(arrays_used)
        else:
            details['arrays_used'] = float(arrays_used)

        return EstimationResult(
            latency_cycles=latency_cycles,
            throughput_ops_per_cycle=throughput,
            energy_pJ=energy,
            area_mm2=area,
            utilization=util,
            details=details
        )
