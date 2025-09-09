from ..core.types import MappingStrategy, HardwareConfig, EstimationResult
from ..analysis.compute_cycles import ComputeCycleEstimator
from ..analysis.memory_traffic import MemoryTrafficEstimator
from ..cost.constants import (E_mac_pJ, E_sram_pJ_per_byte, E_offchip_pJ_per_byte,
                            E_noc_pJ_per_byte, AREA_PER_PE_mm2, AREA_PER_SRAM_BYTE_mm2)
import math
from ..core.log import debug, is_debug

class PerformanceModel:
    def estimate(self, hw: HardwareConfig, mapping: MappingStrategy,
                 double_buffer: bool = True, overlap_load_store: float = 0.8) -> EstimationResult:
        compute = ComputeCycleEstimator.estimate(mapping, hw)
        traffic = MemoryTrafficEstimator.estimate(mapping, double_buffer=double_buffer, overlap_load_store=overlap_load_store)
        ops = mapping.workload.ops()
        if hasattr(mapping.tiling, 'total_tiles'):
            num_tiles = max(1, mapping.tiling.total_tiles())
        else:
            num_tiles = max(1, sum(s.cycles for s in mapping.schedule.steps))
        tile_ops = ops / num_tiles
        eff_pes = compute.get('effective_pes', hw.pe_array.total_pes() * mapping.spatial.pe_utilization)
        macs_per_cycle = eff_pes * ComputeCycleEstimator.MACS_PER_PE_PER_CYCLE * ComputeCycleEstimator.PIPELINE_EFF
        tile_compute_cycles = math.ceil(tile_ops / macs_per_cycle) if macs_per_cycle > 0 else 10**12
        bw = hw.memory.bandwidth_bytes_per_cycle or 1
        tile_weight_load = traffic['weight_tile_bytes'] / bw
        tile_input_load = traffic['input_tile_bytes'] / bw
        tile_store = traffic['output_tile_bytes'] / bw
        tile_load = max(tile_weight_load, tile_input_load)
        overlap_ratio = traffic.get('overlap_load_store_ratio', overlap_load_store)
        if is_debug():
            debug(f"[Perf] mapping={mapping.id} ops={ops} tiles={num_tiles} tile_ops={tile_ops:.2f} eff_pes={eff_pes:.2f} macs_per_cycle={macs_per_cycle:.2f}")
            debug(f"[Perf] tile_load_w={tile_weight_load:.2f} tile_load_i={tile_input_load:.2f} tile_store={tile_store:.2f} overlap_ratio={overlap_ratio}")
        if double_buffer:
            load_eff = tile_load * (1 - overlap_ratio)
            store_eff = tile_store * (1 - overlap_ratio)
            steady_cost = max(tile_compute_cycles, load_eff, store_eff)
            first_tile_cost = tile_load + tile_compute_cycles
            last_tile_cost = max(tile_compute_cycles, store_eff)
            if num_tiles == 1:
                latency_cycles = int(first_tile_cost + tile_store)
            elif num_tiles == 2:
                latency_cycles = int(first_tile_cost + last_tile_cost)
            else:
                latency_cycles = int(first_tile_cost + (num_tiles - 2) * steady_cost + last_tile_cost)
            if is_debug():
                debug(f"[Perf][DBUF] first={first_tile_cost:.2f} steady={steady_cost:.2f} last={last_tile_cost:.2f} latency={latency_cycles}")
        else:
            hidden_load = min(tile_load, tile_compute_cycles * overlap_ratio)
            hidden_store = min(tile_store, tile_compute_cycles * overlap_ratio)
            per_tile_cost = tile_load + tile_compute_cycles + tile_store - hidden_load - hidden_store
            latency_cycles = int(per_tile_cost * num_tiles)
            first_tile_cost = per_tile_cost
            steady_cost = per_tile_cost
            last_tile_cost = per_tile_cost
            if is_debug():
                debug(f"[Perf][SEQ] per_tile={per_tile_cost:.2f} hidden_load={hidden_load:.2f} hidden_store={hidden_store:.2f} latency={latency_cycles}")
        throughput = ops / latency_cycles if latency_cycles > 0 else 0.0
        total_offchip = traffic.get('total_offchip_bytes', traffic['bytes_offchip'] * num_tiles)
        total_sram_read = traffic.get('total_sram_read_bytes', traffic['bytes_sram_read'] * num_tiles)
        total_sram_write = traffic.get('total_sram_write_bytes', traffic['bytes_sram_write'] * num_tiles)
        total_noc = traffic.get('total_noc_bytes', traffic['bytes_noc'] * num_tiles)
        E_mac = ops * E_mac_pJ
        E_off = total_offchip * E_offchip_pJ_per_byte
        E_sram = (total_sram_read + total_sram_write) * E_sram_pJ_per_byte
        E_noc = total_noc * E_noc_pJ_per_byte
        energy = E_mac + E_off + E_sram + E_noc
        if is_debug():
            debug(f"[Perf][Energy] E_mac={E_mac:.2f} E_off={E_off:.2f} E_sram={E_sram:.2f} E_noc={E_noc:.2f} total={energy:.2f}")
        area = hw.pe_array.total_pes() * AREA_PER_PE_mm2 + hw.memory.onchip_bytes * AREA_PER_SRAM_BYTE_mm2
        util = compute['mac_util']
        details = {
            'num_tiles': float(num_tiles),
            'tile_compute_cycles': float(tile_compute_cycles),
            'tile_load_cycles': float(tile_load),
            'tile_store_cycles': float(tile_store),
            'first_tile_cycles': float(first_tile_cost),
            'steady_tile_cycles': float(steady_cost),
            'last_tile_cycles': float(last_tile_cost),
            'macs_per_cycle_effective': float(macs_per_cycle),
            'energy_mac_pJ': float(E_mac),
            'energy_offchip_pJ': float(E_off),
            'energy_sram_pJ': float(E_sram),
            'energy_noc_pJ': float(E_noc),
            'double_buffer': bool(double_buffer),
            'overlap_ratio': float(overlap_ratio)
        }
        # 新增 conv2D decomposition metadata
        if mapping.workload.workload_type.name == 'CONV2D':
            if mapping.metadata:
                if 'num_ci_t' in mapping.metadata:
                    details['num_ci_t'] = float(mapping.metadata['num_ci_t'])
                if 'ho_t' in mapping.metadata:
                    details['ho_t'] = float(mapping.metadata['ho_t'])
                if 'row_pe_sets' in mapping.metadata:
                    details['row_pe_sets'] = float(mapping.metadata['row_pe_sets'])
        return EstimationResult(
            latency_cycles=latency_cycles,
            throughput_ops_per_cycle=throughput,
            energy_pJ=energy,
            area_mm2=area,
            utilization=util,
            details=details
        )
