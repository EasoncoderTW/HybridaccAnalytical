from ..core.types import MappingStrategy, HardwareConfig, EstimationResult, Conv2DWorkload, GEMMWorkload, MHAWorkload, PerfTuningConfig
from ..analysis.compute_cycles import ComputeCycleEstimator
from ..analysis.memory_traffic import MemoryTrafficEstimator
from ..cost.constants import (E_mac_pJ, E_sram_pJ_per_byte, E_offchip_pJ_per_byte,
                            E_noc_pJ_per_byte, AREA_PER_PE_mm2, AREA_PER_SRAM_BYTE_mm2)
import math
from ..core.log import debug, is_debug

class PerformanceModel:
    """簡化性能模型 (更新版):
    latency = compute_cycles + memory_cycles
    memory_cycles 依重疊策略 (overlap_policy) 組合 DRAM / NoC / SRAM。
    - 多 array: NoC 與 SRAM 頻寬 = per_array_bw * arrays * eta_parallel
    - DRAM 單一管道，所有 array 競爭 (序列化總 bytes)
    - MHA attention transfer：使用單一 top controller，僅用單 array NoC 頻寬 (不放大)
    """

    def estimate(self, hw: HardwareConfig, mapping: MappingStrategy) -> EstimationResult:
        traffic = MemoryTrafficEstimator.estimate(mapping)
        base_compute = ComputeCycleEstimator.estimate(mapping, hw)
        ops = mapping.workload.ops()
        arrays = max(1, hw.pe_array.arrays)
        # 讀取調校參數 (若無則建立預設)
        perf: PerfTuningConfig = hw.perf or PerfTuningConfig()
        dram_bw_base = hw.memory.offchip_bandwidth_bytes_per_cycle or hw.memory.bandwidth_bytes_per_cycle or 1
        noc_bw_base  = hw.noc.bandwidth_bytes_per_cycle or 1
        sram_bw_base = hw.memory.onchip_bandwidth_bytes_per_cycle or 1
        effective_noc_bw  = noc_bw_base  * arrays * perf.eta_noc_parallel
        effective_sram_bw = sram_bw_base * arrays * perf.eta_sram_parallel
        total_dram = traffic.get('total_DRAM_bytes', 0.0)
        total_noc  = traffic.get('total_NoC_bytes', 0.0)
        dram_cycles = math.ceil(total_dram / dram_bw_base)
        noc_cycles  = math.ceil(total_noc  / effective_noc_bw)
        sram_reads  = traffic.get('total_SRAM_read_bytes', 0.0)
        sram_writes = traffic.get('total_SRAM_write_bytes', 0.0)
        total_sram_bytes = sram_reads + sram_writes
        sram_cycles = math.ceil(total_sram_bytes / effective_sram_bw)
        extra_cycles = 0
        transfer_cycles = 0
        transfer_bytes = 0.0
        details = {'traffic': traffic}
        if isinstance(mapping.workload, MHAWorkload):
            wl = mapping.workload
            # Phase ops with S_q, S_k
            ops_phase1 = 2 * wl.B * wl.H * wl.S_q * wl.S_k * wl.D
            ops_phase2 = 2 * wl.B * wl.H * wl.S_q * wl.S_k * wl.D
            denom = base_compute['effective_pes'] * base_compute['macs_per_pe_per_cycle'] * base_compute['pipeline_eff']
            phase1_compute = math.ceil(ops_phase1 / denom) if denom > 0 else 0
            phase2_compute = math.ceil(ops_phase2 / denom) if denom > 0 else 0
            # Softmax config: prefer mapping.metadata -> hw.non_linear -> default (32,4)
            meta = mapping.metadata or {}
            smeta = meta.get('softmax') if isinstance(meta, dict) else None
            par = 32
            stages = 4
            if isinstance(smeta, dict):
                par = int(smeta.get('parallel', par) or par)
                stages = int(smeta.get('stages', stages) or stages)
            elif hw.non_linear:
                par = max(1, int(hw.non_linear.parallel_entries))
                stages = max(1, int(hw.non_linear.latency_per_entry))
            # 每 query-row 的 softmax over S_k
            per_row = math.ceil(wl.S_k / max(1, par)) * max(1, stages)
            softmax_rows = wl.B * wl.H * wl.S_q
            softmax_cycles = per_row * softmax_rows
            # Attention score 轉送（DLB->DLB）：僅用單 array NoC 頻寬
            dtype = getattr(wl, 'dtype_bytes', 2)
            attn_row_bytes = wl.S_k * dtype
            transfer_bytes = float(softmax_rows * attn_row_bytes)
            transfer_cycles = math.ceil(transfer_bytes / (noc_bw_base * perf.eta_noc_parallel))
            # Pipeline handling
            pipeline = bool(meta.get('pipeline'))
            if pipeline:
                # 粗估：兩相 pipeline，總時間受較慢之階段主導
                p1_total = phase1_compute + softmax_cycles + transfer_cycles
                p2_total = phase2_compute
                extra_cycles = max(p1_total, p2_total)
            else:
                extra_cycles = phase1_compute + softmax_cycles + transfer_cycles + phase2_compute
            details.update({
                'phase1_compute_cycles': float(phase1_compute),
                'phase2_compute_cycles': float(phase2_compute),
                'softmax_cycles': float(softmax_cycles),
                'transfer_cycles': float(transfer_cycles),
                'softmax_rows': float(softmax_rows),
                'softmax_per_row_cycles': float(per_row),
                'transfer_bytes': float(transfer_bytes),
                'pipeline': pipeline,
                'arrays_split': meta.get('arrays_split', {})
            })
            compute_cycles = int(extra_cycles)
        else:
            compute_cycles = int(base_compute['cycles_compute'])
        policy = perf.overlap_policy
        if policy == 'serial_all':
            memory_cycles = dram_cycles + noc_cycles + sram_cycles
        elif policy == 'max_all':
            memory_cycles = max(dram_cycles, noc_cycles, sram_cycles)
        else:  # dram_plus_max
            memory_cycles = dram_cycles + max(noc_cycles, sram_cycles)
        latency = compute_cycles + memory_cycles
        throughput = ops / latency if latency > 0 else 0.0
        E_mac = ops * E_mac_pJ
        E_dram = total_dram * E_offchip_pJ_per_byte
        total_sram_bytes = sram_reads + sram_writes
        E_sram = total_sram_bytes * E_sram_pJ_per_byte
        E_noc_main = total_noc * E_noc_pJ_per_byte
        E_noc_transfer = (transfer_bytes * E_noc_pJ_per_byte) if (transfer_bytes > 0 and perf.include_transfer_energy) else 0.0
        E_noc = E_noc_main + E_noc_transfer
        energy = E_mac + E_dram + E_sram + E_noc
        area = hw.pe_array.total_pes() * AREA_PER_PE_mm2 + hw.memory.onchip_bytes * AREA_PER_SRAM_BYTE_mm2
        util = base_compute['mac_util']
        details.update({
            'dram_cycles': float(dram_cycles),
            'noc_cycles': float(noc_cycles),
            'sram_cycles': float(sram_cycles),
            'memory_overlap_policy': policy,
            'effective_noc_bw_bytes_per_cycle': float(effective_noc_bw),
            'effective_sram_bw_bytes_per_cycle': float(effective_sram_bw),
            'per_array_noc_bw': float(noc_bw_base),
            'per_array_sram_bw': float(sram_bw_base),
            'noc_parallel_arrays_used': float(arrays),
            'eta_noc_parallel': float(perf.eta_noc_parallel),
            'eta_sram_parallel': float(perf.eta_sram_parallel),
            'total_DRAM_bytes': float(total_dram),
            'total_NoC_bytes': float(total_noc),
            'total_SRAM_bytes': float(total_sram_bytes),
            'SRAM_read_bytes': float(sram_reads),
            'SRAM_write_bytes': float(sram_writes),
            'energy_mac_pJ': float(E_mac),
            'energy_dram_pJ': float(E_dram),
            'energy_sram_pJ': float(E_sram),
            'energy_noc_pJ': float(E_noc),
            'energy_noc_main_pJ': float(E_noc_main),
            'energy_noc_transfer_pJ': float(E_noc_transfer),
            'effective_pes': float(base_compute['effective_pes']),
            'macs_per_pe_per_cycle': float(base_compute['macs_per_pe_per_cycle']),
            'pipeline_eff': float(base_compute['pipeline_eff'])
        })
        mem_break = {
            'DRAM': dram_cycles,
            'NoC': noc_cycles,
            'SRAM': sram_cycles,
            'DRAM_weight': math.ceil(traffic.get('DRAM_weight_bytes',0)/dram_bw_base) if dram_bw_base else 0,
            'DRAM_input': math.ceil(traffic.get('DRAM_input_bytes',0)/dram_bw_base) if dram_bw_base else 0,
            'DRAM_output': math.ceil(traffic.get('DRAM_output_bytes',0)/dram_bw_base) if dram_bw_base else 0,
            'NoC_weight': math.ceil(traffic.get('NoC_weight_bytes',0)/effective_noc_bw) if effective_noc_bw else 0,
            'NoC_input': math.ceil(traffic.get('NoC_input_bytes',0)/effective_noc_bw) if effective_noc_bw else 0,
            'NoC_output': math.ceil(traffic.get('NoC_output_bytes',0)/effective_noc_bw) if effective_noc_bw else 0,
            'DRAM_weight_read': math.ceil(traffic.get('DRAM_weight_read_bytes',0)/dram_bw_base) if dram_bw_base else 0,
            'DRAM_weight_write': math.ceil(traffic.get('DRAM_weight_write_bytes',0)/dram_bw_base) if dram_bw_base else 0,
            'DRAM_input_read': math.ceil(traffic.get('DRAM_input_read_bytes',0)/dram_bw_base) if dram_bw_base else 0,
            'DRAM_input_write': math.ceil(traffic.get('DRAM_input_write_bytes',0)/dram_bw_base) if dram_bw_base else 0,
            'DRAM_output_read': math.ceil(traffic.get('DRAM_output_read_bytes',0)/dram_bw_base) if dram_bw_base else 0,
            'DRAM_output_write': math.ceil(traffic.get('DRAM_output_write_bytes',0)/dram_bw_base) if dram_bw_base else 0,
        }
        details['memory_cycles_breakdown'] = mem_break
        debug(f"[Perf] mapping={mapping.id} compute={compute_cycles} mem={memory_cycles} lat={latency} thr={throughput:.4f}")
        return EstimationResult(
            latency_cycles=int(latency),
            throughput_ops_per_cycle=throughput,
            energy_pJ=energy,
            area_mm2=area,
            utilization=util,
            compute_cycles=int(compute_cycles),
            memory_cycles=int(memory_cycles),
            details=details
        )
