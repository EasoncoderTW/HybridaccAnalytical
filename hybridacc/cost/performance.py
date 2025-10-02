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
        noc_main_bytes = total_noc  # 可能於 MHA 分支中覆寫
        details = {'traffic': traffic}
        # 為 MHA 的 phase 記憶體覆蓋做準備
        memory_cycles_override = None
        mem_break_mha = None
        if isinstance(mapping.workload, MHAWorkload):
            wl = mapping.workload
            # Phase ops with S_q, S_k
            ops_phase1 = 2 * wl.B * wl.H * wl.S_q * wl.S_k * wl.D
            ops_phase2 = 2 * wl.B * wl.H * wl.S_q * wl.S_k * wl.D
            # 取得每 PE 每 cycle 的 MAC 與 pipeline 效率
            macs_per_pe = float(base_compute['macs_per_pe_per_cycle'])
            pipe_eff = float(base_compute['pipeline_eff'])
            # 從 metadata 取得各 phase 實際啟用的 rows/cols 以計算有效 PEs
            meta = mapping.metadata or {}
            al = meta.get('arrays_layout') if isinstance(meta, dict) else None
            prc = meta.get('phase_rows_cols') if isinstance(meta, dict) else None
            a_split = meta.get('arrays_split') if isinstance(meta, dict) else None
            def eff_pes_from_layout(phase_key: str) -> int:
                if isinstance(al, dict) and isinstance(al.get(phase_key), list) and len(al[phase_key]) > 0:
                    total = 0
                    for ent in al[phase_key]:
                        try:
                            if phase_key == 'phase1':
                                # phase1 使用 pe_groups 表示每 array 的並行群組數（近似為有效 PE）
                                g = int(ent.get('pe_groups', 0) or 0)
                                total += max(0, g)
                            else:
                                r = int(ent.get('rows', 0) or 0)
                                c = int(ent.get('cols', 0) or 0)
                                total += max(0, r) * max(0, c)
                        except Exception:
                            continue
                    return total
                # 後援：以 phase_rows_cols 與 arrays_split 推估
                rows = 0; cols = 0; arrays_used = 0
                if isinstance(prc, dict):
                    p = prc.get('p1' if phase_key=='phase1' else 'p2', {})
                    try:
                        rows = int(p.get('rows', 0) or 0)
                        cols = int(p.get('cols', 0) or 0)
                    except Exception:
                        rows, cols = 0, 0
                if isinstance(a_split, dict):
                    arrays_used = int(a_split.get('phase1' if phase_key=='phase1' else 'phase2', 0) or 0)
                return max(0, rows) * max(0, cols) * max(0, arrays_used)
            eff_pes_p1 = eff_pes_from_layout('phase1')
            eff_pes_p2 = eff_pes_from_layout('phase2')
            denom_p1 = eff_pes_p1 * macs_per_pe * pipe_eff
            denom_p2 = eff_pes_p2 * macs_per_pe * pipe_eff
            phase1_compute = math.ceil(ops_phase1 / denom_p1) if denom_p1 > 0 else 0
            phase2_compute = math.ceil(ops_phase2 / denom_p2) if denom_p2 > 0 else 0
            # Softmax config: prefer mapping.metadata -> hw.non_linear -> default (32,4)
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
            # Attention score 轉送（DLB->DLB）：使用單一 top controller 頻寬
            dtype = getattr(wl, 'dtype_bytes', 2)
            transfer_bytes = float(traffic.get('NoC_transfer_bytes', 0.0))
            transfer_bw = (noc_bw_base * perf.eta_noc_parallel)
            transfer_cycles = math.ceil(transfer_bytes / transfer_bw) if transfer_bytes > 0 else 0
            # 避免 NoC transfer 雙重計入：從 total_NoC_bytes 扣除
            noc_main_bytes = max(0.0, total_noc - transfer_bytes)
            noc_cycles_main = math.ceil(noc_main_bytes / effective_noc_bw) if effective_noc_bw > 0 else 0
            # Pipeline handling（僅對 compute/transfer，memory 仍沿用 overlap policy，下方以修正後的 per-phase 計算覆蓋）
            pipeline = bool(meta.get('pipeline'))
            if pipeline:
                p1_total = phase1_compute + softmax_cycles + transfer_cycles
                p2_total = phase2_compute
                extra_cycles = max(p1_total, p2_total)
            else:
                extra_cycles = phase1_compute + softmax_cycles + transfer_cycles + phase2_compute
            # Per-phase memory cycles with a1/a2 arrays
            a1 = int((a_split or {}).get('phase1', 0) or 0)
            a2 = int((a_split or {}).get('phase2', 0) or 0)
            eff_noc_p1 = noc_bw_base * max(1, a1) * perf.eta_noc_parallel
            eff_noc_p2 = noc_bw_base * max(1, a2) * perf.eta_noc_parallel
            eff_sram_p1 = sram_bw_base * max(1, a1) * perf.eta_sram_parallel
            eff_sram_p2 = sram_bw_base * max(1, a2) * perf.eta_sram_parallel
            dram_p1_bytes = float(traffic.get('P1_DRAM_input_read_bytes', 0.0))
            dram_p2_bytes = float(traffic.get('P2_DRAM_weight_read_bytes', 0.0) + traffic.get('P2_DRAM_output_write_bytes', 0.0))
            # MHA 此處 NoC main 視為 0（transfer 已獨立處理），若之後加入主 NoC 跨陣列流量，可再細分至 phase
            noc_p1_bytes = 0.0
            noc_p2_bytes = 0.0
            sram_p1_bytes = float(traffic.get('SRAM_psum_write_bytes', 0.0))
            sram_p2_bytes = float(traffic.get('SRAM_psum_read_bytes', 0.0))
            dram_p1_cycles = math.ceil(dram_p1_bytes / dram_bw_base) if dram_bw_base > 0 else 0
            dram_p2_cycles = math.ceil(dram_p2_bytes / dram_bw_base) if dram_bw_base > 0 else 0
            noc_p1_cycles  = math.ceil(noc_p1_bytes / eff_noc_p1) if eff_noc_p1 > 0 else 0
            noc_p2_cycles  = math.ceil(noc_p2_bytes / eff_noc_p2) if eff_noc_p2 > 0 else 0
            sram_p1_cycles = math.ceil(sram_p1_bytes / eff_sram_p1) if eff_sram_p1 > 0 else 0
            sram_p2_cycles = math.ceil(sram_p2_bytes / eff_sram_p2) if eff_sram_p2 > 0 else 0
            pol = perf.overlap_policy
            if pol == 'serial_all':
                mem_p1 = dram_p1_cycles + noc_p1_cycles + sram_p1_cycles
                mem_p2 = dram_p2_cycles + noc_p2_cycles + sram_p2_cycles
            elif pol == 'max_all':
                mem_p1 = max(dram_p1_cycles, noc_p1_cycles, sram_p1_cycles)
                mem_p2 = max(dram_p2_cycles, noc_p2_cycles, sram_p2_cycles)
            else:  # dram_plus_max
                mem_p1 = dram_p1_cycles + max(noc_p1_cycles, sram_p1_cycles)
                mem_p2 = dram_p2_cycles + max(noc_p2_cycles, sram_p2_cycles)
            memory_cycles_override = max(mem_p1, mem_p2) if pipeline else (mem_p1 + mem_p2)
            mem_break_mha = {
                'P1': {'DRAM': dram_p1_cycles, 'NoC': noc_p1_cycles, 'SRAM': sram_p1_cycles, 'total': mem_p1, 'arrays': a1,
                       'eff_sram_bw': eff_sram_p1, 'eff_noc_bw': eff_noc_p1},
                'P2': {'DRAM': dram_p2_cycles, 'NoC': noc_p2_cycles, 'SRAM': sram_p2_cycles, 'total': mem_p2, 'arrays': a2,
                       'eff_sram_bw': eff_sram_p2, 'eff_noc_bw': eff_noc_p2},
                'pipeline': pipeline,
                'policy': pol,
                'memory_cycles_mha': int(memory_cycles_override)
            }
            # 報表
            expected_transfer_bytes = float(wl.B * wl.H * wl.S_q * wl.S_k * dtype)
            expected_transfer_cycles = math.ceil(expected_transfer_bytes / transfer_bw) if expected_transfer_bytes > 0 else 0
            report = {
                'p1_effective_pes': float(eff_pes_p1),
                'p2_effective_pes': float(eff_pes_p2),
                'denom_p1': float(denom_p1),
                'denom_p2': float(denom_p2),
                'p1_dram_input_bytes': float(traffic.get('P1_DRAM_input_read_bytes', 0.0)),
                'p2_dram_weight_bytes': float(traffic.get('P2_DRAM_weight_read_bytes', 0.0)),
                'p2_dram_output_bytes': float(traffic.get('P2_DRAM_output_write_bytes', 0.0)),
                'transfer_bytes': float(transfer_bytes),
                'transfer_cycles': float(transfer_cycles),
                'transfer_bw_bytes_per_cycle': float(transfer_bw),
                'expected_transfer_bytes': float(expected_transfer_bytes),
                'expected_transfer_cycles': float(expected_transfer_cycles),
                'check_transfer_bytes_match': bool(abs(transfer_bytes - expected_transfer_bytes) < 1e-6),
                'check_transfer_cycles_match': bool(transfer_cycles == expected_transfer_cycles),
                'NoC_main_bytes': float(noc_main_bytes),
                'NoC_main_cycles': float(noc_cycles_main)
            }
            details.update({
                'phase1_compute_cycles': float(phase1_compute),
                'phase2_compute_cycles': float(phase2_compute),
                'softmax_cycles': float(softmax_cycles),
                'transfer_cycles': float(transfer_cycles),
                'softmax_rows': float(softmax_rows),
                'softmax_per_row_cycles': float(per_row),
                'transfer_bytes': float(transfer_bytes),
                'pipeline': pipeline,
                'arrays_split': meta.get('arrays_split', {}),
                'consistency_report': report,
                'memory_phases': mem_break_mha or {}
            })
            compute_cycles = int(extra_cycles)
            # 覆寫 NoC cycles 以移除 transfer，記憶體週期留待全域重疊策略或 MHA 覆蓋
            noc_cycles = math.ceil(noc_main_bytes / effective_noc_bw) if effective_noc_bw > 0 else 0
        else:
            compute_cycles = int(base_compute['cycles_compute'])
        policy = perf.overlap_policy
        if policy == 'serial_all':
            memory_cycles = dram_cycles + noc_cycles + sram_cycles
        elif policy == 'max_all':
            memory_cycles = max(dram_cycles, noc_cycles, sram_cycles)
        else:  # dram_plus_max
            memory_cycles = dram_cycles + max(noc_cycles, sram_cycles)
        # 若 MHA 提供 per-phase 記憶體覆蓋，使用之
        if isinstance(mapping.workload, MHAWorkload) and memory_cycles_override is not None:
            memory_cycles = int(memory_cycles_override)
        latency = compute_cycles + memory_cycles
        throughput = ops / latency if latency > 0 else 0.0
        E_mac = ops * E_mac_pJ
        E_dram = total_dram * E_offchip_pJ_per_byte
        total_sram_bytes = sram_reads + sram_writes
        E_sram = total_sram_bytes * E_sram_pJ_per_byte
        # 避免 transfer 能量雙重計入
        noc_bytes_for_energy = (noc_main_bytes if isinstance(mapping.workload, MHAWorkload) else total_noc)
        E_noc_main = noc_bytes_for_energy * E_noc_pJ_per_byte
        E_noc_transfer = (transfer_bytes * E_noc_pJ_per_byte) if (transfer_bytes > 0 and perf.include_transfer_energy) else 0.0
        E_noc = E_noc_main + E_noc_transfer
        energy = E_mac + E_dram + E_sram + E_noc
        area = hw.pe_array.total_pes() * AREA_PER_PE_mm2 + hw.memory.onchip_bytes * AREA_PER_SRAM_BYTE_mm2
        # 利用率：若有 phase_utilization 則依 compute cycles 加權
        util = base_compute['mac_util']
        if isinstance(mapping.workload, MHAWorkload):
            meta = mapping.metadata or {}
            pu = meta.get('phase_utilization') if isinstance(meta, dict) else None
            if isinstance(pu, dict):
                u1 = float(pu.get('p1', 0.0) or 0.0)
                u2 = float(pu.get('p2', 0.0) or 0.0)
                w1 = float(details.get('phase1_compute_cycles', 0.0) or 0.0)
                w2 = float(details.get('phase2_compute_cycles', 0.0) or 0.0)
                wsum = w1 + w2
                if wsum > 0:
                    util = (u1 * w1 + u2 * w2) / wsum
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
            'NoC_main_bytes': float(noc_main_bytes),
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
        # 若為 MHA，覆蓋 breakdown 為 per-phase
        if isinstance(mapping.workload, MHAWorkload) and mem_break_mha is not None:
            details['memory_cycles_breakdown'] = mem_break_mha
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
