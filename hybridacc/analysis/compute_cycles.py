import math
from typing import Dict
from ..core.types import MappingStrategy, HardwareConfig
from ..core.log import debug, is_debug

class ComputeCycleEstimator:
    MACS_PER_PE_PER_CYCLE = 4  # 假設單 PE 4 MAC/cycle
    PIPELINE_EFF = 0.85 # 假設 85% pipeline efficiency

    @staticmethod
    def estimate(mapping: MappingStrategy, hw: HardwareConfig) -> Dict[str, float]:
        # 計算整體 compute cycles
        ops = mapping.workload.ops()
        # 若已有預估利用率直接使用；否則以 assignment 近似
        pe_util = mapping.spatial.pe_utilization
        if pe_util <= 0:
            total_pes = hw.pe_array.total_pes()
            # 簡化: 利用 tile 空間大小 / total_pes 限制 1
            pe_util = min(1.0, max(1.0/total_pes, pe_util))
        # 估算有效 PE 數與 MAC 利用率
        effective_pes = pe_util * hw.pe_array.total_pes()
        denom = effective_pes * ComputeCycleEstimator.MACS_PER_PE_PER_CYCLE * ComputeCycleEstimator.PIPELINE_EFF
        cycles_compute = math.ceil(ops / denom) if denom > 0 else 10**12
        mac_util = pe_util * ComputeCycleEstimator.PIPELINE_EFF
        if is_debug():
            debug(f"[Compute] mapping={mapping.id} ops={ops} effective_pes={effective_pes:.2f} pe_util={pe_util:.3f} mac_util={mac_util:.3f} cycles={cycles_compute}")
        return {
            'cycles_compute': float(cycles_compute),
            'effective_pes': float(effective_pes),
            'mac_util': float(mac_util)
        }
