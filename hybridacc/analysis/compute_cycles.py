import math
from typing import Dict
from ..core.types import MappingStrategy, HardwareConfig
from ..core.log import debug, is_debug

class ComputeCycleEstimator:
    # 仍保留預設（若硬體未提供）
    MACS_PER_PE_PER_CYCLE = 4
    PIPELINE_EFF = 0.8

    @staticmethod
    def _resolve_rates(mapping: MappingStrategy, hw: HardwareConfig) -> Dict[str, float]:
        # 來源優先序：mapping.metadata.compute_override > hw.pe_array.* > class default
        macs = getattr(hw.pe_array, 'macs_per_pe_per_cycle', ComputeCycleEstimator.MACS_PER_PE_PER_CYCLE)
        pipe = getattr(hw.pe_array, 'pipeline_eff', ComputeCycleEstimator.PIPELINE_EFF)
        override = (mapping.metadata or {}).get('compute_override') if mapping.metadata else None
        if isinstance(override, dict):
            macs = override.get('macs_per_pe_per_cycle', macs)
            pipe = override.get('pipeline_eff', pipe)
        return {'macs_per_pe_per_cycle': float(macs), 'pipeline_eff': float(pipe)}

    @staticmethod
    def estimate(mapping: MappingStrategy, hw: HardwareConfig) -> Dict[str, float]:
        ops = mapping.workload.ops()
        rates = ComputeCycleEstimator._resolve_rates(mapping, hw)
        macs_per_pe = rates['macs_per_pe_per_cycle']
        pipe_eff = rates['pipeline_eff']
        pe_util = mapping.spatial.pe_utilization
        if pe_util <= 0:
            total_pes = hw.pe_array.total_pes()
            pe_util = min(1.0, max(1.0/total_pes, pe_util))
        total_pes = hw.pe_array.total_pes()
        effective_pes = pe_util * total_pes
        denom = effective_pes * macs_per_pe * pipe_eff
        cycles_compute = math.ceil(ops / denom) if denom > 0 else 10**12
        mac_util = pe_util * pipe_eff
        if is_debug():
            debug(f"[Compute] mapping={mapping.id} ops={ops} eff_pes={effective_pes:.2f} macs/pe={macs_per_pe} pipe_eff={pipe_eff} cycles={cycles_compute}")
        return {
            'cycles_compute': float(cycles_compute),
            'effective_pes': float(effective_pes),
            'mac_util': float(mac_util),
            'macs_per_pe_per_cycle': macs_per_pe,
            'pipeline_eff': pipe_eff
        }
