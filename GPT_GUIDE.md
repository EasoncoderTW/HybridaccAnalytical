## Analytical Model (HybridAcc Architecture)
The analytical model is a structured approach to problem-solving that involves breaking down complex issues into smaller, manageable components. This method emphasizes logical reasoning, data analysis, and systematic evaluation to derive insights and make informed decisions.

### Key Components of the Analytical Model
1. **AI model workloas**: Convolution 2D, GEMM, MHA.
2. **Hardware parameters**: Number of PEs, Memory Bandwidth, On-chip Memory Size, Off-chip Memory Size, PE rows, PE columns, PE arrays.
3. **Dataflow**: Weight Stationary (WS), Output Stationary (OS), Input Stationary (IS), Row Stationary (RS).
4. **Performance Metrics**: Latency, Throughput, Energy Consumption, Area.
5. **Constraints**: Memory bandwidth limitations, On-chip memory size, Off-chip memory size, PE array dimensions.

### Constraints
1. **PE Array Dimensions**: PE_rows * PE_columns * PE_arrays
2. **Capacity / Size Handling**: 單次計算資料佔用主要由「PE tiling」決定 (已內嵌大小限制)，不再獨立寫死；DLB (SRAM) 容納 input tile、output partial sums (psum) 與最終 output。
3. **PE tiling** (定義硬體內部 weight stationary 下支持的 channel 對應):
    a. Convolution 1D, K=1: in_ch = 12, out_ch = 16
    b. Convolution 1D, K=3: in_ch = 4, out_ch = 16
    c. Convolution 1D, K=5: in_ch = 2, out_ch = 16
    d. Convolution 1D, K=7: in_ch = 1, out_ch = 16
    e. GEMM: M = 8, N = 12, K = 32

4. **PE Port I/O Bandwidth**:
    a. input activation = 16 bytes/cycle (fp16)
    b. weight = 64 bytes/cycle (fp16 * 4)
    c. output activation = 64 bytes/cycle (fp16 * 4)

5. **PE Array Configurations**:
    a. same PE columns can accumulate psums
    b. different PE columns cannot accumulate psums
    c. same PE arrays can share (broadcast) weights, input activations
    d. different PE arrays cannot共享上述資料
    e. psums + inputs + outputs 可放置於 DLB (SRAM)

6. **NoC**: The Network on Chip (NoC) must efficiently handle data movement between PEs and memory, considering bandwidth and latency constraints.
    - NoC bandwidth = 64 bytes/cycle (fp16 * 4)
    - NoC latency = 1 cycle
    - All PEs can access the NoC simultaneously
    - NoC can support multicast and broadcast
    - NoC within a PE array has an YBus architecture and number of ports = PE_rows
    - NoC within a PE array has an XBus architecture and number of ports = PE_columns
    - NoC between PE arrays has a crossbar architecture and number of ports = PE_arrays
    - Each PE has multicast port with weight ID, input activation ID, output activation ID

### Design Space Exploration (DSE) Parameters
以下為可搜尋 / 枚舉參數空間 (可依需求擴充):
- pe_rows ∈ R_set (e.g. [4,8,16])
- pe_cols ∈ C_set (e.g. [4,8,16])
- pe_arrays ∈ A_set (e.g. [1,2,4])
- sram_size_bytes ∈ S_set (e.g. [128KB, 256KB, 512KB])
搜尋流程：對 (rows, cols, arrays, sram) 組合 → 產生對應 HardwareConfig → 套用固定階層式 dataflow 與 mapping 搜尋。

### Analytical Model Components
1. **Workload Characterization**: Analyze the specific AI model workloads (e.g., Convolution 2D, GEMM, MHA) to understand their computational and memory access patterns.
2. **Hardware Parameter Definition**: Define the hardware parameters, including the number of PEs, memory bandwidth, on-chip and off-chip memory sizes, and PE array configurations.
3. **Tiling Strategy**: Develop a tiling strategy for the workloads to optimize data locality and minimize memory access latency.
4. **Mapping Strategy**: Create a mapping strategy that aligns the workload characteristics with the hardware capabilities, considering dataflow options (WS, OS, IS, RS).
    - Generate mapping ID and mapping strategy and PE array configuration for each workload (spacial)
    - Generate sheduling strategy for each workload (temporal)
    - Generate DLB management strategy for each workload
5. **Performance Estimation**: Use mathematical models to estimate performance metrics such as latency, throughput, energy consumption, and area based on the defined hardware parameters and mapping strategies.

### 階層式 Dataflow 說明
固定策略：
- PE 內部: Weight Stationary (WS) — 權重載入後多次重用，符合給定 channel tiling 規則。
- PE Array 層: Input Stationary (IS) + Output Stationary (OS) — 輸入 activation 在陣列層被廣播與重用；輸出 partial sums (psum) 留在 DLB 做累加後一次性寫回。
此為固定 hierarchical hybrid dataflow，目前不做枚舉；mapping 探索聚焦於 tiling 與空間維度對應 (pe_assignment) 與 temporal schedule。
---
```
### Python classes
# 基礎型別 / Enum -----------------------------------------------------------
from enum import Enum, auto
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Any

class DataflowType(Enum):
    WS = auto()
    OS = auto()
    IS = auto()
    RS = auto()

class WorkloadType(Enum):
    CONV2D = auto()
    GEMM = auto()
    MHA = auto()

# Workload 抽象與具體 ------------------------------------------------------
class Workload:
    """抽象工作負載：定義計算維度、張量形狀、訪問模式。"""
    workload_type: WorkloadType
    def ops(self) -> int: ...  # 總 MAC 數
    def footprint_bytes(self) -> Dict[str, int]: ...  # activation/weights
    def loop_nest(self) -> List[str]: ...  # 回圈層級 (e.g. N,C,H,W,K,R,S)

@dataclass
class Conv2DWorkload(Workload):
    N: int; C: int; H: int; W: int
    K: int; R: int; S: int; stride: int = 1; padding: int = 0
    def __post_init__(self): self.workload_type = WorkloadType.CONV2D
    # ...methods: ops(), footprint_bytes(), loop_nest()

@dataclass
class GEMMWorkload(Workload):
    M: int; N_: int; K: int
    def __post_init__(self): self.workload_type = WorkloadType.GEMM
    # 注意: N_ 用於避免覆蓋 N batch 符號

@dataclass
class MHAWorkload(Workload):
    B: int; Hh: int; S: int; Dh: int  # batch, heads, seq_len, head_dim
    def __post_init__(self): self.workload_type = WorkloadType.MHA
    # 可能拆解成 QK^T, Softmax, V 投影等子工作負載

# 硬體結構描述 --------------------------------------------------------------
@dataclass
class PEArrayConfig:
    rows: int
    cols: int
    arrays: int
    def total_pes(self) -> int: return self.rows * self.cols * self.arrays

@dataclass
class PortBandwidth:
    in_act: int  # bytes/cycle
    weight: int
    out_act: int

@dataclass
class MemoryConfig:
    onchip_bytes: int
    offchip_bytes: int
    bandwidth_bytes_per_cycle: int

@dataclass
class NoCConfig:
    bandwidth_bytes_per_cycle: int
    latency_cycles: int
    support_multicast: bool = True
    support_broadcast: bool = True

@dataclass
class HardwareConfig:
    pe_array: PEArrayConfig
    ports: PortBandwidth
    memory: MemoryConfig
    noc: NoCConfig

# 新增: DSE 參數空間 --------------------------------------------------------
@dataclass
class DSEParameterSpace:
    pe_rows: List[int]
    pe_cols: List[int]
    pe_arrays: List[int]
    sram_sizes_bytes: List[int]

    def enumerate(self) -> List[Tuple[int,int,int,int]]:
        combos = []
        for r in self.pe_rows:
            for c in self.pe_cols:
                for a in self.pe_arrays:
                    for s in self.sram_sizes_bytes:
                        combos.append((r,c,a,s))
        return combos

# Tiling / Mapping / Scheduling --------------------------------------------
@dataclass
class TileDimension:
    name: str
    size: int
    factor: int  # tile size

@dataclass
class TilingStrategy:
    dims: List[TileDimension]  # 每個回圈的 tile 方式
    def tile_volume(self) -> int: ...

# 新增: 階層式資料流設定
@dataclass
class HierarchicalDataflow:
    pe_level: DataflowType              # 單一 PE 內部 (例: WS)
    array_level: List[DataflowType]     # 在 PE array 空間層可同時包含多種 (例: [IS, OS])
    def describe(self) -> str:
        return f"PE={self.pe_level.name}, ARRAY={'+'.join([d.name for d in self.array_level])}"

@dataclass
class SpatialMapping:
    dataflow: DataflowType
    pe_utilization: float
    pe_assignment: Dict[str, Tuple[int, int, int]]  # dim -> (rows, cols, arrays)
    hierarchical: Optional[HierarchicalDataflow] = None  # 固定: HierarchicalDataflow(WS, [IS, OS])

@dataclass
class TemporalScheduleStep:
    id: int
    loop_indices: Dict[str, Tuple[int, int]]  # dim -> (start,end)
    cycles: int

@dataclass
class TemporalSchedule:
    steps: List[TemporalScheduleStep]
    def total_cycles(self) -> int: return sum(s.cycles for s in self.steps)

@dataclass
class DLBBlock:
    name: str
    capacity_bytes: int
    used_bytes: int = 0

@dataclass
class DLBManager:
    blocks: Dict[str, DLBBlock]
    def allocate(self, name: str, bytes_needed: int) -> bool: ...
    def release(self, name: str): ...

@dataclass
class MappingStrategy:
    workload: Workload
    tiling: TilingStrategy
    spatial: SpatialMapping
    schedule: TemporalSchedule
    dlb: DLBManager
    id: str

# 效能/能耗模型 -------------------------------------------------------------
@dataclass
class EstimationResult:
    latency_cycles: int
    throughput_ops_per_cycle: float
    energy_pJ: float
    area_mm2: float
    utilization: float

class PerformanceModel:
    def estimate(self, hw: HardwareConfig, mapping: MappingStrategy) -> EstimationResult:
        """根據計算/資料搬移/NoC/記憶體訪問估算延遲與能耗。"""
        ...

# 主分析器 ----------------------------------------------------------------
class AnalyticalModel:
    def __init__(self, hw: HardwareConfig, perf_model: PerformanceModel):
        self.hw = hw
        self.perf_model = perf_model

    # 新增: 簡單硬體空間探索 (使用固定階層式 dataflow)
    def explore_hw_space(self, dse: 'DSEParameterSpace') -> List[HardwareConfig]:
        configs = []
        for (r,c,a,s) in dse.enumerate():
            configs.append(HardwareConfig(
                pe_array=PEArrayConfig(rows=r, cols=c, arrays=a),
                ports=self.hw.ports,
                memory=MemoryConfig(onchip_bytes=s, offchip_bytes=self.hw.memory.offchip_bytes,
                                     bandwidth_bytes_per_cycle=self.hw.memory.bandwidth_bytes_per_cycle),
                noc=self.hw.noc
            ))
        return configs

    def explore_mappings(self, workload: Workload) -> List[MappingStrategy]:
        """產生候選 mapping (tiling + spatial + schedule + DLB) 集合。"""
        ...

    def select_best(self, workload: Workload, objective: str = "latency") -> Tuple[MappingStrategy, EstimationResult]:
        candidates = self.explore_mappings(workload)
        best: Optional[Tuple[MappingStrategy, EstimationResult]] = None
        for m in candidates:
            est = self.perf_model.estimate(self.hw, m)
            if not best or getattr(est, f"{objective}_cycles" if objective=="latency" else objective) < \
               getattr(best[1], f"{objective}_cycles" if objective=="latency" else objective):
                best = (m, est)
        return best
```
# 延伸: 可再加入 EnergyModel, AreaModel, AutoTuner, ConstraintChecker 等。
