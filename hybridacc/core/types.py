from enum import Enum, auto
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Any
import math

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------
class DataflowType(Enum):
    WS = auto()
    OS = auto()
    IS = auto()
    RS = auto()

class WorkloadType(Enum):
    CONV2D = auto()
    GEMM = auto()
    MHA = auto()

# ---------------------------------------------------------------------------
# Workload abstraction
# ---------------------------------------------------------------------------
class Workload:
    workload_type: WorkloadType
    def ops(self) -> int: ...
    def footprint_bytes(self) -> Dict[str, int]: ...
    def loop_nest(self) -> List[str]: ...

@dataclass
class Conv2DWorkload(Workload):
    N: int; C: int; H: int; W: int
    K: int; R: int; S: int; stride: int = 1; padding: int = 0
    dtype_bytes: int = 2  # fp16
    def __post_init__(self): self.workload_type = WorkloadType.CONV2D
    def out_shape(self) -> Tuple[int,int,int,int]:
        Ho = (self.H + 2*self.padding - self.R)//self.stride + 1
        Wo = (self.W + 2*self.padding - self.S)//self.stride + 1
        return (self.N, self.K, Ho, Wo)
    def ops(self) -> int:
        N,K,Ho,Wo = self.out_shape()
        return N * K * Ho * Wo * self.C * self.R * self.S
    def footprint_bytes(self) -> Dict[str,int]:
        N,K,Ho,Wo = self.out_shape()
        act_in = self.N * self.C * self.H * self.W * self.dtype_bytes
        act_out = N * K * Ho * Wo * self.dtype_bytes
        weight = self.K * self.C * self.R * self.S * self.dtype_bytes
        return {"input": act_in, "output": act_out, "weight": weight}
    def loop_nest(self) -> List[str]:
        return ["N","K","C","Ho","Wo","R","S"]

@dataclass
class GEMMWorkload(Workload):
    M: int; N: int; K: int
    dtype_bytes: int = 2
    def __post_init__(self): self.workload_type = WorkloadType.GEMM
    def ops(self) -> int:
        # 簡化：不計加法與乘法分離常數，僅 M*N*K*2 代表 MAC => 2 ops
        return 2 * self.M * self.N * self.K
    def footprint_bytes(self) -> Dict[str,int]:
        a = self.M * self.K * self.dtype_bytes
        b = self.K * self.N * self.dtype_bytes
        c = self.M * self.N * self.dtype_bytes
        return {"A": a, "B": b, "C": c}
    def loop_nest(self) -> List[str]:
        return ["M","N","K"]

@dataclass
class MHAWorkload(Workload):
    # Cross-/Self-Attention 通用：S_q 與 S_k 可不同；自注意力時 S_q=S_k
    B: int  # batch
    H: int  # heads
    S_q: int  # query length
    S_k: int  # key/value length
    D: int  # head dimension
    dtype_bytes: int = 2
    include_proj: bool = False  # 是否包含 Q/K/V/輸出線性投影
    def __post_init__(self): self.workload_type = WorkloadType.MHA
    def ops(self) -> int:
        # QK^T: 2 * B*H*S_q*S_k*D
        # softmax 近似: B*H*S_q*S_k
        # Attn*V: 2 * B*H*S_q*S_k*D
        base = 4 * self.B * self.H * self.S_q * self.S_k * self.D + self.B * self.H * self.S_q * self.S_k
        if self.include_proj:
            # Q,K,V linear projections + output: 4 * (B*seq*H*D*D) 以 MAC 計，乘加 => *2
            # 其中 seq 分別為 S_q (Q/Out) 與 S_k (K/V)
            base += 2 * ( # 兩次乘加
                (self.B * self.H * self.S_q * self.D * self.D) * 2  # Q + Out 各一
                + (self.B * self.H * self.S_k * self.D * self.D) * 2  # K + V 各一
            )
        return base
    def footprint_bytes(self) -> Dict[str,int]:
        # 近似：Q: B*H*S_q*D, K/V: 各 B*H*S_k*D, Attn: B*H*S_q*S_k, Output: B*H*S_q*D
        q = self.B * self.H * self.S_q * self.D * self.dtype_bytes
        k = self.B * self.H * self.S_k * self.D * self.dtype_bytes
        v = k
        out = q
        attn = self.B * self.H * self.S_q * self.S_k * self.dtype_bytes
        return {"Q": q, "K": k, "V": v, "Attn": attn, "Output": out}
    def loop_nest(self) -> List[str]:
        # 兩層 sequence (query,pos) * (key,pos)
        return ["B","H","S_q","S_k","D"]
    # 相容舊欄位：提供 S 屬性（預設回傳 S_q）。
    @property
    def S(self) -> int:
        return self.S_q

# ---------------------------------------------------------------------------
# Hardware / memory / interconnect
# ---------------------------------------------------------------------------
@dataclass
class PEArrayConfig:
    rows: int
    cols: int
    arrays: int
    macs_per_pe_per_cycle: int = 4  # 新增: 可配置每 PE 每 cycle MAC 數
    pipeline_eff: float = 0.8       # 新增: 可配置 pipeline 效率
    def total_pes(self) -> int: return self.rows * self.cols * self.arrays

@dataclass
class PortBandwidth:
    in_act: int
    weight: int
    out_act: int

@dataclass
class MemoryConfig:
    onchip_bytes: int
    offchip_bytes: int
    bandwidth_bytes_per_cycle: int = 0  # legacy aggregate BW (kept for backward compatibility)
    onchip_bandwidth_bytes_per_cycle: int = 0
    offchip_bandwidth_bytes_per_cycle: int = 0
    onchip_latency_cycles: int = 0
    offchip_latency_cycles: int = 0

@dataclass
class NoCConfig:
    bandwidth_bytes_per_cycle: int
    latency_cycles: int

@dataclass
class NonLinearUnitConfig:
    parallel_entries: int
    latency_per_entry: int
    # 產能報告: 每 row 估計 cycles = ceil(S / parallel_entries)*latency_per_entry

@dataclass
class PerfTuningConfig:
    eta_noc_parallel: float = 0.9
    eta_sram_parallel: float = 0.9
    overlap_policy: str = 'dram_plus_max'  # 'serial_all' | 'dram_plus_max' | 'max_all'
    include_transfer_energy: bool = True

@dataclass
class HardwareConfig:
    pe_array: PEArrayConfig
    ports: PortBandwidth
    memory: MemoryConfig
    noc: NoCConfig
    non_linear: NonLinearUnitConfig | None = None  # 新增: softmax / exp 等非線性單元
    perf: PerfTuningConfig | None = None           # 新增: 性能調校參數

# ---------------------------------------------------------------------------
# Mapping related
# ---------------------------------------------------------------------------
@dataclass
class TileDimension:
    name: str
    full: int
    tile: int
    num_tiles: int
    def __post_init__(self):
        if self.tile <= 0 or self.full <= 0:
            raise ValueError(f"Invalid tile dimension {self.name}: full={self.full}, tile={self.tile}")
        if self.full % self.tile != 0:
            # allow partial tile by rounding up when needed, but record num_tiles accordingly
            self.num_tiles = math.ceil(self.full / self.tile)
        else:
            self.num_tiles = self.full // self.tile if self.num_tiles == 0 else self.num_tiles

@dataclass
class TilingStrategy:
    dims: List[TileDimension]
    def tile_volume(self) -> int:
        v = 1
        for d in self.dims:
            v *= d.tile
        return v
    def tile_size_dict(self) -> Dict[str,int]:
        return {d.name: d.tile for d in self.dims}
    def full_size_dict(self) -> Dict[str,int]:
        return {d.name: d.full for d in self.dims}
    def num_tiles_dict(self) -> Dict[str,int]:
        # 修正：回傳所有維度的 num_tiles 對應
        return {d.name: d.num_tiles for d in self.dims}
    def total_tiles(self) -> int:
        t = 1
        for d in self.dims:
            t *= d.num_tiles
        return t
    # Backward compatibility (deprecated)
    def factor_dict(self) -> Dict[str,int]:
        return self.tile_size_dict()

@dataclass
class HierarchicalDataflow:
    pe_level: DataflowType
    array_level: List[DataflowType]
    def describe(self) -> str:
        return f"PE={self.pe_level.name}, ARRAY={'+'.join([d.name for d in self.array_level])}"

@dataclass
class SpatialMapping:
    dataflow: DataflowType
    pe_utilization: float
    pe_assignment: Dict[str, Tuple[int,int,int]]  # dim -> (rows, cols, arrays)
    hierarchical: Optional[HierarchicalDataflow] = None

@dataclass
class TemporalScheduleStep:
    id: int
    loop_indices: Dict[str, Tuple[int,int]]
    cycles: int

@dataclass
class TemporalSchedule:
    steps: List[TemporalScheduleStep]
    def total_cycles(self) -> int:
        return sum(s.cycles for s in self.steps)

@dataclass
class DLBBlock:
    name: str
    capacity_bytes: int
    used_bytes: int = 0

@dataclass
class DLBManager:
    blocks: Dict[str, DLBBlock]
    def allocate(self, name: str, bytes_needed: int) -> bool:
        b = self.blocks.get(name)
        if not b: return False
        if b.used_bytes + bytes_needed > b.capacity_bytes: return False
        b.used_bytes += bytes_needed
        return True
    def release(self, name: str):
        b = self.blocks.get(name)
        if b: b.used_bytes = 0

@dataclass
class MappingStrategy:
    workload: Workload
    tiling: TilingStrategy
    spatial: SpatialMapping
    schedule: TemporalSchedule
    dlb: DLBManager
    id: str
    metadata: Dict[str, Any] = field(default_factory=dict)

# ---------------------------------------------------------------------------
# Estimation result
# ---------------------------------------------------------------------------
@dataclass
class EstimationResult:
    latency_cycles: int
    throughput_ops_per_cycle: float
    energy_pJ: float
    area_mm2: float
    utilization: float
    compute_cycles: int = 0  # 新增: 純計算週期
    memory_cycles: int = 0   # 新增: 記憶體週期 (DRAM+NoC)
    details: Dict[str, float] = field(default_factory=dict)
