# HybridAccAnalytical 使用者指南

## 專案概要
HybridAccAnalytical 是一個針對異質 / 可重構 AI 加速器 (例如含多維 PE 陣列、層級記憶體、NoC) 之工作負載 (Conv2D / GEMM / MHA) 進行：
1. 映射 (mapping) 方案產生
2. 週期 (latency) 與吞吐量估算
3. 記憶體 / NoC 流量與能量推估
4. 匯出 IR 與（選擇性）自動產生 C runtime header

重點特色：
- 抽象化工作負載 (Conv2D / GEMM / MHA)
- Tiling / Spatial Mapping / Temporal Schedule 基本模型
- Double Buffer 與 Load/Store 與 Compute 重疊 (overlap ratio) 參數化
- 能量模型 (MAC / SRAM / Off-Chip / NoC)
- 可擴充的 IR 匯出

## 目錄結構
```
hybridacc/
  analysis/      計算週期與記憶體流量分析
  cli/           CLI 入口 (hybridacc 指令對應 hybridacc.cli.main:main)
  core/          型別與核心資料結構
  cost/          效能 / 能量 / 面積模型
  ir/            IR 匯出與 schema
  mapping/       映射產生器
  validation/    約束檢查
examples/        範例輸入 JSON
scripts/         Demo 與環境管理腳本
```

## 安裝與環境
### 使用 uv (推薦)
1. 安裝 uv (若尚未安裝)：
```
curl -Ls https://astral.sh/uv/install.sh | sh
```
2. 建立 / 同步虛擬環境：
```
./scripts/setup_uv.sh      # 建立 .venv 並安裝 (含 dev 依賴)
./scripts/update_uv.sh     # 更新依賴 (重新同步)
```
3. 使用：
```
source .venv/bin/activate
hybridacc -h
```

### 使用傳統 venv + pip
```
python -m venv .venv
source .venv/bin/activate  # macOS / Linux
pip install -e .[dev]
```
執行 CLI：
```
hybridacc -h
```

## 範例輸入 (Conv2D)
檔案：examples/conv2d_example.json
```json
{
  "hardware": {
    "pe_array": {"rows": 8, "cols": 8, "arrays": 1},
    "ports": {"in_act": 32, "weight": 32, "out_act": 32},
    "memory": {"onchip_bytes": 262144, "offchip_bytes": 2147483648, "bandwidth_bytes_per_cycle": 256},
    "noc": {"bandwidth_bytes_per_cycle": 512, "latency_cycles": 5, "support_multicast": true, "support_broadcast": true}
  },
  "workload": {
    "type": "CONV2D",
    "N": 1, "C": 64, "H": 56, "W": 56,
    "K": 64, "R": 3, "S": 3,
    "stride": 1, "padding": 1,
    "dtype_bytes": 2
  }
}
```

## 產生 Mapping 與 IR
```
hybridacc gen-mapping \
  -i examples/conv2d_example.json \
  -o outputs/conv2d \
  --overlap-ratio 0.8
```
參數說明：
- --no-double-buffer ：停用 double buffer（預設啟用）
- --overlap-ratio    ：0~1 之間，代表 tile load/store 與 compute 可被隱藏 (overlap) 的比例

產出：
- outputs/conv2d/<mapping_id>.json ：含 mapping / performance / traffic 詳細資訊
- outputs/conv2d/summary.json     ：所有 mapping 的摘要 (latency / energy / throughput)

## 選擇最佳 Mapping
```
hybridacc pick-best -d outputs/conv2d -obj latency
hybridacc pick-best -d outputs/conv2d -obj energy
hybridacc pick-best -d outputs/conv2d -obj throughput
```

## 匯出 C Runtime Header
```
hybridacc dump-c-runtime -f outputs/conv2d/<mapping_id>.json -o mapping_config.h
```

## 效能模型摘要
核心計算：
- 有效 PE 數 = spatial mapping 利用率 * PE 陣列大小
- 每 PE 每 cycle MAC 數 (內建常數) * pipeline 效率 -> macs_per_cycle
- Tile compute cycles = ceil(tile_ops / macs_per_cycle)
- 記憶體 / NoC 以 bytes / (bandwidth_bytes_per_cycle) 轉換為 cycles
- Double buffer：第一個 tile 有 load + compute，steady state 取 max(compute, (load/store)*(1-overlap_ratio))
- 無 double buffer：tile 內用 overlap_ratio 隱藏部分 load/store

能量模型：
- E_mac = ops * E_mac_pJ
- E_offchip / E_sram / E_noc 以 total_*_bytes * 對應 pJ/byte
- 面積 = #PE * AREA_PER_PE + onchip_SRAM_bytes * AREA_PER_SRAM_BYTE

## Scripts 範例
scripts/ 內提供：
- demo_conv2d.sh ：Conv2D 映射 + 最佳 latency + 生成 header
- demo_gemm.sh    ：GEMM 映射 + 最佳 throughput + 生成 header
- demo_mha.sh     ：MHA 映射 + 最佳 energy + 生成 header
- setup_uv.sh     ：使用 uv 建立並安裝環境 (.venv)
- update_uv.sh    ：重新同步 / 更新依賴
執行前：
```
chmod +x scripts/*.sh
./scripts/setup_uv.sh   # 若使用 uv
./scripts/demo_conv2d.sh
```

## 擴充指引
1. 新增 Workload：
   - 在 core/types.py 新增 dataclass 並實作 ops() / footprint_bytes() / loop_nest()
2. 新增資料流型態：擴充 DataflowType Enum，並在 mapping 生成器與分析模組支援
3. 效能/能量模型改進：調整 cost/performance.py 或 constants
4. 匯出格式：修改 ir/exporter.py 以加入自訂欄位

## 常見問題
Q: overlap-ratio 超出 0~1 會怎樣？
A: CLI 會自動 clamp 並顯示警告。

Q: 缺少第三方依賴嗎？
A: 目前無；可自行加入 (更新 pyproject.toml)。

## 授權
(請在此填入專案授權，例如 MIT / Apache-2.0)

## 貢獻
歡迎透過 PR / Issue 回饋。
