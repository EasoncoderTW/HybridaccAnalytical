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
- 記憶體 / NoC 流量分解 (DRAM / SRAM / NoC) 與 reuse 分析
- 能量模型 (MAC / SRAM / DRAM / NoC)
- 可擴充 IR (v0.3) 與 schema 驗證 (新增 compute_cycles / memory_cycles / traffic 細分)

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
    "noc": {"bandwidth_bytes_per_cycle": 512, "latency_cycles": 5}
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

> 備註：自 v0.3 起不再需要 `support_multicast` 欄位，系統預設視為支援 multicast。

## 產生 Mapping 與 IR (IR 0.3)
```
hybridacc gen-mapping \
  --input examples/conv2d_example.json \
  --output-dir outputs/conv2d
```
產出：
- outputs/conv2d/<mapping_id>.json ：含 mapping / performance / traffic 詳細資訊 (IR 0.3)
- outputs/conv2d/summary.json     ：所有 mapping 的摘要 (latency / energy / throughput)

## 選擇最佳 Mapping
```
hybridacc pick-best --ir-dir outputs/conv2d --objective latency
hybridacc pick-best --ir-dir outputs/conv2d --objective energy
hybridacc pick-best --ir-dir outputs/conv2d --objective throughput
```

## 匯出 C Runtime Header
```
hybridacc dump-c-runtime --ir-file outputs/conv2d/<mapping_id>.json --out mapping_config.h
```

## 顯示 DRAM / 記憶體流量
```
# text (預設)
hybridacc show-traffic --ir-file outputs/conv2d/<mapping_id>.json --percent
# csv
ybridacc show-traffic --ir-file outputs/conv2d/<mapping_id>.json --format csv
# json
ybridacc show-traffic --ir-file outputs/conv2d/<mapping_id>.json --format json | jq '.'
```

## 多工作負載 / 多硬體輸入格式
examples/workloads_multi.json：
```json
{
  "workloads": [
    {"id":"conv_small","type":"CONV2D","N":1,"C":32,"H":56,"W":56,"K":64,"R":3,"S":3,"stride":1,"padding":1,"dtype_bytes":2},
    {"id":"gemm_mid","type":"GEMM","M":512,"N":512,"K":512,"dtype_bytes":2},
    {"id":"mha_tiny","type":"MHA","B":1,"H":4,"S":128,"D":64,"include_proj":true,"dtype_bytes":2}
  ]
}
```
examples/hardwares_multi.json：
```json
{
  "hardwares": [
    {"id":"tiny","hardware":{"pe_array":{"rows":8,"cols":8,"arrays":1},"memory":{"onchip_bytes":262144,"offchip_bytes":2147483648,"bandwidth_bytes_per_cycle":256},"noc":{"bandwidth_bytes_per_cycle":512,"latency_cycles":5}}},
    {"id":"wider","hardware":{"pe_array":{"rows":8,"cols":16,"arrays":1},"memory":{"onchip_bytes":524288,"offchip_bytes":2147483648,"bandwidth_bytes_per_cycle":512},"noc":{"bandwidth_bytes_per_cycle":1024,"latency_cycles":5}}},
    {"id":"deep_array","hardware":{"pe_array":{"rows":16,"cols":16,"arrays":2},"memory":{"onchip_bytes":1048576,"offchip_bytes":4294967296,"bandwidth_bytes_per_cycle":1024},"noc":{"bandwidth_bytes_per_cycle":2048,"latency_cycles":6}}}
  ]
}
```

## run-job (集中式批次執行)
建立 job 檔 examples/job_dse.json：
```json
{
  "command": "dse-pe-array",
  "input": "examples/conv2d_example.json",
  "workloads": "examples/workloads_multi.json",
  "hardwares": "examples/hardwares_multi.json",
  "out_root": "outputs/job_dse",
  "plot_output": "outputs/job_dse/dse.png",
  "objective": "latency",
  "limit_mappings": 30,
  "progress": true,
  "eta_noc": 0.9,
  "eta_sram": 0.9,
  "overlap_policy": "dram_overlap",
  "include_transfer_energy": true
}
```
執行：
```
hybridacc run-job --file examples/job_dse.json
```
此命令會組裝等價於一組 dse-pe-array 參數並執行，適合 CI 或多次重複試驗。

## overlap-policy 新別名與能量旗標
效能調校可用：
```
--eta-noc <float>
--eta-sram <float>
--overlap-policy {serial_all,dram_plus_max,max_all,serial,dram_overlap,full_overlap}
--include-transfer-energy / --no-include-transfer-energy
```
別名對應：
- serial -> serial_all
- dram_overlap -> dram_plus_max
- full_overlap -> max_all
能量：`--include-transfer-energy` 與 `--no-include-transfer-energy` 互斥；未指定預設包含。

## GEMM / MHA 範例
GEMM 輸入：examples/gemm_example.json
```json
{
  "hardware": {"pe_array": {"rows": 8, "cols": 8, "arrays": 1}, "memory": {"onchip_bytes": 262144, "offchip_bytes": 2147483648, "bandwidth_bytes_per_cycle": 256}, "noc": {"bandwidth_bytes_per_cycle": 512, "latency_cycles": 5}},
  "workload": {"type": "GEMM", "M": 512, "N": 512, "K": 512, "dtype_bytes": 2}
}
```
執行：
```
hybridacc gen-mapping -i examples/gemm_example.json -o outputs/gemm_demo
```

MHA 輸入：examples/mha_example.json
```json
{
  "hardware": {"pe_array": {"rows": 8, "cols": 8, "arrays": 1}, "memory": {"onchip_bytes": 524288, "offchip_bytes": 2147483648, "bandwidth_bytes_per_cycle": 256}, "noc": {"bandwidth_bytes_per_cycle": 512, "latency_cycles": 7}},
  "workload": {"type": "MHA", "B": 1, "H": 8, "S": 128, "D": 64, "include_proj": true, "dtype_bytes": 2}
}
```
執行：
```
hybridacc gen-mapping -i examples/mha_example.json -o outputs/mha_demo
```

## IR 0.3 遷移說明
IR 版本已升級至 0.3，主要變更如下：

新增 / 重構：
- traffic 欄位全面改為前綴分類：
  - DRAM_*: DRAM_weight_bytes, DRAM_input_bytes, DRAM_output_bytes
  - SRAM_*: SRAM_weight_read_bytes, SRAM_weight_write_bytes, SRAM_input_read_bytes, SRAM_input_write_bytes, SRAM_psum_read_bytes, SRAM_psum_write_bytes, SRAM_output_read_bytes, SRAM_output_write_bytes
  - NoC_* : NoC_weight_bytes, NoC_input_bytes, NoC_output_bytes
  - 彙總：total_DRAM_bytes, total_SRAM_read_bytes, total_SRAM_write_bytes, total_NoC_bytes
- performance 新增：compute_cycles, memory_cycles, memory_cycles_breakdown (若有)
- pe_bindings_summary 簡化為：{ summary, rows, cols, arrays, tiles }

移除 (不再輸出)：
- memory_tiles (舊 tile bytes 區塊)
- bytes_offchip / offchip_bytes / total_offchip_bytes
- bytes_noc / bytes_sram_read / bytes_sram_write
- double_buffer / overlap_load_store_ratio / weight_broadcast_factor (模型改為直接給出 memory_cycles)

行為調整：
- OI (Roofline) 計算改用 total_DRAM_bytes 作為 Byte 分母。
- 不再提供 CLI 層級的 --overlap-ratio 或 --no-double-buffer 參數；隱藏/重疊策略內嵌於效能模型並由 compute_cycles / memory_cycles 直接反映。

相容性：
- 既有依賴舊欄位的下游工具需改讀新欄位；未提供舊欄位別名。
- schema.json 的 ir_version 現為 0.3；compatible_min / max 同為 0.3。

更新建議步驟：
1. 重新產生 IR：刪除舊輸出資料夾後重新執行 gen-mapping。
2. 若下游腳本使用 offchip_bytes 等欄位，改為 total_DRAM_bytes。
3. Roofline 或 OI 評估：改讀 traffic.total_DRAM_bytes。
4. 若需區分 SRAM read/write，直接使用 total_SRAM_read_bytes 與 total_SRAM_write_bytes；若需更細粒度，使用各 SRAM_*_*_bytes。
5. 利用 performance.compute_cycles 與 performance.memory_cycles 做 pipeline/瓶頸分析。

## DRAM 流量細分 (v0.3 追加)
為分析讀寫瓶頸，新增下列欄位（非必填，存在時代表細分）：
- DRAM_weight_read_bytes / DRAM_weight_write_bytes
- DRAM_input_read_bytes / DRAM_input_write_bytes
- DRAM_output_read_bytes / DRAM_output_write_bytes

聚合欄位仍維持：DRAM_weight_bytes / DRAM_input_bytes / DRAM_output_bytes
且滿足：
- DRAM_weight_bytes = read + write
- DRAM_input_bytes  = read + write
- DRAM_output_bytes = read + write

total_DRAM_bytes = 三個聚合欄位總和（相容舊用法）。

## 效能模型摘要 (更新)
核心計算：
- compute_cycles：由 tile ops / (有效 MAC 吞吐) 累積
- memory_cycles：整體資料搬運臨界路徑，取代舊式 double buffering / overlap ratio 手動參數
- latency_cycles ≈ max(compute_cycles, memory_cycles)（加上排程與啟動/收尾）
- throughput_ops_per_cycle = ops / latency_cycles
- 能量：拆分 MAC / DRAM / SRAM / NoC（公式保持）

## Schema 驗證教學
若需在 CI / 下游工具驗證 IR 是否符合 schema.json：
1. 安裝 jsonschema：
```
pip install jsonschema
```
2. 驗證範例 (Python)：
```python
import json, pathlib
from jsonschema import validate
schema = json.loads(pathlib.Path('hybridacc/ir/schema.json').read_text())
for p in pathlib.Path('outputs/conv2d_demo').glob('*.json'):
    ir = json.loads(p.read_text())
    validate(ir, schema)
print('OK')
```
3. 若需忽略某些新增欄位，可在載入後先移除再驗證。

## Roofline 圖示產生教學
以 Python 直接呼叫 API：
```python
from hybridacc.plot.scatter import roofline_across_dirs
# 假設有多組硬體搜尋結果資料夾 (各內含多個 workload 子資料夾 / IR)
result = roofline_across_dirs(
    ir_dirs=[
        'outputs/dse_pe_array/case_r8c8a1',
        'outputs/dse_pe_array/case_r8c16a1',
        'outputs/dse_pe_array/case_r16c16a1'
    ],
    labels=['r8c8','r8c16','r16c16'],
    out='outputs/roofline.png',
    title='PE Array Sweep Roofline',
    show=False
)
print(result)
```
要點：
- OI = workload.ops / traffic.total_DRAM_bytes
- P_peak = total_pes (1 PE = 1 FLOP/cycle 假設)
- BW = hardware.memory.bandwidth_bytes_per_cycle
- y = min(P_peak, BW * OI)

若需 CLI 版，可自行撰寫簡易指令包裝：
```bash
python - <<'PY'
from hybridacc.plot.scatter import roofline_across_dirs
import sys
roofline_across_dirs(sys.argv[1:-1], out=sys.argv[-1], title='Roofline')
PY outputs/dse_pe_array/case_r8c8a1 outputs/dse_pe_array/case_r8c16a1 outputs/dse_pe_array/case_r16c16a1 outputs/roofline.png
```

## Scripts 範例 (更新)
scripts/ 內提供：
- demo_conv2d.sh  (更新：使用 --input / --output-dir / --objective / --plot-output / show-traffic)
- demo_gemm.sh     (更新：throughput 目標 + traffic 百分比)
- demo_mha.sh      (更新：energy 目標 + CSV traffic)
- demo_run_job.sh  (新增：run-job 批次示例)
- dse_pe_array.sh  (DSE 掃描輔助腳本，支援 --max-pes)
- setup_uv.sh / update_uv.sh

執行示例：
```
./scripts/demo_conv2d.sh
./scripts/demo_gemm.sh
./scripts/demo_mha.sh
./scripts/demo_run_job.sh
```

## 設計空間探索 (PE Array DSE) 新增 --max-pes 支援
自 v0.3 起提供 `dse-pe-array` 子指令，用於掃描不同 PE 陣列組態 (rows/cols/arrays) 並對單一或多個 workloads 做聚合分析。v0.3.1 新增 `--max-pes` 用來限制總 PE 數量 (rows*cols*arrays) 不超過指定上限，避免設計空間爆炸。

指令說明 (節錄)：
```
hybridacc dse-pe-array --input <input.json> --output-dir <out_root> \
  --rows 8 16 32 --cols 8 16 32 --arrays 1 2 \
  --workload-set examples/workload_sets/resnet50_800x800x3.json \
  --objective latency --plot-mode util-latency --plot-output outputs/dse.png \
  --max-pes 4096
```
主要參數：
- --rows / --cols / --arrays：掃描列表；未提供則使用 base hardware。
- --workload-set：提供多 workload JSON，對每個硬體組態挑出該 objective 最佳 mapping，再做聚合統計。
- --objective：latency / energy / throughput 擇優。
- --plot-mode：throughput-latency | util-latency | box | roofline。
- --max-pes：新增，上限 (rows*cols*arrays)。超過會被跳過並於 debug log 顯示。
- --plot-only：不重跑估算，直接從現有輸出重繪。

輸出結構 (out-root)：
```
out-root/
  r8c8a1/
    <workload_id>/  # 每個 workload 的 IR / summary.json
    agg_summary.json
  r8c16a1/
  ...
```
`agg_summary.json` 內含：
- per_workload_best：每個 workload 針對目標 (objective) 的最佳 mapping 摘要
- stats：latency / utilization 平均與變異數

腳本輔助：
```
./scripts/dse_pe_array.sh --input examples/conv2d_example.json \
  --workloads examples/workload_sets/resnet50_800x800x3.json \
  --rows "8 16 32" --cols "8 16 32" --arrays "1 2" --max-pes 4096 \
  --objective latency --plot-mode util-latency --plot-output outputs/dse_pe_array/dse.png
```
或一次產全部圖：
```
./scripts/dse_pe_array.sh --input examples/conv2d_example.json \
  --workloads examples/workload_sets/resnet50_800x800x3.json \
  --rows "8 16 32" --cols "8 16 32" --arrays "1 2" --max-pes 4096 \
  --all --plot-output outputs/dse_pe_array/dse.png
```
產出 *_util / *_thr / *_box / *_roofline 四張圖。

## 擴充指引
1. 新增 Workload：
   - 在 core/types.py 新增 dataclass 並實作 ops() / footprint_bytes() / loop_nest()
2. 新增資料流型態：擴充 DataflowType Enum，並在 mapping 生成器與分析模組支援
3. 效能/能量模型改進：調整 cost/performance.py 或 constants
4. 匯出格式：修改 ir/exporter.py 以加入自訂欄位

## 常見問題 (更新節錄)
Q: 為什麼找不到 --overlap-ratio？
A: 0.3 移除。重疊由模型自動推估並反映為 memory_cycles。

Q: 如何取得 DRAM vs SRAM vs NoC traffic？
A: 讀取 traffic.* 前綴分類與 total_* 聚合欄位。

Q: pe_bindings_summary 為何不再列出所有 PE？
A: 為降低 IR 體積改為摘要格式，可自行在 mapping 與 tiling/spatial 邏輯重建細節。

## 已移除 / 棄用參數 (補充)
新參數與替換：
- --input 取代 -i (仍保留短參)；--output-dir 取代 -o / --out-dir
- --objective 取代 -obj (仍保留 -obj 短暫支援期間)  ※ 若仍使用 -obj 可能顯示警告
- --plot-output 取代 -o (plot-scatter 內) 避免與全域輸出目錄混淆

## 效能調校參數 (Perf Tuning Config)
自 v0.3.1 起可在硬體 JSON `hardware.perf` 指定下列欄位，或用 CLI 參數覆寫：
```jsonc
"perf": {
  "eta_noc_parallel": 0.9,              // NoC 併行效率 (0~1)
  "eta_sram_parallel": 0.9,             // SRAM 併行效率 (0~1)
  "overlap_policy": "dram_plus_max",   // serial_all | dram_plus_max | max_all
  "include_transfer_energy": true       // 是否計入 MHA softmax 前後中間矩陣搬移能量
}
```
CLI 覆寫參數：
- gen-mapping / dse-pe-array:
  - `--eta-noc <float>`
  - `--eta-sram <float>`
  - `--overlap-policy {serial_all,dram_plus_max,max_all}`
  - `--no-transfer-energy`  (將 include_transfer_energy 設為 false)

Performance 區塊新增欄位 (若模型可推導)：
- dram_cycles / noc_cycles / sram_cycles
- memory_overlap_policy
- effective_bandwidth: { noc_effective_bytes_per_cycle, sram_effective_bytes_per_cycle, ... }
- parallel_efficiency: { eta_noc_parallel, eta_sram_parallel, noc_parallel_arrays_used }
- energy_breakdown: { mac, dram, sram, noc_total, noc_main, noc_transfer }

分析指引：
- memory_cycles 與 compute_cycles 對照，辨識瓶頸
- 若 memory_overlap_policy = dram_plus_max，實際總 memory_cycles = dram_cycles + max(noc_cycles, sram_cycles)
- 平行效率顯示實際生效的多 array 併行比例，可調整 eta_* 做敏感度分析

## 授權
(請在此填入專案授權，例如 MIT / Apache-2.0)

## 貢獻
歡迎透過 PR / Issue 回饋。
