# Changelog

所有顯著版本變更會記錄於此。

## [0.3.1] - 2025-09-23
### 新增
- PerformanceModel 在估算時於 EstimationResult.details 增添 `traffic`，避免 exporter 重複計算記憶體流量。
- ir/exporter 改為若偵測 `est.details['traffic']` 直接使用，減少 DSE 大量映射時之重複分析開銷。
- CLI: `dse-pe-array` 新增 `--max-pes` 參數，可限制 `rows*cols*arrays` 不得超過指定值，縮小設計空間。
- scripts/dse_pe_array.sh 新增 `-x / --max-pes` 參數與使用說明。

### 變更
- README 增補「設計空間探索 (PE Array DSE)」章節與 `--max-pes` 使用範例。
- DSE 流程在超出 PE 上限時以 debug 訊息標示跳過，不產生輸出資料夾。

### 修正
- 避免 exporter 重複呼叫 MemoryTrafficEstimator 時可能造成的效能浪費（尤其在大規模 DSE）。

### 相容性
- 與 0.3.0 IR schema 相容；未更動 schema version（仍為 0.3）。
- 下游若依賴自行重新估算 traffic 的流程，可改讀 `est.details['traffic']` 以節省時間。

---

## [0.3.0] - 2025-09-21
### 新增
- IR schema v0.3：新增 performance.compute_cycles / performance.memory_cycles / (可選) memory_cycles_breakdown。
- traffic 區塊全面前綴分類：DRAM_*, SRAM_*, NoC_*，並提供 total_DRAM_bytes, total_SRAM_read_bytes, total_SRAM_write_bytes, total_NoC_bytes 聚合欄位。
- 新增 DRAM 讀寫細分欄位（可選）：
  - DRAM_weight_read_bytes / DRAM_weight_write_bytes
  - DRAM_input_read_bytes / DRAM_input_write_bytes
  - DRAM_output_read_bytes / DRAM_output_write_bytes
  聚合欄位維持：DRAM_weight_bytes / DRAM_input_bytes / DRAM_output_bytes（= read + write），total_DRAM_bytes 相容舊用法。
- pe_bindings_summary：提供精簡綁定摘要（summary / rows / cols / arrays / tiles）。
- README 新增「已移除參數 (v0.3)」章節與「DRAM 流量細分」章節。

### 變更
- latency_cycles 由 max(compute_cycles, memory_cycles) + 排程開銷組成（模型內隱含管線/重疊）。
- OI (Roofline) 計算改用 traffic.total_DRAM_bytes 作為 Byte 分母。
- 計算 / 記憶體臨界路徑拆分，便於瓶頸分析。
- memory_cycles_breakdown 現可包含細分 DRAM_*_read / DRAM_*_write 週期，有助定位讀寫瓶頸。

### 移除
- JSON: hardware.noc.support_multicast（預設視為支援，多播行為納入 NoC 模型）。
- CLI 參數：--overlap-ratio, --no-double-buffer（重疊/雙緩衝行為改由模型自動推估）。
- 舊 IR 欄位：memory_tiles、bytes_offchip / offchip_bytes / total_offchip_bytes、bytes_noc、bytes_sram_read、bytes_sram_write、double_buffer、overlap_load_store_ratio、weight_broadcast_factor。
- 不再提供舊欄位別名；下游需改讀新 traffic 前綴欄位。

### 修正
- 匯出工具移除對已棄用欄位的輸出。
- 範例與腳本同步清理棄用欄位與參數。

### 遷移指南摘要
1. 重新產生所有 IR（舊版本產出與 v0.3 不相容）。
2. 若腳本讀取 offchip_bytes => 改用 traffic.total_DRAM_bytes。
3. 若腳本依賴 overlap/double buffer 參數 => 移除；改用 performance.compute_cycles / memory_cycles 分析瓶頸。
4. 若需要流量分解 => 使用新前綴欄位 (DRAM_*, SRAM_*, NoC_*)；若要細分 DRAM 讀寫 => 使用 *_read_bytes / *_write_bytes。
5. 若需要原 multicast 邏輯 => 現在視為一律啟用；必要時可在未來版本加入 NoC 能力標誌擴充。

---

## [0.2.x] - 2025-??-?? (未完整記錄)
- 舊版使用 overlap-ratio / double buffer 參數手動調整重疊。
- traffic 欄位未分前綴、僅提供總合與部分 SRAM/NoC 統計。

## 格式說明
- 日期格式：YYYY-MM-DD
- 版本遵循語意化版本（SemVer）規則（本專案仍處於 0.x 快速演進階段，破壞式更新可能頻繁出現）。
