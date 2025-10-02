#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="$ROOT_DIR/outputs/conv2d_demo"
INPUT_JSON="$ROOT_DIR/examples/conv2d_example.json"

# 新增：支援腳本層級 --debug 參數，傳遞到 hybridacc 全域旗標
DEBUG_FLAG=()
for a in "$@"; do
  if [[ "$a" == "--debug" ]]; then DEBUG_FLAG=(--debug); fi
done

mkdir -p "$OUT_DIR"

echo "[1] 產生映射 (Conv2D)..."
hybridacc ${DEBUG_FLAG[@]:-} gen-mapping --input "$INPUT_JSON" --output-dir "$OUT_DIR" --progress --limit-mappings 80 || {
  echo "gen-mapping 失敗" >&2; exit 1; }

echo "[2] 挑選最佳 latency mapping..."
BEST_JSON=$(hybridacc ${DEBUG_FLAG[@]:-} pick-best --ir-dir "$OUT_DIR" --objective latency | grep '"chosen_mapping"' || true)
CHOSEN_ID=$(echo "$BEST_JSON" | sed -E 's/.*"chosen_mapping" *: *"([^"]+)".*/\1/')
if [ -z "$CHOSEN_ID" ]; then
  echo "找不到 mapping (可能 gen 失敗)" >&2; exit 1
fi
MAPPING_FILE="$OUT_DIR/$CHOSEN_ID.json"
echo "最佳 mapping: $CHOSEN_ID"

echo "[3] 匯出 C header..."
hybridacc ${DEBUG_FLAG[@]:-} dump-c-runtime --ir-file "$MAPPING_FILE" --out "$OUT_DIR/mapping_config.h"
[ -f "$OUT_DIR/mapping_config.h" ] && echo "已產生 header: $OUT_DIR/mapping_config.h"

echo "[4] 顯示 DRAM traffic (JSON)..."
hybridacc ${DEBUG_FLAG[@]:-} show-traffic --ir-file "$MAPPING_FILE" --percent --format text | sed -n '1,15p'

if command -v python >/dev/null 2>&1; then
  echo "[5] 解析 latency/throughput (Python quick check)"
  python - <<PY
import json,glob,os,sys
p='$OUT_DIR'
vals=[]
for f in glob.glob(os.path.join(p,'*.json')):
    if f.endswith('summary.json'): continue
    with open(f) as fh: ir=json.load(fh)
    perf=ir['performance']
    vals.append((perf['latency_cycles'],perf['throughput_ops_per_cycle'],os.path.basename(f)))
vals.sort()
print('最小 latency 前 5:')
for v in vals[:5]: print(v)
PY
fi

echo "[6] 繪製散佈圖 (throughput-latency)..."
PLOT_PNG="$OUT_DIR/scatter.png"
hybridacc ${DEBUG_FLAG[@]:-} plot-scatter -d "$OUT_DIR" --plot-output "$PLOT_PNG" --cmap viridis --pickbest || {
  echo "繪圖失敗：請確認已安裝 matplotlib (pip install matplotlib)" >&2; }
[ -f "$PLOT_PNG" ] && echo "散佈圖輸出：$PLOT_PNG"

echo "完成 Conv2D demo"
