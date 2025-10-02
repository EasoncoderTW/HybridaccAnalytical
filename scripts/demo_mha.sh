#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="$ROOT_DIR/outputs/mha_demo"
INPUT_JSON="$ROOT_DIR/examples/mha_example.json"

# 新增：支援腳本層級 --debug，傳遞給 hybridacc 全域參數
DEBUG_FLAG=()
for a in "$@"; do
  if [[ "$a" == "--debug" ]]; then DEBUG_FLAG=(--debug); fi
done

if [ ! -f "$INPUT_JSON" ]; then
  echo "找不到 MHA 範例 JSON: $INPUT_JSON" >&2; exit 1
fi

mkdir -p "$OUT_DIR"

echo "[1] 產生映射 (MHA)..."
hybridacc ${DEBUG_FLAG[@]:-} gen-mapping --input "$INPUT_JSON" --output-dir "$OUT_DIR" --limit-mappings 70 || { echo "gen-mapping 失敗" >&2; exit 1; }

echo "[2] 選擇最佳 latency mapping..."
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

echo "[4] 顯示 DRAM traffic (CSV)..."
hybridacc ${DEBUG_FLAG[@]:-} show-traffic --ir-file "$MAPPING_FILE" --format csv | sed -n '1,3p'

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

echo "完成 MHA demo"
