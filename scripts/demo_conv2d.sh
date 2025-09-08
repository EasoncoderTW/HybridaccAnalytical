#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="$ROOT_DIR/outputs/conv2d_demo"
INPUT_JSON="$ROOT_DIR/examples/conv2d_example.json"

if [ ! -f "$INPUT_JSON" ]; then
  cat > "$INPUT_JSON" <<'EOF'
{
  "hardware": {
    "pe_array": {"rows": 8, "cols": 8, "arrays": 1},
    "ports": {"in_act": 32, "weight": 32, "out_act": 32},
    "memory": {"onchip_bytes": 262144, "offchip_bytes": 1073741824, "bandwidth_bytes_per_cycle": 256},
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
EOF
fi

mkdir -p "$OUT_DIR"

echo "[1] 產生映射..."
python -m cli.main gen-mapping -i "$INPUT_JSON" -o "$OUT_DIR" --overlap-ratio 0.8

echo "[2] 挑選最佳 latency mapping..."
BEST_JSON=$(python -m cli.main pick-best -d "$OUT_DIR" -obj latency | grep '"chosen_mapping"' || true)
CHOSEN_ID=$(echo "$BEST_JSON" | sed -E 's/.*"chosen_mapping" *: *"([^"]+)".*/\1/')
if [ -z "$CHOSEN_ID" ]; then
  echo "找不到 mapping (可能 gen 失敗)" >&2; exit 1
fi

MAPPING_FILE="$OUT_DIR/$CHOSEN_ID.json"
echo "最佳 mapping: $CHOSEN_ID"

echo "[3] 匯出 C header..."
python -m cli.main dump-c-runtime -f "$MAPPING_FILE" -o "$OUT_DIR/mapping_config.h"
echo "完成，輸出位於 $OUT_DIR"
