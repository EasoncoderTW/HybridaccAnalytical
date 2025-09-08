#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="$ROOT_DIR/outputs/mha_demo"
INPUT_JSON="$ROOT_DIR/examples/mha_example.json"

if [ ! -f "$INPUT_JSON" ]; then
  cat > "$INPUT_JSON" <<'EOF'
{
  "hardware": {
    "pe_array": {"rows": 32, "cols": 16, "arrays": 1},
    "ports": {"in_act": 128, "weight": 128, "out_act": 128},
    "memory": {"onchip_bytes": 1048576, "offchip_bytes": 4294967296, "bandwidth_bytes_per_cycle": 1024},
    "noc": {"bandwidth_bytes_per_cycle": 2048, "latency_cycles": 6, "support_multicast": true, "support_broadcast": true}
  },
  "workload": {
    "type": "MHA",
    "B": 1, "H": 8, "S": 512, "D": 64,
    "dtype_bytes": 2,
    "include_proj": false
  }
}
EOF
fi

mkdir -p "$OUT_DIR"

echo "[1] 產生映射 (MHA)..."
python -m cli.main gen-mapping -i "$INPUT_JSON" -o "$OUT_DIR" --overlap-ratio 0.9

echo "[2] 選擇最佳 energy mapping..."
BEST_JSON=$(python -m cli.main pick-best -d "$OUT_DIR" -obj energy | grep '"chosen_mapping"' || true)
CHOSEN_ID=$(echo "$BEST_JSON" | sed -E 's/.*"chosen_mapping" *: *"([^"]+)".*/\1/')
if [ -z "$CHOSEN_ID" ]; then
  echo "找不到 mapping (可能 gen 失敗)" >&2; exit 1
fi
MAPPING_FILE="$OUT_DIR/$CHOSEN_ID.json"
echo "最佳 mapping: $CHOSEN_ID"

echo "[3] 匯出 C header..."
python -m cli.main dump-c-runtime -f "$MAPPING_FILE" -o "$OUT_DIR/mapping_config.h"
echo "完成，輸出位於 $OUT_DIR"
