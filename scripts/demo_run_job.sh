#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JOB_JSON="$ROOT_DIR/examples/job_dse.json"
OUT_DIR="$ROOT_DIR/outputs/job_dse"

# 支援 --debug：轉傳給 hybridacc 全域旗標
DEBUG_FLAG=()
for a in "$@"; do
  if [[ "$a" == "--debug" ]]; then DEBUG_FLAG=(--debug); fi
done

if [ ! -f "$JOB_JSON" ]; then
  echo "找不到 job JSON: $JOB_JSON" >&2; exit 1
fi

mkdir -p "$OUT_DIR"

echo "[1] 執行 run-job ..."
hybridacc ${DEBUG_FLAG[@]:-} run-job --file "$JOB_JSON" || { echo "run-job 執行失敗" >&2; exit 1; }

echo "[2] 列出硬體子資料夾 (最多 5 個)"
find "$OUT_DIR" -maxdepth 1 -type d -name 'r*' | head -n 5

echo "[3] 隨機挑一個硬體組態的 agg_summary.json (若存在)"
CFG_DIR=$(find "$OUT_DIR" -maxdepth 1 -type d -name 'r*' | head -n 1 || true)
if [ -n "$CFG_DIR" ] && [ -f "$CFG_DIR/agg_summary.json" ]; then
  sed -n '1,40p' "$CFG_DIR/agg_summary.json"
else
  echo "未找到 agg_summary.json" >&2
fi

echo "[4] 顯示產生的 PNG (檔案存在性)"
ls -lh "$OUT_DIR"/*.png 2>/dev/null || echo "尚未產生圖檔或 job 未要求圖表"

echo "run-job demo 完成"