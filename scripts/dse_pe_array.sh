#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
DSE for PE-array parameters (rows, cols, arrays) and plot aggregated results.

Options:
  -i, --input PATH           Input JSON (base hardware; workload ignored if --workloads given).
                             Default: examples/conv2d_example.json
  -w, --workloads PATH       Workload set JSON. Default: examples/workload_sets/resnet50_800x800x3.json
  -o, --output-root DIR         Output root directory for DSE results.   Default: outputs/dse_pe_array
  -p, --plot-output PATH        Output image path base. Default: <out-root>/dse_scatter.png
  -m, --plot-mode MODE       Plot mode: throughput-latency | util-latency | box | roofline | roofline-multilevel.
                             Default: util-latency
  -A, --all-plots            Generate all plots (util/thr/box/roofline/roofline-multilevel) using existing results.
  -r, --rows "LIST"          Rows list (space-separated in quotes), e.g. "4 7 8"
  -c, --cols "LIST"          Cols list (space-separated in quotes), e.g. "8 16"
  -a, --arrays "LIST"        Arrays list (space-separated in quotes), e.g. "1 3"
  -x, --max-pes INT          Maximum allowed total PEs (rows*cols*arrays). Above this value configs are skipped.
  -j, --objective STR        Best objective: latency | throughput | energy. Default: latency
  -t, --title STR            Custom plot title
      --cmap STR             Matplotlib colormap. Default: viridis
      --no-annotate          Disable point labels on plot
      --leader-lines         Use leader lines to reduce label overlap
      --show                 Show plot window (do not rely on output only)
      --debug                Enable debug logs (passed through to hybridacc as a global flag)
  -h, --help                 Show this help

Notes:
- Removed legacy options: --overlap-ratio / --no-double-buffer (model v0.3+ auto-handles overlap).
- If rows/cols/arrays are not provided, defaults to the base hardware values from input JSON.
- When --workloads is provided, the set is evaluated per hardware and aggregated into agg_summary.json.
- Use --max-pes to constrain design space by total PE budget.
EOF
}

# Defaults
INPUT="examples/conv2d_example.json"
WORKLOAD_SET="examples/workload_sets/detr.json"
OUT_ROOT="outputs/dse_pe_array"
PLOT_OUT=""
PLOT_MODE="util-latency"
ALL=0
ROWS=""
COLS=""
ARRAYS=""
MAX_PES=""
OBJ="latency"
TITLE=""
CMAP="viridis"
ANNOTATE=1
LEADER=0
SHOW=0

# 新增：腳本層級 --debug 旗標，傳遞給 hybridacc
DEBUG_FLAG=()

# Parse args
while [[ $# -gt 0 ]]; do
  case "$1" in
    -i|--input) INPUT="$2"; shift 2;;
    -w|--workloads) WORKLOAD_SET="$2"; shift 2;;
    -o|--output-root) OUT_ROOT="$2"; shift 2;;
    -p|--plot-output) PLOT_OUT="$2"; shift 2;;
    -m|--plot-mode) PLOT_MODE="$2"; shift 2;;
    -A|--all-plots) ALL=1; shift;;
    -r|--rows) ROWS="$2"; shift 2;;
    -c|--cols) COLS="$2"; shift 2;;
    -a|--arrays) ARRAYS="$2"; shift 2;;
    -x|--max-pes) MAX_PES="$2"; shift 2;;
    -j|--objective) OBJ="$2"; shift 2;;
    -t|--title) TITLE="$2"; shift 2;;
    --cmap) CMAP="$2"; shift 2;;
    --no-annotate) ANNOTATE=0; shift;;
    --leader-lines) LEADER=1; shift;;
    --show) SHOW=1; shift;;
    --debug) DEBUG_FLAG=(--debug); shift;;
    -h|--help) usage; exit 0;;
    *) echo "Unknown option: $1" >&2; usage; exit 1;;
  esac
done

# Validate input
if [[ ! -f "$INPUT" ]]; then
  echo "Input file not found: $INPUT" >&2
  exit 1
fi
if [[ -n "$WORKLOAD_SET" && ! -f "$WORKLOAD_SET" ]]; then
  echo "Workload set file not found: $WORKLOAD_SET" >&2
  exit 1
fi

mkdir -p "$OUT_ROOT"
if [[ -z "$PLOT_OUT" ]]; then
  PLOT_OUT="$OUT_ROOT/dse_scatter.png"
fi

# Derive file names
EXT="${PLOT_OUT##*.}"
BASE="${PLOT_OUT%.*}"
UTIL_OUT="${BASE}_util.${EXT}"
THR_OUT="${BASE}_thr.${EXT}"
BOX_OUT="${BASE}_box.${EXT}"
ROOF_OUT="${BASE}_roofline.${EXT}"
ROOF_ML_OUT="${BASE}_roofline_multi.${EXT}"

# Build base command（插入全域 --debug 於子指令前）
CMD=(hybridacc ${DEBUG_FLAG[@]:-} dse-pe-array -i "$INPUT" -o "$OUT_ROOT" --objective "$OBJ" --cmap "$CMAP")

if [[ -n "$WORKLOAD_SET" ]]; then
  CMD+=(--workloads "$WORKLOAD_SET")
fi
if [[ -n "$TITLE" ]]; then CMD+=(--title "$TITLE"); fi
if [[ $ANNOTATE -eq 0 ]]; then CMD+=(--no-annotate); fi
if [[ $LEADER -eq 1 ]]; then CMD+=(--leader-lines); fi
if [[ $SHOW -eq 1 ]]; then CMD+=(--show); fi
if [[ -n "$MAX_PES" ]]; then CMD+=(--max-pes "$MAX_PES"); fi

if [[ -n "$ROWS" ]]; then
  ROWS_ARR=($ROWS)
  CMD+=(--rows "${ROWS_ARR[@]}")
fi
if [[ -n "$COLS" ]]; then
  COLS_ARR=($COLS)
  CMD+=(--cols "${COLS_ARR[@]}")
fi
if [[ -n "$ARRAYS" ]]; then
  ARRAYS_ARR=($ARRAYS)
  CMD+=(--arrays "${ARRAYS_ARR[@]}")
fi

if [[ $ALL -eq 1 ]]; then
  CMD_UTIL=("${CMD[@]}" --plot-only --plot-mode util-latency --plot-output "$UTIL_OUT")
  echo "[DSE] Running (util-latency): ${CMD_UTIL[*]}"
  "${CMD_UTIL[@]}"

  CMD_THR=("${CMD[@]}" --plot-only --plot-mode throughput-latency --plot-output "$THR_OUT")
  echo "[DSE] Running (throughput-latency): ${CMD_THR[*]}"
  "${CMD_THR[@]}"

  CMD_BOX=("${CMD[@]}" --plot-only --plot-mode box --plot-output "$BOX_OUT")
  echo "[DSE] Running (box): ${CMD_BOX[*]}"
  "${CMD_BOX[@]}"

  CMD_ROOF=("${CMD[@]}" --plot-only --plot-mode roofline --plot-output "$ROOF_OUT")
  echo "[DSE] Running (roofline): ${CMD_ROOF[*]}"
  "${CMD_ROOF[@]}"

  CMD_ROOF_ML=("${CMD[@]}" --plot-only --plot-mode roofline-multilevel --plot-output "$ROOF_ML_OUT")
  echo "[DSE] Running (roofline-multilevel): ${CMD_ROOF_ML[*]}"
  "${CMD_ROOF_ML[@]}"

  echo "[DSE] Done. Plots:"
  echo " - $UTIL_OUT"
  echo " - $THR_OUT"
  echo " - $BOX_OUT"
  echo " - $ROOF_OUT"
  echo " - $ROOF_ML_OUT"
else
  OUT_PATH="$PLOT_OUT"
  case "$PLOT_MODE" in
    util-latency) OUT_PATH="$UTIL_OUT";;
    throughput-latency) OUT_PATH="$THR_OUT";;
    box) OUT_PATH="$BOX_OUT";;
    roofline) OUT_PATH="$ROOF_OUT";;
    roofline-multilevel) OUT_PATH="$ROOF_ML_OUT";;
  esac
  CMD_ONE=("${CMD[@]}" --plot-mode "$PLOT_MODE" --plot-output "$OUT_PATH")
  echo "[DSE] Running: ${CMD_ONE[*]}"
  "${CMD_ONE[@]}"
  echo "[DSE] Done. Plot: $OUT_PATH"
fi
