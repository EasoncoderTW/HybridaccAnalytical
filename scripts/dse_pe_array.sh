#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
DSE for PE-array parameters (rows, cols, arrays) and plot aggregated results.

Options:
  -i, --input PATH           Input JSON (base hardware; workload ignored if --workload-set given).
                             Default: examples/conv2d_example.json
  -w, --workload-set PATH    Workload set JSON. Default: examples/workload_sets/resnet50_800x800x3.json
  -o, --out-root DIR         Output root directory for DSE results.   Default: outputs/dse_pe_array
  -p, --plot-out PATH        Output image path base. Default: <out-root>/dse_scatter.png
  -m, --plot-mode MODE       Plot mode: throughput-latency | util-latency | box. Default: util-latency
  -A, --all-plots            Generate all three plots in one go (util/thr/box). Uses --plot-only for follow-ups.
  -r, --rows "LIST"          Rows list (space-separated in quotes), e.g. "4 7 8"
  -c, --cols "LIST"          Cols list (space-separated in quotes), e.g. "8 16"
  -a, --arrays "LIST"        Arrays list (space-separated in quotes), e.g. "1 3"
  -j, --objective STR        Best objective: latency | throughput | energy. Default: latency
  -t, --title STR            Custom plot title
      --cmap STR             Matplotlib colormap. Default: viridis
      --no-annotate          Disable point labels on plot
      --leader-lines         Use leader lines to reduce label overlap
      --show                 Show plot window (do not rely on output only)
      --no-double-buffer     Disable double buffering during estimation
      --overlap-ratio F      Load/store vs compute overlap ratio in [0,1]. Default: 0.8
  -h, --help                 Show this help

Notes:
- If rows/cols/arrays are not provided, defaults to the base hardware values from input JSON.
- When --workload-set is provided, the set is evaluated per hardware and aggregated into agg_summary.json.
EOF
}

# Defaults
INPUT="examples/conv2d_example.json"
WORKLOAD_SET="examples/workload_sets/resnet50_800x800x3.json"
OUT_ROOT="outputs/dse_pe_array"
PLOT_OUT=""
PLOT_MODE="util-latency"
ALL=0
ROWS=""
COLS=""
ARRAYS=""
OBJ="latency"
TITLE=""
CMAP="viridis"
ANNOTATE=1
LEADER=0
SHOW=0
NO_DB=0
OVERLAP="0.8"

# Parse args
while [[ $# -gt 0 ]]; do
  case "$1" in
    -i|--input) INPUT="$2"; shift 2;;
    -w|--workload-set) WORKLOAD_SET="$2"; shift 2;;
    -o|--out-root) OUT_ROOT="$2"; shift 2;;
    -p|--plot-out) PLOT_OUT="$2"; shift 2;;
    -m|--plot-mode) PLOT_MODE="$2"; shift 2;;
    -A|--all-plots) ALL=1; shift;;
    -r|--rows) ROWS="$2"; shift 2;;
    -c|--cols) COLS="$2"; shift 2;;
    -a|--arrays) ARRAYS="$2"; shift 2;;
    -j|--objective) OBJ="$2"; shift 2;;
    -t|--title) TITLE="$2"; shift 2;;
    --cmap) CMAP="$2"; shift 2;;
    --no-annotate) ANNOTATE=0; shift;;
    --leader-lines) LEADER=1; shift;;
    --show) SHOW=1; shift;;
    --no-double-buffer) NO_DB=1; shift;;
    --overlap-ratio) OVERLAP="$2"; shift 2;;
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

# Build base command
CMD=(hybridacc dse-pe-array -i "$INPUT" -o "$OUT_ROOT" --objective "$OBJ" --cmap "$CMAP" --overlap-ratio "$OVERLAP")

if [[ -n "$WORKLOAD_SET" ]]; then
  CMD+=(--workload-set "$WORKLOAD_SET")
fi

if [[ -n "$TITLE" ]]; then
  CMD+=(--title "$TITLE")
fi
if [[ $ANNOTATE -eq 0 ]]; then
  CMD+=(--no-annotate)
fi
if [[ $LEADER -eq 1 ]]; then
  CMD+=(--leader-lines)
fi
if [[ $SHOW -eq 1 ]]; then
  CMD+=(--show)
fi
if [[ $NO_DB -eq 1 ]]; then
  CMD+=(--no-double-buffer)
fi

if [[ -n "$ROWS" ]]; then
  # shellcheck disable=SC2206
  ROWS_ARR=($ROWS)
  CMD+=(--rows "${ROWS_ARR[@]}")
fi
if [[ -n "$COLS" ]]; then
  # shellcheck disable=SC2206
  COLS_ARR=($COLS)
  CMD+=(--cols "${COLS_ARR[@]}")
fi
if [[ -n "$ARRAYS" ]]; then
  # shellcheck disable=SC2206
  ARRAYS_ARR=($ARRAYS)
  CMD+=(--arrays "${ARRAYS_ARR[@]}")
fi

if [[ $ALL -eq 1 ]]; then
  # 1) Run util-latency (compute + plot)
  CMD_UTIL=("${CMD[@]}" --plot-mode util-latency --plot-out "$UTIL_OUT")
  echo "[DSE] Running (util-latency): ${CMD_UTIL[*]}"
  "${CMD_UTIL[@]}"

  # 2) Run throughput-latency (plot-only)
  CMD_THR=("${CMD[@]}" --plot-only --plot-mode throughput-latency --plot-out "$THR_OUT")
  echo "[DSE] Running (throughput-latency, plot-only): ${CMD_THR[*]}"
  "${CMD_THR[@]}"

  # 3) Run box plot (plot-only)
  CMD_BOX=("${CMD[@]}" --plot-only --plot-mode box --plot-out "$BOX_OUT")
  echo "[DSE] Running (box, plot-only): ${CMD_BOX[*]}"
  "${CMD_BOX[@]}"

  echo "[DSE] Done. Plots:"
  echo " - $UTIL_OUT"
  echo " - $THR_OUT"
  echo " - $BOX_OUT"
else
  # Single run according to PLOT_MODE
  OUT_PATH="$PLOT_OUT"
  case "$PLOT_MODE" in
    util-latency) OUT_PATH="$UTIL_OUT";;
    throughput-latency) OUT_PATH="$THR_OUT";;
    box) OUT_PATH="$BOX_OUT";;
  esac
  CMD_ONE=("${CMD[@]}" --plot-mode "$PLOT_MODE" --plot-out "$OUT_PATH")
  echo "[DSE] Running: ${CMD_ONE[*]}"
  "${CMD_ONE[@]}"
  echo "[DSE] Done. Plot: $OUT_PATH"
fi
