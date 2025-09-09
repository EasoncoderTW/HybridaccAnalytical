#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
if ! command -v uv >/dev/null 2>&1; then
  echo "[error] 未找到 uv，請先安裝：curl -Ls https://astral.sh/uv/install.sh | sh" >&2
  exit 1
fi
if [ ! -d .venv ]; then
  echo "[warn] 尚未建立 .venv，自動建立..."
  uv venv .venv
fi
. .venv/bin/activate
echo "[info] 重新同步專案依賴 (含 dev)"
uv pip install -e .[dev]
echo "[done] 完成更新。"
