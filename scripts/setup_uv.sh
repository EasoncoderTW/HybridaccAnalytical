#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
if ! command -v uv >/dev/null 2>&1; then
  echo "[error] 未找到 uv，請先安裝：curl -Ls https://astral.sh/uv/install.sh | sh" >&2
  exit 1
fi

if [ ! -d ".venv" ]; then
  echo "[info] 建立 .venv"
  uv venv .venv
fi

echo "[info] 安裝專案 (含 dev)"
. .venv/bin/activate
uv pip install -e .[dev]
echo "[done] 已完成安裝。使用方式：source .venv/bin/activate && hybridacc -h"
