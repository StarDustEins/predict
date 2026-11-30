#!/usr/bin/env bash
# Start the FastAPI static control plane for the reactive strategy process.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

if ! command -v uv >/dev/null 2>&1; then
  echo "错误: 未找到 uv，请先安装并确保 uv 在 PATH 中。" >&2
  exit 1
fi

# Local-only by default: this UI can change live strategy flags and has no login.
export PREDICT_REACTIVE_HOST="${PREDICT_REACTIVE_HOST:-127.0.0.1}"
export PREDICT_REACTIVE_PORT="${PREDICT_REACTIVE_PORT:-8501}"
exec uv run python -m predict.reactive_console.server
