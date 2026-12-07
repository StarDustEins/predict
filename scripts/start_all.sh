#!/usr/bin/env bash
# One-click launcher for ALL configured poly-mm strategies in a single NautilusTrader 2.0 service.
#
# Usage:
#   ./scripts/start_all.sh                 # Pre-flight check + start all strategies (live + shadow paper)
#   ./scripts/start_all.sh --dry-run       # Pre-flight validation only (zero orders, no network)
#   ./scripts/start_all.sh --paper         # Start ALL strategies in safe paper mode (zero live orders)
#   ./scripts/start_all.sh --systemd       # Pre-flight check + restart poly-mm.service via systemd
#   ./scripts/start_all.sh [extra poly-mm start args...]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

if [[ -x "${REPO_ROOT}/.venv/bin/poly-mm" ]]; then
  POLY_MM=("${REPO_ROOT}/.venv/bin/poly-mm")
elif command -v uv >/dev/null 2>&1; then
  POLY_MM=(uv run poly-mm)
else
  echo "[ERROR] Neither .venv/bin/poly-mm nor uv was found." >&2
  exit 1
fi

USE_SYSTEMD=0
IS_DRY_RUN=0
PASS_ARGS=()

for arg in "$@"; do
  case "$arg" in
    --systemd)
      USE_SYSTEMD=1
      ;;
    --dry-run)
      IS_DRY_RUN=1
      PASS_ARGS+=("$arg")
      ;;
    *)
      PASS_ARGS+=("$arg")
      ;;
  esac
done

if [[ "${USE_SYSTEMD}" -eq 1 ]]; then
  echo "[start_all] Running pre-flight dry-run validation..."
  "${POLY_MM[@]}" start --dry-run "${PASS_ARGS[@]}"
  echo "[start_all] Restarting poly-mm.service via systemd..."
  sudo systemctl restart poly-mm.service
  sudo systemctl status poly-mm.service --no-pager -n 10
  exit 0
fi

if [[ "${IS_DRY_RUN}" -eq 0 ]]; then
  echo "[start_all] Running pre-flight dry-run validation..."
  "${POLY_MM[@]}" start --dry-run "${PASS_ARGS[@]}"
  echo "[start_all] Launching all strategies..."
fi

exec "${POLY_MM[@]}" start "${PASS_ARGS[@]}"
