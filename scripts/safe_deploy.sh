#!/usr/bin/env bash
# Zero-loss anytime deploy & upgrade script for poly-mm on gcp-eu6.
#
# Usage:
#   ./scripts/safe_deploy.sh                     # Instant zero-loss checkpoint upgrade (<10s)
#   ./scripts/safe_deploy.sh --mode drain        # Wait for open positions to settle before restart
#   ./scripts/safe_deploy.sh --skip-tests        # Skip local pytest gate
#   ./scripts/safe_deploy.sh --host gcp-eu6      # Override SSH target host
#
# Safety guarantees:
# 1. Local ruff + pytest gate (unless --skip-tests).
# 2. Atomic staging via rsync + timestamped tarball backup of remote src/ and config/.
# 3. Remote `poly-mm ops upgrade` runs pre-flight --dry-run, freezes new entries via drain.flag,
#    checkpoints all open positions cleanly on SIGTERM, clears drain.flag BEFORE start (zero race),
#    hydrates open positions on boot, and verifies ActiveState==active & PID errors==0.
# 4. Automatic rollback to the pre-deploy tarball if pre-flight or post-flight fails!

set -euo pipefail

HOST="gcp-eu6"
MODE="checkpoint"
DRAIN_TIMEOUT="180"
VERIFY_SEC="15"
SKIP_TESTS="0"
FORCE_UNVERIFIED_LIVE="0"
REMOTE_APP="/opt/poly-mm/app"
MANIFEST="config/research/live_service_btc_hybrid_1h_har.json"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host) HOST="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --drain-timeout) DRAIN_TIMEOUT="$2"; shift 2 ;;
    --verify-sec) VERIFY_SEC="$2"; shift 2 ;;
    --skip-tests) SKIP_TESTS="1"; shift ;;
    --force-unverified-live) FORCE_UNVERIFIED_LIVE="1"; shift ;;
    -h|--help)
      sed -n '2,18p' "$0"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ "$SKIP_TESTS" != "1" ]]; then
  echo "==> [1/4] Local ruff + pytest gate..."
  uv run ruff check src tests
  uv run pytest -q
else
  echo "==> [1/4] Skipping local pytest (--skip-tests); running ruff check..."
  uv run ruff check src
fi

STAGE_TAR="/tmp/poly-mm-stage-$$.tar.gz"
echo "==> [2/4] Streaming src/poly_mm and config/research tarball to ${HOST}:${STAGE_TAR}..."
COPYFILE_DISABLE=1 tar --no-xattrs -czf - \
  --exclude='__pycache__' --exclude='*.pyc' --exclude='.DS_Store' \
  src/poly_mm config/research | ssh "$HOST" "cat > '${STAGE_TAR}'"

echo "==> [3/4] Backing up remote app, installing staged files, and running zero-loss ops upgrade (${MODE})..."
ssh "$HOST" bash -s -- "$REMOTE_APP" "$STAGE_TAR" "$MANIFEST" "$MODE" "$DRAIN_TIMEOUT" "$VERIFY_SEC" "$FORCE_UNVERIFIED_LIVE" <<'REMOTE_EOF'
set -euo pipefail
APP_DIR="$1"
STAGE_TAR="$2"
MANIFEST="$3"
MODE="$4"
DRAIN_TIMEOUT="$5"
VERIFY_SEC="$6"
FORCE_UNVERIFIED_LIVE="$7"

TS="$(date -u +%Y%m%dT%H%M%SZ)"
BACKUP="/tmp/poly-mm-rollback-${TS}.tar.gz"
tar -czf "$BACKUP" -C "$APP_DIR" src/poly_mm config/research
echo "Backup saved: $BACKUP"

rollback() {
  echo "!!! UPGRADE FAILED — Rolling back from $BACKUP !!!" >&2
  sudo tar -xzf "$BACKUP" -C "$APP_DIR"
  sudo chown -R polymm:polymm "$APP_DIR/src/poly_mm" "$APP_DIR/config/research"
  sudo rm -f /var/lib/poly-mm/drain.flag
  sudo systemctl restart poly-mm.service || true
  rm -f "$STAGE_TAR"
  exit 1
}

sudo tar -xzf "$STAGE_TAR" -C "$APP_DIR"
sudo chown -R polymm:polymm "$APP_DIR/src/poly_mm" "$APP_DIR/config/research"
rm -f "$STAGE_TAR"

cd "$APP_DIR"
EXTRA_UPGRADE_ARGS=()
if [[ "$FORCE_UNVERIFIED_LIVE" == "1" ]]; then
  EXTRA_UPGRADE_ARGS+=(--force-unverified-live)
fi
if ! sudo "$APP_DIR/.venv/bin/poly-mm" ops upgrade \
    --manifest "$MANIFEST" \
    --mode "$MODE" \
    --drain-timeout "$DRAIN_TIMEOUT" \
    --verify-sec "$VERIFY_SEC" \
    "${EXTRA_UPGRADE_ARGS[@]}"; then
  rollback
fi
REMOTE_EOF

echo "==> [4/4] Deploy complete & verified on ${HOST}!"
