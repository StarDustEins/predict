#!/usr/bin/env bash
# Deploy the Poly-MM v1.0 web console (FastAPI backend + static Next.js UI) to gcp-eu6.
#
# Usage:
#   ./scripts/deploy_web.sh                  # Build web/out, sync, restart poly-mm-web.service, verify
#   ./scripts/deploy_web.sh --skip-build     # Reuse the existing local web/out export
#   ./scripts/deploy_web.sh --host gcp-eu6   # Override SSH target host
#
# Scope & safety:
# - ONLY syncs src/poly_mm/api/, src/poly_mm/db.py (hard dependency of api/),
#   and web/out/ into /opt/poly-mm/app/ (owned polymm:polymm).
# - ONLY restarts poly-mm-web.service. The live trading daemon poly-mm.service is never
#   touched; its MainPID is recorded before/after and the script fails loudly if it changed.
# - Remote web/out is replaced atomically (staged dir + rename), with a tarball backup of the
#   previous api/ + web/out in /tmp for manual rollback.
# - Verifies http://127.0.0.1:8000/api/health and / return HTTP 200 on the host.

set -euo pipefail

HOST="gcp-eu6"
SKIP_BUILD="0"
REMOTE_APP="/opt/poly-mm/app"
WEB_UNIT="poly-mm-web.service"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host) HOST="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD="1"; shift ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ "$SKIP_BUILD" != "1" ]]; then
  echo "==> [1/4] Building static Next.js export (pnpm build:static)..."
  (cd web && pnpm build:static)
else
  echo "==> [1/4] Skipping build (--skip-build); using existing web/out"
fi

for page in index.html strategies/index.html risk/index.html trades/index.html ops/index.html; do
  if [[ ! -f "web/out/$page" ]]; then
    echo "!!! web/out/$page missing — run without --skip-build" >&2
    exit 1
  fi
done

STAGE_TAR="/tmp/poly-mm-web-stage-$$.tar.gz"
echo "==> [2/4] Streaming src/poly_mm/api + src/poly_mm/db.py + web/out to ${HOST}:${STAGE_TAR}..."
# db.py is the schema/DSM source of truth and a hard dependency of api/ (service_kv
# boot markers, session stats); it is synced alongside api/ so the web process
# never imports a stale db layer. The live daemon is NOT restarted by this script.
COPYFILE_DISABLE=1 tar --no-xattrs -czf - \
  --exclude='__pycache__' --exclude='*.pyc' --exclude='.DS_Store' \
  src/poly_mm/api src/poly_mm/db.py web/out | ssh "$HOST" "cat > '${STAGE_TAR}'"

echo "==> [3/4] Installing files and restarting ${WEB_UNIT} (poly-mm.service untouched)..."
ssh "$HOST" bash -s -- "$REMOTE_APP" "$STAGE_TAR" "$WEB_UNIT" <<'REMOTE_EOF'
set -euo pipefail
APP_DIR="$1"
STAGE_TAR="$2"
WEB_UNIT="$3"

TRADING_PID_BEFORE="$(systemctl show -p MainPID --value poly-mm.service)"
echo "poly-mm.service MainPID before: ${TRADING_PID_BEFORE}"

TS="$(date -u +%Y%m%dT%H%M%SZ)"
BACKUP="/tmp/poly-mm-web-rollback-${TS}.tar.gz"
BACKUP_PATHS=()
[[ -d "$APP_DIR/src/poly_mm/api" ]] && BACKUP_PATHS+=(src/poly_mm/api)
[[ -f "$APP_DIR/src/poly_mm/db.py" ]] && BACKUP_PATHS+=(src/poly_mm/db.py)
[[ -d "$APP_DIR/web/out" ]] && BACKUP_PATHS+=(web/out)
if [[ ${#BACKUP_PATHS[@]} -gt 0 ]]; then
  sudo tar -czf "$BACKUP" -C "$APP_DIR" "${BACKUP_PATHS[@]}"
  echo "Backup saved: $BACKUP"
fi

STAGE_DIR="$(mktemp -d /tmp/poly-mm-web-stage.XXXXXX)"
tar -xzf "$STAGE_TAR" -C "$STAGE_DIR"
rm -f "$STAGE_TAR"

# api/: overwrite files in place (python package, tiny).
sudo mkdir -p "$APP_DIR/src/poly_mm/api"
sudo cp -R "$STAGE_DIR/src/poly_mm/api/." "$APP_DIR/src/poly_mm/api/"
# db.py: synced alongside api/ (schema source of truth; see staging step above).
sudo cp "$STAGE_DIR/src/poly_mm/db.py" "$APP_DIR/src/poly_mm/db.py"
# web/out: atomic directory swap so stale hashed chunks don't accumulate.
sudo mkdir -p "$APP_DIR/web"
sudo rm -rf "$APP_DIR/web/out.new" "$APP_DIR/web/out.old"
sudo cp -R "$STAGE_DIR/web/out" "$APP_DIR/web/out.new"
if [[ -d "$APP_DIR/web/out" ]]; then
  sudo mv "$APP_DIR/web/out" "$APP_DIR/web/out.old"
fi
sudo mv "$APP_DIR/web/out.new" "$APP_DIR/web/out"
sudo rm -rf "$APP_DIR/web/out.old" "$STAGE_DIR"
sudo chown -R polymm:polymm "$APP_DIR/src/poly_mm/api" "$APP_DIR/src/poly_mm/db.py" "$APP_DIR/web"

sudo systemctl restart "$WEB_UNIT"

ok=0
for _ in $(seq 1 30); do
  sleep 1
  h="$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/api/health || true)"
  if [[ "$h" == "200" ]]; then ok=1; break; fi
done
if [[ "$ok" != "1" ]]; then
  echo "!!! /api/health did not return 200 (last: ${h:-none})" >&2
  sudo journalctl -u "$WEB_UNIT" -n 40 --no-pager >&2 || true
  exit 1
fi
root="$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/)"
echo "GET /api/health -> 200"
echo "GET /           -> ${root}"
curl -s http://127.0.0.1:8000/api/health; echo
if [[ "$root" != "200" ]]; then
  echo "!!! / returned ${root}" >&2
  exit 1
fi

TRADING_PID_AFTER="$(systemctl show -p MainPID --value poly-mm.service)"
TRADING_STATE="$(systemctl is-active poly-mm.service || true)"
echo "poly-mm.service MainPID after: ${TRADING_PID_AFTER} (${TRADING_STATE})"
if [[ "$TRADING_PID_BEFORE" != "$TRADING_PID_AFTER" ]]; then
  echo "!!! WARNING: poly-mm.service MainPID changed during web deploy — investigate!" >&2
  exit 1
fi
systemctl is-active "$WEB_UNIT"
REMOTE_EOF

echo "==> [4/4] Web console deployed & verified on ${HOST}!"
