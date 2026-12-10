#!/usr/bin/env bash
# Zero-disruption deployment script for ApexAlpha 4-sleeve calibrated-Kelly paper service on gcp-eu6.
# Does NOT restart live poly-mm.service or existing poly-mm-paper-convex495.service.

set -euo pipefail

HOST="${1:-gcp-eu6}"
REMOTE_APP="/opt/poly-mm/app"
ETC_DIR="/etc/poly-mm-paper-apex-alpha"
UNIT_NAME="poly-mm-paper-apex-alpha.service"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

STAGE_TAR="/tmp/poly-mm-apex-stage-$$.tar.gz"
echo "==> [1/4] Streaming src/poly_mm and ApexAlpha configs to ${HOST}:${STAGE_TAR}..."
COPYFILE_DISABLE=1 tar --no-xattrs -czf - \
  --exclude='__pycache__' --exclude='*.pyc' --exclude='.DS_Store' \
  src/poly_mm \
  config/research/btc_15m_apex_alpha_paper.json \
  config/research/btc_1h_apex_alpha_paper.json \
  config/research/eth_5m_apex_alpha_paper.json \
  config/research/btc_4h_apex_alpha_paper.json \
  config/research/paper_service_apex_alpha.json \
  config/research/poly-mm-paper-apex-alpha.service \
  | ssh "$HOST" "cat > '${STAGE_TAR}'"

echo "==> [2/4] Backing up remote app and installing ApexAlpha code + configs (live service untouched)..."
ssh "$HOST" "set -euo pipefail
TS=\$(date -u +%Y%m%dT%H%M%SZ)
BACKUP=/tmp/poly-mm-pre-apex-\${TS}.tar.gz
tar -czf \"\$BACKUP\" -C '${REMOTE_APP}' src/poly_mm config/research
echo \"Backup saved: \$BACKUP\"

sudo tar -xzf '${STAGE_TAR}' -C '${REMOTE_APP}'
sudo chown -R polymm:polymm '${REMOTE_APP}/src/poly_mm' '${REMOTE_APP}/config/research'
rm -f '${STAGE_TAR}'

sudo mkdir -p '${ETC_DIR}'
sudo cp '${REMOTE_APP}/config/research/paper_service_apex_alpha.json' '${ETC_DIR}/'
sudo cp '${REMOTE_APP}/config/research/btc_15m_apex_alpha_paper.json' '${ETC_DIR}/'
sudo cp '${REMOTE_APP}/config/research/btc_1h_apex_alpha_paper.json' '${ETC_DIR}/'
sudo cp '${REMOTE_APP}/config/research/eth_5m_apex_alpha_paper.json' '${ETC_DIR}/'
sudo cp '${REMOTE_APP}/config/research/btc_4h_apex_alpha_paper.json' '${ETC_DIR}/'
sudo chmod 644 '${ETC_DIR}'/*.json
sudo cp '${REMOTE_APP}/config/research/${UNIT_NAME}' '/etc/systemd/system/${UNIT_NAME}'
sudo chmod 644 '/etc/systemd/system/${UNIT_NAME}'"

echo "==> [3/4] Running remote pre-flight dry-run validation (both live & ApexAlpha paper manifests)..."
ssh "$HOST" "set -euo pipefail
cd '${REMOTE_APP}'
sudo -u polymm '${REMOTE_APP}/.venv/bin/poly-mm' strategies | grep -i apex_alpha
sudo -u polymm '${REMOTE_APP}/.venv/bin/poly-mm' service -m config/research/live_service_btc_hybrid_1h_har.json --dry-run --no-tg >/dev/null
echo 'Live manifest dry-run: OK'
sudo -u polymm '${REMOTE_APP}/.venv/bin/poly-mm' service -m '${ETC_DIR}/paper_service_apex_alpha.json' --base-latency-ms 400 --cancel-latency-ms 550 --dry-run --no-tg >/dev/null
echo 'ApexAlpha paper manifest dry-run: OK'"

echo "==> [4/4] Enabling and starting ${UNIT_NAME}..."
ssh "$HOST" "set -euo pipefail
sudo systemctl daemon-reload
sudo systemctl enable '${UNIT_NAME}'
sudo systemctl restart '${UNIT_NAME}'
sleep 12
echo '--- Service Status ---'
for u in poly-mm.service poly-mm-paper-convex495.service '${UNIT_NAME}'; do
  echo \"\$u: \$(systemctl is-active \"\$u\")\"
done
echo '--- Recent Logs (${UNIT_NAME}) ---'
journalctl -u '${UNIT_NAME}' -n 35 --no-pager"
