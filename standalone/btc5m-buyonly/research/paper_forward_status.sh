#!/bin/sh
# Project-local observer. Only read summaries created by the isolated public paper process.
set -eu
cd "$(dirname "$0")/.."
dir=../../data/research/almach_next
mkdir -p "$dir"
tmp=$(mktemp "$dir/.status.XXXXXX")
trap 'rm -f "$tmp"' EXIT
ssh -o BatchMode=yes -o ConnectTimeout=8 gcp-eu6 'sudo -n python3 -I -B -' > "$tmp" <<'PY'
from pathlib import Path
import time,json
root=Path("/var/lib/btc5m-shadow-1212")
if not root.is_dir():
    raise FileNotFoundError("Missing public paper directory")
now=int(time.time())
rows=[json.loads(f.read_text()) for f in sorted(root.glob("[0-9]*.json"))]
print(json.dumps(dict(now=now,rows=rows)))
PY
PYTHONPATH=src:research ../../.venv/bin/python research/paper_forward_report.py "$tmp"
mv "$tmp" "$dir/paper_status.json"
