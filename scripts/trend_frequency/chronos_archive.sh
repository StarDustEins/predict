#!/bin/sh
# Reuse previous V1/V2 caches. No live trading service or network required.
set -eu
cd "$(dirname "$0")/../.."
export HF_HUB_OFFLINE=1
if [ "${1:-}" = --infer ]; then
    data/chronos3/venv/bin/python -u scripts/trend_frequency/chronos_archive.py
fi
.venv/bin/python scripts/trend_frequency/chronos_archive_audit.py
.venv/bin/python scripts/trend_frequency/chronos_archive_eval.py
