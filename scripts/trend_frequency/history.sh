#!/bin/sh
# Run after replay.sh. Every output goes under data/research/trend_frequency/history.
set -eu
cd "$(dirname "$0")/../.."
for script in history history_reprice history_levels; do
    .venv/bin/python "scripts/trend_frequency/$script.py"
done
