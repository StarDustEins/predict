#!/bin/sh
# Requires the existing replay.sh and history.sh output and the local 90-day BTC tape.
set -eu
cd "$(dirname "$0")/../.."
out=data/research/trend_frequency/alpha
mkdir -p "$out"
for sql in alpha alpha_timing; do
    (cd "$out/.." && duckdb -bail < "../../../scripts/trend_frequency/$sql.sql")
done
for script in alpha alpha_timing alpha_recovery alpha_walk alpha_retry; do
    .venv/bin/python "scripts/trend_frequency/$script.py" > "$out/$script.log"
done
