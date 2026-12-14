#!/bin/sh
# Requires the BTC historical tape and the prior reference signal extracts.
set -eu
cd "$(dirname "$0")/../.."
out=data/research/trend_frequency
mkdir -p "$out"
(cd "$out" && duckdb -csv -bail <../../../scripts/trend_frequency/tape.sql)
for script in frequency early evaluate retry walk coverage; do
    .venv/bin/python "scripts/trend_frequency/$script.py" > "$out/$script.log"
done
cat "$out/coverage.log"
