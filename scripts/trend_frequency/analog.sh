#!/bin/sh
# Requires the 90-day archive and the outputs of alpha.sh. No service or trading access.
set -eu
cd "$(dirname "$0")/../.."
for script in analog analog_eval analog_checks; do
    .venv/bin/python "scripts/trend_frequency/$script.py"
done
