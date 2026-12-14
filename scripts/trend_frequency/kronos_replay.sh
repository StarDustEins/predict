#!/bin/sh
# Re-run cached forecasts locally by default. --infer uses an isolated directory on macmini.
set -eu
cd "$(dirname "$0")/../.."
out=data/research/trend_frequency/kronos
mkdir -p "$out"
if [ "${1:-}" = --infer ]; then
    stage=$(ssh -o BatchMode=yes macmini 'mktemp -d /tmp/btc-kronos.XXXXXXXX')
    case "$stage" in /tmp/btc-kronos.????????) ;; *) exit 1 ;; esac
    (cd "$out" && duckdb -bail -c "
        copy (select open_ms//1000 as stamp,open,high,low,close,volume
          from '../../historical_tape_90d/spot_1m.parquet' where symbol='BTC'
          order by stamp) to 'bars.csv.gz' (header,compression gzip);
        copy (select ws,iv,t from '../alpha/signals.parquet'
          where orig is not null and twap and day>=30 order by day desc,iv,ws)
          to 'events.csv' (header);")
    scp -q scripts/trend_frequency/kronos_infer.py "$out/bars.csv.gz" "$out/events.csv" "macmini:$stage/"
    for seed in 726 1221; do
        dest="$out"
        if [ "$seed" = 1221 ]; then dest="$out/repeat"; fi
        mkdir -p "$dest"
        ssh -o BatchMode=yes macmini "cd ~/gate-pearl-robot/hummingbot &&
            KRONOS_TRIAL_SEED=$seed PYTHONPATH=\$PWD/scripts HF_HUB_OFFLINE=1 nice -n 10 .venv-kronos/bin/python -u $stage/kronos_infer.py"
        scp -q "macmini:$stage/result.csv" "$dest/result.csv"
    done
    ssh macmini "cd $stage && rm bars.csv.gz events.csv kronos_infer.py result.csv && rmdir $stage"
fi
.venv/bin/python scripts/trend_frequency/kronos_eval.py
