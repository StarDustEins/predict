#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
root=data/chronos3
if [ "${1:-}" = --infer ]; then
    mkdir -p "$root/base"
    rev=82143e8cca0640097599f53020829e66423e1f20
    for f in config.json model.safetensors; do
        if [ ! -f "$root/base/$f" ]; then
            curl -fsSL --retry 3 "https://huggingface.co/amazon/chronos-3-base/resolve/$rev/$f" -o "$root/base/$f.part"
            mv "$root/base/$f.part" "$root/base/$f"
        fi
    done
    echo "ff8ec0605f8fa6114fa8b9a379a016babb547c7dada91c007ac9bea7643a8ccc  $root/base/model.safetensors" | shasum -a 256 -c -
    if [ ! -x "$root/venv/bin/python" ]; then uv venv --python 3.12 "$root/venv"; fi
    uv pip install --python "$root/venv/bin/python" chronos-forecasting==3.0.0 torch==2.15.0
    duckdb -bail -c "copy (select b.open_ms//1000 stamp,b.close btc,e.close eth,b.volume volume_btc,
        2*b.taker_buy_base-b.volume flow_btc from 'data/research/historical_tape_90d/spot_1m.parquet' b
        join 'data/research/historical_tape_90d/spot_1m.parquet' e using(open_ms)
        where b.symbol='BTC' and e.symbol='ETH' and b.close_ms=e.close_ms
        and b.close_ms=b.open_ms+60000 order by stamp) to '$root/bars.csv.gz' (header,compression gzip)"
    HF_HUB_OFFLINE=1 "$root/venv/bin/python" -u scripts/trend_frequency/chronos3_local.py
fi
.venv/bin/python scripts/trend_frequency/chronos3_eval.py
