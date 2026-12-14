#!/bin/sh
# Bootstrap only. Replay never requires SSH once the local assets are present.
set -eu
cd "$(dirname "$0")/../.."
mkdir -p data/kronos
cd data/kronos
base=models--NeoQuasar--Kronos-base/snapshots/2b554741eca47781b64468546e77fef3e85130e6
token=models--NeoQuasar--Kronos-Tokenizer-base/snapshots/0e0117387f39004a9016484a186a908917e22426
for dir in "$base" "$token"; do
    mkdir -p "$dir"
    for name in config.json model.safetensors; do
        if [ ! -f "$dir/$name" ]; then
            scp -q "macmini:.cache/huggingface/hub/$dir/$name" "$dir/$name.part"
            mv "$dir/$name.part" "$dir/$name"
        fi
    done
done
mkdir -p kronos_vendor
for name in __init__.py kronos.py module.py LICENSE; do
    if [ ! -f "kronos_vendor/$name" ]; then
        scp -q "macmini:gate-pearl-robot/hummingbot/scripts/kronos_vendor/$name" kronos_vendor/
    fi
done
shasum -a 256 -c <<EOF
2366e7ccfec76cbc19cf3c4c1b9c5d901be336ca1e83f2d2292c9bff381b77a2  models--NeoQuasar--Kronos-Tokenizer-base/snapshots/0e0117387f39004a9016484a186a908917e22426/config.json
59d85f6af76a2c3b8240ea06cb21db4213b4eeca053f246b23e29cf832fc6bee  models--NeoQuasar--Kronos-Tokenizer-base/snapshots/0e0117387f39004a9016484a186a908917e22426/model.safetensors
77ebc3038b647709b92be002f801d72e1a385f4c8c2c5aa1cc6cf21fcfe44eb2  models--NeoQuasar--Kronos-base/snapshots/2b554741eca47781b64468546e77fef3e85130e6/config.json
abff193acab6db1a0368e9773e75799d11403b6d054ee6d5f0a11aeabc5f4b83  models--NeoQuasar--Kronos-base/snapshots/2b554741eca47781b64468546e77fef3e85130e6/model.safetensors
f8f856ca3fedadcaac97e196be23d1aeda1c3c9ffe8903d66d43ea3bcac6240c  kronos_vendor/__init__.py
0fbf4adc015ec9cec741bcc2608d473e2d416e5212cd960a1eb95387c9659a6d  kronos_vendor/kronos.py
a07edbadc0e96804c8158c021bbc6063bb7cc43b34d7fc470d5c8ff2005a409f  kronos_vendor/module.py
EOF
if [ ! -x venv/bin/python ]; then uv venv --python 3.12 venv; fi
uv pip install --python venv/bin/python torch==2.15.0 numpy==2.5.5 pandas==3.1.2 huggingface_hub==2.7.0 einops==0.8.2 safetensors==0.8.0 tqdm==4.70.1
