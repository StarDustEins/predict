#!/bin/zsh
cd /Users/elysioneins/orca/workspaces/predict/predict
exec uv run --no-sync python -m predict.training.microstructure
