"""Lightweight model doubles for tests that do not exercise model inference."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch


def preopen_model(symbol: str) -> dict[str, Any]:
    return {
        "symbol": symbol.upper(),
        "version": 0,
        "features": [],
        "coef": {},
        "mean": {},
        "scale": {},
        "beta0": 0.0,
        "lgbm_fusion": None,
    }


def patch_preopen_model_load():
    return patch(
        "predict.strategies.preopen_alpha.paper.runner.load_model",
        side_effect=preopen_model,
    )
