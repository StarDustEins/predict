"""Scalar/vector probability math and TWAP variance helpers."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .constants import _INV_SQRT_2, DATA_DIR


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x * _INV_SQRT_2))


def norm_cdf_arr(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(x * _INV_SQRT_2))


def student_t_cdf(x: float, df: int = 6) -> float:
    """Exact closed-form Student-t CDF for even df in {4, 6, 8} (machine precision, ~0.1us)."""
    if df <= 0:
        return norm_cdf(x)
    if df == 6:
        r = 6.0 + x * x
        s = x / math.sqrt(r)
        c2 = 6.0 / r
        return 0.5 + 0.5 * s * (1.0 + 0.5 * c2 + 0.375 * c2 * c2)
    if df == 4:
        r = 4.0 + x * x
        s = x / math.sqrt(r)
        c2 = 4.0 / r
        return 0.5 + 0.5 * s * (1.0 + 0.5 * c2)
    if df == 8:
        r = 8.0 + x * x
        s = x / math.sqrt(r)
        c2 = 8.0 / r
        return 0.5 + 0.5 * s * (1.0 + 0.5 * c2 + 0.375 * c2 * c2 + 0.3125 * c2 * c2 * c2)
    return norm_cdf(x)


def sigmoid(x: float) -> float:
    x = max(-20.0, min(20.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def sigmoid_arr(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def logit(p: float) -> float:
    p = max(1e-6, min(1.0 - 1e-6, p))
    return math.log(p / (1.0 - p))


def logit_arr(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def brownian_twap_variance_factor(unknown_secs: int) -> float:
    """Exact Brownian-bridge variance factor for the remaining ``unknown_secs`` of a 60s TWAP.

    Matches ``twap-exec/engine/src/math.rs::brownian_variance_factor``:
        sum_{k=1..m} k^2 / 60^2 = m(m+1)(2m+1) / (6 * 3600).
    """
    m = max(0, min(60, int(unknown_secs)))
    if m == 0:
        return 0.0
    return (m * (m + 1) * (2 * m + 1)) / (6.0 * 3600.0)


def default_inplay_model_path(symbol: str) -> Path:
    return DATA_DIR / f"inplay_tail_{symbol.lower()}_model.json"


# ---------------------------------------------------------------------------
# Offline training helpers (strictly 1-to-1 parity with online ring extractor)
# ---------------------------------------------------------------------------

