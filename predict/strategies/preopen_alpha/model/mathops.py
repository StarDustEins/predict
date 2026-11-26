"""Probability/logit math helpers and small pandas transformers."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def logit(p: np.ndarray | float) -> np.ndarray | float:
    if isinstance(p, float | int):
        c = min(max(float(p), 1e-6), 1.0 - 1e-6)
        return math.log(c / (1.0 - c))
    arr = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(arr / (1.0 - arr))


def sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    if isinstance(z, float | int):
        c = min(max(float(z), -30.0), 30.0)
        return 1.0 / (1.0 + math.exp(-c))
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, dtype=float), -30.0, 30.0)))


def apply_probability_calibrator(
    p: np.ndarray | float, model: dict
) -> np.ndarray | float:
    """Apply a versioned identity-regularized Platt sidecar to raw Up probabilities."""
    cal = model.get("probability_calibrator")
    if not isinstance(cal, dict) or not cal.get("enabled", True):
        return p
    if cal.get("method") != "platt_identity_regularized":
        return p
    a = min(max(float(cal.get("a", 1.0)), 0.25), 2.0)
    b = min(max(float(cal.get("b", 0.0)), -1.0), 1.0)
    return sigmoid(a * logit(p) + b)


def calibrated_alpha_tilt(
    prior_up: float, alpha_tilt: float, model: dict
) -> tuple[float, float, float]:
    """Return calibrated residual alpha plus raw/calibrated Up probabilities."""
    prior = min(max(float(prior_up), 1e-6), 1.0 - 1e-6)
    prior_logit = float(logit(prior))
    raw_p = float(sigmoid(prior_logit + float(alpha_tilt)))
    calibrated_p = float(apply_probability_calibrator(raw_p, model))
    calibrated_alpha = float(logit(calibrated_p)) - prior_logit
    return calibrated_alpha, raw_p, calibrated_p


def _norm_cdf_array(z: np.ndarray) -> np.ndarray:
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    return np.fromiter(
        (0.5 * (1.0 + math.erf(float(v) * inv_sqrt2)) for v in z),
        dtype=float,
        count=len(z),
    )


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def _centered_rsi(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    loss = (
        (-delta.clip(upper=0.0))
        .ewm(alpha=1.0 / period, adjust=False, min_periods=period)
        .mean()
    )
    total = (gain + loss).replace(0.0, np.nan)
    return (gain - loss) / total


def _ewm_taker_imbalance(
    taker_buy_quote: pd.Series,
    quote_volume: pd.Series,
    period: int,
) -> pd.Series:
    alpha = 1.0 / period
    buy = taker_buy_quote.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    total = quote_volume.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    return 2.0 * buy / total.replace(0.0, np.nan) - 1.0


