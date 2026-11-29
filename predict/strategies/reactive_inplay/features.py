"""Shared causal feature extraction for reactive 15m/5m cross-asset models.

Guarantees exact training-serving parity: both batch historical training and
real-time 1-second streaming inference call the exact same feature transformations.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.special import ndtr

VOL_FEATURE_NAMES: tuple[str, ...] = (
    "v3",
    "v5",
    "v15",
    "v60",
    "vew",
    "pk5",
    "pk15",
    "abs_r5",
    "abs_r15",
    "abs_r60",
)

MM_FEATURE_NAMES: tuple[str, ...] = (
    "z_rt",
    "z_pk5",
    "z_ew",
    "z_60",
    "abs_z_rt",
    "t_left_frac",
    *(f"log_{n}" for n in VOL_FEATURE_NAMES),
)

ALPHA_FEATURE_NAMES: tuple[str, ...] = (
    "p_mm_rt",
    "t_left_frac",
    "slope3",
    "slope8",
    "d_slope3_1m",
    "d_slope8_2m",
    "dist_ema21",
    "dist_ema60",
    "trend_8_21",
    "pos_60m",
    "pos_240m",
    "wick_imb_5m",
    "clv_5m",
    "vol_fade_1m",
    "perp_tbi_1m",
    "perp_tbi_5m",
    "perp_tbi_60m",
    "ret_15m_z",
    "ret_60m_z",
    "x_ret1_z",
    "x_ret5_z",
    "x_ret15_z",
    "x_div_1m",
    "x_div_5m",
    "x_tbi_1m",
)

# Directional bar features inside ALPHA_FEATURE_NAMES (after p_mm_rt, t_left_frac)
BAR_ALPHA_COLS: tuple[str, ...] = ALPHA_FEATURE_NAMES[2:]


def polymarket_fee(p: np.ndarray | float, rate: float = 0.01) -> np.ndarray | float:
    """Polymarket dynamic binary fee: rate * p * (1 - p)."""
    return rate * p * (1.0 - p)


def logit(p: np.ndarray | float) -> np.ndarray | float:
    p_clip = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p_clip / (1.0 - p_clip))


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return np.clip(1.0 / (1.0 + np.exp(-np.clip(x, -15.0, 15.0))), 0.005, 0.995)


def compute_asset_feature_frame(
    df: pd.DataFrame,
    other_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute undirected vol matrix V (N, 10) and user+cross alpha matrix A (N, 23).

    Expected columns in both ``df`` and ``other_df``:
      open, high, low, close, volume, p_volume, p_taker_buy_base
    """
    c = df["close"].astype(float)
    h = df["high"].astype(float)
    low = df["low"].astype(float)
    o = df["open"].astype(float)
    v = df["volume"].astype(float).clip(lower=1e-9)
    pv_raw = df["p_volume"].astype(float).clip(lower=0.0)
    pv = pv_raw.clip(lower=1e-9)
    ptb = df["p_taker_buy_base"].astype(float).clip(lower=0.0)
    r1 = np.log(c / c.shift(1))

    # Undirected real-time multi-horizon volatility
    pk1 = np.log(h / low.clip(lower=1e-9)) / math.sqrt(4.0 * math.log(2.0))
    v3 = np.sqrt((r1**2).rolling(3).mean()).clip(lower=1e-5)
    v5 = np.sqrt((r1**2).rolling(5).mean()).clip(lower=1e-5)
    v15 = np.sqrt((r1**2).rolling(15).mean()).clip(lower=1e-5)
    v60 = r1.rolling(60, min_periods=20).std().clip(lower=1e-5)
    vew = r1.ewm(halflife=5).std().clip(lower=1e-5)
    pk5 = pk1.rolling(5).mean().clip(lower=1e-5)
    pk15 = pk1.rolling(15).mean().clip(lower=1e-5)

    vol_df = pd.DataFrame(
        {
            "v3": v3,
            "v5": v5,
            "v15": v15,
            "v60": v60,
            "vew": vew,
            "pk5": pk5,
            "pk15": pk15,
            "abs_r5": np.abs(np.log(c / c.shift(5))),
            "abs_r15": np.abs(np.log(c / c.shift(15))),
            "abs_r60": np.abs(np.log(c / c.shift(60))),
        },
        index=df.index,
    ).fillna(1e-4)

    # Smoothed curve slope & inflection (1st & 2nd derivative)
    ema3 = c.ewm(span=3, adjust=False).mean()
    ema8 = c.ewm(span=8, adjust=False).mean()
    ema21 = c.ewm(span=21, adjust=False).mean()
    ema60 = c.ewm(span=60, adjust=False).mean()
    slope3 = (np.log(ema3 / ema3.shift(1)) / v15).clip(-6.0, 6.0)
    slope8 = (np.log(ema8 / ema8.shift(1)) / v15).clip(-6.0, 6.0)
    d_slope3_1m = (slope3 - slope3.shift(1)).clip(-6.0, 6.0)
    d_slope8_2m = (slope8 - slope8.shift(2)).clip(-6.0, 6.0)

    # Trend, MA distance, range extremes, 5m upper/lower wick constraints
    dist_ema21 = (np.log(c / ema21) / (v60 * math.sqrt(21.0))).clip(-6.0, 6.0)
    dist_ema60 = (np.log(c / ema60) / (v60 * math.sqrt(60.0))).clip(-6.0, 6.0)
    trend_8_21 = (np.log(ema8 / ema21) / (v60 * math.sqrt(15.0))).clip(-6.0, 6.0)
    hi60, lo60 = h.rolling(60).max(), low.rolling(60).min()
    pos_60m = ((c - lo60) / (hi60 - lo60).clip(lower=c * 1e-4) - 0.5).clip(-1.0, 1.0)
    hi240, lo240 = h.rolling(240).max(), low.rolling(240).min()
    pos_240m = ((c - lo240) / (hi240 - lo240).clip(lower=c * 1e-4) - 0.5).clip(-1.0, 1.0)
    h5, l5, o5 = h.rolling(5).max(), low.rolling(5).min(), o.shift(4)
    rng5 = (h5 - l5).clip(lower=c * 1e-5)
    wick_imb_5m = ((h5 - np.maximum(o5, c)) - (np.minimum(o5, c) - l5)) / rng5
    clv_5m = (c - l5) / rng5 - 0.5
    vol_fade_1m = np.log((v / v.shift(1).clip(lower=1e-9)).clip(0.05, 20.0))
    perp_tbi_1m = np.where(pv_raw > 1e-8, (2.0 * ptb / pv - 1.0).clip(-1.0, 1.0), 0.0)
    pv5 = pv_raw.rolling(5).sum()
    perp_tbi_5m = np.where(
        pv5 > 1e-8,
        (2.0 * ptb.rolling(5).sum() / pv5.clip(lower=1e-9) - 1.0).clip(-1.0, 1.0),
        0.0,
    )
    pv60 = pv_raw.rolling(60).sum()
    perp_tbi_60m = np.where(
        pv60 > 1e-8,
        (2.0 * ptb.rolling(60).sum() / pv60.clip(lower=1e-9) - 1.0).clip(-1.0, 1.0),
        0.0,
    )
    ret_15m_z = (np.log(c / c.shift(15)) / (v60 * math.sqrt(15.0))).clip(-6.0, 6.0)
    ret_60m_z = (np.log(c / c.shift(60)) / (v60 * math.sqrt(60.0))).clip(-6.0, 6.0)

    # Cross-asset BTC<->ETH lead-lag & divergence
    oc = other_df["close"].astype(float)
    opv_raw = other_df["p_volume"].astype(float).clip(lower=0.0)
    opv = opv_raw.clip(lower=1e-9)
    optb = other_df["p_taker_buy_base"].astype(float).clip(lower=0.0)
    or1 = np.log(oc / oc.shift(1))
    ov15 = np.sqrt((or1**2).rolling(15).mean()).clip(lower=1e-5)
    ov60 = or1.rolling(60, min_periods=20).std().clip(lower=1e-5)
    x_ret1_z = (or1 / ov15).clip(-6.0, 6.0)
    x_ret5_z = (np.log(oc / oc.shift(5)) / (ov15 * math.sqrt(5.0))).clip(-6.0, 6.0)
    x_ret15_z = (np.log(oc / oc.shift(15)) / (ov60 * math.sqrt(15.0))).clip(-6.0, 6.0)
    x_div_1m = (x_ret1_z - (r1 / v15).clip(-6.0, 6.0)).clip(-6.0, 6.0)
    x_div_5m = (x_ret5_z - (np.log(c / c.shift(5)) / (v15 * math.sqrt(5.0))).clip(-6.0, 6.0)).clip(
        -6.0, 6.0
    )
    x_tbi_1m = np.where(opv_raw > 1e-8, (2.0 * optb / opv - 1.0).clip(-1.0, 1.0), 0.0)

    alpha_df = pd.DataFrame(
        {
            "slope3": slope3,
            "slope8": slope8,
            "d_slope3_1m": d_slope3_1m,
            "d_slope8_2m": d_slope8_2m,
            "dist_ema21": dist_ema21,
            "dist_ema60": dist_ema60,
            "trend_8_21": trend_8_21,
            "pos_60m": pos_60m,
            "pos_240m": pos_240m,
            "wick_imb_5m": wick_imb_5m,
            "clv_5m": clv_5m,
            "vol_fade_1m": vol_fade_1m,
            "perp_tbi_1m": perp_tbi_1m,
            "perp_tbi_5m": perp_tbi_5m,
            "perp_tbi_60m": perp_tbi_60m,
            "ret_15m_z": ret_15m_z,
            "ret_60m_z": ret_60m_z,
            "x_ret1_z": x_ret1_z,
            "x_ret5_z": x_ret5_z,
            "x_ret15_z": x_ret15_z,
            "x_div_1m": x_div_1m,
            "x_div_5m": x_div_5m,
            "x_tbi_1m": x_tbi_1m,
        },
        index=df.index,
    )
    alpha_df = alpha_df[list(BAR_ALPHA_COLS)].replace([np.inf, -np.inf], 0.0).fillna(0.0)
    vol_df = vol_df[list(VOL_FEATURE_NAMES)].replace([np.inf, -np.inf], 1e-4).fillna(1e-4)
    return vol_df.to_numpy(dtype=np.float64), alpha_df.to_numpy(dtype=np.float64)


def compute_single_point_features(
    v_row: np.ndarray,
    a_row: np.ndarray,
    *,
    spot_now: float,
    spot_open: float,
    secs_to_end: float,
    period_secs: float,
) -> tuple[np.ndarray, float, float]:
    """Assemble exact MM feature vector (1, 16), p_bs_rt, and bar-alpha vector (23,)."""
    t_left_min = max(float(secs_to_end) / 60.0, 0.05)
    t_left_frac = min(max(float(secs_to_end) / float(period_secs), 0.0), 1.0)
    ret_inbar = math.log(max(spot_now, 1e-9) / max(spot_open, 1e-9))

    v15 = max(float(v_row[2]), 1e-5)
    v60 = max(float(v_row[3]), 1e-5)
    vew = max(float(v_row[4]), 1e-5)
    pk5 = max(float(v_row[5]), 1e-5)

    sq_t = math.sqrt(t_left_min)
    z_rt = min(max(ret_inbar / (v15 * sq_t), -6.0), 6.0)
    z_pk5 = min(max(ret_inbar / (pk5 * sq_t), -6.0), 6.0)
    z_ew = min(max(ret_inbar / (vew * sq_t), -6.0), 6.0)
    z_60 = min(max(ret_inbar / (v60 * sq_t), -6.0), 6.0)
    p_bs_rt = float(np.clip(ndtr(z_rt), 0.005, 0.995))

    log_v = np.log(np.maximum(v_row, 1e-6))
    x_mm = np.concatenate(
        [
            np.array([z_rt, z_pk5, z_ew, z_60, abs(z_rt), t_left_frac], dtype=np.float64),
            log_v,
        ]
    ).reshape(1, -1)
    return x_mm, p_bs_rt, a_row
