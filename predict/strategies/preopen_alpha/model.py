"""Self-contained v7 T-1s pre-open Dual-Fusion residual-alpha feature and model module.

All features are strictly causal at ``T - 1s`` (using completed 1m bars up to
``[T - 1m, T)``, where at ``T - 2s ~ T - 1s`` the latest 1m bar is 97%~98%
complete).

v7 first-principles upgrade over v6 (validated across all 5 settlement anchors:
Binance ETH/BTC TWAP, Chainlink 70/30 proxy, Coinbase USD proxy & Real CLOB):
- Retains the 91-feature zero-intercept Ridge-Logit + Continuous-Drift linear
  backbone (smooth low-variance additive signal aggregation).
- Adds a strictly causal **LightGBM Dual-Fusion (F5)** layer over 97 features
  (91 linear features + 6 raw regime/clock context splitters):
  1. 3-seed bagged independent shallow fixed-offset LightGBM (``IndBag``,
     ``max_depth=3, num_leaves=7, reg_lambda=120``) for structural diversity.
  2. 3-seed bagged two-stage residual LightGBM (``ResHeavy``, ``max_depth=3,
     num_leaves=6, reg_lambda=400, min_child_samples=1000``) trained on
     chronological 5-block purged OOF linear logits to capture nonlinear
     regime-gated interactions (e.g., Perp-Spot basis level, vol shock, clock
     phase & 3m pin-bars).
  3. Cascade-safe residual gating (symmetric ``±0.18`` logit clip + smooth
     high-vol ``VolGate(tau=1.4, scale=0.8)`` suppression):

        raw_tilt = clip(0.85 * lin_tilt + 0.15 * ind_tilt + 0.70 * gate(res_tilt), -4, 4)
        logit(P(TWAP_Up | F_{T-1s})) = logit(p_prior) + damp(raw_tilt)
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..next5 import cache_key
from .events import (
    DEFAULT_JUMP_15M_GAMMA,
    DEFAULT_JUMP_15M_TAU,
    DEFAULT_MACRO_SHOCK_MULT,
    DEFAULT_VOL_SHOCK_GAMMA,
    DEFAULT_VOL_SHOCK_TAU,
    damp_alpha_tilt,
    damp_alpha_tilt_vec,
    is_macro_shock_window_vec,
    macro_event_status,
)

DATA_DIR = Path(__file__).resolve().parents[3] / "data"
MODEL_VERSION = 7
DEFAULT_TRAIN_DAYS = 180
DEFAULT_HALF_LIFE_DAYS = 60.0
DEFAULT_L2 = 500.0
DEFAULT_CONT_ALPHA = 0.25
DEFAULT_CONT_L2 = 1200.0
PROBIT_TO_LOGIT_SCALE = 1.702

# v7 Dual-Fusion (F5) defaults: 5-anchor winner with cascade-safe residual gating
DEFAULT_FUSION_LIN_WEIGHT = 0.85
DEFAULT_FUSION_IND_WEIGHT = 0.15
DEFAULT_FUSION_RES_WEIGHT = 0.70
DEFAULT_RES_CLIP_ABS = 0.18
DEFAULT_RES_VOL_GATE_TAU = 1.4
DEFAULT_RES_VOL_GATE_SCALE = 0.8
DEFAULT_LGBM_SEEDS: tuple[int, ...] = (42, 137, 2026)
DEFAULT_LGBM_IND_ROUNDS = 100
DEFAULT_LGBM_RES_ROUNDS = 50
DEFAULT_OOF_BLOCKS = 5
DEFAULT_OOF_PURGE = 12

DEFAULT_LGBM_IND_PARAMS: dict[str, Any] = {
    "max_depth": 3,
    "num_leaves": 7,
    "learning_rate": 0.025,
    "min_child_samples": 500,
    "reg_lambda": 120.0,
    "reg_alpha": 5.0,
    "colsample_bytree": 0.45,
    "subsample": 0.70,
    "subsample_freq": 1,
}

DEFAULT_LGBM_RES_PARAMS: dict[str, Any] = {
    "max_depth": 3,
    "num_leaves": 6,
    "learning_rate": 0.02,
    "min_child_samples": 1000,
    "reg_lambda": 400.0,
    "reg_alpha": 15.0,
    "colsample_bytree": 0.40,
    "subsample": 0.70,
    "subsample_freq": 1,
}

_BOOSTER_CACHE: dict[str, tuple[list[lgb.Booster], list[lgb.Booster]]] = {}

DEFAULT_FEE_RATES: dict[str, float] = {
    "ETH": 0.01,
    "BTC": 0.05,
}

# Full 91 validated linear features:
# 12 Base + 14 MA-Ribbon + 24 BOLL/KC/MACD/KDJ/CCI/VWAP + 18 1m-Micro
# + 8 Rust v3 + 5 v3 Pin/Vol + 2 v4 Vol-Shock + 3 v5 Perp-Spot Basis
# + 5 v6 Top-of-Hour / NTM Final-Minute / Order-Flow Absorption
FEATURES: tuple[str, ...] = (
    # 1. Base Regime / Centered RSI / Multi-horizon Taker Flow (12)
    "tz_1m",
    "crsi_14",
    "crsi_60",
    "ema_dev_240",
    "clv_180",
    "tbi_5",
    "tbi_15",
    "tbi_60",
    "mfi_60",
    "qh_x_crsi60",
    "hvol_x_crsi60",
    "crsi60_cube",
    # 2. Multi-scale 5m MA Ribbon & Volume-MA climax (14)
    "ma_dev_5",
    "ma_dev_10",
    "ma_dev_20",
    "ma_dev_30",
    "ma_dev_60",
    "ma_dev_99",
    "ma_dev_220",
    "spread_30_99",
    "spread_99_220",
    "slope_ma30_30m",
    "slope_ma99_60m",
    "vol_spike_x_dev30",
    "vol_spike_x_dev99",
    "cross_ma30_15m",
    # 3. BOLL / Keltner / TTM / MACD / KDJ / CCI / VWAP (24)
    "boll_b_1m_20",
    "boll_b_1m_60",
    "boll_b_5m_20",
    "boll_pierce_1m_20",
    "boll_pierce_5m_20",
    "boll_reentry_1m_20",
    "boll_sqz_x_b_1m_20",
    "boll_wide_x_b_1m_20",
    "kc_z_1m_20",
    "kc_z_5m_20",
    "ttm_sqz_x_boll",
    "macd_hist_1m",
    "macd_hist_5m",
    "macd_hist_chg_1m",
    "kdj_k_1m_14",
    "kdj_j_1m_14",
    "kdj_k_5m_9",
    "kdj_j_5m_9",
    "kdj_kd_diff_1m_14",
    "cci_1m_20",
    "cci_5m_20",
    "vwap_dev_15m",
    "vwap_dev_60m",
    "vwap_dev_240m",
    # 4. 1-Minute Intra-5m Microstructure & CVD (18)
    "m1_ret_1m_z",
    "m1_ret_2m_z",
    "m1_ret_3m_z",
    "m1_ret_5m_z",
    "m1_late_vs_early",
    "m1_accel_1m",
    "m1_intra5_signed_er",
    "m1_clv_1m",
    "m1_wick_asym_1m",
    "m1_clv_5m",
    "m1_tbi_1m",
    "m1_tbi_2m",
    "m1_tbi_3m",
    "m1_tbi_accel",
    "m1_whale_x_ret1m",
    "m1_volsurge_x_ret1m",
    "m1_cvd_15m",
    "m1_cvd_60m",
    # 5. Rust v3 conservative max(10m,30m,60m) vol & T-1s head-start interactions (8)
    "v3_ret1m_maxvol",
    "v3_ret2m_maxvol",
    "v3_ret5m_maxvol",
    "v3_ma30_dev_maxvol",
    "v3_vol_regime_ratio",
    "v3_hs_x_boll20",
    "v3_hs_x_clv1m",
    "v3_hs_x_volsurge",
    # 6. v3 Asymmetric 3m Volatility-Scaled Pin-Bars & 1m Volume Trend Dynamics (5)
    "pin_uw_3m",
    "pin_lw_3m",
    "signed_vol_5m",
    "signed_vol_15m",
    "vol_ramp5_x_ret5",
    # 7. v4 1h-vs-7d Volatility-Shock Regime Interactions (2)
    "vs7d_x_ret5",
    "vs7d_x_crsi60",
    # 8. v5 Binance Perp-Spot Basis Impulse (3)
    "perp_basis_chg_1m_v",
    "perp_basis_chg_5m_v",
    "perp_basis_chg_15m_v",
    # 9. v6 Top-of-Hour Clock-Phase, NTM Final-Minute Push & Order-Flow Absorption (5)
    "toh_x_ret5",
    "toh_x_crsi60",
    "ntm_x_ret1",
    "ntm_x_tbi1",
    "tbi_ret_div_5m",
)

# 6 raw regime/clock context columns passed only to tree splitters (91 + 6 = 97)
TREE_CONTEXT_FEATURES: tuple[str, ...] = (
    "vol_shock_1h_7d",
    "shock_15m_7d",
    "perp_basis_bps",
    "z_hs",
    "ctx_hour_utc",
    "ctx_min_in_hour",
)

TREE_FEATURES: tuple[str, ...] = FEATURES + TREE_CONTEXT_FEATURES

# Warmup covers MA(220) on 5m (1100m) + full 24h rolling median (1440m)
MIN_WARMUP_1M_BARS = 1450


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


def _prepare_1m_frame(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
    bars = df.set_index("open_time").sort_index()
    bars = bars[~bars.index.duplicated(keep="last")].asfreq("min")
    return bars


def _compute_1m_feature_table(
    bars: pd.DataFrame,
    *,
    override_last_headstart: float | None = None,
    vol_7d_5m: float | None = None,
    perp_close: pd.Series | None = None,
    override_last_perp_basis_bps: float | None = None,
) -> pd.DataFrame:
    """Compute all 91 causal features + p_mm + vol/jump shocks on a regular 1-minute bar grid."""
    o = bars["open"].astype(float)
    h = bars["high"].astype(float)
    lo = bars["low"].astype(float)
    c = bars["close"].astype(float)
    v = bars["volume"].astype(float)
    q = bars["quote_volume"].astype(float) if "quote_volume" in bars.columns else (v * c)
    tbq = (
        bars["taker_buy_quote"].astype(float)
        if "taker_buy_quote" in bars.columns
        else (0.5 * q)
    )
    trades = (
        bars["trades"].astype(float).replace(0.0, np.nan)
        if "trades" in bars.columns
        else pd.Series(1.0, index=bars.index)
    )

    ret1 = c.pct_change(fill_method=None)
    vol60 = ret1.rolling(60, min_periods=20).std().replace(0.0, np.nan)
    vol_med = vol60.rolling(1440, min_periods=120).median().replace(0.0, np.nan)
    vol_ratio = vol60 / vol_med

    # Rust v3 conservative multi-scale volatility: max(RMS_10m, RMS_30m, RMS_60m)
    lr = np.log(c).diff()
    sq = lr.pow(2)
    rms10 = sq.rolling(10, min_periods=10).mean().pow(0.5)
    rms30 = sq.rolling(30, min_periods=20).mean().pow(0.5)
    rms60 = sq.rolling(60, min_periods=30).mean().pow(0.5)
    max_vol_1m = pd.concat([rms10, rms30, rms60], axis=1).max(axis=1).replace(0.0, np.nan)
    sig_sec = max_vol_1m / math.sqrt(60.0)

    tr1 = pd.concat(
        [(h - lo), (h - c.shift(1)).abs(), (lo - c.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    atr20 = tr1.rolling(20, min_periods=10).mean().replace(0.0, np.nan)
    atr100 = tr1.rolling(100, min_periods=30).mean().replace(0.0, np.nan)

    feats: dict[str, pd.Series] = {}

    # === 1. Base Regime / Centered RSI / Multi-horizon Taker Flow (12) ===
    ema240 = c.ewm(span=240, adjust=False).mean()
    hh180 = h.rolling(180, min_periods=180).max()
    ll180 = lo.rolling(180, min_periods=180).min()
    delta_px = c.diff()
    mf_pos = (
        (delta_px.clip(lower=0.0) * q)
        .ewm(alpha=1.0 / 60.0, adjust=False, min_periods=60)
        .mean()
    )
    mf_neg = (
        ((-delta_px.clip(upper=0.0)) * q)
        .ewm(alpha=1.0 / 60.0, adjust=False, min_periods=60)
        .mean()
    )

    crsi_60 = _centered_rsi(c, 60)
    target_ts = bars.index + pd.Timedelta(minutes=1)
    is_qh_centered = pd.Series(
        (target_ts.minute % 15 == 0).astype(float) - (1.0 / 3.0),
        index=bars.index,
    )

    feats["tz_1m"] = np.tanh((c / c.shift(1) - 1.0) / vol60 / 2.0)
    feats["crsi_14"] = _centered_rsi(c, 14)
    feats["crsi_60"] = crsi_60
    feats["ema_dev_240"] = np.tanh((c / ema240 - 1.0) / (vol60 * math.sqrt(120.0)) / 2.0)
    feats["clv_180"] = 2.0 * (c - ll180) / (hh180 - ll180).replace(0.0, np.nan) - 1.0
    feats["tbi_5"] = _ewm_taker_imbalance(tbq, q, 5)
    feats["tbi_15"] = _ewm_taker_imbalance(tbq, q, 15)
    feats["tbi_60"] = _ewm_taker_imbalance(tbq, q, 60)
    feats["mfi_60"] = (mf_pos - mf_neg) / (mf_pos + mf_neg).replace(0.0, np.nan)
    feats["qh_x_crsi60"] = is_qh_centered * crsi_60
    feats["hvol_x_crsi60"] = np.maximum(vol_ratio - 1.4, 0.0) * crsi_60
    feats["crsi60_cube"] = crsi_60**3

    # === 2. Multi-scale 5m MA Ribbon & Volume-MA climax (14) ===
    mas: dict[int, pd.Series] = {}
    for k in (5, 10, 20, 30, 60, 99, 220):
        win = k * 5
        ma = c.rolling(win, min_periods=win).mean()
        mas[k] = ma
        denom = (vol60 * math.sqrt(float(win))).replace(0.0, np.nan)
        feats[f"ma_dev_{k}"] = np.tanh((c / ma - 1.0) / denom / 2.0)

    ma30, ma99, ma220 = mas[30], mas[99], mas[220]
    feats["spread_30_99"] = np.tanh((ma30 / ma99 - 1.0) / (vol60 * math.sqrt(300.0)) / 2.0)
    feats["spread_99_220"] = np.tanh((ma99 / ma220 - 1.0) / (vol60 * math.sqrt(750.0)) / 2.0)
    feats["slope_ma30_30m"] = np.tanh(
        (ma30 / ma30.shift(30) - 1.0) / (vol60 * math.sqrt(30.0)) / 1.5
    )
    feats["slope_ma99_60m"] = np.tanh(
        (ma99 / ma99.shift(60) - 1.0) / (vol60 * math.sqrt(60.0)) / 1.0
    )

    vol5 = v.rolling(5, min_periods=5).sum()
    vol5_ma10 = vol5.rolling(50, min_periods=25).mean().replace(0.0, np.nan)
    vol_spike = np.clip(vol5 / vol5_ma10 - 1.0, 0.0, 5.0)
    feats["vol_spike_x_dev30"] = vol_spike * feats["ma_dev_30"]
    feats["vol_spike_x_dev99"] = vol_spike * feats["ma_dev_99"]

    above30 = (c > ma30).astype(float)
    feats["cross_ma30_15m"] = above30 - above30.shift(15)

    # === 3. BOLL / Keltner / TTM / MACD / KDJ / CCI / VWAP (24) ===
    for tag, win in (("1m_20", 20), ("1m_60", 60), ("5m_20", 100)):
        mid = c.rolling(win, min_periods=win).mean()
        sd = c.rolling(win, min_periods=win).std().replace(0.0, np.nan)
        z_2s = (c - mid) / (2.0 * sd)
        feats[f"boll_b_{tag}"] = np.clip(z_2s, -2.5, 2.5)
        if tag in ("1m_20", "5m_20"):
            feats[f"boll_pierce_{tag}"] = np.sign(z_2s) * np.maximum(np.abs(z_2s) - 1.0, 0.0)
        if tag == "1m_20":
            bbw = (4.0 * sd) / mid.replace(0.0, np.nan)
            bbw_med = bbw.rolling(1440, min_periods=180).median().replace(0.0, np.nan)
            bbw_ratio = bbw / bbw_med
            was_out = np.sign(z_2s.shift(2)) * (np.abs(z_2s.shift(2)) > 1.0).astype(float)
            now_in = (np.abs(z_2s) <= 0.95).astype(float)
            feats["boll_reentry_1m_20"] = was_out * now_in
            feats["boll_sqz_x_b_1m_20"] = (bbw_ratio < 0.75).astype(float) * np.clip(
                z_2s, -2.0, 2.0
            )
            feats["boll_wide_x_b_1m_20"] = np.maximum(bbw_ratio - 1.3, 0.0) * np.clip(
                z_2s, -2.0, 2.0
            )

    kc_mid_20 = _ema(c, 20)
    feats["kc_z_1m_20"] = np.tanh(((c - kc_mid_20) / (2.0 * atr20 * math.sqrt(5.0))) / 2.0)

    kc_mid_100 = _ema(c, 100)
    feats["kc_z_5m_20"] = np.tanh(((c - kc_mid_100) / (2.0 * atr100 * math.sqrt(20.0))) / 2.0)

    sd20 = c.rolling(20, min_periods=20).std()
    ttm_sqz = (2.0 * sd20 < 1.5 * atr20 * math.sqrt(5.0)).astype(float)
    feats["ttm_sqz_x_boll"] = ttm_sqz * feats["boll_b_1m_20"]

    for tag, fast, slow, sig in (("1m", 12, 26, 9), ("5m", 60, 130, 45)):
        macd = (_ema(c, fast) - _ema(c, slow)) / c
        sig_line = _ema(macd, sig)
        hist = macd - sig_line
        norm = vol60 * math.sqrt(float(fast))
        feats[f"macd_hist_{tag}"] = np.tanh(hist / (norm * 0.4) / 2.0)
        if tag == "1m":
            feats["macd_hist_chg_1m"] = np.tanh((hist - hist.shift(5)) / (norm * 0.3) / 2.0)

    for tag, win in (("1m_14", 14), ("5m_9", 45)):
        hh = h.rolling(win, min_periods=win).max()
        ll = lo.rolling(win, min_periods=win).min()
        rsv = 2.0 * (c - ll) / (hh - ll).replace(0.0, np.nan) - 1.0
        k_val = rsv.ewm(alpha=1.0 / 3.0, adjust=False).mean()
        d_val = k_val.ewm(alpha=1.0 / 3.0, adjust=False).mean()
        feats[f"kdj_k_{tag}"] = k_val
        feats[f"kdj_j_{tag}"] = np.clip(3.0 * k_val - 2.0 * d_val, -2.0, 2.0)
        if tag == "1m_14":
            feats["kdj_kd_diff_1m_14"] = k_val - d_val

    tp = (h + lo + c) / 3.0
    for tag, win in (("1m_20", 20), ("5m_20", 100)):
        tp_ma = tp.rolling(win, min_periods=win).mean()
        tp_mad = (tp.rolling(win, min_periods=win).std() * 0.7979).replace(0.0, np.nan)
        feats[f"cci_{tag}"] = np.tanh(((tp - tp_ma) / (1.5 * tp_mad)) / 2.0)

    for w in (15, 60, 240):
        vwap = q.rolling(w, min_periods=w).sum() / v.rolling(w, min_periods=w).sum().replace(
            0.0, np.nan
        )
        feats[f"vwap_dev_{w}m"] = np.tanh((c / vwap - 1.0) / (vol60 * math.sqrt(float(w))) / 2.0)

    # === 4. 1-Minute Microstructure & CVD (18) ===
    ret_1m = c / o - 1.0
    ret_2m = c / c.shift(2) - 1.0
    ret_3m = c / c.shift(3) - 1.0
    ret_5m = c / c.shift(5) - 1.0
    ret_first3 = c.shift(2) / c.shift(5) - 1.0

    ret_1m_z = np.tanh(ret_1m / vol60 / 2.0)
    feats["m1_ret_1m_z"] = ret_1m_z
    feats["m1_ret_2m_z"] = np.tanh(ret_2m / (vol60 * math.sqrt(2.0)) / 2.0)
    feats["m1_ret_3m_z"] = np.tanh(ret_3m / (vol60 * math.sqrt(3.0)) / 2.0)
    feats["m1_ret_5m_z"] = np.tanh(ret_5m / (vol60 * math.sqrt(5.0)) / 2.0)
    feats["m1_late_vs_early"] = np.tanh(
        (ret_2m - ret_first3) / (vol60 * math.sqrt(5.0)) / 2.0
    )
    feats["m1_accel_1m"] = np.tanh((ret_1m - ret_1m.shift(1)) / (vol60 * math.sqrt(2.0)) / 2.0)

    sum_abs_1m = ret1.abs().rolling(5, min_periods=5).sum().replace(0.0, np.nan)
    feats["m1_intra5_signed_er"] = (ret_5m / sum_abs_1m).fillna(0.0)

    rng1 = (h - lo).replace(0.0, np.nan)
    clv_1m = ((2.0 * c - h - lo) / rng1).fillna(0.0)
    body_hi = pd.concat([o, c], axis=1).max(axis=1)
    body_lo = pd.concat([o, c], axis=1).min(axis=1)
    wick_asym_1m = (((body_lo - lo) - (h - body_hi)) / rng1).fillna(0.0)

    h5 = h.rolling(5, min_periods=5).max()
    l5 = lo.rolling(5, min_periods=5).min()
    rng5 = (h5 - l5).replace(0.0, np.nan)
    clv_5m = ((2.0 * c - h5 - l5) / rng5).fillna(0.0)

    tbi_1m = (2.0 * tbq / q.replace(0.0, np.nan) - 1.0).fillna(0.0)
    tbi_2m = (2.0 * tbq.rolling(2).sum() / q.rolling(2).sum().replace(0.0, np.nan) - 1.0).fillna(
        0.0
    )
    tbi_3m = (2.0 * tbq.rolling(3).sum() / q.rolling(3).sum().replace(0.0, np.nan) - 1.0).fillna(
        0.0
    )
    tbi_5m = (2.0 * tbq.rolling(5).sum() / q.rolling(5).sum().replace(0.0, np.nan) - 1.0).fillna(
        0.0
    )

    avg_sz = q / trades
    avg_sz_med = avg_sz.rolling(60, min_periods=20).median().replace(0.0, np.nan)
    sz_surge = np.clip(avg_sz / avg_sz_med - 1.0, 0.0, 4.0).fillna(0.0)

    v_med20 = v.rolling(20, min_periods=10).median().replace(0.0, np.nan)
    v_surge1 = np.clip(v / v_med20 - 1.0, 0.0, 5.0).fillna(0.0)
    v_surge4 = np.clip(v / v_med20 - 1.0, 0.0, 4.0).fillna(0.0)

    delta_q = 2.0 * tbq - q
    cvd_15m = (
        delta_q.rolling(15).sum() / q.rolling(15).sum().replace(0.0, np.nan)
    ).fillna(0.0)
    cvd_60m = (
        delta_q.rolling(60).sum() / q.rolling(60).sum().replace(0.0, np.nan)
    ).fillna(0.0)

    feats["m1_clv_1m"] = clv_1m
    feats["m1_wick_asym_1m"] = wick_asym_1m
    feats["m1_clv_5m"] = clv_5m
    feats["m1_tbi_1m"] = tbi_1m
    feats["m1_tbi_2m"] = tbi_2m
    feats["m1_tbi_3m"] = tbi_3m
    feats["m1_tbi_accel"] = tbi_1m - tbi_5m
    feats["m1_whale_x_ret1m"] = (sz_surge * ret_1m_z).fillna(0.0)
    feats["m1_volsurge_x_ret1m"] = (v_surge1 * ret_1m_z).fillna(0.0)
    feats["m1_cvd_15m"] = cvd_15m
    feats["m1_cvd_60m"] = cvd_60m

    # === 5. Rust v3 Multi-Scale Vol & T-1s Head-Start Interactions (8) ===
    ohlc4 = 0.25 * (o + h + lo + c)
    hs_diff = c - ohlc4
    if override_last_headstart is not None and len(hs_diff) > 0:
        hs_diff = hs_diff.copy()
        hs_diff.iloc[-1] = float(override_last_headstart)
    sd_261 = (c * sig_sec * math.sqrt(261.0)).replace(0.0, np.nan)
    z_hs = (hs_diff / sd_261).clip(-3.5, 3.5)

    feats["v3_ret1m_maxvol"] = np.tanh(ret_1m / max_vol_1m / 2.0)
    feats["v3_ret2m_maxvol"] = np.tanh(ret_2m / (max_vol_1m * math.sqrt(2.0)) / 2.0)
    feats["v3_ret5m_maxvol"] = np.tanh(ret_5m / (max_vol_1m * math.sqrt(5.0)) / 2.0)
    feats["v3_ma30_dev_maxvol"] = np.tanh(
        (c / ma30 - 1.0) / (max_vol_1m * math.sqrt(150.0)) / 2.0
    )
    feats["v3_vol_regime_ratio"] = np.tanh((rms10 / rms60.replace(0.0, np.nan) - 1.0) / 1.0)
    feats["v3_hs_x_boll20"] = z_hs * feats["boll_b_1m_20"].abs()
    feats["v3_hs_x_clv1m"] = z_hs * clv_1m.abs()
    feats["v3_hs_x_volsurge"] = z_hs * v_surge4

    # === 6. v3 Asymmetric 3m Volatility-Scaled Pin-Bars & 1m Volume Trend Dynamics (5) ===
    h3 = h.rolling(3, min_periods=3).max()
    l3 = lo.rolling(3, min_periods=3).min()
    o3 = o.shift(2)
    bh3 = pd.concat([o3, c], axis=1).max(axis=1)
    bl3 = pd.concat([o3, c], axis=1).min(axis=1)
    denom_3m = (c * vol60 * math.sqrt(3.0)).replace(0.0, np.nan)
    feats["pin_uw_3m"] = np.tanh(((h3 - bh3) / denom_3m) / 2.0)
    feats["pin_lw_3m"] = np.tanh(((bl3 - l3) / denom_3m) / 2.0)

    sign_bar = np.sign(c - o)
    feats["signed_vol_5m"] = (
        (v * sign_bar).rolling(5, min_periods=5).sum()
        / v.rolling(5, min_periods=5).sum().replace(0.0, np.nan)
    ).fillna(0.0)
    feats["signed_vol_15m"] = (
        (v * sign_bar).rolling(15, min_periods=15).sum()
        / v.rolling(15, min_periods=15).sum().replace(0.0, np.nan)
    ).fillna(0.0)

    v_last2 = v.rolling(2, min_periods=2).mean()
    v_first3 = v.shift(2).rolling(3, min_periods=3).mean().replace(0.0, np.nan)
    v_ramp5 = np.tanh(np.log((v_last2 / v_first3).clip(0.1, 10.0)) / 1.5)
    feats["vol_ramp5_x_ret5"] = v_ramp5 * feats["m1_ret_5m_z"]

    # === 7. v4 1h-vs-7d Volatility-Shock Regime Interactions (2) ===
    c_5m_end = c[bars.index.minute % 5 == 4]
    r5 = np.log(c_5m_end / c_5m_end.shift(1))
    sd5_1h = r5.rolling(12, min_periods=6).std().bfill()
    sd5_7d = r5.rolling(2016, min_periods=288).std().bfill()
    if sd5_7d.isna().all():
        # Graceful fallback when standalone caller supplies < 24h of 1m bars without vol_7d_5m
        sd5_7d = r5.rolling(288, min_periods=36).std().bfill()
    if vol_7d_5m is not None and math.isfinite(float(vol_7d_5m)) and float(vol_7d_5m) > 0.0:
        if len(sd5_7d) > 0:
            sd5_7d = sd5_7d.copy()
            sd5_7d.iloc[-1] = float(vol_7d_5m)
    vs_5m = np.clip(np.log((sd5_1h + 1e-12) / (sd5_7d + 1e-12)), -2.5, 2.5)
    vol_shock_1h_7d = vs_5m.reindex(bars.index).ffill().fillna(0.0)
    sd5_7d_1m = sd5_7d.reindex(bars.index).ffill().bfill().clip(lower=1e-6)
    ret_15m_abs = np.abs(np.log((c + 1e-12) / (c.shift(15) + 1e-12))).fillna(0.0)
    shock_15m_7d = (ret_15m_abs / (sd5_7d_1m * math.sqrt(3.0))).clip(0.0, 20.0).fillna(0.0)
    feats["vs7d_x_ret5"] = vol_shock_1h_7d * feats["m1_ret_5m_z"]
    feats["vs7d_x_crsi60"] = vol_shock_1h_7d * feats["crsi_60"]

    # === 8. v5 Binance Perp-Spot Basis Impulse (3) ===
    if perp_close is not None and len(perp_close) > 0:
        pp_c = perp_close.reindex(bars.index).astype(float)
        basis_bps = 10000.0 * np.log((pp_c + 1e-12) / (c + 1e-12))
        if (
            override_last_perp_basis_bps is not None
            and math.isfinite(float(override_last_perp_basis_bps))
            and len(basis_bps) > 0
        ):
            basis_bps = basis_bps.copy()
            basis_bps.iloc[-1] = float(override_last_perp_basis_bps)
        sp_vol60_bps = (lr * 10000.0).rolling(60, min_periods=20).std().clip(lower=1.0)
        for horizon in (1, 5, 15):
            d_bps = (basis_bps - basis_bps.shift(horizon)).clip(-40.0, 40.0)
            feats[f"perp_basis_chg_{horizon}m_v"] = (
                np.tanh(d_bps / (sp_vol60_bps * 0.5)).fillna(0.0)
            )
        out_basis_bps = basis_bps.fillna(0.0)
    else:
        zero_s = pd.Series(0.0, index=bars.index, dtype=float)
        feats["perp_basis_chg_1m_v"] = zero_s
        feats["perp_basis_chg_5m_v"] = zero_s
        feats["perp_basis_chg_15m_v"] = zero_s
        out_basis_bps = zero_s

    # === 9. v6 Top-of-Hour Clock-Phase, NTM Final-Minute Push & Order-Flow Absorption (5) ===
    is_toh_centered = pd.Series(
        (target_ts.minute == 0).astype(float) - (1.0 / 12.0),
        index=bars.index,
    )
    feats["toh_x_ret5"] = is_toh_centered * feats["m1_ret_5m_z"]
    feats["toh_x_crsi60"] = is_toh_centered * crsi_60

    # Expiring 5m window [T-5m, T) near-the-money kernel right before final minute [T-1m, T)
    ret_prev4m = (c.shift(1) / o.shift(4) - 1.0).fillna(0.0)
    z_prev4m = (ret_prev4m / (vol60 * 2.0 + 1e-8)).clip(-5.0, 5.0).fillna(0.0)
    prev_ntm = np.exp(-0.5 * (z_prev4m**2))
    feats["ntm_x_ret1"] = prev_ntm * ret_1m_z
    feats["ntm_x_tbi1"] = prev_ntm * tbi_1m
    feats["tbi_ret_div_5m"] = (tbi_5m - feats["m1_ret_5m_z"]).clip(-2.0, 2.0)

    out = pd.DataFrame(feats, index=bars.index)
    out["sig_sec"] = sig_sec
    out["z_hs"] = z_hs
    out["ohlc4"] = ohlc4
    out["close_px"] = c
    out["vol_shock_1h_7d"] = vol_shock_1h_7d
    out["shock_15m_7d"] = shock_15m_7d
    out["perp_basis_bps"] = out_basis_bps
    out["ctx_hour_utc"] = target_ts.hour.astype(float)
    out["ctx_min_in_hour"] = target_ts.minute.astype(float)
    return out


def _prepare_perp_close(raw_perp: pd.DataFrame | None) -> pd.Series | None:
    if raw_perp is None or len(raw_perp) == 0:
        return None
    df = raw_perp[["open_time", "close"]].copy()
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
    s = df.set_index("open_time")["close"].astype(float).sort_index()
    return s[~s.index.duplicated(keep="last")]


def preopen_features(
    raw: pd.DataFrame,
    *,
    raw_perp: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute strictly causal T-1s pre-open features indexed by target 5m ``window_start``.

    Each row at index ``T`` uses ONLY 1m bars up through ``[T - 1m, T)``.
    """
    bars = _prepare_1m_frame(raw)
    perp_close = _prepare_perp_close(raw_perp)
    tbl = _compute_1m_feature_table(bars, perp_close=perp_close)
    # Bar [T - 1m, T) closes at T -> aligns causally to target window [T, T + 5m)
    tbl.index = tbl.index + pd.Timedelta(minutes=1)
    windows = tbl[tbl.index == tbl.index.floor("5min")].copy()
    windows = windows.replace([np.inf, -np.inf], np.nan).dropna(subset=[*FEATURES, "z_hs"])
    windows["p_mm"] = _norm_cdf_array(windows["z_hs"].to_numpy(dtype=float))
    windows["logit_mm"] = logit(windows["p_mm"].to_numpy(dtype=float))
    return windows


_PARTIAL_FLOW_COLS = (
    "volume",
    "quote_volume",
    "taker_buy_base",
    "taker_buy_quote",
    "trades",
)


def _prorate_partial_bar(bar: dict, elapsed_secs: float | None) -> dict:
    """Causally pro-rate cumulative flow fields of an in-progress 1m bar to 60s scale.

    - Leaves ratios (``taker_buy_quote / quote_volume``, ``quote_volume / trades``) invariant.
    - Caps scaling at 4.0x (``max(elapsed_secs, 15.0)``) to avoid early-second noise blowup.
    - Returns unmodified bar when ``elapsed_secs`` is None or ``>= 57.0`` (exact T-3s..T-1s parity).
    """
    if elapsed_secs is None or not math.isfinite(elapsed_secs) or elapsed_secs >= 57.0:
        return bar
    scale = 60.0 / max(float(elapsed_secs), 15.0)
    out = dict(bar)
    for col in _PARTIAL_FLOW_COLS:
        val = out.get(col)
        if val is not None and math.isfinite(float(val)):
            out[col] = float(val) * scale
    return out


def latest_preopen_features(
    raw_1m: pd.DataFrame,
    *,
    partial_bar: dict | None = None,
    partial_elapsed_secs: float | None = None,
    live_headstart_diff: float | None = None,
    vol_7d_5m: float | None = None,
    raw_perp_1m: pd.DataFrame | None = None,
    partial_perp_bar: dict | None = None,
    live_perp_basis_bps: float | None = None,
) -> dict[str, float]:
    """Compute a single live [T-60s, T-1s] feature dict from recent 1m bars + forming bar."""
    frame = raw_1m.tail(MIN_WARMUP_1M_BARS + 150).copy()
    if partial_bar is not None:
        scaled_bar = _prorate_partial_bar(partial_bar, partial_elapsed_secs)
        frame = pd.concat([frame, pd.DataFrame([scaled_bar])], ignore_index=True)
    bars = _prepare_1m_frame(frame)

    perp_close: pd.Series | None = None
    if raw_perp_1m is not None and len(raw_perp_1m) > 0:
        pframe = raw_perp_1m.tail(120).copy()
        if partial_perp_bar is not None:
            pframe = pd.concat([pframe, pd.DataFrame([partial_perp_bar])], ignore_index=True)
        perp_close = _prepare_perp_close(pframe)

    tbl = _compute_1m_feature_table(
        bars,
        override_last_headstart=live_headstart_diff,
        vol_7d_5m=vol_7d_5m,
        perp_close=perp_close,
        override_last_perp_basis_bps=live_perp_basis_bps,
    )
    row = tbl.iloc[-1]
    out_cols = (
        *FEATURES,
        "z_hs",
        "sig_sec",
        "vol_shock_1h_7d",
        "shock_15m_7d",
        "perp_basis_bps",
        "ctx_hour_utc",
        "ctx_min_in_hour",
    )
    result = {col: float(row[col]) for col in out_cols}
    if any(not math.isfinite(val) for val in result.values()):
        raise ValueError(
            f"实时特征存在 NaN/Inf，请确认至少提供 {MIN_WARMUP_1M_BARS} 根连续 1m K 线"
        )
    result["p_mm"] = float(0.5 * (1.0 + math.erf(result["z_hs"] / math.sqrt(2.0))))
    return result


def training_frame(
    raw: pd.DataFrame,
    *,
    raw_perp: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Attach 60s-TWAP (OHLC4 proxy) and Binance spot 5m direction targets to preopen features."""
    bars = _prepare_1m_frame(raw)
    ohlc4 = 0.25 * (bars["open"] + bars["high"] + bars["low"] + bars["close"])

    # Open TWAP = [T - 1m, T) shifted +1m to T; Close TWAP = [T + 4m, T + 5m) shifted -4m to T
    open_twap = ohlc4.copy()
    open_twap.index = open_twap.index + pd.Timedelta(minutes=1)
    close_twap = ohlc4.copy()
    close_twap.index = close_twap.index - pd.Timedelta(minutes=4)

    spot_5m = bars.resample("5min").agg(
        open_px=("open", "first"),
        close_px=("close", "last"),
        n=("close", "size"),
    )
    spot_5m = spot_5m[spot_5m["n"] == 5].copy()
    spot_5m["up_spot"] = (spot_5m["close_px"] > spot_5m["open_px"]).astype(float)

    twap_df = pd.DataFrame({"open_twap": open_twap, "close_twap": close_twap})
    twap_df = twap_df[twap_df.index == twap_df.index.floor("5min")].dropna()
    twap_df["up_twap"] = (twap_df["close_twap"] > twap_df["open_twap"]).astype(float)

    feats = preopen_features(raw, raw_perp=raw_perp)
    joined = feats.join(twap_df, how="inner").join(spot_5m[["up_spot"]], how="inner")
    sd_261 = (joined["close_px"] * joined["sig_sec"] * math.sqrt(261.0)).replace(0.0, np.nan)
    joined["fut_z"] = ((joined["close_twap"] - joined["close_px"]) / sd_261).clip(-2.5, 2.5)
    return joined.dropna(subset=[*FEATURES, "up_twap", "logit_mm", "fut_z"])


def fit_fixed_offset_logistic(
    x: np.ndarray,
    y: np.ndarray,
    offset: np.ndarray,
    *,
    l2: float = DEFAULT_L2,
    sample_weight: np.ndarray | None = None,
    z_fut: np.ndarray | None = None,
    cont_alpha: float = 0.0,
    cont_l2: float = DEFAULT_CONT_L2,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Zero-intercept weighted Newton-IRLS L2 logistic + optional continuous-drift Ridge blend.

    Returns ``(coef, scale, n_eff)`` where ``coef`` is a single unified standardized logit
    coefficient vector ready for ``(x / scale) @ coef``.
    """
    n = len(y)
    if sample_weight is None:
        sw = np.ones(n, dtype=float)
    else:
        sw = np.asarray(sample_weight, dtype=float)
    sw_sum = float(np.sum(sw))
    sw_sq_sum = float(np.sum(sw**2))
    n_eff = (sw_sum * sw_sum) / max(sw_sq_sum, 1e-12)
    sw_n = sw * (n / max(sw_sum, 1e-12))

    mean = np.average(x, axis=0, weights=sw_n)
    var = np.average((x - mean) ** 2, axis=0, weights=sw_n)
    scale = np.sqrt(np.maximum(var, 1e-16))
    xs = x / scale
    d = xs.shape[1]

    # Scale regularization inversely with effective sample ratio so L2 strength stays invariant
    ratio = n / max(n_eff, 1.0)
    eff_l2 = float(l2) * ratio
    w_bin = np.zeros(d, dtype=float)
    eye = eff_l2 * np.eye(d, dtype=float)
    for _ in range(30):
        p = np.asarray(sigmoid(offset + xs @ w_bin), dtype=float)
        wt = sw_n * np.clip(p * (1.0 - p), 1e-6, 0.25)
        grad = xs.T @ (sw_n * (p - y)) + eff_l2 * w_bin
        hess = (xs.T * wt) @ xs + eye
        step = np.linalg.solve(hess, grad)
        w_bin -= step
        if float(np.max(np.abs(step))) < 1e-8:
            break

    if cont_alpha <= 0.0 or z_fut is None:
        return w_bin, scale, float(n_eff)

    eff_cont_l2 = float(cont_l2) * ratio
    w_z = np.linalg.solve(
        (xs.T * sw_n) @ xs + eff_cont_l2 * np.eye(d, dtype=float),
        xs.T @ (sw_n * np.asarray(z_fut, dtype=float)),
    )
    w_cont = PROBIT_TO_LOGIT_SCALE * w_z
    w_comb = (1.0 - float(cont_alpha)) * w_bin + float(cont_alpha) * w_cont
    return w_comb, scale, float(n_eff)


def _normalize_weights(sw: np.ndarray) -> np.ndarray:
    arr = np.asarray(sw, dtype=float)
    total = float(np.sum(arr))
    return arr * (len(arr) / max(total, 1e-12))


def _fit_lgbm_bagged_strings(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    sw_n: np.ndarray,
    init_tr: np.ndarray,
    cols: list[str],
    *,
    params: dict[str, Any],
    num_boost_round: int,
    seeds: tuple[int, ...] = DEFAULT_LGBM_SEEDS,
) -> list[str]:
    x32 = np.asarray(x_tr, dtype=np.float32)
    y32 = np.asarray(y_tr, dtype=np.float32)
    init64 = np.asarray(init_tr, dtype=np.float64)
    model_strings: list[str] = []
    for sd in seeds:
        dtrain = lgb.Dataset(
            x32,
            label=y32,
            weight=sw_n,
            init_score=init64,
            feature_name=cols,
            free_raw_data=True,
        )
        full_params = {
            "objective": "binary",
            "boosting_type": "gbdt",
            "boost_from_average": False,
            "verbosity": -1,
            "n_jobs": -1,
            "seed": sd,
            "bagging_seed": sd + 11,
            "feature_fraction_seed": sd + 23,
            **params,
        }
        bst = lgb.train(full_params, dtrain, num_boost_round=num_boost_round)
        model_strings.append(bst.model_to_string())
    return model_strings


def _compute_purged_oof_linear(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    off_tr: np.ndarray,
    z_tr: np.ndarray,
    sw: np.ndarray,
    *,
    l2: float,
    cont_alpha: float,
    cont_l2: float,
    n_blocks: int = DEFAULT_OOF_BLOCKS,
    purge: int = DEFAULT_OOF_PURGE,
) -> np.ndarray:
    """Chronological block-OOF linear tilts with purge gap for leak-free residual boosting."""
    n = len(y_tr)
    oof = np.zeros(n, dtype=float)
    edges = np.linspace(0, n, n_blocks + 1, dtype=int)
    for k in range(n_blocks):
        a, b = int(edges[k]), int(edges[k + 1])
        mask_fit = np.ones(n, dtype=bool)
        mask_fit[max(0, a - purge) : min(n, b + purge)] = False
        coef, scale, _ = fit_fixed_offset_logistic(
            x_tr[mask_fit],
            y_tr[mask_fit],
            off_tr[mask_fit],
            l2=l2,
            sample_weight=sw[mask_fit],
            z_fut=z_tr[mask_fit],
            cont_alpha=cont_alpha,
            cont_l2=cont_l2,
        )
        oof[a:b] = np.clip((x_tr[a:b] / scale) @ coef, -4.0, 4.0)
    return oof


def _get_fusion_boosters(model: dict) -> tuple[list[lgb.Booster], list[lgb.Booster]] | None:
    fusion = model.get("lgbm_fusion")
    if not fusion:
        return None
    ind_strs: list[str] = list(fusion.get("ind_models", ()))
    res_strs: list[str] = list(fusion.get("res_models", ()))
    if not ind_strs and not res_strs:
        return None
    h = hashlib.sha256()
    for s in ind_strs:
        h.update(b"I:")
        h.update(s.encode("utf-8"))
    for s in res_strs:
        h.update(b"R:")
        h.update(s.encode("utf-8"))
    key = h.hexdigest()
    cached = _BOOSTER_CACHE.get(key)
    if cached is not None:
        return cached
    ind_boosters = [lgb.Booster(model_str=s) for s in ind_strs]
    res_boosters = [lgb.Booster(model_str=s) for s in res_strs]
    if len(_BOOSTER_CACHE) > 16:
        _BOOSTER_CACHE.clear()
    _BOOSTER_CACHE[key] = (ind_boosters, res_boosters)
    return ind_boosters, res_boosters


def _gate_residual_scalar(
    res: float,
    vol_shock_1h_7d: float,
    shock_15m_7d: float,
    *,
    clip_abs: float = DEFAULT_RES_CLIP_ABS,
    vol_gate_tau: float = DEFAULT_RES_VOL_GATE_TAU,
    vol_gate_scale: float = DEFAULT_RES_VOL_GATE_SCALE,
) -> float:
    r = min(max(float(res), -clip_abs), clip_abs)
    shock = max(float(vol_shock_1h_7d), float(shock_15m_7d))
    excess = max(shock - vol_gate_tau, 0.0)
    mult = 1.0 / (1.0 + (excess / vol_gate_scale) ** 2)
    return r * mult


def _gate_residual_vec(
    res: np.ndarray,
    vol_shock_1h_7d: np.ndarray,
    shock_15m_7d: np.ndarray,
    *,
    clip_abs: float = DEFAULT_RES_CLIP_ABS,
    vol_gate_tau: float = DEFAULT_RES_VOL_GATE_TAU,
    vol_gate_scale: float = DEFAULT_RES_VOL_GATE_SCALE,
) -> np.ndarray:
    r = np.clip(np.asarray(res, dtype=float), -clip_abs, clip_abs)
    shock = np.maximum(
        np.asarray(vol_shock_1h_7d, dtype=float),
        np.asarray(shock_15m_7d, dtype=float),
    )
    excess = np.maximum(shock - vol_gate_tau, 0.0)
    mult = 1.0 / (1.0 + (excess / vol_gate_scale) ** 2)
    return r * mult


def model_path_for(symbol: str) -> Path:
    return DATA_DIR / f"preopen_alpha_{symbol.lower()}_model.json"


def load_perp_1m(symbol: str) -> pd.DataFrame | None:
    """Load local Binance USD-M Perpetual Futures 1m parquet if present."""
    parquet = DATA_DIR / f"{symbol.lower()}_perp_1m.parquet"
    if not parquet.exists():
        return None
    return pd.read_parquet(parquet)


def fit_model(
    raw: pd.DataFrame,
    *,
    symbol: str = "ETH",
    raw_perp: pd.DataFrame | None = None,
    train_end: str | None = None,
    train_days: int | None = DEFAULT_TRAIN_DAYS,
    half_life_days: float | None = DEFAULT_HALF_LIFE_DAYS,
    l2: float = DEFAULT_L2,
    cont_alpha: float = DEFAULT_CONT_ALPHA,
    cont_l2: float = DEFAULT_CONT_L2,
    enable_lgbm: bool = True,
) -> dict:
    """Train a strictly causal v7 Dual-Fusion (F5) fixed-offset residual-alpha model.

    Combines the 91-feature Ridge-Logit + Continuous-Drift linear backbone with
    3-seed bagged independent shallow LightGBM (``IndBag``) and 3-seed bagged
    two-stage residual LightGBM (``ResHeavy``) over 97 features, protected by
    symmetric residual clipping and smooth high-vol cascade gating.
    """
    perp_df = load_perp_1m(symbol) if raw_perp is None else raw_perp
    frame = training_frame(raw, raw_perp=perp_df)
    if frame.empty:
        raise ValueError(f"preopen-alpha-5m ({symbol}) 无可用训练样本")

    end_ts = frame.index.max() if train_end is None else pd.Timestamp(train_end)
    if train_end is not None:
        train = frame[frame.index < end_ts]
    else:
        train = frame

    if train_days is not None and train_days > 0:
        start_ts = end_ts - pd.Timedelta(days=int(train_days))
        train = train[train.index >= start_ts]

    if len(train) < 2000:
        raise ValueError(f"preopen-alpha-5m ({symbol}) 训练样本不足: {len(train)}")

    if half_life_days is not None and half_life_days > 0.0:
        age_days = np.maximum(
            (end_ts - train.index).total_seconds().to_numpy(dtype=float) / 86400.0,
            0.0,
        )
        sw = np.power(0.5, age_days / float(half_life_days))
    else:
        sw = np.ones(len(train), dtype=float)

    x_tr = train.loc[:, list(FEATURES)].to_numpy(dtype=float)
    y_tr = train["up_twap"].to_numpy(dtype=float)
    z_tr = train["fut_z"].to_numpy(dtype=float)
    off_tr = train["logit_mm"].to_numpy(dtype=float)
    coef, scale, n_eff = fit_fixed_offset_logistic(
        x_tr,
        y_tr,
        off_tr,
        l2=l2,
        sample_weight=sw,
        z_fut=z_tr,
        cont_alpha=cont_alpha,
        cont_l2=cont_l2,
    )

    lgbm_fusion: dict[str, Any] | None = None
    if enable_lgbm:
        sw_n = _normalize_weights(sw)
        tree_cols = list(TREE_FEATURES)
        x_tree = train.loc[:, tree_cols].to_numpy(dtype=np.float32)
        ind_models = _fit_lgbm_bagged_strings(
            x_tree,
            y_tr,
            sw_n,
            off_tr,
            tree_cols,
            params=DEFAULT_LGBM_IND_PARAMS,
            num_boost_round=DEFAULT_LGBM_IND_ROUNDS,
            seeds=DEFAULT_LGBM_SEEDS,
        )
        oof_lin = _compute_purged_oof_linear(
            x_tr,
            y_tr,
            off_tr,
            z_tr,
            sw,
            l2=l2,
            cont_alpha=cont_alpha,
            cont_l2=cont_l2,
        )
        res_models = _fit_lgbm_bagged_strings(
            x_tree,
            y_tr,
            sw_n,
            off_tr + oof_lin,
            tree_cols,
            params=DEFAULT_LGBM_RES_PARAMS,
            num_boost_round=DEFAULT_LGBM_RES_ROUNDS,
            seeds=DEFAULT_LGBM_SEEDS,
        )
        lgbm_fusion = {
            "arch": "F5_dual_fusion_v7",
            "tree_features": tree_cols,
            "lin_weight": DEFAULT_FUSION_LIN_WEIGHT,
            "ind_weight": DEFAULT_FUSION_IND_WEIGHT,
            "res_weight": DEFAULT_FUSION_RES_WEIGHT,
            "res_clip_abs": DEFAULT_RES_CLIP_ABS,
            "res_vol_gate_tau": DEFAULT_RES_VOL_GATE_TAU,
            "res_vol_gate_scale": DEFAULT_RES_VOL_GATE_SCALE,
            "seeds": list(DEFAULT_LGBM_SEEDS),
            "ind_rounds": DEFAULT_LGBM_IND_ROUNDS,
            "res_rounds": DEFAULT_LGBM_RES_ROUNDS,
            "ind_models": ind_models,
            "res_models": res_models,
        }

    sym = symbol.upper()
    return {
        "version": MODEL_VERSION,
        "symbol": sym,
        "target": "up_twap_ohlc4_plus_fut_z_lgbm_f5",
        "decision_timing": "T-2s_to_T-1s",
        "beta0": 1.0,
        "zero_intercept": True,
        "perp_enabled": perp_df is not None and len(perp_df) > 0,
        "train_start": train.index.min().isoformat(),
        "train_end": (
            train.index.max().isoformat() if train_end is None else str(train_end)
        ),
        "train_days": int(train_days) if train_days is not None else None,
        "half_life_days": float(half_life_days) if half_life_days is not None else None,
        "train_rows": int(len(train)),
        "n_eff": round(n_eff, 1),
        "train_up_rate": round(float(train["up_twap"].mean()), 5),
        "l2": float(l2),
        "cont_alpha": float(cont_alpha),
        "cont_l2": float(cont_l2),
        "vol_shock_tau": DEFAULT_VOL_SHOCK_TAU,
        "vol_shock_gamma": DEFAULT_VOL_SHOCK_GAMMA,
        "jump_15m_tau": DEFAULT_JUMP_15M_TAU,
        "jump_15m_gamma": DEFAULT_JUMP_15M_GAMMA,
        "macro_shock_mult": DEFAULT_MACRO_SHOCK_MULT,
        "default_fee_rate": DEFAULT_FEE_RATES.get(sym, 0.01),
        "features": list(FEATURES),
        "scale": {name: float(val) for name, val in zip(FEATURES, scale, strict=True)},
        "coef": {name: float(val) for name, val in zip(FEATURES, coef, strict=True)},
        "lgbm_fusion": lgbm_fusion,
    }


def save_model(model: dict, path: Path | None = None) -> Path:
    target = model_path_for(str(model.get("symbol", "ETH"))) if path is None else path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(model, indent=2, sort_keys=True), encoding="utf-8")
    return target


def load_model(
    symbol: str = "ETH",
    raw: pd.DataFrame | None = None,
    path: Path | None = None,
    *,
    raw_perp: pd.DataFrame | None = None,
    train_end: str | None = None,
    train_days: int | None = DEFAULT_TRAIN_DAYS,
    half_life_days: float | None = DEFAULT_HALF_LIFE_DAYS,
    cont_alpha: float = DEFAULT_CONT_ALPHA,
) -> dict:
    """Load cached v7 preopen-alpha model or fit and persist it from local 1m parquet."""
    sym = symbol.upper()
    target = model_path_for(sym) if path is None else path
    if target.exists():
        model = json.loads(target.read_text(encoding="utf-8"))
        end_ok = train_end is None or model.get("train_end") == train_end
        fusion = model.get("lgbm_fusion")
        fusion_ok = (
            isinstance(fusion, dict)
            and tuple(fusion.get("tree_features", ())) == TREE_FEATURES
            and bool(fusion.get("ind_models"))
            and bool(fusion.get("res_models"))
        )
        if (
            model.get("version") == MODEL_VERSION
            and model.get("symbol") == sym
            and end_ok
            and tuple(model.get("features", ())) == FEATURES
            and fusion_ok
        ):
            # Pre-warm booster cache on load so live inference is sub-millisecond
            _get_fusion_boosters(model)
            return model
    if raw is None:
        parquet = DATA_DIR / f"{sym.lower()}_1m.parquet"
        if not parquet.exists():
            raise FileNotFoundError(f"缺少 {parquet}，请先下载 {sym} 1m 数据")
        raw = pd.read_parquet(parquet)
    model = fit_model(
        raw,
        symbol=sym,
        raw_perp=raw_perp,
        train_end=train_end,
        train_days=train_days,
        half_life_days=half_life_days,
        cont_alpha=cont_alpha,
    )
    save_model(model, target)
    _get_fusion_boosters(model)
    return model


def predict_tilt_dict(
    feature_dict: dict[str, float],
    model: dict,
    *,
    ts_sec: int | None = None,
    apply_damping: bool = True,
) -> float:
    """Compute scalar logit alpha tilt (v7 Dual-Fusion + causal Bayesian shock damping)."""
    total = 0.0
    scale = model["scale"]
    coef = model["coef"]
    for name in model["features"]:
        total += (float(feature_dict[name]) / float(scale[name])) * float(coef[name])
    lin_tilt = float(min(max(total, -4.0), 4.0))

    vs = float(feature_dict.get("vol_shock_1h_7d", 0.0))
    s15 = float(feature_dict.get("shock_15m_7d", 0.0))

    boosters = _get_fusion_boosters(model)
    if boosters is not None:
        ind_boosters, res_boosters = boosters
        fusion = model["lgbm_fusion"]
        t_cols: list[str] = list(fusion["tree_features"])
        x_row = np.array([[float(feature_dict[c]) for c in t_cols]], dtype=np.float32)

        ind_tilt = 0.0
        if ind_boosters:
            ind_tilt = float(
                sum(float(b.predict(x_row, raw_score=True, num_threads=1)[0]) for b in ind_boosters)
                / len(ind_boosters)
            )
            ind_tilt = float(min(max(ind_tilt, -4.0), 4.0))

        res_tilt = 0.0
        if res_boosters:
            res_raw = float(
                sum(float(b.predict(x_row, raw_score=True, num_threads=1)[0]) for b in res_boosters)
                / len(res_boosters)
            )
            res_raw = float(min(max(res_raw, -4.0), 4.0))
            res_tilt = _gate_residual_scalar(
                res_raw,
                vs,
                s15,
                clip_abs=float(fusion.get("res_clip_abs", DEFAULT_RES_CLIP_ABS)),
                vol_gate_tau=float(fusion.get("res_vol_gate_tau", DEFAULT_RES_VOL_GATE_TAU)),
                vol_gate_scale=float(
                    fusion.get("res_vol_gate_scale", DEFAULT_RES_VOL_GATE_SCALE)
                ),
            )

        w_lin = float(fusion.get("lin_weight", DEFAULT_FUSION_LIN_WEIGHT))
        w_ind = float(fusion.get("ind_weight", DEFAULT_FUSION_IND_WEIGHT))
        w_res = float(fusion.get("res_weight", DEFAULT_FUSION_RES_WEIGHT))
        fused = w_lin * lin_tilt + w_ind * ind_tilt + w_res * res_tilt
        raw_tilt = float(min(max(fused, -4.0), 4.0))
    else:
        raw_tilt = lin_tilt

    if not apply_damping:
        return raw_tilt
    in_macro = macro_event_status(ts_sec).in_shock_window if ts_sec is not None else False
    return damp_alpha_tilt(
        raw_tilt,
        vs,
        shock_15m_7d=s15,
        in_macro_window=in_macro,
        tau=float(model.get("vol_shock_tau", DEFAULT_VOL_SHOCK_TAU)),
        gamma=float(model.get("vol_shock_gamma", DEFAULT_VOL_SHOCK_GAMMA)),
        jump_tau=float(model.get("jump_15m_tau", DEFAULT_JUMP_15M_TAU)),
        jump_gamma=float(model.get("jump_15m_gamma", DEFAULT_JUMP_15M_GAMMA)),
        macro_mult=float(model.get("macro_shock_mult", DEFAULT_MACRO_SHOCK_MULT)),
    )


def predict_tilt(
    frame: pd.DataFrame,
    model: dict,
    *,
    apply_damping: bool = True,
) -> pd.Series:
    """Vectorized logit alpha tilt (v7 Dual-Fusion + causal Bayesian shock damping)."""
    cols = list(model["features"])
    scale = np.array([float(model["scale"][name]) for name in cols], dtype=float)
    coef = np.array([float(model["coef"][name]) for name in cols], dtype=float)
    x = frame.loc[:, cols].to_numpy(dtype=float) / scale
    lin_tilt = np.clip(x @ coef, -4.0, 4.0)

    vs = (
        frame["vol_shock_1h_7d"].to_numpy(dtype=float)
        if "vol_shock_1h_7d" in frame.columns
        else np.zeros(len(frame), dtype=float)
    )
    s15 = (
        frame["shock_15m_7d"].to_numpy(dtype=float)
        if "shock_15m_7d" in frame.columns
        else np.zeros(len(frame), dtype=float)
    )

    boosters = _get_fusion_boosters(model)
    if boosters is not None:
        ind_boosters, res_boosters = boosters
        fusion = model["lgbm_fusion"]
        t_cols = list(fusion["tree_features"])
        x_tree = frame.loc[:, t_cols].to_numpy(dtype=np.float32)

        ind_tilt = np.zeros(len(frame), dtype=float)
        if ind_boosters:
            for b in ind_boosters:
                ind_tilt += np.asarray(b.predict(x_tree, raw_score=True), dtype=float)
            ind_tilt = np.clip(ind_tilt / float(len(ind_boosters)), -4.0, 4.0)

        res_tilt = np.zeros(len(frame), dtype=float)
        if res_boosters:
            res_raw = np.zeros(len(frame), dtype=float)
            for b in res_boosters:
                res_raw += np.asarray(b.predict(x_tree, raw_score=True), dtype=float)
            res_raw = np.clip(res_raw / float(len(res_boosters)), -4.0, 4.0)
            res_tilt = _gate_residual_vec(
                res_raw,
                vs,
                s15,
                clip_abs=float(fusion.get("res_clip_abs", DEFAULT_RES_CLIP_ABS)),
                vol_gate_tau=float(fusion.get("res_vol_gate_tau", DEFAULT_RES_VOL_GATE_TAU)),
                vol_gate_scale=float(
                    fusion.get("res_vol_gate_scale", DEFAULT_RES_VOL_GATE_SCALE)
                ),
            )

        w_lin = float(fusion.get("lin_weight", DEFAULT_FUSION_LIN_WEIGHT))
        w_ind = float(fusion.get("ind_weight", DEFAULT_FUSION_IND_WEIGHT))
        w_res = float(fusion.get("res_weight", DEFAULT_FUSION_RES_WEIGHT))
        tilt = np.clip(w_lin * lin_tilt + w_ind * ind_tilt + w_res * res_tilt, -4.0, 4.0)
    else:
        tilt = lin_tilt

    if apply_damping and "vol_shock_1h_7d" in frame.columns:
        s15_opt = (
            frame["shock_15m_7d"].to_numpy(dtype=float)
            if "shock_15m_7d" in frame.columns
            else None
        )
        in_macro = None
        if isinstance(frame.index, pd.DatetimeIndex):
            ts_sec = (frame.index.asi8 // 10**9).astype(np.int64)
            in_macro = is_macro_shock_window_vec(ts_sec)
        tilt = damp_alpha_tilt_vec(
            tilt,
            vs,
            shock_15m_7d=s15_opt,
            in_macro_window=in_macro,
            tau=float(model.get("vol_shock_tau", DEFAULT_VOL_SHOCK_TAU)),
            gamma=float(model.get("vol_shock_gamma", DEFAULT_VOL_SHOCK_GAMMA)),
            jump_tau=float(model.get("jump_15m_tau", DEFAULT_JUMP_15M_TAU)),
            jump_gamma=float(model.get("jump_15m_gamma", DEFAULT_JUMP_15M_GAMMA)),
            macro_mult=float(model.get("macro_shock_mult", DEFAULT_MACRO_SHOCK_MULT)),
        )
    return pd.Series(tilt, index=frame.index, name="alpha_tilt")


def predict_up_prob(
    frame: pd.DataFrame,
    model: dict,
    *,
    prior_up: np.ndarray | pd.Series | float | None = None,
) -> pd.Series:
    """Combine prior Up probability with residual alpha tilt: ``sigmoid(logit(prior) + tilt)``."""
    tilt = predict_tilt(frame, model).to_numpy(dtype=float)
    if prior_up is None:
        prior = frame["p_mm"].to_numpy(dtype=float) if "p_mm" in frame.columns else 0.5
    else:
        prior = prior_up
    off = np.asarray(logit(prior), dtype=float)
    beta0 = float(model.get("beta0", 1.0))
    probs = np.asarray(sigmoid(beta0 * off + tilt), dtype=float)
    return pd.Series(probs, index=frame.index, name="p_up")


def tilt_map(
    raw: pd.DataFrame,
    model: dict,
    *,
    raw_perp: pd.DataFrame | None = None,
) -> dict[str, float]:
    """Return ``{iso_window_start: alpha_tilt}`` for fast backtest lookup."""
    perp_df = (
        load_perp_1m(str(model.get("symbol", "ETH")))
        if raw_perp is None
        else raw_perp
    )
    feats = preopen_features(raw, raw_perp=perp_df)
    tilts = predict_tilt(feats, model)
    return {
        cache_key(ts): float(val)
        for ts, val in zip(tilts.index, tilts.to_numpy(), strict=True)
    }


def probability_map(
    raw: pd.DataFrame,
    model: dict,
    *,
    raw_perp: pd.DataFrame | None = None,
) -> dict[str, float]:
    """Return ``{iso_window_start: p_up_neutral}`` (prior = 0.50) for unified spot backtest."""
    perp_df = (
        load_perp_1m(str(model.get("symbol", "ETH")))
        if raw_perp is None
        else raw_perp
    )
    feats = preopen_features(raw, raw_perp=perp_df)
    probs = predict_up_prob(feats, model, prior_up=0.5)
    return {
        cache_key(ts): float(val)
        for ts, val in zip(probs.index, probs.to_numpy(), strict=True)
    }
