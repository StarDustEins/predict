"""In-Play Last-60s TWAP LightGBM Tail-Snipe & Reversal Salvage/Flip Engine.

Combines:
1. Causal 60s-TWAP Brownian-bridge locking (ported from ``twap-exec/engine/src/forecast.rs``
   & ``v3.rs``) anchored strictly on live Chainlink ``open_ref`` + basis-corrected spot.
2. 48 strictly causal, real-time-computable microstructure/volatility/path/cross-asset
   features scored by a 3-bagged LightGBM residual model (~56us total local compute).
3. Dual independent switches:
   - Module A (``enable_module_a``): Salvage (exit losing PreOpen) + Flip (reverse snipe)
     on windows where PreOpen entered and is losing decisively in the final 60s.
   - Module B (``enable_module_b``): Standalone last-60s tail-snipe on empty windows
     where PreOpen did not enter.

Strictly read-only / pure decision math here (zero network I/O, zero order signing).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
import pandas as pd

from predict.strategies.preopen_alpha.execution import (
    DepthLevel,
    OrderFill,
    all_in_unit_cost,
    polymarket_fee,
    walk_ask_depth,
)

INPLAY_MODEL_VERSION = 1
DATA_DIR = Path(__file__).resolve().parents[3] / "data"

INPLAY_CORE_FEATURES: tuple[str, ...] = (
    "z_30m",
    "z_5m",
    "z_15m",
    "z_60m",
    "z_hl5",
    "z_hl30",
    "z_twap",
    "z_conservative",
    "move_bps",
    "ret_last1m_z",
    "ret_last2m_z",
    "accel_1m_z",
    "mono_frac",
    "path_eff",
    "pullback_from_ext",
    "pullback_ratio",
    "worst_adv_z",
    "last_bar_close_ext",
    "headstart_lead",
    "pre5m_ret_lead",
    "pre1m_ret_lead",
    "sig_30m_bps",
    "vol_ratio_5_30",
    "vol_ratio_5_60",
    "hl_ratio_5_30",
    "last_bar_vol_shock",
    "ofi_spot_1m",
    "ofi_spot_4m",
    "ofi_perp_1m",
    "ofi_perp_4m",
    "ofi_dual_1m",
    "vol_surge_4m",
    "vol_surge_1m",
    "last1m_vol_share",
    "trade_surge_1m",
    "perp_basis_chg_lead",
    "perp_basis_level_lead",
    "perp_lead_1m",
    "perp_spot_vol_ratio",
    "cross_z_30m",
    "cross_ret_1m",
    "cross_ofi_spot_1m",
    "cross_ofi_perp_1m",
    "cross_basis_chg",
    "rel_z_diff",
    "lead_is_up",
    "hour_sin",
    "hour_cos",
)

INPLAY_LGBM_SEEDS: tuple[int, ...] = (42, 137, 2026)
INPLAY_LGBM_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "learning_rate": 0.03,
    "num_leaves": 31,
    "max_depth": 5,
    "min_child_samples": 120,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.75,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "n_jobs": 4,
    "verbose": -1,
}

_INPLAY_BOOSTER_CACHE: dict[str, list[lgb.Booster]] = {}
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_4LN2 = 1.0 / math.sqrt(4.0 * math.log(2.0))
_SQRT_3 = math.sqrt(3.0)


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x * _INV_SQRT_2))


def norm_cdf_arr(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(x * _INV_SQRT_2))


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


def _prep_spot_1m(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values("open_time").drop_duplicates("open_time", keep="last").copy()
    out["ts"] = (pd.to_datetime(out["open_time"], utc=True).astype("int64") // 10**9).astype(
        np.int64
    )
    out["ohlc4"] = 0.25 * (out["open"] + out["high"] + out["low"] + out["close"])
    out["lr"] = np.log(out["close"] / out["close"].shift(1))
    out["sig_5m"] = out["lr"].rolling(5, min_periods=3).std().clip(lower=1e-4)
    out["sig_15m"] = out["lr"].rolling(15, min_periods=10).std().clip(lower=1e-4)
    out["sig_30m"] = out["lr"].rolling(30, min_periods=15).std().clip(lower=1e-4)
    out["sig_60m"] = out["lr"].rolling(60, min_periods=30).std().clip(lower=1e-4)
    hl = np.log(out["high"] / out["low"].clip(lower=1e-9)) * _INV_SQRT_4LN2
    out["hl_vol_1m"] = hl
    out["hl_vol_5m"] = hl.rolling(5, min_periods=3).mean().clip(lower=1e-4)
    out["hl_vol_30m"] = hl.rolling(30, min_periods=15).mean().clip(lower=1e-4)
    tbr = np.where(out["quote_volume"] > 0, out["taker_buy_quote"] / out["quote_volume"], 0.5)
    out["ofi_1m"] = 2.0 * tbr - 1.0
    out["qvol_ma60"] = out["quote_volume"].rolling(60, min_periods=20).mean().clip(lower=1.0)
    out["trades_ma60"] = out["trades"].rolling(60, min_periods=20).mean().clip(lower=1.0)
    rng = (out["high"] - out["low"]).clip(lower=1e-9)
    out["bar_pos"] = (out["close"] - out["low"]) / rng
    return out.set_index("ts")


def _prep_perp_1m(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values("open_time").drop_duplicates("open_time", keep="last").copy()
    out["ts"] = (pd.to_datetime(out["open_time"], utc=True).astype("int64") // 10**9).astype(
        np.int64
    )
    tbr = np.where(out["quote_volume"] > 0, out["taker_buy_quote"] / out["quote_volume"], 0.5)
    out["ofi_1m"] = 2.0 * tbr - 1.0
    out["qvol_ma60"] = out["quote_volume"].rolling(60, min_periods=20).mean().clip(lower=1.0)
    return out[
        ["ts", "open", "high", "low", "close", "quote_volume", "ofi_1m", "qvol_ma60"]
    ].set_index("ts")


def build_inplay_training_frame(
    spot_1m: pd.DataFrame,
    perp_1m: pd.DataFrame,
    cross_spot_1m: pd.DataFrame,
    cross_perp_1m: pd.DataFrame,
) -> pd.DataFrame:
    """Build strictly causal 48-feature training frame at ``t = 240s`` (``secs_left = 60s``)."""
    k1 = _prep_spot_1m(spot_1m)
    p1 = _prep_perp_1m(perp_1m)
    c1 = _prep_spot_1m(cross_spot_1m)
    cp1 = _prep_perp_1m(cross_perp_1m)

    t_min = max(int(k1.index.min()), int(p1.index.min()), int(c1.index.min()), int(cp1.index.min()))
    t_max = min(int(k1.index.max()), int(p1.index.max()), int(c1.index.max()), int(cp1.index.max()))
    t_min = ((t_min + 3600) // 300) * 300
    t_max = ((t_max - 600) // 300) * 300
    all_ts = np.arange(t_min, t_max + 1, 300, dtype=np.int64)

    open_twap = k1["ohlc4"].reindex(all_ts - 60).to_numpy()
    open_close = k1["close"].reindex(all_ts - 60).to_numpy()
    close_twap = k1["ohlc4"].reindex(all_ts + 240).to_numpy()

    last_bar_ts = all_ts + 180  # covers [T+180, T+240), close is t=240s
    px_t = k1["close"].reindex(last_bar_ts).to_numpy()
    bar_closes = np.column_stack(
        [k1["close"].reindex(all_ts + m * 60).to_numpy() for m in range(4)]
    )
    bar_highs = np.column_stack([k1["high"].reindex(all_ts + m * 60).to_numpy() for m in range(4)])
    bar_lows = np.column_stack([k1["low"].reindex(all_ts + m * 60).to_numpy() for m in range(4)])
    bar_qvols = np.column_stack(
        [k1["quote_volume"].reindex(all_ts + m * 60).to_numpy() for m in range(4)]
    )
    bar_ofis = np.column_stack([k1["ofi_1m"].reindex(all_ts + m * 60).to_numpy() for m in range(4)])
    bar_pofis = np.column_stack(
        [p1["ofi_1m"].reindex(all_ts + m * 60).to_numpy() for m in range(4)]
    )

    sig_5m = k1["sig_5m"].reindex(last_bar_ts).to_numpy()
    sig_15m = k1["sig_15m"].reindex(last_bar_ts).to_numpy()
    sig_30m = k1["sig_30m"].reindex(last_bar_ts).to_numpy()
    sig_60m = k1["sig_60m"].reindex(last_bar_ts).to_numpy()
    hl_vol_1m = k1["hl_vol_1m"].reindex(last_bar_ts).to_numpy()
    hl_vol_5m = k1["hl_vol_5m"].reindex(last_bar_ts).to_numpy()
    hl_vol_30m = k1["hl_vol_30m"].reindex(last_bar_ts).to_numpy()
    qvol_ma60 = k1["qvol_ma60"].reindex(last_bar_ts).to_numpy()
    trades_1m = k1["trades"].reindex(last_bar_ts).to_numpy()
    trades_ma60 = k1["trades_ma60"].reindex(last_bar_ts).to_numpy()
    bar_pos_last = k1["bar_pos"].reindex(last_bar_ts).to_numpy()

    px_pre5 = k1["close"].reindex(all_ts - 360).to_numpy()
    px_pre1 = k1["close"].reindex(all_ts - 120).to_numpy()

    p_open = p1["close"].reindex(all_ts - 60).to_numpy()
    p_t = p1["close"].reindex(last_bar_ts).to_numpy()
    p_prev = p1["close"].reindex(last_bar_ts - 60).to_numpy()
    p_qvol = p1["quote_volume"].reindex(last_bar_ts).to_numpy()
    p_qvol_ma60 = p1["qvol_ma60"].reindex(last_bar_ts).to_numpy()

    c_open_twap = c1["ohlc4"].reindex(all_ts - 60).to_numpy()
    c_px_t = c1["close"].reindex(last_bar_ts).to_numpy()
    c_px_prev = c1["close"].reindex(last_bar_ts - 60).to_numpy()
    c_sig_30m = c1["sig_30m"].reindex(last_bar_ts).to_numpy()
    c_ofi_1m = c1["ofi_1m"].reindex(last_bar_ts).to_numpy()
    cp_ofi_1m = cp1["ofi_1m"].reindex(last_bar_ts).to_numpy()
    cp_open = cp1["close"].reindex(all_ts - 60).to_numpy()
    cp_t = cp1["close"].reindex(last_bar_ts).to_numpy()

    raw_move = np.log(px_t / open_twap)
    lead_up = raw_move >= 0.0
    s = np.where(lead_up, 1.0, -1.0)
    up_twap = close_twap > open_twap
    y = (lead_up == up_twap).astype(np.float64)

    move_lead = s * raw_move
    z_30m = move_lead / sig_30m
    z_5m = move_lead / sig_5m
    z_15m = move_lead / sig_15m
    z_60m = move_lead / sig_60m
    z_hl5 = move_lead / hl_vol_5m
    z_hl30 = move_lead / hl_vol_30m
    z_twap = move_lead / (sig_30m / _SQRT_3)
    z_conservative = np.minimum(z_30m, np.minimum(z_5m, z_hl5))

    prev_closes = np.column_stack([open_close, bar_closes[:, :-1]])
    bar_rets = s[:, None] * np.log(bar_closes / prev_closes)
    ret_last1m = bar_rets[:, -1]
    ret_last2m = bar_rets[:, -1] + bar_rets[:, -2]
    accel_1m = ret_last1m - (move_lead * 0.25)
    mono_frac = (bar_rets > 0.0).mean(axis=1)
    path_eff = move_lead / (np.abs(bar_rets).sum(axis=1) + 1e-6)

    run_high = bar_highs.max(axis=1)
    run_low = bar_lows.min(axis=1)
    best_fav = np.where(lead_up, np.log(run_high / open_twap), np.log(open_twap / run_low))
    worst_adv = np.where(lead_up, np.log(open_twap / run_low), np.log(run_high / open_twap))
    pullback_from_ext = (best_fav - move_lead) / (sig_30m + 1e-6)
    pullback_ratio = (best_fav - move_lead) / (best_fav + 1e-6)
    last_bar_close_ext = np.where(lead_up, bar_pos_last, 1.0 - bar_pos_last)
    headstart_lead = s * np.log(open_close / open_twap) / (sig_30m + 1e-6)
    pre5m_ret_lead = s * np.log(open_close / px_pre5) / (sig_30m * math.sqrt(5.0) + 1e-6)
    pre1m_ret_lead = s * np.log(open_close / px_pre1) / (sig_30m + 1e-6)

    vol_ratio_5_30 = sig_5m / (sig_30m + 1e-6)
    vol_ratio_5_60 = sig_5m / (sig_60m + 1e-6)
    hl_ratio_5_30 = hl_vol_5m / (hl_vol_30m + 1e-6)
    last_bar_vol_shock = hl_vol_1m / (hl_vol_30m + 1e-6)

    ofi_spot_1m = s * bar_ofis[:, -1]
    ofi_spot_4m = s * bar_ofis.mean(axis=1)
    ofi_perp_1m = s * bar_pofis[:, -1]
    ofi_perp_4m = s * bar_pofis.mean(axis=1)
    ofi_dual_1m = 0.5 * (ofi_spot_1m + ofi_perp_1m)
    vol_surge_4m = bar_qvols.mean(axis=1) / qvol_ma60
    vol_surge_1m = bar_qvols[:, -1] / qvol_ma60
    last1m_vol_share = bar_qvols[:, -1] / (bar_qvols.sum(axis=1) + 1.0)
    trade_surge_1m = trades_1m / trades_ma60

    perp_basis_open = (p_open - open_close) / open_close * 1e4
    perp_basis_t = (p_t - px_t) / px_t * 1e4
    perp_basis_chg_lead = s * (perp_basis_t - perp_basis_open)
    perp_basis_level_lead = s * perp_basis_t
    perp_lead_1m = s * (np.log(p_t / p_prev) - np.log(px_t / bar_closes[:, -2])) * 1e4
    perp_spot_vol_ratio = (p_qvol / p_qvol_ma60) / (vol_surge_1m + 0.1)

    cross_move = s * np.log(c_px_t / c_open_twap)
    cross_z_30m = cross_move / c_sig_30m
    cross_ret_1m = s * np.log(c_px_t / c_px_prev) / (c_sig_30m + 1e-6)
    cross_ofi_spot_1m = s * c_ofi_1m
    cross_ofi_perp_1m = s * cp_ofi_1m
    cross_basis_chg = s * (((cp_t - c_px_t) / c_px_t - (cp_open - c_open_twap) / c_open_twap) * 1e4)
    rel_z_diff = z_30m - cross_z_30m

    utc_hour = (all_ts % 86400) / 3600.0
    data = {
        "window_ts": all_ts,
        "lead_up": lead_up,
        "up_twap": up_twap,
        "y": y,
        "z_30m": z_30m,
        "z_5m": z_5m,
        "z_15m": z_15m,
        "z_60m": z_60m,
        "z_hl5": z_hl5,
        "z_hl30": z_hl30,
        "z_twap": z_twap,
        "z_conservative": z_conservative,
        "move_bps": move_lead * 1e4,
        "ret_last1m_z": ret_last1m / (sig_30m + 1e-6),
        "ret_last2m_z": ret_last2m / (sig_30m + 1e-6),
        "accel_1m_z": accel_1m / (sig_30m + 1e-6),
        "mono_frac": mono_frac,
        "path_eff": path_eff,
        "pullback_from_ext": pullback_from_ext,
        "pullback_ratio": pullback_ratio,
        "worst_adv_z": worst_adv / (sig_30m + 1e-6),
        "last_bar_close_ext": last_bar_close_ext,
        "headstart_lead": headstart_lead,
        "pre5m_ret_lead": pre5m_ret_lead,
        "pre1m_ret_lead": pre1m_ret_lead,
        "sig_30m_bps": sig_30m * 1e4,
        "vol_ratio_5_30": vol_ratio_5_30,
        "vol_ratio_5_60": vol_ratio_5_60,
        "hl_ratio_5_30": hl_ratio_5_30,
        "last_bar_vol_shock": last_bar_vol_shock,
        "ofi_spot_1m": ofi_spot_1m,
        "ofi_spot_4m": ofi_spot_4m,
        "ofi_perp_1m": ofi_perp_1m,
        "ofi_perp_4m": ofi_perp_4m,
        "ofi_dual_1m": ofi_dual_1m,
        "vol_surge_4m": np.log1p(np.clip(vol_surge_4m, 0.0, 50.0)),
        "vol_surge_1m": np.log1p(np.clip(vol_surge_1m, 0.0, 50.0)),
        "last1m_vol_share": last1m_vol_share,
        "trade_surge_1m": np.log1p(np.clip(trade_surge_1m, 0.0, 50.0)),
        "perp_basis_chg_lead": np.clip(perp_basis_chg_lead, -30.0, 30.0),
        "perp_basis_level_lead": np.clip(perp_basis_level_lead, -50.0, 50.0),
        "perp_lead_1m": np.clip(perp_lead_1m, -30.0, 30.0),
        "perp_spot_vol_ratio": np.log1p(np.clip(perp_spot_vol_ratio, 0.0, 20.0)),
        "cross_z_30m": cross_z_30m,
        "cross_ret_1m": cross_ret_1m,
        "cross_ofi_spot_1m": cross_ofi_spot_1m,
        "cross_ofi_perp_1m": cross_ofi_perp_1m,
        "cross_basis_chg": np.clip(cross_basis_chg, -30.0, 30.0),
        "rel_z_diff": rel_z_diff,
        "lead_is_up": lead_up.astype(float),
        "hour_sin": np.sin(2.0 * math.pi * utc_hour / 24.0),
        "hour_cos": np.cos(2.0 * math.pi * utc_hour / 24.0),
    }
    return pd.DataFrame(data).replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)


def _binary_logloss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def fit_inplay_model(
    spot_1m: pd.DataFrame,
    perp_1m: pd.DataFrame,
    cross_spot_1m: pd.DataFrame,
    cross_perp_1m: pd.DataFrame,
    *,
    symbol: str,
    val_days: int = 30,
    end_ts: int | None = None,
) -> dict[str, Any]:
    """Train 3-bagged residual LightGBM + validation Platt calibration for a symbol."""
    df = build_inplay_training_frame(spot_1m, perp_1m, cross_spot_1m, cross_perp_1m)
    if end_ts is not None:
        df = df[df["window_ts"] < int(end_ts)].reset_index(drop=True)
    if len(df) < 5000:
        raise ValueError(f"{symbol} in-play 训练样本不足: {len(df)}")

    max_ts = int(df["window_ts"].max())
    val_start = max_ts - int(val_days) * 86400
    tr = df[df["window_ts"] < val_start]
    va = df[df["window_ts"] >= val_start]

    feat_cols = list(INPLAY_CORE_FEATURES)
    w_tr = np.where((tr["z_30m"] >= 0.5) & (tr["z_30m"] <= 2.2), 2.0, 1.0)
    w_va = np.where((va["z_30m"] >= 0.5) & (va["z_30m"] <= 2.2), 2.0, 1.0)
    init_tr = logit_arr(norm_cdf_arr(tr["z_30m"].to_numpy()))
    init_va = logit_arr(norm_cdf_arr(va["z_30m"].to_numpy()))

    x_tr = tr[feat_cols].to_numpy(dtype=np.float32)
    y_tr = tr["y"].to_numpy(dtype=np.float32)
    x_va = va[feat_cols].to_numpy(dtype=np.float32)
    y_va = va["y"].to_numpy(dtype=np.float32)

    model_strings: list[str] = []
    tree_counts: list[int] = []
    va_logits = np.zeros(len(va), dtype=np.float64)

    for seed in INPLAY_LGBM_SEEDS:
        dtrain = lgb.Dataset(
            x_tr, label=y_tr, weight=w_tr, init_score=init_tr, feature_name=feat_cols
        )
        dval = lgb.Dataset(x_va, label=y_va, weight=w_va, init_score=init_va, reference=dtrain)
        params = {**INPLAY_LGBM_PARAMS, "seed": seed}
        bst = lgb.train(
            params,
            dtrain,
            num_boost_round=500,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        model_strings.append(bst.model_to_string())
        tree_counts.append(bst.num_trees())
        va_logits += (init_va + bst.predict(x_va, raw_score=True, num_threads=1)) / len(
            INPLAY_LGBM_SEEDS
        )

    best_a, best_b, best_ll = 1.0, 0.0, 1e9
    for a in np.linspace(0.75, 1.25, 21):
        for b in np.linspace(-0.25, 0.25, 21):
            ll = _binary_logloss(y_va, sigmoid_arr(a * va_logits + b))
            if ll < best_ll:
                best_ll, best_a, best_b = ll, float(a), float(b)

    p_va_base = norm_cdf_arr(va["z_twap"].to_numpy())
    p_va_lgb = sigmoid_arr(best_a * va_logits + best_b)
    return {
        "version": INPLAY_MODEL_VERSION,
        "symbol": symbol.upper(),
        "features": feat_cols,
        "seeds": list(INPLAY_LGBM_SEEDS),
        "tree_counts": tree_counts,
        "cal_a": round(best_a, 4),
        "cal_b": round(best_b, 4),
        "train_rows": int(len(tr)),
        "val_rows": int(len(va)),
        "train_start": str(pd.to_datetime(int(tr["window_ts"].min()), unit="s", utc=True)),
        "train_end": str(pd.to_datetime(int(tr["window_ts"].max()), unit="s", utc=True)),
        "val_start": str(pd.to_datetime(int(va["window_ts"].min()), unit="s", utc=True)),
        "val_end": str(pd.to_datetime(int(va["window_ts"].max()), unit="s", utc=True)),
        "val_logloss_base_twap": round(_binary_logloss(y_va, p_va_base), 5),
        "val_logloss_lgbm": round(_binary_logloss(y_va, p_va_lgb), 5),
        "models": model_strings,
    }


def save_inplay_model(model: dict[str, Any], path: Path | None = None) -> Path:
    dest = path or default_inplay_model_path(str(model["symbol"]))
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(model), encoding="utf-8")
    return dest


def load_inplay_model(symbol: str, path: Path | None = None) -> dict[str, Any]:
    src = path or default_inplay_model_path(symbol)
    if not src.exists():
        raise FileNotFoundError(f"未找到盘中尾盘模型: {src}")
    data = json.loads(src.read_text(encoding="utf-8"))
    if tuple(data.get("features", ())) != INPLAY_CORE_FEATURES:
        raise ValueError(f"盘中模型特征列表不匹配: {src}")
    return data


def _get_inplay_boosters(model: dict[str, Any]) -> list[lgb.Booster]:
    model_strs = model.get("models")
    if not isinstance(model_strs, list) or not model_strs:
        raise ValueError("盘中模型缺少 LightGBM models 字段")
    key = hashlib.sha1(
        f"{model.get('symbol')}:{model.get('train_end')}:{len(model_strs)}:{len(model_strs[0])}".encode()
    ).hexdigest()
    cached = _INPLAY_BOOSTER_CACHE.get(key)
    if cached is not None:
        return cached
    boosters = [lgb.Booster(model_str=s) for s in model_strs]
    _INPLAY_BOOSTER_CACHE[key] = boosters
    return boosters


def predict_inplay_prob(model: dict[str, Any], feat_row: np.ndarray) -> tuple[float, float]:
    """Score a single ``(1, 48)`` float32 feature row; returns ``(prob, infer_us)``."""
    boosters = _get_inplay_boosters(model)
    z_30m = float(feat_row[0, 0])
    init_score = logit(norm_cdf(z_30m))
    t0 = time.perf_counter_ns()
    raw_sum = 0.0
    for bst in boosters:
        raw_sum += float(bst.predict(feat_row, raw_score=True, num_threads=1)[0])
    infer_us = (time.perf_counter_ns() - t0) / 1000.0
    mean_logit = init_score + raw_sum / len(boosters)
    cal_a = float(model.get("cal_a", 1.0))
    cal_b = float(model.get("cal_b", 0.0))
    prob = max(0.001, min(0.999, sigmoid(cal_a * mean_logit + cal_b)))
    return prob, infer_us


# ---------------------------------------------------------------------------
# Fast O(1) NumPy real-time ring-buffer feature extractor (zero pandas!)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class BarWindowArrays:
    """Fixed-length (>= 66) aligned 1m OHLCV NumPy arrays ending at the current window checkpoint.

    Indices:
      - ``[-1]`` is the 4th minute bar ``[T+180, T+240)`` (live price enters via ``live_eff_px``)
      - ``[-4:]`` are the 4 elapsed 1m bars of the current 5m window ``[T+0 .. T+240)``
      - ``[-5]`` is the pre-open bar ``[T-60, T)``
      - ``[-6]`` is ``[T-120, T-60)`` and ``[-10]`` is ``[T-360, T-300)``
    """

    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    quote_volume: np.ndarray
    taker_buy_quote: np.ndarray
    trades: np.ndarray


@dataclass(slots=True)
class PerpWindowArrays:
    close: np.ndarray
    quote_volume: np.ndarray
    taker_buy_quote: np.ndarray


def _clip(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def extract_inplay_features_fast(
    *,
    spot: BarWindowArrays,
    perp: PerpWindowArrays,
    cross_spot: BarWindowArrays,
    cross_perp: PerpWindowArrays,
    window_start_ts: int,
    open_anchor_px: float | None = None,
    live_eff_px: float | None = None,
    cross_open_anchor_px: float | None = None,
    cross_live_eff_px: float | None = None,
    out_buf: np.ndarray | None = None,
) -> tuple[np.ndarray, bool, float, float]:
    """Compute exact 48 real-time features in ~35us with zero pandas allocations.

    Parameters
    ----------
    open_anchor_px, live_eff_px :
        Optional live Chainlink-anchored prices (``open_ref`` and basis-corrected spot /
        causal TWAP mean). When omitted (offline parity check), falls back to exact
        ``ohlc4[-5]`` and ``close[-1]``.

    Returns
    -------
    ``(feat_row_1x48, lead_up, sig_30m_1m, feature_us)``
    """
    t0 = time.perf_counter_ns()
    n = len(spot.close)
    if n < 61 or len(perp.close) < 60 or len(cross_spot.close) < 35 or len(cross_perp.close) < 10:
        raise ValueError("实时 K 线缓冲不足，至少需要 61 根 1m Bar")

    buf = (
        out_buf
        if out_buf is not None
        else np.empty((1, len(INPLAY_CORE_FEATURES)), dtype=np.float32)
    )
    f = buf[0]

    sc = spot.close
    sh = spot.high
    sl = spot.low
    sqv = spot.quote_volume
    stbq = spot.taker_buy_quote
    strd = spot.trades

    lr = np.log(sc[1:] / np.maximum(sc[:-1], 1e-12))
    sig_5m = max(float(np.std(lr[-5:], ddof=1)), 1e-4)
    sig_15m = max(float(np.std(lr[-15:], ddof=1)), 1e-4)
    sig_30m = max(float(np.std(lr[-30:], ddof=1)), 1e-4)
    sig_60m = max(float(np.std(lr[-60:], ddof=1)), 1e-4)

    hl = np.log(sh[-30:] / np.maximum(sl[-30:], 1e-12)) * _INV_SQRT_4LN2
    hl_vol_1m = float(hl[-1])
    hl_vol_5m = max(float(np.mean(hl[-5:])), 1e-4)
    hl_vol_30m = max(float(np.mean(hl)), 1e-4)

    open_twap = (
        float(open_anchor_px)
        if open_anchor_px is not None and open_anchor_px > 0.0
        else 0.25 * float(spot.open[-5] + sh[-5] + sl[-5] + sc[-5])
    )
    open_close = float(sc[-5])
    px_t = float(live_eff_px) if live_eff_px is not None and live_eff_px > 0.0 else float(sc[-1])
    px_spot_last = float(sc[-1])
    px_spot_prev = float(sc[-2])

    # Keep anchor ratio consistent when open_anchor_px is Chainlink USD while bars are Binance USDT
    scale_to_anchor = open_twap / max(0.25 * float(spot.open[-5] + sh[-5] + sl[-5] + sc[-5]), 1e-12)
    open_close_eff = open_close * scale_to_anchor if open_anchor_px is not None else open_close

    raw_move = math.log(px_t / max(open_twap, 1e-12))
    lead_up = raw_move >= 0.0
    s = 1.0 if lead_up else -1.0
    move_lead = s * raw_move

    z_30m = move_lead / sig_30m
    z_5m = move_lead / sig_5m
    z_15m = move_lead / sig_15m
    z_60m = move_lead / sig_60m
    z_hl5 = move_lead / hl_vol_5m
    z_hl30 = move_lead / hl_vol_30m
    z_twap = move_lead / (sig_30m / _SQRT_3)
    z_conservative = min(z_30m, z_5m, z_hl5)

    # Elapsed 4 bars [-4:]
    bar_rets = s * lr[-4:]
    ret_last1m = float(bar_rets[-1])
    ret_last2m = float(bar_rets[-1] + bar_rets[-2])
    accel_1m = ret_last1m - move_lead * 0.25
    mono_frac = float(np.mean(bar_rets > 0.0))
    path_eff = move_lead / (float(np.sum(np.abs(bar_rets))) + 1e-6)

    run_high = float(np.max(sh[-4:])) * (scale_to_anchor if open_anchor_px is not None else 1.0)
    run_low = float(np.min(sl[-4:])) * (scale_to_anchor if open_anchor_px is not None else 1.0)
    if lead_up:
        run_high = max(run_high, px_t)
        best_fav = math.log(max(run_high, px_t) / max(open_twap, 1e-12))
        worst_adv = math.log(max(open_twap, 1e-12) / max(run_low, 1e-12))
    else:
        run_low = min(run_low, px_t)
        best_fav = math.log(max(open_twap, 1e-12) / max(min(run_low, px_t), 1e-12))
        worst_adv = math.log(max(run_high, 1e-12) / max(open_twap, 1e-12))
    pullback_from_ext = (best_fav - move_lead) / (sig_30m + 1e-6)
    pullback_ratio = (best_fav - move_lead) / (best_fav + 1e-6)

    last_rng = max(float(sh[-1] - sl[-1]), 1e-9)
    bar_pos_last = (px_spot_last - float(sl[-1])) / last_rng
    last_bar_close_ext = bar_pos_last if lead_up else (1.0 - bar_pos_last)
    headstart_lead = (
        s * math.log(max(open_close_eff, 1e-12) / max(open_twap, 1e-12)) / (sig_30m + 1e-6)
    )
    pre5m_ret_lead = (
        s
        * math.log(max(open_close, 1e-12) / max(float(sc[-10]), 1e-12))
        / (sig_30m * math.sqrt(5.0) + 1e-6)
    )
    pre1m_ret_lead = (
        s * math.log(max(open_close, 1e-12) / max(float(sc[-6]), 1e-12)) / (sig_30m + 1e-6)
    )

    # Orderflow & volume
    spot_ofi_4 = np.where(
        sqv[-4:] > 0.0, 2.0 * (stbq[-4:] / np.maximum(sqv[-4:], 1e-12)) - 1.0, 0.0
    )
    perp_ofi_4 = np.where(
        perp.quote_volume[-4:] > 0.0,
        2.0 * (perp.taker_buy_quote[-4:] / np.maximum(perp.quote_volume[-4:], 1e-12)) - 1.0,
        0.0,
    )
    ofi_spot_1m = s * float(spot_ofi_4[-1])
    ofi_spot_4m = s * float(np.mean(spot_ofi_4))
    ofi_perp_1m = s * float(perp_ofi_4[-1])
    ofi_perp_4m = s * float(np.mean(perp_ofi_4))
    ofi_dual_1m = 0.5 * (ofi_spot_1m + ofi_perp_1m)

    qvol_ma60 = max(float(np.mean(sqv[-60:])), 1.0)
    vol_surge_4m = float(np.mean(sqv[-4:])) / qvol_ma60
    vol_surge_1m = float(sqv[-1]) / qvol_ma60
    last1m_vol_share = float(sqv[-1]) / (float(np.sum(sqv[-4:])) + 1.0)
    trades_ma60 = max(float(np.mean(strd[-60:])), 1.0)
    trade_surge_1m = float(strd[-1]) / trades_ma60

    # Perp basis & lead
    p_open = float(perp.close[-5])
    p_t = float(perp.close[-1])
    p_prev = float(perp.close[-2])
    perp_basis_open = (p_open - open_close) / max(open_close, 1e-12) * 1e4
    perp_basis_t = (p_t - px_spot_last) / max(px_spot_last, 1e-12) * 1e4
    perp_basis_chg_lead = s * (perp_basis_t - perp_basis_open)
    perp_basis_level_lead = s * perp_basis_t
    perp_lead_1m = (
        s
        * (math.log(p_t / max(p_prev, 1e-12)) - math.log(px_spot_last / max(px_spot_prev, 1e-12)))
        * 1e4
    )
    pqv_ma60 = max(float(np.mean(perp.quote_volume[-60:])), 1.0)
    perp_spot_vol_ratio = (float(perp.quote_volume[-1]) / pqv_ma60) / (vol_surge_1m + 0.1)

    # Cross-asset (BTC <-> ETH)
    cc = cross_spot.close
    clr = np.log(cc[1:] / np.maximum(cc[:-1], 1e-12))
    c_sig_30m = max(float(np.std(clr[-30:], ddof=1)), 1e-4)
    c_open_twap = (
        float(cross_open_anchor_px)
        if cross_open_anchor_px is not None and cross_open_anchor_px > 0.0
        else 0.25 * float(cross_spot.open[-5] + cross_spot.high[-5] + cross_spot.low[-5] + cc[-5])
    )
    c_px_t = (
        float(cross_live_eff_px)
        if cross_live_eff_px is not None and cross_live_eff_px > 0.0
        else float(cc[-1])
    )
    c_px_spot = float(cc[-1])
    cross_z_30m = s * math.log(c_px_t / max(c_open_twap, 1e-12)) / c_sig_30m
    cross_ret_1m = s * math.log(c_px_spot / max(float(cc[-2]), 1e-12)) / (c_sig_30m + 1e-6)
    c_qv_last = float(cross_spot.quote_volume[-1])
    c_ofi = (
        (2.0 * float(cross_spot.taker_buy_quote[-1]) / c_qv_last - 1.0) if c_qv_last > 0.0 else 0.0
    )
    cp_qv_last = float(cross_perp.quote_volume[-1])
    cp_ofi = (
        (2.0 * float(cross_perp.taker_buy_quote[-1]) / cp_qv_last - 1.0)
        if cp_qv_last > 0.0
        else 0.0
    )
    c_open_spot_twap = 0.25 * float(
        cross_spot.open[-5] + cross_spot.high[-5] + cross_spot.low[-5] + cc[-5]
    )
    cross_basis_chg = s * (
        (
            (float(cross_perp.close[-1]) - c_px_spot) / max(c_px_spot, 1e-12)
            - (float(cross_perp.close[-5]) - c_open_spot_twap) / max(c_open_spot_twap, 1e-12)
        )
        * 1e4
    )
    rel_z_diff = z_30m - cross_z_30m

    utc_hour = (window_start_ts % 86400) / 3600.0
    f[0] = z_30m
    f[1] = z_5m
    f[2] = z_15m
    f[3] = z_60m
    f[4] = z_hl5
    f[5] = z_hl30
    f[6] = z_twap
    f[7] = z_conservative
    f[8] = move_lead * 1e4
    f[9] = ret_last1m / (sig_30m + 1e-6)
    f[10] = ret_last2m / (sig_30m + 1e-6)
    f[11] = accel_1m / (sig_30m + 1e-6)
    f[12] = mono_frac
    f[13] = path_eff
    f[14] = pullback_from_ext
    f[15] = pullback_ratio
    f[16] = worst_adv / (sig_30m + 1e-6)
    f[17] = last_bar_close_ext
    f[18] = headstart_lead
    f[19] = pre5m_ret_lead
    f[20] = pre1m_ret_lead
    f[21] = sig_30m * 1e4
    f[22] = sig_5m / (sig_30m + 1e-6)
    f[23] = sig_5m / (sig_60m + 1e-6)
    f[24] = hl_vol_5m / (hl_vol_30m + 1e-6)
    f[25] = hl_vol_1m / (hl_vol_30m + 1e-6)
    f[26] = ofi_spot_1m
    f[27] = ofi_spot_4m
    f[28] = ofi_perp_1m
    f[29] = ofi_perp_4m
    f[30] = ofi_dual_1m
    f[31] = math.log1p(_clip(vol_surge_4m, 0.0, 50.0))
    f[32] = math.log1p(_clip(vol_surge_1m, 0.0, 50.0))
    f[33] = last1m_vol_share
    f[34] = math.log1p(_clip(trade_surge_1m, 0.0, 50.0))
    f[35] = _clip(perp_basis_chg_lead, -30.0, 30.0)
    f[36] = _clip(perp_basis_level_lead, -50.0, 50.0)
    f[37] = _clip(perp_lead_1m, -30.0, 30.0)
    f[38] = math.log1p(_clip(perp_spot_vol_ratio, 0.0, 20.0))
    f[39] = cross_z_30m
    f[40] = cross_ret_1m
    f[41] = s * c_ofi
    f[42] = s * cp_ofi
    f[43] = _clip(cross_basis_chg, -30.0, 30.0)
    f[44] = rel_z_diff
    f[45] = 1.0 if lead_up else 0.0
    f[46] = math.sin(2.0 * math.pi * utc_hour / 24.0)
    f[47] = math.cos(2.0 * math.pi * utc_hour / 24.0)

    feat_us = (time.perf_counter_ns() - t0) / 1000.0
    return buf, lead_up, sig_30m, feat_us


# ---------------------------------------------------------------------------
# Dual-switch real-time In-Play Salvage/Flip (Module A) & Tail-Snipe (Module B)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class InPlayTailConfig:
    """Risk and signal parameters for real-time last-60s In-Play decisions."""

    enable_module_a: bool = True  # Losing PreOpen: Salvage + Reverse Flip
    enable_module_b: bool = True  # Empty window: Standalone last-60s tail-snipe
    min_secs_left: float = 5.0
    max_secs_left: float = 60.0
    z_v3_60_30_min: float = 1.00  # Hard Chainlink TWAP z floor in [30s, 60s]
    z_v3_30_5_min: float = 0.70  # Hard Chainlink TWAP z floor in [5s, 30s]
    max_lgbm_upgrade: float = 0.035  # LGBM may freely downgrade, but upgrade <= +3.5% vs Gaussian
    max_divergence: float = 0.15  # Anti-adverse-selection guard: p_final - ask <= 0.15
    min_ask: float = 0.70
    max_ask: float = 0.96
    min_ev: float = 0.015
    min_net: float = 0.015
    execution_buffer: float = 0.005
    snipe_stake_usdc: float = 10.0
    max_snipe_usdc: float = 15.0
    salvage_min_bid: float = 0.04
    salvage_min_edge: float = 0.015


@dataclass(slots=True)
class InPlayPreOpenPosition:
    """Open PreOpen position held in the current 5m window (for Module A)."""

    side: Literal["YES", "NO"]
    shares: float
    stake_usdc: float
    avg_price: float


@dataclass(slots=True)
class SalvageSellPlan:
    side: Literal["YES", "NO"]
    shares: float
    avg_bid: float
    min_limit_price: float
    net_proceeds_usdc: float
    net_unit_price: float
    expected_gain_vs_hold: float


@dataclass(slots=True)
class InPlayDecision:
    action: Literal["SKIP", "MODULE_A", "MODULE_B"]
    slug: str
    symbol: str
    secs_left: float
    lead_side: Literal["YES", "NO"]
    z_v3: float
    z_30m: float
    p_cl_gauss: float
    p_lgbm: float
    p_final: float
    rev_ask: float | None
    hold_bid: float | None
    expected_ev: float | None
    salvage: SalvageSellPlan | None
    snipe_fill: OrderFill | None
    skip_reason: str | None
    feature_us: float
    lgbm_us: float
    total_compute_us: float
    known_twap_secs: int
    reference_px: float
    open_ref: float
    live_eff_px: float


def walk_orderbook_sell(
    bid_levels: list[tuple[float, float]],
    *,
    shares_to_sell: float,
    min_acceptable_net_px: float,
    fee_rate: float,
    execution_buffer: float = 0.005,
    tick_size: float = 0.01,
) -> SalvageSellPlan | None:
    """Walk descending bid levels to compute conservative FAK salvage proceeds."""
    if not bid_levels or shares_to_sell <= 0.0:
        return None
    rem = float(shares_to_sell)
    filled = 0.0
    gross = 0.0
    worst_px = 0.0
    for px, sz in sorted(bid_levels, key=lambda kv: -kv[0]):
        if not (math.isfinite(px) and math.isfinite(sz)) or px <= 0.0 or sz <= 0.0:
            continue
        net_lvl = px - polymarket_fee(px, fee_rate) - execution_buffer
        if net_lvl < min_acceptable_net_px:
            break
        take = min(rem, sz)
        filled += take
        gross += take * px
        worst_px = px
        rem -= take
        if rem <= 1e-9:
            break
    if filled < shares_to_sell * 0.50 or filled <= 0.0:
        return None
    avg_bid = gross / filled
    net_unit = avg_bid - polymarket_fee(avg_bid, fee_rate) - execution_buffer
    if net_unit < min_acceptable_net_px:
        return None
    min_lim = max(tick_size, round((worst_px - tick_size) / tick_size) * tick_size)
    return SalvageSellPlan(
        side="YES",  # overwritten by caller with actual held side
        shares=round(filled, 4),
        avg_bid=round(avg_bid, 5),
        min_limit_price=round(min_lim, 4),
        net_proceeds_usdc=round(filled * net_unit, 4),
        net_unit_price=round(net_unit, 5),
        expected_gain_vs_hold=0.0,
    )


def compute_causal_twap_state(
    *,
    open_ref: float,
    live_eff_px: float,
    known_twap_points: list[float],
    secs_left: float,
    sig_30m_1m: float,
    cl_lag_secs: float = 0.35,
) -> tuple[float, float, float, int]:
    """Compute causal final-60s TWAP mean, sigma, and signed z_v3 (matching ``forecast.rs``)."""
    n_known = min(59, max(0, len(known_twap_points)))
    # Unknown seconds in the final 60s are bounded by both secs_left and (60 - n_known)
    unknown = max(1, min(60 - n_known, int(math.ceil(max(secs_left, 0.5)))))
    if n_known > 0:
        known_sum = sum(known_twap_points[-n_known:])
        mean_final = (known_sum + unknown * live_eff_px) / float(n_known + unknown)
    else:
        mean_final = live_eff_px

    sig_sec = max(sig_30m_1m / math.sqrt(60.0), 1e-6)
    lag = max(0.0, min(5.0, cl_lag_secs))
    eff_unknown = min(60, int(math.ceil(unknown + lag)))
    var_factor = brownian_twap_variance_factor(eff_unknown)
    sigma_final = max(mean_final * sig_sec * math.sqrt(max(var_factor, 1e-6)), 1e-6)
    z_signed = (mean_final - open_ref) / sigma_final
    return mean_final, sigma_final, z_signed, n_known


class InPlayTailEngine:
    """Real-time, dual-switch In-Play evaluator (pure decision logic, zero I/O)."""

    def __init__(
        self,
        symbol: str,
        *,
        model: dict[str, Any] | None = None,
        config: InPlayTailConfig | None = None,
        fee_rate: float = 0.01,
    ) -> None:
        self.symbol = symbol.upper()
        self.model = model if model is not None else load_inplay_model(self.symbol)
        self.config = config or InPlayTailConfig()
        self.fee_rate = float(fee_rate)
        self._feat_buf = np.empty((1, len(INPLAY_CORE_FEATURES)), dtype=np.float32)
        self._triggered_slugs: set[str] = set()
        # Warm up LightGBM booster cache once at init so first live tick is ~25us
        _get_inplay_boosters(self.model)

    def has_triggered(self, slug: str) -> bool:
        return slug in self._triggered_slugs

    def mark_triggered(self, slug: str) -> None:
        self._triggered_slugs.add(slug)

    def evaluate(
        self,
        *,
        slug: str,
        window_start_ts: int,
        secs_left: float,
        open_ref: float | None,
        open_ref_reliable: bool,
        live_eff_px: float,
        known_twap_points: list[float],
        cl_lag_secs: float,
        spot: BarWindowArrays,
        perp: PerpWindowArrays,
        cross_spot: BarWindowArrays,
        cross_perp: PerpWindowArrays,
        up_asks: list[tuple[float, float]],
        up_bids: list[tuple[float, float]],
        down_asks: list[tuple[float, float]],
        down_bids: list[tuple[float, float]],
        fee_rate: float | None = None,
        min_shares: float = 5.0,
        tick_size: float = 0.01,
        available_cash: float = 1000.0,
        preopen_pos: InPlayPreOpenPosition | None = None,
        cross_open_ref: float | None = None,
        cross_live_eff_px: float | None = None,
    ) -> InPlayDecision:
        cfg = self.config
        fee = self.fee_rate if fee_rate is None else float(fee_rate)

        def _skip(
            reason: str,
            *,
            lead_side: Literal["YES", "NO"] = "YES",
            z_v3: float = 0.0,
            z_30m: float = 0.0,
            p_cl: float = 0.5,
            p_lgb: float = 0.5,
            p_fin: float = 0.5,
            rev_ask: float | None = None,
            hold_bid: float | None = None,
            ev: float | None = None,
            feat_us: float = 0.0,
            lgb_us: float = 0.0,
            n_known: int = 0,
            ref_px: float = live_eff_px,
        ) -> InPlayDecision:
            return InPlayDecision(
                action="SKIP",
                slug=slug,
                symbol=self.symbol,
                secs_left=round(secs_left, 3),
                lead_side=lead_side,
                z_v3=round(z_v3, 4),
                z_30m=round(z_30m, 4),
                p_cl_gauss=round(p_cl, 5),
                p_lgbm=round(p_lgb, 5),
                p_final=round(p_fin, 5),
                rev_ask=rev_ask,
                hold_bid=hold_bid,
                expected_ev=ev,
                salvage=None,
                snipe_fill=None,
                skip_reason=reason,
                feature_us=round(feat_us, 1),
                lgbm_us=round(lgb_us, 1),
                total_compute_us=round(feat_us + lgb_us, 1),
                known_twap_secs=n_known,
                reference_px=round(ref_px, 4),
                open_ref=round(open_ref or 0.0, 4),
                live_eff_px=round(live_eff_px, 4),
            )

        if not (cfg.enable_module_a or cfg.enable_module_b):
            return _skip("盘中双开关均已关闭")
        if slug in self._triggered_slugs:
            return _skip("本窗口已触发盘中动作(单窗口限1次)")
        if not (cfg.min_secs_left <= secs_left <= cfg.max_secs_left):
            return _skip("不在最后60秒盘中判断窗口")
        if not open_ref_reliable or open_ref is None or open_ref <= 0.0:
            return _skip("开盘基准价 open_ref 不可靠")
        if live_eff_px <= 0.0 or not math.isfinite(live_eff_px):
            return _skip("实时有效价无效")

        # 1. Fast O(1) feature extraction anchored strictly on Chainlink open_ref & live_eff_px
        feat_row, lead_up_spot, sig_30m_1m, feat_us = extract_inplay_features_fast(
            spot=spot,
            perp=perp,
            cross_spot=cross_spot,
            cross_perp=cross_perp,
            window_start_ts=window_start_ts,
            open_anchor_px=open_ref,
            live_eff_px=live_eff_px,
            cross_open_anchor_px=cross_open_ref,
            cross_live_eff_px=cross_live_eff_px,
            out_buf=self._feat_buf,
        )
        z_30m = float(feat_row[0, 0])

        # 2. Causal final-60s TWAP60 Brownian-bridge locking (forecast.rs / v3.rs)
        mean_final, _sigma_final, z_signed_cl, n_known = compute_causal_twap_state(
            open_ref=open_ref,
            live_eff_px=live_eff_px,
            known_twap_points=known_twap_points,
            secs_left=secs_left,
            sig_30m_1m=sig_30m_1m,
            cl_lag_secs=cl_lag_secs,
        )
        lead_up = z_signed_cl >= 0.0
        lead_side: Literal["YES", "NO"] = "YES" if lead_up else "NO"
        z_v3 = abs(z_signed_cl)
        p_cl_gauss = max(0.001, min(0.999, norm_cdf(z_v3)))

        # 3. LightGBM inference (~90us) + time-consistent log-odds residual fusion:
        # LGBM is trained at secs_left=60s (z_twap_t60); extract its pure residual over
        # norm_cdf(z_twap_t60) and scale by remaining Brownian uncertainty sqrt(secs_left / 60).
        p_lgbm_t60, lgb_us = predict_inplay_prob(self.model, feat_row)
        z_twap_t60 = float(feat_row[0, 6])
        p_base_t60 = max(0.001, min(0.999, norm_cdf(z_twap_t60)))
        lgbm_delta_logit = logit(p_lgbm_t60) - logit(p_base_t60)
        time_weight = math.sqrt(max(min(secs_left, 60.0), 1.0) / 60.0)
        p_lgbm = max(
            0.001,
            min(0.999, sigmoid(logit(p_cl_gauss) + time_weight * lgbm_delta_logit)),
        )

        # 4. Determine module eligibility (strictly mutually exclusive!)
        if preopen_pos is not None:
            if preopen_pos.side == lead_side:
                return _skip(
                    "开盘前持仓处于顺风，继续持有到期",
                    lead_side=lead_side,
                    z_v3=z_v3,
                    z_30m=z_30m,
                    p_cl=p_cl_gauss,
                    p_lgb=p_lgbm,
                    p_fin=p_cl_gauss,
                    feat_us=feat_us,
                    lgb_us=lgb_us,
                    n_known=n_known,
                    ref_px=mean_final,
                )
            if not cfg.enable_module_a:
                return _skip(
                    "模块A已关闭",
                    lead_side=lead_side,
                    z_v3=z_v3,
                    z_30m=z_30m,
                    p_cl=p_cl_gauss,
                    p_lgb=p_lgbm,
                    p_fin=p_cl_gauss,
                    feat_us=feat_us,
                    lgb_us=lgb_us,
                    n_known=n_known,
                    ref_px=mean_final,
                )
            target_action: Literal["MODULE_A", "MODULE_B"] = "MODULE_A"
        else:
            if not cfg.enable_module_b:
                return _skip(
                    "模块B已关闭",
                    lead_side=lead_side,
                    z_v3=z_v3,
                    z_30m=z_30m,
                    p_cl=p_cl_gauss,
                    p_lgb=p_lgbm,
                    p_fin=p_cl_gauss,
                    feat_us=feat_us,
                    lgb_us=lgb_us,
                    n_known=n_known,
                    ref_px=mean_final,
                )
            target_action = "MODULE_B"

        # 5. Hard safety gates (v3.rs + 210-slug real CLOB audit)
        # 5a. Spot agrees with TWAP direction (prevent TWAP inertia trap!)
        spot_agrees = (live_eff_px > open_ref) if lead_up else (live_eff_px < open_ref)
        if not spot_agrees or (lead_up_spot != lead_up):
            return _skip(
                "现货与TWAP方向背离(防惯性骗炮)",
                lead_side=lead_side,
                z_v3=z_v3,
                z_30m=z_30m,
                p_cl=p_cl_gauss,
                p_lgb=p_lgbm,
                p_fin=min(p_cl_gauss, p_lgbm),
                feat_us=feat_us,
                lgb_us=lgb_us,
                n_known=n_known,
                ref_px=mean_final,
            )

        # 5b. Hard Chainlink z_v3 threshold (eliminates anchor-drift adverse selection)
        z_need = cfg.z_v3_60_30_min if secs_left > 30.0 else cfg.z_v3_30_5_min
        if z_v3 < z_need:
            return _skip(
                f"Chainlink z_v3={z_v3:.2f} < {z_need:.2f}",
                lead_side=lead_side,
                z_v3=z_v3,
                z_30m=z_30m,
                p_cl=p_cl_gauss,
                p_lgb=p_lgbm,
                p_fin=min(p_cl_gauss, p_lgbm),
                feat_us=feat_us,
                lgb_us=lgb_us,
                n_known=n_known,
                ref_px=mean_final,
            )

        # 5c. Asymmetric probability fusion:
        # LGBM residual may freely veto/downgrade (vol shock / pullback trap),
        # while upward upgrade over Chainlink Brownian-bridge is capped at max_lgbm_upgrade.
        if p_lgbm < p_cl_gauss:
            p_final = p_lgbm
        else:
            p_final = min(p_lgbm, min(0.995, p_cl_gauss + cfg.max_lgbm_upgrade))

        rev_asks = up_asks if lead_side == "YES" else down_asks
        hold_bids = down_bids if lead_side == "YES" else up_bids
        best_rev_ask = min((px for px, sz in rev_asks if sz > 0.0), default=None)
        best_hold_bid = max((px for px, sz in hold_bids if sz > 0.0), default=None)

        # 6. Evaluate Step 1 (Salvage old losing position for Module A)
        salvage_plan: SalvageSellPlan | None = None
        if target_action == "MODULE_A" and preopen_pos is not None and best_hold_bid is not None:
            p_hold_true = 1.0 - p_final
            min_salvage_net = p_hold_true + cfg.salvage_min_edge
            if best_hold_bid >= cfg.salvage_min_bid:
                plan = walk_orderbook_sell(
                    hold_bids,
                    shares_to_sell=preopen_pos.shares,
                    min_acceptable_net_px=min_salvage_net,
                    fee_rate=fee,
                    execution_buffer=cfg.execution_buffer,
                    tick_size=tick_size,
                )
                if plan is not None:
                    plan.side = preopen_pos.side
                    plan.expected_gain_vs_hold = round(
                        plan.shares * (plan.net_unit_price - p_hold_true), 4
                    )
                    salvage_plan = plan

        # 7. Evaluate Step 2 (Snipe / Flip buy on leading side)
        snipe_fill: OrderFill | None = None
        ev_final: float | None = None
        snipe_skip_reason: str | None = None

        if best_rev_ask is None:
            snipe_skip_reason = "反向盘口无卖盘深度"
        elif not (cfg.min_ask <= best_rev_ask <= cfg.max_ask):
            snipe_skip_reason = (
                f"卖一价 {best_rev_ask:.3f} 超出安全区间 [{cfg.min_ask:.2f},{cfg.max_ask:.2f}]"
            )
        elif (p_final - best_rev_ask) > cfg.max_divergence:
            snipe_skip_reason = (
                f"模型与盘口分歧过大 ({p_final:.3f}-{best_rev_ask:.3f}"
                f">{cfg.max_divergence:.2f} 防逆向选择)"
            )
        else:
            unit_top = all_in_unit_cost(best_rev_ask, fee, cfg.execution_buffer)
            if (1.0 - unit_top) < cfg.min_net:
                snipe_skip_reason = f"毛净利空间不足 ({1.0 - unit_top:.4f} < {cfg.min_net:.4f})"
            elif (p_final - unit_top) < cfg.min_ev:
                snipe_skip_reason = f"LGBM融合EV不足 ({p_final - unit_top:+.4f} < {cfg.min_ev:.4f})"
            else:
                target_usdc = min(cfg.snipe_stake_usdc, cfg.max_snipe_usdc)
                # Salvage cash becomes immediately reusable if Module A also sells old position
                eff_cash = available_cash + (
                    salvage_plan.net_proceeds_usdc if salvage_plan else 0.0
                )
                depth_levels = [
                    DepthLevel(price=px, size=sz)
                    for px, sz in rev_asks
                    if px <= best_rev_ask + 0.04 and sz > 0.0
                ]
                fill = walk_ask_depth(
                    depth_levels,
                    target_usdc=target_usdc,
                    min_shares=min_shares,
                    available_cash=eff_cash,
                    p_lead=p_final,
                    fee_rate=fee,
                    min_ev=cfg.min_ev,
                    max_ask=cfg.max_ask,
                    max_depth_fraction=0.50,
                    tick_buffer=tick_size,
                    execution_buffer=cfg.execution_buffer,
                )
                if fill is not None:
                    eff_unit = all_in_unit_cost(fill.avg_price, fee, cfg.execution_buffer)
                    if (1.0 - eff_unit) >= cfg.min_net:
                        snipe_fill = fill
                        ev_final = round(p_final - eff_unit, 5)
                    else:
                        snipe_skip_reason = "逐档扫盘后毛净利空间不足"
                else:
                    snipe_skip_reason = "逐档扫盘深度不足或滑点后EV不达标"

        if salvage_plan is None and snipe_fill is None:
            return _skip(
                snipe_skip_reason or "无可执行平仓或捡漏机会",
                lead_side=lead_side,
                z_v3=z_v3,
                z_30m=z_30m,
                p_cl=p_cl_gauss,
                p_lgb=p_lgbm,
                p_fin=p_final,
                rev_ask=best_rev_ask,
                hold_bid=best_hold_bid,
                ev=ev_final,
                feat_us=feat_us,
                lgb_us=lgb_us,
                n_known=n_known,
                ref_px=mean_final,
            )

        return InPlayDecision(
            action=target_action,
            slug=slug,
            symbol=self.symbol,
            secs_left=round(secs_left, 3),
            lead_side=lead_side,
            z_v3=round(z_v3, 4),
            z_30m=round(z_30m, 4),
            p_cl_gauss=round(p_cl_gauss, 5),
            p_lgbm=round(p_lgbm, 5),
            p_final=round(p_final, 5),
            rev_ask=best_rev_ask,
            hold_bid=best_hold_bid,
            expected_ev=ev_final,
            salvage=salvage_plan,
            snipe_fill=snipe_fill,
            skip_reason=None,
            feature_us=round(feat_us, 1),
            lgbm_us=round(lgb_us, 1),
            total_compute_us=round(feat_us + lgb_us, 1),
            known_twap_secs=n_known,
            reference_px=round(mean_final, 4),
            open_ref=round(open_ref, 4),
            live_eff_px=round(live_eff_px, 4),
        )


def train_and_save_cli(symbols: list[str], *, val_days: int = 30) -> None:
    cross_map = {"ETH": "BTC", "BTC": "ETH"}
    for sym in [s.upper() for s in symbols]:
        cross = cross_map[sym]
        spot = pd.read_parquet(DATA_DIR / f"{sym.lower()}_1m.parquet")
        perp = pd.read_parquet(DATA_DIR / f"{sym.lower()}_perp_1m.parquet")
        cspot = pd.read_parquet(DATA_DIR / f"{cross.lower()}_1m.parquet")
        cperp = pd.read_parquet(DATA_DIR / f"{cross.lower()}_perp_1m.parquet")
        model = fit_inplay_model(spot, perp, cspot, cperp, symbol=sym, val_days=val_days)
        dest = save_inplay_model(model)
        print(
            f"已保存 {sym} 盘中尾盘模型 -> {dest} | trees={model['tree_counts']} | "
            f"cal=({model['cal_a']},{model['cal_b']:+.4f}) | "
            f"val_LL: base={model['val_logloss_base_twap']} -> lgbm={model['val_logloss_lgbm']} | "
            f"train={model['train_rows']} val={model['val_rows']}"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="盘中最后60秒 TWAP LightGBM 模型训练工具")
    sub = parser.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train", help="训练并保存 ETH/BTC 盘中尾盘 LightGBM 模型")
    tr.add_argument("--symbols", default="ETH,BTC", help="逗号分隔标的，默认 ETH,BTC")
    tr.add_argument("--val-days", type=int, default=30, help="验证与温度校准窗口天数")
    args = parser.parse_args(argv)
    if args.cmd == "train":
        syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
        train_and_save_cli(syms, val_days=args.val_days)


if __name__ == "__main__":
    main()
