#!/usr/bin/env python3
"""BTC 1h Deep Alpha Mining Lab.

Reproducible, strictly causal quantitative research harness combining:
1. Live Polymarket BTC 1h CLOB + Binance spot tape (``gcp_live.db``, 9 windows, 7,754 ticks)
   for exact microstructure calibration (spread, complement sum, IV/RV, 1s distributed lag,
   shock impulse response, and ``theta = 0.01`` taker economics).
2. Two full years of 1-minute BTC spot, BTC perp, and ETH spot bars (~17,569 full 1h windows;
   Train = 2024-11-26..2025-11-30, Strict OOS = 2025-12-01..2026-11-29) for optimal causal
   volatility forecasting (HAR-Parkinson + intra-hour decay + UTC seasonality), fat-tail
   calibration (Gaussian vs Student-t vs Merton Jump-Diffusion), and 6-dimension feature ablation.
3. Dual-layer strategy validation:
   - 8,727-window Strict OOS simulator across three CLOB pricing regimes (RegA: empirically
     calibrated ``gcp_live.db`` IV curve, RegB: naive BS(RV_60m), RegC: adversarial efficient
     HAR-Merton CLOB).
   - Direct replay on the 8 settled live ``gcp_live.db`` BTC 1h windows under 0s..5s latency.

Usage:
    uv run python scripts/btc1h_alpha_lab.py --mode summary
    uv run python scripts/btc1h_alpha_lab.py --mode full --out-json /tmp/btc1h_alpha.json
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from scipy.stats import t as student_t

from poly_mm.db import connect as pg_connect
from poly_mm.db import resolve_dsn

DEFAULT_DATA_DIR = Path("/Users/elysioneins/orca/workspaces/predict/predict/data")
DEFAULT_LIVE_DSN = resolve_dsn(None)
CHECKPOINTS_MIN: tuple[int, ...] = (10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 58)
OOS_SPLIT_UTC = pd.Timestamp("2025-12-01 00:00:00+00:00")
TAKER_FEE_THETA_1H = 0.01


def taker_fee(price: float | np.ndarray, theta: float = TAKER_FEE_THETA_1H) -> float | np.ndarray:
    """Exact 2026 Polymarket dynamic taker fee: ``theta * p * (1 - p)``."""
    return theta * price * (1.0 - price)


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((y - p) ** 2))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def log_loss_vec(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))


def ece_score(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error across equal-width probability bins."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(y)
    if total == 0:
        return 0.0
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        mask = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / total) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def dm_tstat_clustered(
    ref_loss: np.ndarray,
    cand_loss: np.ndarray,
    window_ids: np.ndarray,
) -> float:
    """Window-clustered Diebold-Mariano t-stat (positive = candidate beats reference)."""
    diff = ref_loss - cand_loss
    if np.std(diff) < 1e-12:
        return 0.0
    g = pd.Series(diff).groupby(window_ids).mean()
    se = float(g.std(ddof=1)) / np.sqrt(len(g))
    return float(g.mean() / (se + 1e-12))


def rolling_mean_1d(arr: np.ndarray, window: int) -> np.ndarray:
    """Strictly causal trailing rolling mean over ``window`` bars (inclusive of current bar)."""
    cs = np.concatenate([[0.0], np.cumsum(arr, dtype=np.float64)])
    out = np.full(len(arr), np.nan, dtype=np.float64)
    out[window - 1 :] = (cs[window:] - cs[:-window]) / float(window)
    return out


def ewma_1d(arr: np.ndarray, halflife: float) -> np.ndarray:
    alpha = 1.0 - np.exp(-np.log(2.0) / halflife)
    return pd.Series(arr).ewm(alpha=alpha, adjust=False).mean().to_numpy(dtype=np.float64)


def merton_cdf(z: np.ndarray | float, q_jump: float, s_jump: float) -> np.ndarray | float:
    """2-component scale-mixture-of-normals (Merton jump-diffusion binary CDF)."""
    return (1.0 - q_jump) * norm.cdf(z) + q_jump * norm.cdf(z / s_jump)


@dataclass
class Fitted1hModel:
    """Strictly Train-fitted parameters for BTC 1h pricing and alpha."""

    w_har_merton: np.ndarray
    q_jump: float
    s_jump: float
    w_har_t: np.ndarray
    nu_t: float
    hr_mult: np.ndarray
    min_var_ratio: np.ndarray
    eff_tau_by_m: np.ndarray
    mr_stats: dict[str, tuple[float, float]]
    beta_mr: float
    r5m_mu: float
    r5m_sd: float


# =============================================================================
# SECTION 1: LIVE POLYMARKET 1h CLOB MICROSTRUCTURE ANALYSIS (gcp_live.db)
# =============================================================================


def analyze_live_clob(live_dsn: str | None) -> dict[str, Any]:
    """Measure empirical Polymarket BTC 1h CLOB spread, IV/RV, lag, and shock response."""
    conn = pg_connect(resolve_dsn(live_dsn))
    tape_1h = pd.read_sql_query(
        "SELECT * FROM market_tape WHERE symbol='BTC' AND interval_mins=60 "
        "ORDER BY condition_id, ts_ms",
        conn,
    )
    spot_all = pd.read_sql_query(
        "SELECT ts_ms, btc_mid FROM market_tape "
        "WHERE symbol='BTC' AND btc_mid IS NOT NULL AND btc_mid > 0 ORDER BY ts_ms",
        conn,
    )
    wr_1h = pd.read_sql_query(
        "SELECT * FROM window_results WHERE symbol='BTC' AND interval_mins=60 ORDER BY id",
        conn,
    )
    conn.close()

    # Build 1-second spot series from all BTC tapes (5m tape provides ~1s resolution!)
    spot_all["sec"] = (spot_all["ts_ms"] // 1000).astype(np.int64)
    spot_1s = spot_all.groupby("sec")["btc_mid"].last().sort_index()
    full_sec = np.arange(int(spot_1s.index.min()), int(spot_1s.index.max()) + 1)
    spot_1s = spot_1s.reindex(full_sec).ffill()

    spot_15s = spot_1s.iloc[::15]
    lr_15s = np.log(spot_15s / spot_15s.shift(1))
    rv_15m = (
        (np.sqrt((lr_15s**2).rolling(60, min_periods=20).mean() * 4.0) * 1e4)
        .reindex(full_sec)
        .ffill()
    )
    rv_60m = (
        (np.sqrt((lr_15s**2).rolling(240, min_periods=60).mean() * 4.0) * 1e4)
        .reindex(full_sec)
        .ffill()
    )
    rv_180m = (
        (np.sqrt((lr_15s**2).rolling(720, min_periods=120).mean() * 4.0) * 1e4)
        .reindex(full_sec)
        .ffill()
    )

    v = tape_1h[
        (tape_1h["up_bid"] > 0.0)
        & (tape_1h["up_ask"] < 1.0)
        & (tape_1h["dn_bid"] > 0.0)
        & (tape_1h["dn_ask"] < 1.0)
    ].copy()
    v["up_spr"] = v["up_ask"] - v["up_bid"]
    v["dn_spr"] = v["dn_ask"] - v["dn_bid"]
    v["comp_ba"] = v["up_bid"] + v["dn_ask"]
    v["mid_up"] = 0.25 * (v["up_bid"] + v["up_ask"] + 2.0 - v["dn_bid"] - v["dn_ask"])
    v["fav_mid"] = np.maximum(v["mid_up"], 1.0 - v["mid_up"])
    v["fav_spr"] = np.where(v["mid_up"] >= 0.5, v["up_spr"], v["dn_spr"])
    v["tau_sec"] = (v["window_end_sec"] - v["ts_ms"] / 1000.0).clip(lower=0.0)
    v["sec"] = (v["ts_ms"] // 1000).astype(np.int64)

    spread_by_price = []
    for lo, hi in [
        (0.50, 0.60),
        (0.60, 0.70),
        (0.70, 0.80),
        (0.80, 0.90),
        (0.90, 0.95),
        (0.95, 0.995),
    ]:
        b = v[(v["fav_mid"] >= lo) & (v["fav_mid"] < hi)]
        if len(b):
            pm = float(b["fav_mid"].mean())
            fee = float(taker_fee(pm))
            hspr = 0.5 * float(b["fav_spr"].mean())
            spread_by_price.append(
                {
                    "band": f"[{lo:.2f},{hi:.2f})",
                    "n": len(b),
                    "mean_spr_c": float(b["fav_spr"].mean()) * 100.0,
                    "half_spr_c": hspr * 100.0,
                    "taker_fee_c": fee * 100.0,
                    "all_in_cross_c": (hspr + fee) * 100.0,
                }
            )

    sp = v[
        v["btc_mid"].notna()
        & (v["btc_mid"] > 0.0)
        & v["spot_open"].notna()
        & (v["spot_open"] > 0.0)
    ].copy()
    sp["rv_15m"] = rv_15m.reindex(sp["sec"]).to_numpy()
    sp["rv_60m"] = rv_60m.reindex(sp["sec"]).to_numpy()
    sp["rv_180m"] = rv_180m.reindex(sp["sec"]).to_numpy()
    sp["r_t"] = np.log(sp["btc_mid"] / sp["spot_open"])
    sp["raw_tau_min"] = np.maximum(1.0 / 60.0, sp["tau_sec"] / 60.0)

    iv_mask = (
        sp["mid_up"].between(0.06, 0.94)
        & (sp["r_t"].abs() > 4e-4)
        & (sp["tau_sec"] > 120.0)
        & (np.sign(sp["r_t"]) == np.sign(sp["mid_up"] - 0.5))
    )
    sub = sp[iv_mask].copy()
    sub["sigma_iv_bps"] = (
        sub["r_t"] / (norm.ppf(sub["mid_up"]) * np.sqrt(sub["raw_tau_min"]))
    ) * 1e4
    sub = sub[sub["sigma_iv_bps"].between(1.0, 200.0)]

    iv_by_tau = []
    for lo, hi in [(120, 600), (600, 1200), (1200, 1800), (1800, 2700), (2700, 3600)]:
        ok = sub[(sub["tau_sec"] >= lo) & (sub["tau_sec"] < hi) & sub["rv_60m"].notna()]
        if len(ok):
            iv_by_tau.append(
                {
                    "tau_band": f"[{lo:4d},{hi:4d})s",
                    "n": len(ok),
                    "iv_med": float(ok["sigma_iv_bps"].median()),
                    "rv60_med": float(ok["rv_60m"].median()),
                    "iv_rv_ratio": float((ok["sigma_iv_bps"] / ok["rv_60m"]).median()),
                }
            )

    # 1-second distributed-lag regression of 5s CLOB moves on 1s spot BS fair moves
    ir_rows = []
    shock_rows = []
    for _, g in sp.groupby("condition_id"):
        g = g.sort_values("ts_ms").reset_index(drop=True)
        if len(g) < 30:
            continue
        so = float(g["spot_open"].iloc[0])
        rv = float(g["rv_60m"].median()) / 1e4
        if not np.isfinite(rv) or rv <= 0.0:
            rv = 11.5 / 1e4
        p_bs = norm.cdf(
            np.log(g["btc_mid"].to_numpy() / so)
            / (rv * np.sqrt(np.maximum(1.0, g["tau_sec"].to_numpy()) / 60.0))
        )
        mids = g["mid_up"].to_numpy()
        uask = g["up_ask"].to_numpy()
        dask = g["dn_ask"].to_numpy()
        ts = g["ts_ms"].to_numpy()
        for i in range(1, len(g)):
            dt = (ts[i] - ts[i - 1]) / 1000.0
            if 4.5 <= dt <= 6.0:
                s_now = int(ts[i] // 1000)
                tau_min = max(1.0, float(g.loc[i, "tau_sec"])) / 60.0
                row: dict[str, float] = {"d_clob": float(mids[i] - mids[i - 1])}
                ok_lag = True
                for k in range(8):
                    if (s_now - k) in spot_1s.index and (s_now - k - 1) in spot_1s.index:
                        p1 = float(
                            norm.cdf(np.log(spot_1s.loc[s_now - k] / so) / (rv * np.sqrt(tau_min)))
                        )
                        p0 = float(
                            norm.cdf(
                                np.log(spot_1s.loc[s_now - k - 1] / so) / (rv * np.sqrt(tau_min))
                            )
                        )
                        row[f"d{k}"] = p1 - p0
                    else:
                        ok_lag = False
                        break
                if ok_lag:
                    ir_rows.append(row)
            if 3.0 <= dt <= 8.0 and i < len(g) - 3:
                dbs = float(p_bs[i] - p_bs[i - 1])
                if abs(dbs) >= 0.02:
                    sgn = 1.0 if dbs > 0.0 else -1.0
                    ask_now = float(uask[i] if sgn > 0 else dask[i])
                    fair_now = float(p_bs[i] if sgn > 0 else (1.0 - p_bs[i]))
                    shock_rows.append(
                        {
                            "abs_dbs_c": abs(dbs) * 100.0,
                            "clob_0s_c": sgn * float(mids[i] - mids[i - 1]) * 100.0,
                            "clob_5s_c": sgn * float(mids[i + 1] - mids[i - 1]) * 100.0,
                            "stale_mid_gap_c": (abs(dbs) - sgn * float(mids[i] - mids[i - 1]))
                            * 100.0,
                            "fair_minus_ask_c": (fair_now - ask_now) * 100.0,
                        }
                    )

    irdf = pd.DataFrame(ir_rows)
    betas_1s = np.linalg.lstsq(
        irdf[[f"d{k}" for k in range(8)]].to_numpy(),
        irdf["d_clob"].to_numpy(),
        rcond=None,
    )[0]
    sdf = pd.DataFrame(shock_rows)

    return {
        "total_rows": len(v),
        "n_windows": int(v["condition_id"].nunique()),
        "n_settled": int(len(wr_1h[wr_1h["condition_id"].isin(v["condition_id"].unique())])),
        "spot_rows": len(sp),
        "spot_windows": int(sp["condition_id"].nunique()),
        "mean_spread_c": float(v["up_spr"].mean()) * 100.0,
        "med_spread_c": float(v["up_spr"].median()) * 100.0,
        "p90_spread_c": float(v["up_spr"].quantile(0.90)) * 100.0,
        "comp_ba_mean": float(v["comp_ba"].mean()),
        "desync_rate_pct": float((v["comp_ba"].sub(1.0).abs() >= 0.015).mean()) * 100.0,
        "iv_med_bps": float(sub["sigma_iv_bps"].median()),
        "rv60_med_bps": float(sub["rv_60m"].median()),
        "rv180_med_bps": float(sub["rv_180m"].median()),
        "recorded_sigma_med_bps": float(sub["sigma_1m_bps"].median()),
        "iv_rv60_ratio": float((sub["sigma_iv_bps"] / sub["rv_60m"]).median()),
        "iv_rv180_ratio": float((sub["sigma_iv_bps"] / sub["rv_180m"]).median()),
        "iv_recorded_ratio": float((sub["sigma_iv_bps"] / sub["sigma_1m_bps"]).median()),
        "spread_by_price": spread_by_price,
        "iv_by_tau": iv_by_tau,
        "distributed_lag_1s_beta": [round(float(x), 3) for x in betas_1s],
        "shock_n": len(sdf),
        "shock_summary": {k: round(float(val), 2) for k, val in sdf.mean().items()}
        if len(sdf)
        else {},
        "tape_df": v,
        "wr_df": wr_1h,
        "spot_1s": spot_1s,
    }


# =============================================================================
# SECTION 2: 2-YEAR 17,500-WINDOW DATA PREP, VOL & ALPHA MODELING
# =============================================================================


def load_2yr_panel(data_dir: Path) -> dict[str, Any]:
    """Load and align 2-year 1m BTC spot, BTC perp, and ETH spot bars into 1h windows."""
    btc = pd.read_parquet(data_dir / "btc_1m.parquet")
    perp = pd.read_parquet(data_dir / "btc_perp_1m.parquet")
    eth = pd.read_parquet(data_dir / "eth_1m.parquet")
    for d in (btc, perp, eth):
        d["open_time"] = pd.to_datetime(d["open_time"], utc=True)

    btc = btc.sort_values("open_time").drop_duplicates("open_time").reset_index(drop=True)
    perp = (
        perp.sort_values("open_time")
        .drop_duplicates("open_time")[["open_time", "close", "volume", "taker_buy_base"]]
        .rename(
            columns={"close": "perp_close", "volume": "perp_vol", "taker_buy_base": "perp_tbuy"}
        )
    )
    eth = (
        eth.sort_values("open_time")
        .drop_duplicates("open_time")[["open_time", "open", "close"]]
        .rename(columns={"open": "eth_open", "close": "eth_close"})
    )
    df = btc.merge(perp, on="open_time", how="left").merge(eth, on="open_time", how="left")

    o = df["open"].to_numpy(np.float64)
    h = df["high"].to_numpy(np.float64)
    lo = df["low"].to_numpy(np.float64)
    c = df["close"].to_numpy(np.float64)
    vol = df["volume"].to_numpy(np.float64)
    tbuy = df["taker_buy_base"].to_numpy(np.float64)
    pc = df["perp_close"].to_numpy(np.float64)
    pvol = df["perp_vol"].to_numpy(np.float64)
    ptbuy = df["perp_tbuy"].to_numpy(np.float64)
    ec = df["eth_close"].to_numpy(np.float64)
    eo = df["eth_open"].to_numpy(np.float64)

    lr = np.zeros_like(c)
    lr[1:] = np.log(c[1:] / c[:-1])
    lr2 = lr * lr
    ln_hl = np.log(np.maximum(h, 1e-12) / np.maximum(lo, 1e-12))
    ln_co = np.log(np.maximum(c, 1e-12) / np.maximum(o, 1e-12))
    pk_var = (ln_hl**2) / (4.0 * np.log(2.0))
    gk_var = np.maximum(0.5 * (ln_hl**2) - (2.0 * np.log(2.0) - 1.0) * (ln_co**2), 1e-14)

    vols = {
        "rv_15m": np.sqrt(np.maximum(rolling_mean_1d(lr2, 15), 1e-12)),
        "rv_60m": np.sqrt(np.maximum(rolling_mean_1d(lr2, 60), 1e-12)),
        "rv_240m": np.sqrt(np.maximum(rolling_mean_1d(lr2, 240), 1e-12)),
        "rv_1440m": np.sqrt(np.maximum(rolling_mean_1d(lr2, 1440), 1e-12)),
        "pk_60m": np.sqrt(np.maximum(rolling_mean_1d(pk_var, 60), 1e-12)),
        "pk_240m": np.sqrt(np.maximum(rolling_mean_1d(pk_var, 240), 1e-12)),
        "pk_1440m": np.sqrt(np.maximum(rolling_mean_1d(pk_var, 1440), 1e-12)),
        "gk_60m": np.sqrt(np.maximum(rolling_mean_1d(gk_var, 60), 1e-12)),
        "gk_240m": np.sqrt(np.maximum(rolling_mean_1d(gk_var, 240), 1e-12)),
        "ewma_lr_60m": np.sqrt(np.maximum(ewma_1d(lr2, 60.0), 1e-12)),
    }

    ts_sec = (df["open_time"].astype("int64") // 10**9).to_numpy()
    minute = (ts_sec % 3600) // 60
    start_idxs = np.where(minute == 0)[0]
    valid_starts = np.array(
        [
            i
            for i in start_idxs
            if i + 59 < len(df) and i >= 1440 and ts_sec[i + 59] - ts_sec[i] == 59 * 60
        ],
        dtype=np.int64,
    )
    win_ts = df["open_time"].iloc[valid_starts].reset_index(drop=True)
    win_hr = win_ts.dt.hour.to_numpy()
    is_oos = (win_ts >= OOS_SPLIT_UTC).to_numpy()

    mat_idx = valid_starts[:, None] + np.arange(60)[None, :]
    o_m, h_m, lo_m, c_m = o[mat_idx], h[mat_idx], lo[mat_idx], c[mat_idx]
    y_close = (c_m[:, 59] >= o_m[:, 0]).astype(np.float64)
    twap60 = 0.25 * (o_m[:, 59] + h_m[:, 59] + lo_m[:, 59] + c_m[:, 59])
    y_twap = (twap60 >= o_m[:, 0]).astype(np.float64)

    return {
        "n_bars": len(df),
        "o": o,
        "h": h,
        "lo": lo,
        "c": c,
        "vol": vol,
        "tbuy": tbuy,
        "pc": pc,
        "pvol": pvol,
        "ptbuy": ptbuy,
        "ec": ec,
        "eo": eo,
        "lr": lr,
        "vols": vols,
        "valid_starts": valid_starts,
        "win_ts": win_ts,
        "win_hr": win_hr,
        "is_oos": is_oos,
        "mat_idx": mat_idx,
        "o_m": o_m,
        "h_m": h_m,
        "lo_m": lo_m,
        "c_m": c_m,
        "y_close": y_close,
        "twap_agreement": float((y_close == y_twap).mean()),
    }


def fit_and_evaluate_alpha(
    panel: dict[str, Any], full_mode: bool = False
) -> tuple[Fitted1hModel, dict[str, Any]]:
    """Run Train-only model fitting and Strict OOS evaluation across all 6 alpha dimensions."""
    c, vol, tbuy = panel["c"], panel["vol"], panel["tbuy"]
    pc, pvol, ptbuy, ec = panel["pc"], panel["pvol"], panel["ptbuy"], panel["ec"]
    vols = panel["vols"]
    starts = panel["valid_starts"]
    win_hr = panel["win_hr"]
    is_oos = panel["is_oos"]
    o_m, c_m = panel["o_m"], panel["c_m"]
    y_close = panel["y_close"]
    n_win = len(starts)

    # Train-only UTC hourly vol multiplier & intra-hour minute-of-hour variance profile
    hr_var = np.array(
        [
            np.mean(
                np.log(c_m[(~is_oos) & (win_hr == hh), 59] / o_m[(~is_oos) & (win_hr == hh), 0])
                ** 2
            )
            for hh in range(24)
        ]
    )
    hr_mult = np.sqrt(hr_var / np.mean(hr_var))

    lr_mat = panel["lr"][panel["mat_idx"]]
    min_var_tr = np.mean(lr_mat[~is_oos] ** 2, axis=0)
    min_var_ratio = min_var_tr / np.mean(min_var_tr)
    eff_tau_by_m = np.array([float(np.sum(min_var_ratio[m:])) for m in range(60)])

    # Stacked checkpoint panel (17,569 windows x 11 checkpoints)
    cp_idx = np.concatenate([starts + (m - 1) for m in CHECKPOINTS_MIN])
    cp_wpos = np.concatenate([np.arange(n_win) for _ in CHECKPOINTS_MIN])
    cp_m = np.concatenate([np.full(n_win, m) for m in CHECKPOINTS_MIN])
    cp_tau_raw = 60.0 - cp_m
    cp_tau_eff = eff_tau_by_m[cp_m]
    cp_r = np.log(c[cp_idx] / o_m[cp_wpos, 0])
    cp_y = y_close[cp_wpos]
    cp_oos = is_oos[cp_wpos]
    cp_hr = win_hr[cp_wpos]

    # 1. Single volatility estimator benchmark (raw + Train scale-calibrated Gaussian & Student-t)
    vol_bench = []
    for name in (
        "rv_15m",
        "rv_60m",
        "rv_240m",
        "rv_1440m",
        "pk_60m",
        "pk_240m",
        "gk_60m",
        "ewma_lr_60m",
    ):
        sig = vols[name][cp_idx]
        z_raw = cp_r / (sig * np.sqrt(cp_tau_raw))
        p_raw = norm.cdf(z_raw)
        res_g = minimize(
            lambda x, z=z_raw[~cp_oos]: log_loss(cp_y[~cp_oos], norm.cdf(x[0] * z)),
            [1.0],
            method="Nelder-Mead",
        )
        cg = float(res_g.x[0])
        res_t = minimize(
            lambda x, z=z_raw[~cp_oos]: log_loss(
                cp_y[~cp_oos], student_t.cdf(x[0] * z, df=np.exp(x[1]) + 2.0)
            ),
            [cg, np.log(8.0)],
            method="Nelder-Mead",
        )
        ct, nut = float(res_t.x[0]), float(np.exp(res_t.x[1]) + 2.0)
        p_t = student_t.cdf(ct * z_raw, df=nut)
        vol_bench.append(
            {
                "estimator": name,
                "med_sig_bps": float(np.median(sig[cp_oos]) * 1e4),
                "raw_oos_brier": brier_score(cp_y[cp_oos], p_raw[cp_oos]),
                "raw_oos_ll": log_loss(cp_y[cp_oos], p_raw[cp_oos]),
                "c_opt": cg,
                "nu_opt": nut,
                "t_oos_brier": brier_score(cp_y[cp_oos], p_t[cp_oos]),
                "t_oos_ll": log_loss(cp_y[cp_oos], p_t[cp_oos]),
            }
        )
    vol_bench.sort(key=lambda r: r["t_oos_ll"])

    # 2. Fit HAR-Student-t and HAR-Merton Jump-Diffusion on Train
    x_vol = np.column_stack(
        [
            np.ones(len(cp_idx)),
            np.log(vols["rv_15m"][cp_idx]),
            np.log(vols["rv_60m"][cp_idx]),
            np.log(vols["rv_240m"][cp_idx]),
            np.log(vols["rv_1440m"][cp_idx]),
            np.log(vols["pk_60m"][cp_idx]),
            np.log(vols["pk_240m"][cp_idx]),
            np.log(hr_mult[cp_hr]),
        ]
    )

    def loss_har_t(params: np.ndarray) -> float:
        w = params[:-1]
        nu = float(np.exp(params[-1]) + 2.0)
        sig = np.exp(x_vol[~cp_oos] @ w)
        z = cp_r[~cp_oos] / (sig * np.sqrt(cp_tau_eff[~cp_oos]))
        return log_loss(cp_y[~cp_oos], student_t.cdf(z, df=nu)) + 1e-4 * float(np.sum(w[1:] ** 2))

    res_ht = minimize(
        loss_har_t,
        np.array([-1.3, 0.25, -0.15, -0.05, 0.15, 0.50, 0.15, 0.26, np.log(14.0)]),
        method="BFGS",
    )
    w_har_t = res_ht.x[:-1]
    nu_t = float(np.exp(res_ht.x[-1]) + 2.0)
    z_har_t = cp_r / (np.exp(x_vol @ w_har_t) * np.sqrt(cp_tau_eff))
    p_har_t = student_t.cdf(z_har_t, df=nu_t)

    def loss_har_merton(params: np.ndarray) -> float:
        w = params[:-2]
        q_j = float(1.0 / (1.0 + np.exp(-params[-2])))
        s_j = float(1.0 + np.exp(params[-1]))
        sig = np.exp(x_vol[~cp_oos] @ w)
        z = cp_r[~cp_oos] / (sig * np.sqrt(cp_tau_eff[~cp_oos]))
        return log_loss(cp_y[~cp_oos], merton_cdf(z, q_j, s_j)) + 1e-4 * float(np.sum(w[1:] ** 2))

    res_hm = minimize(
        loss_har_merton,
        np.array([-1.35, 0.25, -0.15, -0.05, 0.15, 0.50, 0.15, 0.26, -2.5, 0.8]),
        method="BFGS",
    )
    w_har_m = res_hm.x[:-2]
    q_jump = float(1.0 / (1.0 + np.exp(-res_hm.x[-2])))
    s_jump = float(1.0 + np.exp(res_hm.x[-1]))
    sig_har_m = np.exp(x_vol @ w_har_m)
    z_har_m = cp_r / (sig_har_m * np.sqrt(cp_tau_eff))
    p_har_m = merton_cdf(z_har_m, q_jump, s_jump)

    # 3. Strictly zero-overlap pre-open features (c[i-1], ZERO overlap with o[i]!)
    sig_pre = vols["rv_240m"][starts - 1]
    r_0_15 = np.clip(np.log(c[starts - 1] / c[starts - 16]) / (sig_pre * np.sqrt(15.0)), -3.5, 3.5)
    r_15_60 = np.clip(
        np.log(c[starts - 16] / c[starts - 61]) / (sig_pre * np.sqrt(45.0)), -3.5, 3.5
    )
    r_60_240 = np.clip(
        np.log(c[starts - 61] / c[starts - 241]) / (sig_pre * np.sqrt(180.0)), -3.5, 3.5
    )
    r_1h_pre = np.clip(
        np.log(c[starts - 1] / c[starts - 61]) / (sig_pre * np.sqrt(60.0)), -3.5, 3.5
    )
    r_4h_pre = np.clip(
        np.log(c[starts - 1] / c[starts - 241]) / (sig_pre * np.sqrt(240.0)), -3.5, 3.5
    )
    r_12h_pre = np.clip(
        np.log(c[starts - 1] / c[starts - 721]) / (sig_pre * np.sqrt(720.0)), -3.5, 3.5
    )
    ofi_spot_1h = np.array(
        [tbuy[i - 60 : i].sum() / max(vol[i - 60 : i].sum(), 1e-9) - 0.5 for i in starts]
    )
    ofi_perp_1h = np.array(
        [ptbuy[i - 60 : i].sum() / max(pvol[i - 60 : i].sum(), 1e-9) - 0.5 for i in starts]
    )
    basis_pre = (pc[starts - 1] / c[starts - 1] - 1.0) * 1e4
    eth_rel_1h = (
        np.log(ec[starts - 1] / ec[starts - 61]) - np.log(c[starts - 1] / c[starts - 61])
    ) / (sig_pre * np.sqrt(60.0))

    mr_stats: dict[str, tuple[float, float]] = {}

    def z_train(key: str, arr: np.ndarray) -> np.ndarray:
        mu = float(np.nanmean(arr[~is_oos]))
        sd = float(np.nanstd(arr[~is_oos])) + 1e-12
        mr_stats[key] = (mu, sd)
        return np.clip((np.nan_to_num(arr, nan=mu) - mu) / sd, -3.0, 3.0)

    mr_raw = (
        0.30 * z_train("r_0_15", r_0_15)
        + 0.20 * z_train("r_15_60", r_15_60)
        + 0.30 * z_train("r_60_240", r_60_240)
        + 0.20 * z_train("ofi_1h", ofi_spot_1h)
    )
    mr_comp = z_train("mr_comp", mr_raw)

    pre_open_table = []
    for fname, arr in [
        ("ret_15m_pre", r_0_15),
        ("ret_1h_pre", r_1h_pre),
        ("ret_4h_pre", r_4h_pre),
        ("ret_12h_pre", r_12h_pre),
        ("ofi_spot_1h_pre", ofi_spot_1h),
        ("ofi_perp_1h_pre", ofi_perp_1h),
        ("basis_pre_bps", basis_pre),
        ("eth_rel_1h_pre", eth_rel_1h),
        ("MR_Composite", mr_comp),
    ]:
        row: dict[str, Any] = {"feature": fname}
        for sp_key, mask in [("tr", ~is_oos), ("oos", is_oos)]:
            ok = mask & np.isfinite(arr)
            xv = arr[ok]
            yv = y_close[ok] - 0.5
            q20, q80 = np.percentile(xv, [20, 80])
            row[f"{sp_key}_q5_q1_c"] = float(yv[xv >= q80].mean() - yv[xv <= q20].mean()) * 100.0
            xc = np.clip(xv, *np.percentile(xv, [0.5, 99.5]))
            xc = (xc - xc.mean()) / (xc.std() + 1e-12)
            b = float(np.mean(xc * yv))
            se = float(np.std(xc * (yv - b * xc))) / np.sqrt(len(xc))
            row[f"{sp_key}_t"] = b / (se + 1e-12)
        pre_open_table.append(row)

    # Skewness verification on MR_Composite deciles
    r_1h_bps = np.log(c_m[:, 59] / o_m[:, 0]) * 1e4
    skew_proof = {}
    for sp_key, mask in [("train", ~is_oos), ("oos", is_oos)]:
        q10, q90 = np.percentile(mr_comp[mask], [10, 90])
        d1 = r_1h_bps[mask][mr_comp[mask] <= q10]
        d10 = r_1h_bps[mask][mr_comp[mask] >= q90]
        skew_proof[sp_key] = {
            "d1_p_up": float((d1 >= 0).mean()) * 100.0,
            "d1_mean_bps": float(d1.mean()),
            "d1_med_bps": float(np.median(d1)),
            "d10_p_up": float((d10 >= 0).mean()) * 100.0,
            "d10_mean_bps": float(d10.mean()),
            "d10_med_bps": float(np.median(d10)),
            "d10_minus_d1_c": float(((d10 >= 0).mean() - (d1 >= 0).mean()) * 100.0),
        }

    # Fit 1-parameter MR drift on top of HAR-Merton (zero overfitting!)
    mr_cp = np.tile(mr_comp, len(CHECKPOINTS_MIN))
    tau_frac = np.sqrt(cp_tau_eff / 60.0)
    res_mr = minimize(
        lambda b: log_loss(
            cp_y[~cp_oos],
            merton_cdf(
                z_har_m[~cp_oos] + b[0] * mr_cp[~cp_oos] * tau_frac[~cp_oos], q_jump, s_jump
            ),
        ),
        [-0.07],
        method="Nelder-Mead",
    )
    beta_mr = float(res_mr.x[0])
    p_har_m_mr = merton_cdf(z_har_m + beta_mr * mr_cp * tau_frac, q_jump, s_jump)

    r5m_cp = np.clip(
        np.log(c[cp_idx] / c[cp_idx - 5]) / (vols["rv_60m"][cp_idx] * np.sqrt(5.0)), -4.0, 4.0
    )
    r5m_mu, r5m_sd = float(r5m_cp[~cp_oos].mean()), float(r5m_cp[~cp_oos].std()) + 1e-12

    # Stepwise model ablation table
    p_naive = norm.cdf(cp_r / (vols["rv_60m"][cp_idx] * np.sqrt(cp_tau_raw)))
    p_rv60_t = student_t.cdf(
        1.106 * (cp_r / (vols["rv_60m"][cp_idx] * np.sqrt(cp_tau_raw))), df=11.05
    )
    ll_naive_oo = log_loss_vec(cp_y[cp_oos], p_naive[cp_oos])
    ll_m1_oo = log_loss_vec(cp_y[cp_oos], p_har_m[cp_oos])
    wpos_oo = cp_wpos[cp_oos]

    ablation = []
    for name, p_arr, ref_ll in [
        ("M0: Naive BS(RV_60m)", p_naive, ll_naive_oo),
        ("M0t: RV_60m Student-t(11.1)", p_rv60_t, ll_naive_oo),
        ("M1a: HAR+IntraHr+Student-t", p_har_t, ll_naive_oo),
        ("M1b: HAR+IntraHr+Merton-Jump", p_har_m, ll_naive_oo),
        ("M2: M1b + 1-param MR Drift", p_har_m_mr, ll_m1_oo),
    ]:
        ablation.append(
            {
                "model": name,
                "tr_brier": brier_score(cp_y[~cp_oos], p_arr[~cp_oos]),
                "tr_ll": log_loss(cp_y[~cp_oos], p_arr[~cp_oos]),
                "oos_brier": brier_score(cp_y[cp_oos], p_arr[cp_oos]),
                "oos_ll": log_loss(cp_y[cp_oos], p_arr[cp_oos]),
                "oos_ece": ece_score(cp_y[cp_oos], p_arr[cp_oos]),
                "dm_t_oos": dm_tstat_clustered(
                    ref_ll, log_loss_vec(cp_y[cp_oos], p_arr[cp_oos]), wpos_oo
                ),
            }
        )

    # Folded favorite calibration table (Naive BS vs HAR-Merton+MR on OOS)
    lead_up = cp_r >= 0.0
    y_fav = np.where(lead_up, cp_y, 1.0 - cp_y)
    p_fav_naive = np.where(lead_up, p_naive, 1.0 - p_naive)
    p_fav_m2 = np.where(lead_up, p_har_m_mr, 1.0 - p_har_m_mr)
    cal_bins = []
    for lo_b, hi_b in [
        (0.50, 0.60),
        (0.60, 0.70),
        (0.70, 0.75),
        (0.75, 0.80),
        (0.80, 0.85),
        (0.85, 0.90),
        (0.90, 0.95),
        (0.95, 0.99),
        (0.99, 1.001),
    ]:
        m0 = cp_oos & (p_fav_naive >= lo_b) & (p_fav_naive < hi_b)
        m2 = cp_oos & (p_fav_m2 >= lo_b) & (p_fav_m2 < hi_b)
        d0 = y_fav[m0] - p_fav_naive[m0]
        d2 = y_fav[m2] - p_fav_m2[m2]
        cal_bins.append(
            {
                "bin": f"[{lo_b:.2f},{min(hi_b, 1.0):.2f})",
                "n_naive": int(m0.sum()),
                "naive_act": float(y_fav[m0].mean()),
                "naive_diff_c": float(d0.mean()) * 100.0,
                "naive_t": float(d0.mean() / (d0.std() / np.sqrt(len(d0)) + 1e-12)),
                "m2_act": float(y_fav[m2].mean()),
                "m2_diff_c": float(d2.mean()) * 100.0,
                "m2_t": float(d2.mean() / (d2.std() / np.sqrt(len(d2)) + 1e-12)),
            }
        )

    # Quarterly stability of MR_Composite
    qtr_table = []
    if full_mode:
        qtr = panel["win_ts"].dt.tz_localize(None).dt.to_period("Q")
        for q, idxs in pd.Series(np.arange(n_win)).groupby(qtr):
            ii = idxs.to_numpy()
            if len(ii) < 200:
                continue
            q20, q80 = np.percentile(mr_comp[ii], [20, 80])
            dy = (
                float(
                    y_close[ii][mr_comp[ii] >= q80].mean() - y_close[ii][mr_comp[ii] <= q20].mean()
                )
                * 100.0
            )
            qtr_table.append({"quarter": str(q), "n": len(ii), "mr_q5_q1_c": dy})

    model = Fitted1hModel(
        w_har_merton=w_har_m,
        q_jump=q_jump,
        s_jump=s_jump,
        w_har_t=w_har_t,
        nu_t=nu_t,
        hr_mult=hr_mult,
        min_var_ratio=min_var_ratio,
        eff_tau_by_m=eff_tau_by_m,
        mr_stats=mr_stats,
        beta_mr=beta_mr,
        r5m_mu=r5m_mu,
        r5m_sd=r5m_sd,
    )
    summary = {
        "n_train_windows": int((~is_oos).sum()),
        "n_oos_windows": int(is_oos.sum()),
        "twap_agreement": panel["twap_agreement"],
        "vol_benchmark": vol_bench,
        "har_merton_params": {
            "q_jump": round(q_jump, 4),
            "s_jump": round(s_jump, 3),
            "w": [round(float(x), 4) for x in w_har_m],
            "beta_mr": round(beta_mr, 4),
        },
        "ablation": ablation,
        "calibration_bins": cal_bins,
        "pre_open_table": pre_open_table,
        "skew_proof": skew_proof,
        "mr_comp_oos": mr_comp[is_oos],
        "intra_hr_vol_ratios": {
            "min_0": float(np.sqrt(min_var_ratio[0])),
            "min_1_5": float(np.sqrt(min_var_ratio[1:5].mean())),
            "min_30_45": float(np.sqrt(min_var_ratio[30:45].mean())),
            "min_55_59": float(np.sqrt(min_var_ratio[55:59].mean())),
            "min_59": float(np.sqrt(min_var_ratio[59])),
        },
        "quarterly_mr": qtr_table,
    }
    return model, summary


# =============================================================================
# SECTION 3: 8,727-WINDOW STRICT OOS SIMULATOR (3 CLOB REGIMES)
# =============================================================================


def make_clob_quotes(
    p_mid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build tick-rounded L1 bid/ask quotes matching empirical gcp_live.db spread profile."""
    fav = np.maximum(p_mid, 1.0 - p_mid)
    spr = np.where(fav >= 0.95, 0.010, np.where(fav >= 0.70, 0.014, 0.016))
    half = 0.5 * spr
    up_bid = np.clip(np.floor((p_mid - half) * 100.0) / 100.0, 0.01, 0.98)
    up_ask = np.clip(np.ceil((p_mid + half) * 100.0) / 100.0, up_bid + 0.01, 0.99)
    dn_bid = np.clip(1.0 - up_ask, 0.01, 0.98)
    dn_ask = np.clip(1.0 - up_bid, dn_bid + 0.01, 0.99)
    return up_bid, up_ask, dn_bid, dn_ask


def run_oos_strategy_suite(
    panel: dict[str, Any],
    model: Fitted1hModel,
    mr_comp_oos: np.ndarray,
    full_mode: bool = False,
) -> dict[str, Any]:
    """Run Strict OOS strategy simulations across RegA (gcp_IV), RegB (Naive_BS), RegC (Eff_HAR)."""
    is_oos = panel["is_oos"]
    oos_idx = np.where(is_oos)[0]
    starts_o = panel["valid_starts"][oos_idx]
    m_oos = starts_o[:, None] + np.arange(60)[None, :]
    o_o = panel["o"][m_oos]
    h_o = panel["h"][m_oos]
    lo_o = panel["lo"][m_oos]
    c_o = panel["c"][m_oos]
    y_o = (c_o[:, 59] >= o_o[:, 0]).astype(np.float64)
    hr_o = panel["win_hr"][oos_idx]
    n_oos = len(oos_idx)

    bar_idx = m_oos[:, :59]
    m_arr = np.arange(1, 60, dtype=np.float64)[None, :]
    tau_raw = 60.0 - m_arr
    tau_eff = model.eff_tau_by_m[1:60][None, :]
    r_o = np.log(c_o[:, :59] / o_o[:, 0:1])
    r_hi_o = np.log(h_o[:, :59] / o_o[:, 0:1])
    r_lo_o = np.log(lo_o[:, :59] / o_o[:, 0:1])

    vols = panel["vols"]
    rv60_o = vols["rv_60m"][bar_idx]
    w = model.w_har_merton
    sig_har_o = np.exp(
        w[0]
        + w[1] * np.log(vols["rv_15m"][bar_idx])
        + w[2] * np.log(rv60_o)
        + w[3] * np.log(vols["rv_240m"][bar_idx])
        + w[4] * np.log(vols["rv_1440m"][bar_idx])
        + w[5] * np.log(vols["pk_60m"][bar_idx])
        + w[6] * np.log(vols["pk_240m"][bar_idx])
        + w[7] * np.log(model.hr_mult[hr_o])[:, None]
    )
    z_m1 = r_o / (sig_har_o * np.sqrt(tau_eff))
    p_m1 = merton_cdf(z_m1, model.q_jump, model.s_jump)
    p_m2 = merton_cdf(
        z_m1 + (model.beta_mr * mr_comp_oos)[:, None] * np.sqrt(tau_eff / 60.0),
        model.q_jump,
        model.s_jump,
    )

    # Calibrated CLOB regimes anchored to gcp_live.db IV/RV curve
    iv_mult_gcp = 0.86 + 0.16 * (tau_raw / 60.0)
    p_reg_a = norm.cdf(r_o / (rv60_o * iv_mult_gcp * np.sqrt(tau_raw)))
    p_reg_b = norm.cdf(r_o / (rv60_o * np.sqrt(tau_raw)))
    p_reg_c = p_m1
    p_lo_up = norm.cdf(r_lo_o / (rv60_o * iv_mult_gcp * np.sqrt(tau_raw)))
    p_hi_up = norm.cdf(r_hi_o / (rv60_o * iv_mult_gcp * np.sqrt(tau_raw)))

    def simulate(
        p_clob: np.ndarray,
        p_mod: np.ndarray | None,
        *,
        start_m: int = 24,
        cutoff_m: int = 55,
        p_min: float = 0.70,
        p_max: float = 0.92,
        dynamic_pmin: bool = False,
        mode: str = "taker",
        edge_min: float = 0.0,
        tp_opp: float = 0.0,
        sl_on: bool = False,
        slip_c: float = 0.0,
        skip_funding: bool = False,
        sess_mask: np.ndarray | None = None,
    ) -> dict[str, Any]:
        ub_m, ua_m, db_m, da_m = make_clob_quotes(p_clob)
        if slip_c > 0.0:
            ua_m = np.minimum(0.99, ua_m + slip_c)
            da_m = np.minimum(0.99, da_m + slip_c)

        # Fast vectorized path for pure taker without SL
        if mode == "taker" and not sl_on:
            cu = ua_m + taker_fee(ua_m)
            cd = da_m + taker_fee(da_m)
            if dynamic_pmin:
                # Smooth ramp from 0.45 early (m=1) to 0.75 late (m=45+)
                pmin_grid = np.clip(0.45 + 0.30 * ((m_arr - 1.0) / 44.0), 0.45, 0.75)
            else:
                pmin_grid = p_min
            if p_mod is None:
                is_fav_up = (ub_m + ua_m) >= (db_m + da_m)
                ok_u = is_fav_up & (ua_m >= pmin_grid) & (ua_m <= p_max)
                ok_d = (~is_fav_up) & (da_m >= pmin_grid) & (da_m <= p_max)
            else:
                eu = p_mod - cu
                ed = (1.0 - p_mod) - cd
                ok_u = (eu >= ed) & (eu >= edge_min) & (ua_m >= pmin_grid) & (ua_m <= p_max)
                ok_d = (ed > eu) & (ed >= edge_min) & (da_m >= pmin_grid) & (da_m <= p_max)

            ok = np.zeros_like(ok_u)
            ok[:, start_m - 1 : cutoff_m] = (ok_u | ok_d)[:, start_m - 1 : cutoff_m]
            if skip_funding:
                ok[np.isin(hr_o, [0, 8, 16])] = False
            if sess_mask is not None:
                ok[~sess_mask] = False

            idx_w = np.where(ok.any(axis=1))[0]
            if len(idx_w) == 0:
                return {
                    "n": 0,
                    "wr": 0.0,
                    "avg_c": 0.0,
                    "roi": 0.0,
                    "tot": 0.0,
                    "sharpe": 0.0,
                    "t": 0.0,
                }
            fk = np.argmax(ok[idx_w], axis=1)
            up_f = ok_u[idx_w, fk]
            cost = np.where(up_f, cu[idx_w, fk], cd[idx_w, fk])
            won = np.where(up_f, y_o[idx_w] == 1.0, y_o[idx_w] == 0.0)
            pnl = np.where(won, 1.0, 0.0) - cost
            if tp_opp > 0.0:
                for j, (wi, k0, u_flag) in enumerate(zip(idx_w, fk, up_f, strict=True)):
                    if k0 + 1 <= 54:
                        opp_a = da_m[wi, k0 + 1 : 55] if u_flag else ua_m[wi, k0 + 1 : 55]
                        hits = np.where((opp_a <= tp_opp) & (1.0 - cost[j] - opp_a >= 0.05))[0]
                        if len(hits):
                            oa = float(opp_a[hits[0]])
                            pnl[j] = 1.0 - cost[j] - (oa + float(taker_fee(oa)))
            n = len(pnl)
            std = float(pnl.std(ddof=1)) if n > 1 else 1.0
            sh = float(pnl.mean() / (std + 1e-12) * np.sqrt(n))
            return {
                "n": n,
                "wr": float((pnl > 0).mean()) * 100.0,
                "avg_c": float(pnl.mean()) * 100.0,
                "roi": float(pnl.sum() / max(float(cost.sum()), 1e-9)) * 100.0,
                "tot": float(pnl.sum()),
                "sharpe": sh,
                "t": sh,
            }

        # General path supporting Maker adverse-selection physics, Hybrid, and Soft/Hard SL
        pnls = []
        costs = []
        for i in range(n_oos):
            if skip_funding and hr_o[i] in (0, 8, 16):
                continue
            if sess_mask is not None and not sess_mask[i]:
                continue
            side = 0
            epx = 0.0
            efee = 0.0
            r_side = 0
            r_px = 0.0
            locked = None
            for m in range(start_m, 60):
                k = m - 1
                tau_m = 60 - m
                ub, ua, db, da = (
                    float(ub_m[i, k]),
                    float(ua_m[i, k]),
                    float(db_m[i, k]),
                    float(da_m[i, k]),
                )
                if side == 0 and r_side != 0:
                    if (r_side == 1 and p_lo_up[i, k] <= r_px - 0.005) or (
                        r_side == -1 and (1.0 - p_hi_up[i, k]) <= r_px - 0.005
                    ):
                        side, epx, efee, r_side = r_side, r_px, 0.0, 0
                if side != 0:
                    opp_b = db if side == 1 else ub
                    opp_a = da if side == 1 else ua
                    opp_ea = opp_a + float(taker_fee(opp_a))
                    if sl_on and opp_a >= 0.72 and (opp_ea + epx >= 1.36):
                        locked = 1.0 - epx - efee - opp_ea
                        break
                    if sl_on and opp_b >= max(0.65, 1.28 - epx):
                        locked = 1.0 - epx - efee - opp_b
                        break
                    if (
                        tp_opp > 0.0
                        and tau_m >= 5
                        and opp_a <= tp_opp
                        and (1.0 - epx - opp_a >= 0.05)
                    ):
                        locked = 1.0 - epx - efee - opp_ea
                        break
                    continue
                if m > cutoff_m:
                    r_side = 0
                    continue
                if p_mod is None:
                    cand = 1 if (ub + ua) >= (db + da) else -1
                    cb, ca = (ub, ua) if cand == 1 else (db, da)
                    e_tk = e_mk = 0.0
                else:
                    pm = float(p_mod[i, k])
                    eu = pm - (ua + float(taker_fee(ua)))
                    ed = (1.0 - pm) - (da + float(taker_fee(da)))
                    cand, cb, ca, cpm = (1, ub, ua, pm) if eu >= ed else (-1, db, da, 1.0 - pm)
                    e_tk = cpm - (ca + float(taker_fee(ca)))
                    e_mk = cpm - max(0.01, cb - 0.01)
                if mode == "taker" or (
                    mode == "hybrid"
                    and (m >= 48 or (p_mod is not None and e_tk >= edge_min + 0.012))
                ):
                    if p_min <= ca <= p_max and (p_mod is None or e_tk >= edge_min):
                        side, epx, efee, r_side = cand, ca, float(taker_fee(ca)), 0
                        continue
                if mode in ("maker", "hybrid"):
                    peg = round(max(0.01, cb - 0.01), 2)
                    if (
                        p_min <= cb <= p_max
                        and peg <= p_max
                        and (p_mod is None or e_mk >= edge_min)
                    ):
                        if r_side != cand:
                            r_side, r_px = cand, peg
                    elif r_side != 0 and ((ub if r_side == 1 else db) < 0.48):
                        r_side = 0
            if side != 0:
                pnl = (
                    locked
                    if locked is not None
                    else ((1.0 if ((y_o[i] == 1.0) == (side == 1)) else 0.0) - epx - efee)
                )
                pnls.append(pnl)
                costs.append(epx + efee)
        n = len(pnls)
        if n == 0:
            return {
                "n": 0,
                "wr": 0.0,
                "avg_c": 0.0,
                "roi": 0.0,
                "tot": 0.0,
                "sharpe": 0.0,
                "t": 0.0,
            }
        arr = np.array(pnls)
        std = float(arr.std(ddof=1)) if n > 1 else 1.0
        sh = float(arr.mean() / (std + 1e-12) * np.sqrt(n))
        return {
            "n": n,
            "wr": float((arr > 0).mean()) * 100.0,
            "avg_c": float(arr.mean()) * 100.0,
            "roi": float(arr.sum() / max(float(sum(costs)), 1e-9)) * 100.0,
            "tot": float(arr.sum()),
            "sharpe": sh,
            "t": sh,
        }

    # Core comparison table across RegA, RegB, RegC
    regime_results: dict[str, list[dict[str, Any]]] = {}
    for rname, pclob in [
        ("RegA_gcp_IV", p_reg_a),
        ("RegB_Naive_BS", p_reg_b),
        ("RegC_Adversarial_HAR", p_reg_c),
    ]:
        rows = []
        for label, pmod, kw in [
            (
                "Pure Canary Maker [24-55m, .70-.92, TP+SL]",
                None,
                dict(
                    start_m=24,
                    cutoff_m=55,
                    p_min=0.70,
                    p_max=0.92,
                    mode="maker",
                    tp_opp=0.04,
                    sl_on=True,
                ),
            ),
            (
                "Pure Canary Taker [24-55m, .70-.92, noSL]",
                None,
                dict(
                    start_m=24,
                    cutoff_m=55,
                    p_min=0.70,
                    p_max=0.92,
                    mode="taker",
                    tp_opp=0.0,
                    sl_on=False,
                ),
            ),
            (
                "Pure Late Taker   [45-58m, .80-.94, noSL]",
                None,
                dict(
                    start_m=45,
                    cutoff_m=58,
                    p_min=0.80,
                    p_max=0.94,
                    mode="taker",
                    tp_opp=0.0,
                    sl_on=False,
                ),
            ),
            (
                "Spot M2 Maker     [15-55m, .55-.92, e>=2c]",
                p_m2,
                dict(
                    start_m=15,
                    cutoff_m=55,
                    p_min=0.55,
                    p_max=0.92,
                    mode="maker",
                    edge_min=0.020,
                    tp_opp=0.04,
                    sl_on=False,
                ),
            ),
            (
                "Spot M2 Hybrid    [15-58m, .55-.94, e>=2c]",
                p_m2,
                dict(
                    start_m=15,
                    cutoff_m=58,
                    p_min=0.55,
                    p_max=0.94,
                    mode="hybrid",
                    edge_min=0.020,
                    tp_opp=0.04,
                    sl_on=False,
                ),
            ),
            (
                "Spot M2 Taker     [20-58m, .65-.95, e>=2c]",
                p_m2,
                dict(start_m=20, cutoff_m=58, p_min=0.65, p_max=0.95, mode="taker", edge_min=0.020),
            ),
            (
                "Spot M2 Taker     [35-58m, .65-.95, e>=2c]",
                p_m2,
                dict(start_m=35, cutoff_m=58, p_min=0.65, p_max=0.95, mode="taker", edge_min=0.020),
            ),
            (
                "Spot M2 Dyn-Band  [1-58m, dyn-.95, e>=2c]",
                p_m2,
                dict(
                    start_m=1,
                    cutoff_m=58,
                    p_min=0.45,
                    p_max=0.95,
                    dynamic_pmin=True,
                    mode="taker",
                    edge_min=0.020,
                ),
            ),
            (
                "Spot M2 Dyn+NoFnd [1-58m, dyn-.95, no0/8/16]",
                p_m2,
                dict(
                    start_m=1,
                    cutoff_m=58,
                    p_min=0.45,
                    p_max=0.95,
                    dynamic_pmin=True,
                    mode="taker",
                    edge_min=0.020,
                    skip_funding=True,
                ),
            ),
            (
                "Spot M2 PreOpenMR [1-15m, .40-.65, e>=1.5c]",
                p_m2,
                dict(start_m=1, cutoff_m=15, p_min=0.40, p_max=0.65, mode="taker", edge_min=0.015),
            ),
        ]:
            res = simulate(pclob, pmod, **kw)
            rows.append({"strategy": label, **res})
        regime_results[rname] = rows

    # Parameter sensitivity sweeps on RegA (gcp_IV)
    tp_sweep = [
        {
            "tp_opp": tp,
            **simulate(
                p_reg_a,
                p_m2,
                start_m=20,
                cutoff_m=58,
                p_min=0.65,
                p_max=0.95,
                mode="taker",
                edge_min=0.020,
                tp_opp=tp,
            ),
        }
        for tp in (0.0, 0.01, 0.02, 0.03, 0.04, 0.06)
    ]
    slip_sweep = [
        {
            "slip_c": sl * 100.0,
            **simulate(
                p_reg_a,
                p_m2,
                start_m=35,
                cutoff_m=58,
                p_min=0.65,
                p_max=0.95,
                mode="taker",
                edge_min=0.020,
                slip_c=sl,
                skip_funding=True,
            ),
        }
        for sl in (0.0, 0.005, 0.010, 0.015, 0.020)
    ]
    sess_sweep = []
    for sname, smask in [
        ("Asia (00-07)", (hr_o >= 0) & (hr_o <= 7)),
        ("Europe (08-13)", (hr_o >= 8) & (hr_o <= 13)),
        ("US (14-20)", (hr_o >= 14) & (hr_o <= 20)),
        ("LateUS (21-23)", (hr_o >= 21) & (hr_o <= 23)),
        ("Funding (0/8/16)", np.isin(hr_o, [0, 8, 16])),
    ]:
        sess_sweep.append(
            {
                "session": sname,
                **simulate(
                    p_reg_a,
                    p_m2,
                    start_m=30,
                    cutoff_m=58,
                    p_min=0.65,
                    p_max=0.95,
                    mode="taker",
                    edge_min=0.020,
                    sess_mask=smask,
                ),
            }
        )

    timing_grid = []
    if full_mode:
        for sm in (1, 10, 15, 20, 24, 30, 35, 40, 45, 50):
            for cm in (55, 58):
                if sm >= cm:
                    continue
                res = simulate(
                    p_reg_a,
                    p_m2,
                    start_m=sm,
                    cutoff_m=cm,
                    p_min=0.45 if sm < 15 else 0.65,
                    p_max=0.95,
                    mode="taker",
                    edge_min=0.020,
                    skip_funding=True,
                )
                timing_grid.append({"start_sec": sm * 60, "cutoff_sec": (60 - cm) * 60, **res})

    return {
        "regime_results": regime_results,
        "tp_sweep": tp_sweep,
        "slip_sweep": slip_sweep,
        "session_sweep": sess_sweep,
        "timing_grid": timing_grid,
    }


# =============================================================================
# SECTION 4: DIRECT LIVE TAPE REPLAY ON gcp_live.db (0s..5s LATENCY)
# =============================================================================


def replay_gcp_live_tape(live_info: dict[str, Any], model: Fitted1hModel) -> list[dict[str, Any]]:
    """Direct tick-by-tick replay on the 8 settled live BTC 1h windows under 0s..5s latency."""
    valid_t: pd.DataFrame = live_info["tape_df"]
    wr: pd.DataFrame = live_info["wr_df"]
    spot_1s: pd.Series = live_info["spot_1s"]
    wr_map = dict(zip(wr["condition_id"], wr["winner"], strict=False))
    settled_cids = [cid for cid in valid_t["condition_id"].unique() if cid in wr_map]

    spot_60s = spot_1s.iloc[::60]
    lr_60s = np.log(spot_60s / spot_60s.shift(1))
    full_idx = spot_1s.index
    rv15_s = np.sqrt((lr_60s**2).rolling(15, min_periods=5).mean()).reindex(full_idx).ffill()
    rv60_s = np.sqrt((lr_60s**2).rolling(60, min_periods=15).mean()).reindex(full_idx).ffill()
    rv180_s = np.sqrt((lr_60s**2).rolling(180, min_periods=30).mean()).reindex(full_idx).ffill()

    def run_cfg(
        *,
        start_sec: float,
        cutoff_sec: float,
        p_min: float,
        p_max: float,
        mode: str,
        tp_opp: float,
        sl_on: bool,
        use_spot: bool,
        edge_min: float,
        latency_sec: float,
    ) -> dict[str, Any]:
        pnls = []
        costs = []
        wins = 0
        for cid in settled_cids:
            g = valid_t[valid_t["condition_id"] == cid].sort_values("ts_ms").reset_index(drop=True)
            win = wr_map[cid]
            if use_spot and not (g["btc_mid"].notna().any() and g["spot_open"].notna().any()):
                continue
            ts = g["ts_ms"].to_numpy() / 1000.0
            t_rel = g["t_rel"].to_numpy()
            tau = g["tau_sec"].to_numpy()
            ub, ua = g["up_bid"].to_numpy(), g["up_ask"].to_numpy()
            db, da = g["dn_bid"].to_numpy(), g["dn_ask"].to_numpy()
            bm, so_a = g["btc_mid"].to_numpy(), g["spot_open"].to_numpy()
            w0 = int(g["window_start_sec"].iloc[0])

            side: str | None = None
            epx = efee = 0.0
            locked: float | None = None
            r_side: str | None = None
            r_px = r_act = c_until = 0.0
            h_side: str | None = None
            h_since = 0.0

            for idx in range(len(g)):
                now, tr, tu = float(ts[idx]), float(t_rel[idx]), float(tau[idx])
                if tu <= 0.0:
                    break
                fav_now = "Up" if ub[idx] >= db[idx] else "Down"
                fav_bid = float(ub[idx] if fav_now == "Up" else db[idx])
                if fav_bid >= p_min - 1e-9:
                    if h_side != fav_now:
                        h_side, h_since = fav_now, now
                else:
                    h_side, h_since = None, 0.0

                if side is None and r_side is not None and now >= r_act:
                    if c_until > 0.0 and now >= c_until:
                        r_side, c_until = None, 0.0
                    else:
                        rb = float(ub[idx] if r_side == "Up" else db[idx])
                        ra = float(ua[idx] if r_side == "Up" else da[idx])
                        if ra <= r_px + 1e-9 or rb < r_px - 1e-9:
                            side, epx, efee, r_side, c_until = r_side, r_px, 0.0, None, 0.0

                if side is not None:
                    opp_b = float(db[idx] if side == "Up" else ub[idx])
                    opp_a = float(da[idx] if side == "Up" else ua[idx])
                    opp_ea = opp_a + float(taker_fee(opp_a))
                    if sl_on and opp_a >= 0.72 - 1e-9 and (opp_ea + epx >= 1.36 - 1e-9):
                        j = int(np.searchsorted(ts, now + latency_sec))
                        if j < len(g):
                            exa = float(da[j] if side == "Up" else ua[j])
                            if exa <= min(0.96, opp_a + 0.04):
                                locked = 1.0 - epx - efee - (exa + float(taker_fee(exa)))
                                break
                    if (
                        tp_opp > 0.0
                        and tu >= 300.0
                        and opp_a <= tp_opp + 1e-9
                        and (1.0 - epx - opp_a >= 0.05)
                    ):
                        j = int(np.searchsorted(ts, now + latency_sec))
                        if j < len(g):
                            exa = float(da[j] if side == "Up" else ua[j])
                            if exa <= tp_opp + 0.01:
                                locked = 1.0 - epx - efee - (exa + float(taker_fee(exa)))
                                break
                    if sl_on and opp_b >= max(0.65, 1.28 - epx) - 1e-9:
                        j = int(np.searchsorted(ts, now + latency_sec))
                        if j < len(g):
                            exa = float(da[j] if side == "Up" else ua[j])
                            if exa <= opp_b + 0.01:
                                locked = 1.0 - epx - efee - opp_b
                                break
                    continue

                if tr < start_sec or tu <= cutoff_sec:
                    if r_side is not None and c_until == 0.0:
                        c_until = now + latency_sec
                    continue

                if not use_spot:
                    cand = "Up" if (ub[idx] + ua[idx]) >= (db[idx] + da[idx]) else "Down"
                    cb, ca = (
                        (float(ub[idx]), float(ua[idx]))
                        if cand == "Up"
                        else (float(db[idx]), float(da[idx]))
                    )
                    if (ca - cb) > 0.04 + 1e-9 or h_side != cand or (now - h_since) < 30.0:
                        continue
                    ok_tk = ok_mk = True
                else:
                    if not (
                        np.isfinite(bm[idx])
                        and bm[idx] > 0
                        and np.isfinite(so_a[idx])
                        and so_a[idx] > 0
                    ):
                        continue
                    sec_i = int(now)
                    r60 = float(rv60_s.get(sec_i, np.nan))
                    r15 = float(rv15_s.get(sec_i, r60))
                    r180 = float(rv180_s.get(sec_i, r60))
                    if not np.isfinite(r60) or r60 <= 0.0:
                        continue
                    sig_live = 0.25 * r15 + 0.50 * r60 + 0.25 * r180
                    m_i = min(59, max(1, int(tr // 60)))
                    eff_t = model.eff_tau_by_m[m_i] * max(0.05, tu / max(60.0 * (60 - m_i), 1.0))
                    z_v = float(np.log(bm[idx] / so_a[idx])) / (
                        sig_live * np.sqrt(max(0.05, eff_t))
                    )
                    mr_d = 0.0
                    if (w0 - 60) in spot_1s.index and (w0 - 3660) in spot_1s.index:
                        r1h_p = float(np.log(spot_1s.loc[w0 - 60] / spot_1s.loc[w0 - 3660])) / (
                            sig_live * np.sqrt(60.0)
                        )
                        mr_d = (
                            model.beta_mr
                            * float(np.clip(r1h_p, -3.0, 3.0))
                            * np.sqrt(max(0.05, eff_t) / 60.0)
                        )
                    pm_up = float(merton_cdf(z_v + mr_d, model.q_jump, model.s_jump))
                    eu = pm_up - (float(ua[idx]) + float(taker_fee(float(ua[idx]))))
                    ed = (1.0 - pm_up) - (float(da[idx]) + float(taker_fee(float(da[idx]))))
                    if eu >= ed:
                        cand, cb, ca, cpm = "Up", float(ub[idx]), float(ua[idx]), pm_up
                    else:
                        cand, cb, ca, cpm = "Down", float(db[idx]), float(da[idx]), 1.0 - pm_up
                    ok_tk = (cpm - (ca + float(taker_fee(ca)))) >= edge_min
                    ok_mk = (cpm - max(0.01, cb - 0.01)) >= edge_min

                if mode == "taker" and p_min <= ca <= p_max and ok_tk:
                    j = int(np.searchsorted(ts, now + latency_sec))
                    if j < len(g):
                        exa = float(ua[j] if cand == "Up" else da[j])
                        if exa <= min(0.99, ca + 0.04) and exa <= p_max + 0.02:
                            side, epx, efee = cand, exa, float(taker_fee(exa))
                elif mode == "maker":
                    peg = round(max(0.01, cb - 0.01), 2)
                    if p_min <= cb <= p_max and peg <= p_max and ok_mk:
                        if r_side is None:
                            r_side, r_px, r_act, c_until = cand, peg, now + latency_sec, 0.0
                    elif r_side is not None and (
                        float(ub[idx] if r_side == "Up" else db[idx]) < 0.48
                    ):
                        if c_until == 0.0:
                            c_until = now + latency_sec

            if side is not None:
                pnl = locked if locked is not None else ((1.0 if side == win else 0.0) - epx - efee)
                pnls.append(pnl)
                costs.append(epx + efee)
                if pnl > 0.0:
                    wins += 1

        n = len(pnls)
        tot = float(sum(pnls)) * 100.0
        roi = (sum(pnls) / max(sum(costs), 1e-9)) * 100.0 if n else 0.0
        return {"n": n, "wr": (wins / n * 100.0) if n else 0.0, "tot_c": tot, "roi": roi}

    configs = [
        (
            "Pure Canary Maker (1440-300, .70-.92, TP+SL)",
            dict(
                start_sec=1440,
                cutoff_sec=300,
                p_min=0.70,
                p_max=0.92,
                mode="maker",
                tp_opp=0.04,
                sl_on=True,
                use_spot=False,
                edge_min=0.0,
            ),
        ),
        (
            "Pure Canary Maker (1440-300, .70-.92, NO SL)",
            dict(
                start_sec=1440,
                cutoff_sec=300,
                p_min=0.70,
                p_max=0.92,
                mode="maker",
                tp_opp=0.04,
                sl_on=False,
                use_spot=False,
                edge_min=0.0,
            ),
        ),
        (
            "Pure Taker FAK    (1440-300, .70-.92, TP+SL)",
            dict(
                start_sec=1440,
                cutoff_sec=300,
                p_min=0.70,
                p_max=0.92,
                mode="taker",
                tp_opp=0.04,
                sl_on=True,
                use_spot=False,
                edge_min=0.0,
            ),
        ),
        (
            "Pure Taker FAK    (1440-300, .70-.92, NO SL)",
            dict(
                start_sec=1440,
                cutoff_sec=300,
                p_min=0.70,
                p_max=0.92,
                mode="taker",
                tp_opp=0.04,
                sl_on=False,
                use_spot=False,
                edge_min=0.0,
            ),
        ),
        (
            "Pure Taker FAK    (1440-300, .70-.92, noTP/SL)",
            dict(
                start_sec=1440,
                cutoff_sec=300,
                p_min=0.70,
                p_max=0.92,
                mode="taker",
                tp_opp=0.0,
                sl_on=False,
                use_spot=False,
                edge_min=0.0,
            ),
        ),
        (
            "Spot M2 Taker     (600-120, .45-.95, e>=2.0c)",
            dict(
                start_sec=600,
                cutoff_sec=120,
                p_min=0.45,
                p_max=0.95,
                mode="taker",
                tp_opp=0.0,
                sl_on=False,
                use_spot=True,
                edge_min=0.020,
            ),
        ),
        (
            "Spot M2 Taker     (600-120, .45-.95, e>=1.5c)",
            dict(
                start_sec=600,
                cutoff_sec=120,
                p_min=0.45,
                p_max=0.95,
                mode="taker",
                tp_opp=0.0,
                sl_on=False,
                use_spot=True,
                edge_min=0.015,
            ),
        ),
    ]
    out = []
    for label, kw in configs:
        lat_map = {
            f"L{int(lat)}": run_cfg(**kw, latency_sec=lat) for lat in (0.0, 1.0, 2.0, 3.0, 5.0)
        }
        out.append({"strategy": label, **lat_map})
    return out


# =============================================================================
# CLI REPORTING
# =============================================================================


def print_report(
    live: dict[str, Any],
    alpha: dict[str, Any],
    oos: dict[str, Any],
    live_replay: list[dict[str, Any]],
) -> None:
    print("=" * 96)
    print("1. LIVE POLYMARKET BTC 1h CLOB MICROSTRUCTURE (gcp_live.db)")
    print("=" * 96)
    print(
        f"Windows: {live['n_windows']} ({live['n_settled']} settled) | "
        f"Valid CLOB ticks: {live['total_rows']:,} | Spot+CLOB ticks: {live['spot_rows']:,} "
        f"({live['spot_windows']} windows)"
    )
    print(
        f"Spread: mean={live['mean_spread_c']:.2f}c med={live['med_spread_c']:.2f}c "
        f"p90={live['p90_spread_c']:.2f}c | Complement up_bid+dn_ask={live['comp_ba_mean']:.4f} "
        f"(desync>=1.5c: {live['desync_rate_pct']:.2f}%)"
    )
    print(
        f"Vol Calibration: IV_med={live['iv_med_bps']:.2f}bps vs "
        f"RV60_med={live['rv60_med_bps']:.2f}bps (IV/RV60={live['iv_rv60_ratio']:.3f}) | "
        f"RV180_med={live['rv180_med_bps']:.2f}bps (IV/RV180={live['iv_rv180_ratio']:.3f}) | "
        f"Sniper recorded={live['recorded_sigma_med_bps']:.2f}bps "
        f"(IV/rec={live['iv_recorded_ratio']:.3f} -> 18bps floor BROKEN!)"
    )
    print("1s Distributed-Lag Beta [t-1..t-8s]:", live["distributed_lag_1s_beta"])
    print("Shock Impulse (|d_BS_5s|>=2c, n={}): {}".format(live["shock_n"], live["shock_summary"]))
    print("\nSpread & theta=0.01 Taker Crossing Cost:")
    for r in live["spread_by_price"]:
        print(
            f"  {r['band']:12s} n={r['n']:4d} | spr={r['mean_spr_c']:.2f}c "
            f"half={r['half_spr_c']:.2f}c fee={r['taker_fee_c']:.3f}c "
            f"all_in={r['all_in_cross_c']:.2f}c"
        )

    print("\n" + "=" * 96)
    print(
        f"2. 2-YEAR PROBABILITY SURFACE & MODEL ABLATION "
        f"(Train={alpha['n_train_windows']:,}, OOS={alpha['n_oos_windows']:,})"
    )
    print("=" * 96)
    print(f"Close vs 60s-TWAP settlement agreement: {alpha['twap_agreement'] * 100:.2f}%")
    print(
        "Intra-hour vol ratios (sqrt var_ratio):",
        {k: round(v, 3) for k, v in alpha["intra_hr_vol_ratios"].items()},
    )
    print("HAR-Merton+MR Params:", alpha["har_merton_params"])
    print(
        f"\n{'Model':30s} {'Tr_Br':>8s} {'Tr_LL':>8s} {'OOS_Br':>8s} "
        f"{'OOS_LL':>8s} {'OOS_ECE':>8s} {'DM_t':>7s}"
    )
    for r in alpha["ablation"]:
        print(
            f"{r['model']:30s} {r['tr_brier']:8.5f} {r['tr_ll']:8.5f} "
            f"{r['oos_brier']:8.5f} {r['oos_ll']:8.5f} {r['oos_ece']:8.5f} {r['dm_t_oos']:+7.2f}"
        )

    print("\nPre-Open Zero-Overlap Predictability (t_rel=0, c[i-1] only):")
    print(f"{'Feature':18s} {'Tr_Q5-Q1':>10s} {'Tr_t':>7s} | {'OOS_Q5-Q1':>10s} {'OOS_t':>7s}")
    for r in alpha["pre_open_table"]:
        print(
            f"{r['feature']:18s} {r['tr_q5_q1_c']:+9.2f}c {r['tr_t']:+7.2f} | "
            f"{r['oos_q5_q1_c']:+9.2f}c {r['oos_t']:+7.2f}"
        )
    sp_oo = alpha["skew_proof"]["oos"]
    print(
        f"OOS Skewness Proof (MR_Composite): D1 P(Up)={sp_oo['d1_p_up']:.2f}% "
        f"(mean={sp_oo['d1_mean_bps']:+.2f}bps, med={sp_oo['d1_med_bps']:+.2f}bps) vs "
        f"D10 P(Up)={sp_oo['d10_p_up']:.2f}% (mean={sp_oo['d10_mean_bps']:+.2f}bps, "
        f"med={sp_oo['d10_med_bps']:+.2f}bps) -> D10-D1={sp_oo['d10_minus_d1_c']:+.2f}c"
    )

    print("\nOOS Favorite Calibration (Naive BS vs HAR-Merton+MR):")
    print(
        f"{'Bin':12s} {'Naive_Act':>9s} {'Naive_d':>8s} {'Naive_t':>8s} | "
        f"{'M2_Act':>8s} {'M2_d':>8s} {'M2_t':>7s}"
    )
    for r in alpha["calibration_bins"]:
        print(
            f"{r['bin']:12s} {r['naive_act']:9.4f} {r['naive_diff_c']:+7.2f}c "
            f"{r['naive_t']:+8.2f} | "
            f"{r['m2_act']:8.4f} {r['m2_diff_c']:+7.2f}c {r['m2_t']:+7.2f}"
        )

    print("\n" + "=" * 96)
    print("3. 8,727-WINDOW STRICT OOS STRATEGY SIMULATOR (3 CLOB REGIMES)")
    print("=" * 96)
    for rname, rows in oos["regime_results"].items():
        print(f"\n[{rname}]")
        for r in rows:
            print(
                f"  {r['strategy']:44s} n={r['n']:4d} WR={r['wr']:5.1f}% "
                f"avg={r['avg_c']:+5.2f}c ROI={r['roi']:+5.2f}% "
                f"tot={r['tot']:+7.1f} Sh={r['sharpe']:+5.2f}"
            )

    print("\n[RegA TP_LOCK Sweep | Spot M2 Taker 20-58m .65-.95 e>=2c]")
    for r in oos["tp_sweep"]:
        print(
            f"  tp_opp={r['tp_opp']:.2f}: n={r['n']:4d} WR={r['wr']:5.1f}% "
            f"avg={r['avg_c']:+5.2f}c ROI={r['roi']:+5.2f}% Sh={r['sharpe']:+5.2f}"
        )

    print("\n[RegA Extra Slippage Stress | Spot M2 Taker 35-58m .65-.95 e>=2c NoFunding]")
    for r in oos["slip_sweep"]:
        print(
            f"  slip=+{r['slip_c']:.1f}c: n={r['n']:4d} WR={r['wr']:5.1f}% "
            f"avg={r['avg_c']:+5.2f}c ROI={r['roi']:+5.2f}% Sh={r['sharpe']:+5.2f}"
        )

    print("\n[RegA UTC Session Breakdown | Spot M2 Taker 30-58m .65-.95 e>=2c]")
    for r in oos["session_sweep"]:
        print(
            f"  {r['session']:18s}: n={r['n']:4d} WR={r['wr']:5.1f}% "
            f"avg={r['avg_c']:+5.2f}c ROI={r['roi']:+5.2f}% Sh={r['sharpe']:+5.2f}"
        )

    print("\n" + "=" * 96)
    print("4. DIRECT LIVE TAPE REPLAY (gcp_live.db, 8 SETTLED BTC 1h WINDOWS, 0s..5s LATENCY)")
    print("=" * 96)
    for r in live_replay:
        print(
            f"  {r['strategy']:46s} | L0: n={r['L0']['n']} WR={r['L0']['wr']:4.0f}% "
            f"{r['L0']['tot_c']:+6.1f}c | "
            f"L1: {r['L1']['tot_c']:+6.1f}c | L2: {r['L2']['tot_c']:+6.1f}c | "
            f"L3: {r['L3']['tot_c']:+6.1f}c | L5: {r['L5']['tot_c']:+6.1f}c"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="BTC 1h Deep Alpha Mining & Calibration Lab")
    parser.add_argument("--mode", choices=("summary", "full"), default="summary")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--live-db",
        type=str,
        default=None,
        help="Ledger DSN (default: POLY_MM_PG_DSN or local dev PostgreSQL)",
    )
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.time()
    live_info = analyze_live_clob(args.live_db or DEFAULT_LIVE_DSN)
    panel = load_2yr_panel(args.data_dir)
    model, alpha_info = fit_and_evaluate_alpha(panel, full_mode=(args.mode == "full"))
    oos_info = run_oos_strategy_suite(
        panel, model, alpha_info["mr_comp_oos"], full_mode=(args.mode == "full")
    )
    live_replay = replay_gcp_live_tape(live_info, model)

    print_report(live_info, alpha_info, oos_info, live_replay)
    if args.mode == "full":
        print("\n[FULL MODE: Quarterly Pre-Open MR_Composite Stability]")
        for r in alpha_info["quarterly_mr"]:
            print(f"  {r['quarter']}: n={r['n']:4d} Q5-Q1={r['mr_q5_q1_c']:+6.2f}c")
        print("\n[FULL MODE: Timing Grid (RegA, Spot M2 Taker, NoFunding)]")
        for r in oos_info["timing_grid"]:
            print(
                f"  start={r['start_sec']:4d}s cut={r['cutoff_sec']:4d}s: "
                f"n={r['n']:4d} WR={r['wr']:5.1f}% avg={r['avg_c']:+5.2f}c "
                f"ROI={r['roi']:+5.2f}% Sh={r['sharpe']:+5.2f}"
            )
    print(f"\nCompleted --mode {args.mode} in {time.time() - t0:.1f}s")

    if args.out_json is not None:
        payload = {
            "live_clob": {
                k: v for k, v in live_info.items() if k not in ("tape_df", "wr_df", "spot_1s")
            },
            "alpha": {k: v for k, v in alpha_info.items() if k != "mr_comp_oos"},
            "oos_strategies": oos_info,
            "live_replay": live_replay,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
