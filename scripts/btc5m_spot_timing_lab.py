#!/usr/bin/env python3
"""BTC 5m Spot-Augmented Fair-Value & Low-Cost (0.50-0.85) Timing Engine Lab.

Strictly causal quantitative research harness testing whether a Spot-Augmented
HAR-Parkinson + 60s-TWAP + Merton Jump-Diffusion + Pre-Open Mean-Reversion
engine (with ZERO rapid micro-cancels) unlocks positive-EV low-cost (0.50-0.85)
BTC 5m entries that beat or complement Pure-5m-FAK ([0.88, 0.96]) across 0s..5s
execution latency.

Experiments:
  1. Live 5m CLOB Microstructure vs Spot (spread, theta=0.05 taker cost,
     IV/RV across tau buckets raw & TWAP-adjusted, 1s distributed lag t-0..t-8s,
     and shock impulse response fair_minus_ask at 0s, 1s, 2s, 3s, 5s).
  2. 2-Year 5m Calibrated Fair-Value Model (Train Year 1 <= 2025-11-30 frozen
     before touching Strict OOS Year 2 2025-12-01..2026-11-29 or live Nov/Dec
     Polymarket tape): M0 (Naive BS) -> M0_twap -> M1 (HAR-Parkinson + Intra-5m
     TWAP + Merton Jump) -> M2 (+ Pre-Open MR). Compares Brier / Log-Loss / ECE
     against live Polymarket 5m CLOB mid across all ticks and [0.50, 0.85].
  3. Zero-Micro-Cancel Low-Cost ([0.50, 0.85]) Execution Sweep on real 1s-spot
     Polymarket 5m tape across Capped-FAK Taker & Sticky Maker, entry bands,
     timing windows, SL=OFF vs TP_LOCK, and (0,0)s -> (5,5)s latencies.
  4. Head-to-Head Paired Bootstrap Verdict vs live Pure-5m-FAK ([0.88, 0.96])
     on the exact same real Polymarket 5m windows.

Usage:
    python scripts/btc5m_spot_timing_lab.py --out-json /tmp/btc5m_spot_lab.json
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import statistics
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from poly_mm.db import connect as pg_connect
from poly_mm.db import resolve_dsn

Outcome = Literal["Up", "Down"]
FillMode = Literal["strict", "bid_clear"]
ExecMode = Literal["taker_fak", "sticky_maker", "saf_maker", "pure_fak"]
ModelKind = Literal["M0", "M0_twap", "M1", "M2", "CLOB_MR"]

DATA_DIR = Path("/Users/elysioneins/orca/workspaces/predict/predict/data")
BTC_1M_PARQUET = DATA_DIR / "btc_1m.parquet"
BTC_PERP_1M_PARQUET = DATA_DIR / "btc_perp_1m.parquet"

# Recorded live-series datasets are PG schemas now. Provide them via
# POLY_MM_LIVE_SERIES_DSNS as comma-separated ``label=dsn`` pairs; Dec-7 snapshot
# via POLY_MM_DEC7_DSN. Missing env vars -> the corresponding datasets are skipped.
def _live_series_dsns() -> tuple[tuple[str, str], ...]:
    out: list[tuple[str, str]] = []
    for item in os.environ.get("POLY_MM_LIVE_SERIES_DSNS", "").split(","):
        item = item.strip()
        if not item:
            continue
        label, _, dsn = item.partition("=")
        out.append((label.strip() or f"series{len(out)}", dsn.strip()))
    return tuple(out)


DEC7_DSN: str | None = os.environ.get("POLY_MM_DEC7_DSN") or None
NOV_DSNS: tuple[tuple[str, str], ...] = _live_series_dsns()

OOS_SPLIT_UTC = pd.Timestamp("2025-12-01 00:00:00+00:00")
CHECKPOINTS_MIN: tuple[int, ...] = (1, 2, 3, 4)  # t_rel = 60, 120, 180, 240s
TAKER_FEE_THETA_5M = 0.05
SESSIONS: tuple[str, ...] = ("S1_Nov29_AM", "S2_Nov29_PM", "S3_Nov30", "S4_Dec7")
LATENCIES: tuple[tuple[float, float], ...] = ((0.0, 0.0), (1.0, 1.0), (2.0, 3.0), (5.0, 5.0))


# =============================================================================
# MATH, SCORING & CAUSAL HELPERS
# =============================================================================


def taker_fee_unit(price: float | np.ndarray, theta: float = TAKER_FEE_THETA_5M) -> Any:
    """Exact 2026 Polymarket dynamic taker fee per share: theta * p * (1 - p)."""
    return theta * price * (1.0 - price)


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((y - p) ** 2)) if len(y) else float("nan")


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    if len(y) == 0:
        return float("nan")
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def log_loss_vec(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))


def brier_vec(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    return (y - p) ** 2


def ece_score(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    total = len(y)
    if total == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        mask = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / total) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def dm_tstat_clustered(
    ref_loss: np.ndarray, cand_loss: np.ndarray, cluster_ids: np.ndarray
) -> float:
    """Clustered Diebold-Mariano t-stat (positive => candidate beats reference)."""
    diff = ref_loss - cand_loss
    if len(diff) < 2 or float(np.std(diff)) < 1e-12:
        return 0.0
    g = pd.Series(diff).groupby(cluster_ids).mean()
    if len(g) < 2:
        return 0.0
    se = float(g.std(ddof=1)) / math.sqrt(len(g))
    return float(g.mean() / (se + 1e-12))


def rolling_mean_1d(arr: np.ndarray, window: int) -> np.ndarray:
    cs = np.concatenate([[0.0], np.cumsum(arr, dtype=np.float64)])
    out = np.full(len(arr), np.nan, dtype=np.float64)
    if len(arr) >= window:
        out[window - 1 :] = (cs[window:] - cs[:-window]) / float(window)
    return out


def merton_cdf(z: float | np.ndarray, q_jump: float, s_jump: float) -> Any:
    """2-component scale-mixture-of-normals (Merton jump-diffusion binary CDF)."""
    return (1.0 - q_jump) * norm.cdf(z) + q_jump * norm.cdf(z / s_jump)


def _round_down_tick(px: float, tick: float = 0.01) -> float:
    return round(math.floor(px / tick + 1e-9) * tick, 4)


def _round_up_tick(px: float, tick: float = 0.01) -> float:
    return round(math.ceil(px / tick - 1e-9) * tick, 4)


def _post_only_bid(
    bid: float, ask: float, cap_px: float | None = None, tick: float = 0.01
) -> float | None:
    if bid <= 0.0 or ask <= tick:
        return None
    raw = _round_down_tick(bid, tick)
    if cap_px is not None:
        raw = min(raw, _round_down_tick(cap_px, tick))
    po_cap = _round_down_tick(ask - tick, tick)
    px = round(min(raw, po_cap), 4)
    return px if px >= tick else None


def twap_eff_tau_min(tau_sec: float, min_var_ratio: np.ndarray) -> float:
    """Exact Brownian remaining variance time (minutes) for 60s-TWAP settlement.

    For a 300s window settling on the final 60s TWAP [240s, 300s], weighted by
    Train-fitted intra-5m minute variance profile ``min_var_ratio[0..4]``:
      - If tau >= 60s: remaining variance = int_{t}^{240} v(s) ds + (1/3) * v_4.
      - If tau <  60s: remaining variance = v_4 * (tau / 60)^3 / 3.
    """
    tau = max(0.5, float(tau_sec))
    v = min_var_ratio
    if tau <= 60.0:
        frac = tau / 60.0
        return max(1e-4, float(v[4]) * (frac**3) / 3.0)
    t_rel = max(0.0, 300.0 - tau)
    m_cur = min(3, int(t_rel // 60.0))
    frac_rem_cur = max(0.0, ((m_cur + 1) * 60.0 - t_rel) / 60.0)
    var_rem = frac_rem_cur * float(v[m_cur])
    for k in range(m_cur + 1, 4):
        var_rem += float(v[k])
    var_rem += float(v[4]) / 3.0
    return max(1e-4, var_rem)


# =============================================================================
# DATA STRUCTURES
# =============================================================================


@dataclass
class Fitted5mModel:
    """Strictly Year-1-fitted (<= 2025-11-30) parameters for BTC 5m fair value."""

    # HAR-Parkinson + Merton Jump (M1)
    w_har_merton: np.ndarray  # [intercept, rv15, rv60, rv240, rv1440, pk60, pk240, utc_mult]
    q_jump: float
    s_jump: float
    # Intra-5m variance profile & UTC hour multiplier
    hr_mult: np.ndarray  # shape (24,)
    min_var_ratio: np.ndarray  # shape (5,)
    eff_tau_by_m: np.ndarray  # shape (5,) for m=0..4
    # Pre-Open MR price-only standardization & 1-param drift (M2)
    mr_stats: dict[str, tuple[float, float]]
    beta_mr_price: float  # fitted on price-only composite (deployable on live tape)
    beta_mr_ofi: float  # fitted on price+OFI composite (2y benchmark only)
    # Train median fallback volatility (per sqrt-min, log return units)
    train_med_rv60: float


@dataclass(frozen=True, slots=True)
class LiveTick:
    """Single 1s Polymarket 5m L1 snapshot + strictly causal spot & model probs."""

    abs_t: float
    t_rel: float
    tau: float
    up_bid: float
    up_ask: float
    dn_bid: float
    dn_ask: float
    up_mid: float
    spot_now: float
    spot_eff: float  # TWAP-blended spot in final 60s, else spot_now
    rv_60m: float  # per-min log-return std (strictly causal)
    sig_har: float  # HAR-Parkinson per-min std (strictly causal)
    p_m0: float  # Naive BS (RV_60m, raw tau)
    p_m0_twap: float  # BS (RV_60m, TWAP tau)
    p_m1: float  # HAR-Parkinson + Intra-5m TWAP + Merton Jump
    p_m2: float  # M1 + Pre-Open MR
    p_clob_mr: float  # Live CLOB mid + Pre-Open MR tilt (immune to vol-lag)
    lead_flips: int


@dataclass(frozen=True, slots=True)
class LiveWindow:
    """One settled Polymarket BTC 5m window with 1s synchronized spot & book."""

    window_id: str
    start_epoch: int
    session: str
    source_db: str
    winner: Outcome
    spot_open: float
    has_1s_spot: bool
    mr_comp: float
    ticks: tuple[LiveTick, ...]


@dataclass(frozen=True, slots=True)
class StrategySpec:
    """Zero-micro-cancel BTC 5m strategy configuration."""

    name: str
    exec_mode: ExecMode
    model_kind: ModelKind = "M2"
    entry_start_sec: float = 60.0
    entry_cutoff_sec: float = 60.0
    entry_min_price: float = 0.50
    entry_max_price: float = 0.85
    min_ev: float = 0.02
    max_spread: float = 0.03
    max_lead_flips: int = -1
    taker_slip_cap: float = 0.04
    fair_cap_fak: bool = True
    min_order_rest_sec: float = 15.0
    lazy_requote_ticks: int = 4
    tp_max_opp_price: float = 0.0  # 0.0 = OFF, 0.04 = TP_LOCK
    tp_min_margin: float = 0.03
    tp_min_tau_sec: float = 25.0
    clip_shares: float = 10.0
    taker_fee_theta: float = TAKER_FEE_THETA_5M
    tick_size: float = 0.01


@dataclass(slots=True)
class _ActiveOrder:
    side: Outcome
    limit_px: float
    size: float
    intent: str
    submit_t: float
    live_t: float
    accepted: bool = False
    cancel_req_t: float | None = None
    cancel_eff_t: float | None = None


@dataclass(slots=True)
class _PendingTaker:
    side: Outcome
    shares: float
    max_px: float
    intent: str
    submit_t: float
    exec_t: float


@dataclass(frozen=True, slots=True)
class WindowResult:
    window_id: str
    session: str
    traded: bool
    winner: Outcome
    side: Outcome | None
    entry_px: float
    total_cost: float
    total_fees: float
    payout: float
    net_pnl: float
    win: bool
    tp_locked: bool
    adverse_inflight: bool
    cancels: int


# =============================================================================
# SECTION 1: 2-YEAR 5m CALIBRATION & ALPHA MODEL (STRICT TRAIN -> OOS)
# =============================================================================


def load_2yr_5m_panel() -> dict[str, Any]:
    """Load 2-year 1m BTC spot & perp bars and slice into complete 5m windows."""
    btc = pd.read_parquet(BTC_1M_PARQUET)
    perp = pd.read_parquet(BTC_PERP_1M_PARQUET)
    btc["open_time"] = pd.to_datetime(btc["open_time"], utc=True)
    perp["open_time"] = pd.to_datetime(perp["open_time"], utc=True)
    btc = btc.sort_values("open_time").drop_duplicates("open_time").reset_index(drop=True)
    perp = (
        perp.sort_values("open_time")
        .drop_duplicates("open_time")[["open_time", "close", "volume", "taker_buy_base"]]
        .rename(
            columns={"close": "perp_close", "volume": "perp_vol", "taker_buy_base": "perp_tbuy"}
        )
    )
    df = btc.merge(perp, on="open_time", how="left")

    o = df["open"].to_numpy(np.float64)
    h = df["high"].to_numpy(np.float64)
    lo = df["low"].to_numpy(np.float64)
    c = df["close"].to_numpy(np.float64)
    ohlc4 = 0.25 * (o + h + lo + c)
    vol = df["volume"].to_numpy(np.float64)
    tbuy = df["taker_buy_base"].to_numpy(np.float64)
    pc = df["perp_close"].to_numpy(np.float64)
    pvol = df["perp_vol"].to_numpy(np.float64)
    ptbuy = df["perp_tbuy"].to_numpy(np.float64)

    lr = np.zeros_like(c)
    lr[1:] = np.log(c[1:] / c[:-1])
    lr2 = lr * lr
    ln_hl = np.log(np.maximum(h, 1e-12) / np.maximum(lo, 1e-12))
    pk_var = (ln_hl**2) / (4.0 * np.log(2.0))

    vols = {
        "rv_5m": np.sqrt(np.maximum(rolling_mean_1d(lr2, 5), 1e-12)),
        "rv_15m": np.sqrt(np.maximum(rolling_mean_1d(lr2, 15), 1e-12)),
        "rv_60m": np.sqrt(np.maximum(rolling_mean_1d(lr2, 60), 1e-12)),
        "rv_240m": np.sqrt(np.maximum(rolling_mean_1d(lr2, 240), 1e-12)),
        "rv_1440m": np.sqrt(np.maximum(rolling_mean_1d(lr2, 1440), 1e-12)),
        "pk_15m": np.sqrt(np.maximum(rolling_mean_1d(pk_var, 15), 1e-12)),
        "pk_60m": np.sqrt(np.maximum(rolling_mean_1d(pk_var, 60), 1e-12)),
        "pk_240m": np.sqrt(np.maximum(rolling_mean_1d(pk_var, 240), 1e-12)),
    }

    ts_sec = (df["open_time"].astype("int64") // 10**9).to_numpy()
    minute_of_5m = (ts_sec % 300) // 60
    start_idxs = np.where(minute_of_5m == 0)[0]
    valid_starts = np.array(
        [
            i
            for i in start_idxs
            if i >= 1442
            and i + 4 < len(df)
            and ts_sec[i + 4] - ts_sec[i] == 240
            and ts_sec[i] - ts_sec[i - 1] == 60
        ],
        dtype=np.int64,
    )
    win_ts = df["open_time"].iloc[valid_starts].reset_index(drop=True)
    win_hr = win_ts.dt.hour.to_numpy()
    is_oos = (win_ts >= OOS_SPLIT_UTC).to_numpy()

    mat_idx = valid_starts[:, None] + np.arange(5)[None, :]
    o_m = o[mat_idx]
    c_m = c[mat_idx]
    # Exact Polymarket 60s-TWAP settlement: TWAP[240..300s] >= TWAP[-60..0s]
    so_twap = ohlc4[valid_starts - 1]
    se_twap = ohlc4[valid_starts + 4]
    y_twap = (se_twap >= so_twap).astype(np.float64)
    # Point-to-point 5m settlement: Close_5m >= Open_5m
    y_close = (c_m[:, 4] >= o_m[:, 0]).astype(np.float64)

    return {
        "df_ohlc": df[["open_time", "open", "high", "low", "close"]],
        "ts_sec": ts_sec,
        "o": o,
        "h": h,
        "lo": lo,
        "c": c,
        "ohlc4": ohlc4,
        "vol": vol,
        "tbuy": tbuy,
        "pc": pc,
        "pvol": pvol,
        "ptbuy": ptbuy,
        "lr": lr,
        "vols": vols,
        "valid_starts": valid_starts,
        "win_ts": win_ts,
        "win_hr": win_hr,
        "is_oos": is_oos,
        "mat_idx": mat_idx,
        "o_m": o_m,
        "c_m": c_m,
        "so_twap": so_twap,
        "se_twap": se_twap,
        "y_twap": y_twap,
        "y_close": y_close,
    }


def _folded_calibration_table(
    y: np.ndarray, p_ref: np.ndarray, p_cand: np.ndarray, lead_up: np.ndarray
) -> list[dict[str, Any]]:
    y_fav = np.where(lead_up, y, 1.0 - y)
    p_ref_fav = np.where(lead_up, p_ref, 1.0 - p_ref)
    p_cand_fav = np.where(lead_up, p_cand, 1.0 - p_cand)
    bins = [
        (0.50, 0.60),
        (0.60, 0.70),
        (0.70, 0.75),
        (0.75, 0.80),
        (0.80, 0.85),
        (0.85, 0.90),
        (0.90, 0.95),
        (0.95, 0.99),
        (0.99, 1.01),
    ]
    rows: list[dict[str, Any]] = []
    for lo, hi in bins:
        m_ref = (p_ref_fav >= lo) & (p_ref_fav < hi)
        m_cnd = (p_cand_fav >= lo) & (p_cand_fav < hi)
        row: dict[str, Any] = {"band": f"[{lo:.2f},{min(hi, 1.0):.2f})"}
        if int(m_ref.sum()) > 0:
            diff_r = y_fav[m_ref] - p_ref_fav[m_ref]
            se_r = float(diff_r.std(ddof=1)) / math.sqrt(len(diff_r)) if len(diff_r) > 1 else 1e-6
            row.update(
                {
                    "n_ref": int(m_ref.sum()),
                    "ref_actual": float(y_fav[m_ref].mean()),
                    "ref_pred": float(p_ref_fav[m_ref].mean()),
                    "ref_err_c": float(diff_r.mean()) * 100.0,
                    "ref_t": float(diff_r.mean() / (se_r + 1e-12)),
                }
            )
        else:
            row.update(
                {"n_ref": 0, "ref_actual": 0.0, "ref_pred": 0.0, "ref_err_c": 0.0, "ref_t": 0.0}
            )
        if int(m_cnd.sum()) > 0:
            diff_c = y_fav[m_cnd] - p_cand_fav[m_cnd]
            se_c = float(diff_c.std(ddof=1)) / math.sqrt(len(diff_c)) if len(diff_c) > 1 else 1e-6
            row.update(
                {
                    "n_cand": int(m_cnd.sum()),
                    "cand_actual": float(y_fav[m_cnd].mean()),
                    "cand_pred": float(p_cand_fav[m_cnd].mean()),
                    "cand_err_c": float(diff_c.mean()) * 100.0,
                    "cand_t": float(diff_c.mean() / (se_c + 1e-12)),
                }
            )
        else:
            row.update(
                {
                    "n_cand": 0,
                    "cand_actual": 0.0,
                    "cand_pred": 0.0,
                    "cand_err_c": 0.0,
                    "cand_t": 0.0,
                }
            )
        rows.append(row)
    return rows


def fit_and_eval_2yr_5m(panel: dict[str, Any]) -> tuple[Fitted5mModel, dict[str, Any]]:
    """Fit HAR-Parkinson + Intra-5m TWAP + Merton + Pre-Open MR strictly on Train Year 1."""
    c = panel["c"]
    vol, tbuy = panel["vol"], panel["tbuy"]
    pc, pvol, ptbuy = panel["pc"], panel["pvol"], panel["ptbuy"]
    vols = panel["vols"]
    starts = panel["valid_starts"]
    win_hr = panel["win_hr"]
    is_oos = panel["is_oos"]
    o_m, c_m = panel["o_m"], panel["c_m"]
    so_twap, y_twap, y_close = panel["so_twap"], panel["y_twap"], panel["y_close"]
    n_win = len(starts)

    # 1. Train-only UTC hourly vol multiplier & intra-5m variance profile
    r5_all = np.log(c_m[:, 4] / o_m[:, 0])
    hr_var = np.array([float(np.mean(r5_all[(~is_oos) & (win_hr == hh)] ** 2)) for hh in range(24)])
    hr_mult = np.sqrt(hr_var / np.mean(hr_var))

    lr_mat = panel["lr"][panel["mat_idx"]]
    min_var_tr = np.mean(lr_mat[~is_oos] ** 2, axis=0)
    min_var_ratio = min_var_tr / np.mean(min_var_tr)
    min_var_oo = np.mean(lr_mat[is_oos] ** 2, axis=0)
    min_var_ratio_oo = min_var_oo / np.mean(min_var_oo)

    # Effective TWAP remaining variance time (in minutes) at m = 0, 1, 2, 3, 4
    eff_tau_by_m = np.array(
        [
            float(np.sum(min_var_ratio[m:4]) + min_var_ratio[4] / 3.0)
            if m < 4
            else float(min_var_ratio[4] / 3.0)
            for m in range(5)
        ]
    )

    # 2. Stacked 5m checkpoint panel (n_win x 4 checkpoints: m=1..4 -> 60..240s)
    cp_idx = np.concatenate([starts + (m - 1) for m in CHECKPOINTS_MIN])
    cp_wpos = np.concatenate([np.arange(n_win) for _ in CHECKPOINTS_MIN])
    cp_m = np.concatenate([np.full(n_win, m) for m in CHECKPOINTS_MIN])
    cp_tau_raw = 5.0 - cp_m  # 4, 3, 2, 1 min
    cp_tau_twap_unif = cp_tau_raw - (2.0 / 3.0)  # 3.333, 2.333, 1.333, 0.333 min
    cp_tau_eff = eff_tau_by_m[cp_m]
    cp_r = np.log(c[cp_idx] / so_twap[cp_wpos])
    cp_y = y_twap[cp_wpos]
    cp_oos = is_oos[cp_wpos]
    cp_hr = win_hr[cp_wpos]

    # 3. Strictly lagged Pre-Open MR features
    #    (A) For point-to-point y_close: strictly lagged to c[i-1] (0 overlap with o[i])
    #    (B) For TWAP60 y_twap: strictly lagged to c[i-2] (0 overlap with opening TWAP bar i-1!)
    sig_pre = vols["rv_240m"][starts - 2]

    def _compute_mr_feats(lag_end: int) -> dict[str, np.ndarray]:
        end_i = starts - lag_end
        r_5m = np.clip(np.log(c[end_i] / c[end_i - 5]) / (sig_pre * math.sqrt(5.0)), -3.5, 3.5)
        r_15m = np.clip(np.log(c[end_i] / c[end_i - 15]) / (sig_pre * math.sqrt(15.0)), -3.5, 3.5)
        r_60m = np.clip(np.log(c[end_i] / c[end_i - 60]) / (sig_pre * math.sqrt(60.0)), -3.5, 3.5)
        r_240m = np.clip(
            np.log(c[end_i] / c[end_i - 240]) / (sig_pre * math.sqrt(240.0)), -3.5, 3.5
        )
        # Vectorized rolling sums for OFI
        cs_v = np.concatenate([[0.0], np.cumsum(vol)])
        cs_tb = np.concatenate([[0.0], np.cumsum(tbuy)])
        cs_pv = np.concatenate([[0.0], np.cumsum(np.nan_to_num(pvol))])
        cs_ptb = np.concatenate([[0.0], np.cumsum(np.nan_to_num(ptbuy))])
        ofi_15m = (cs_tb[end_i + 1] - cs_tb[end_i - 14]) / np.maximum(
            cs_v[end_i + 1] - cs_v[end_i - 14], 1e-9
        ) - 0.5
        ofi_60m = (cs_tb[end_i + 1] - cs_tb[end_i - 59]) / np.maximum(
            cs_v[end_i + 1] - cs_v[end_i - 59], 1e-9
        ) - 0.5
        pofi_15m = (cs_ptb[end_i + 1] - cs_ptb[end_i - 14]) / np.maximum(
            cs_pv[end_i + 1] - cs_pv[end_i - 14], 1e-9
        ) - 0.5
        basis = (pc[end_i] / c[end_i] - 1.0) * 1e4
        return {
            "ret_5m_pre": r_5m,
            "ret_15m_pre": r_15m,
            "ret_60m_pre": r_60m,
            "ret_240m_pre": r_240m,
            "ofi_spot_15m": ofi_15m,
            "ofi_spot_60m": ofi_60m,
            "ofi_perp_15m": pofi_15m,
            "basis_bps": basis,
        }

    feats_pt = _compute_mr_feats(lag_end=1)
    feats_tw = _compute_mr_feats(lag_end=2)

    mr_stats: dict[str, tuple[float, float]] = {}

    def _z_train(key: str, arr: np.ndarray) -> np.ndarray:
        mu = float(np.nanmean(arr[~is_oos]))
        sd = float(np.nanstd(arr[~is_oos])) + 1e-12
        mr_stats[key] = (mu, sd)
        return np.clip((np.nan_to_num(arr, nan=mu) - mu) / sd, -3.0, 3.0)

    # Price-only orthogonal composite (100% deployable on live Binance mid stream!)
    mr_price_raw = (
        0.30 * _z_train("ret_5m_pre", feats_tw["ret_5m_pre"])
        + 0.25 * _z_train("ret_15m_pre", feats_tw["ret_15m_pre"])
        + 0.25 * _z_train("ret_60m_pre", feats_tw["ret_60m_pre"])
        + 0.20 * _z_train("ret_240m_pre", feats_tw["ret_240m_pre"])
    )
    mr_price = _z_train("mr_price", mr_price_raw)

    mr_ofi_raw = 0.80 * mr_price + 0.20 * _z_train("ofi_spot_15m", feats_tw["ofi_spot_15m"])
    mr_ofi = _z_train("mr_ofi", mr_ofi_raw)

    # Same composite evaluated on point-to-point y_close (lag_end=1, zero overlap with o[i])
    def _z_pt(arr: np.ndarray) -> np.ndarray:
        mu, sd = float(np.nanmean(arr[~is_oos])), float(np.nanstd(arr[~is_oos])) + 1e-12
        return np.clip((np.nan_to_num(arr, nan=mu) - mu) / sd, -3.0, 3.0)

    mr_pt_comp = _z_pt(
        0.30 * _z_pt(feats_pt["ret_5m_pre"])
        + 0.25 * _z_pt(feats_pt["ret_15m_pre"])
        + 0.25 * _z_pt(feats_pt["ret_60m_pre"])
        + 0.20 * _z_pt(feats_pt["ret_240m_pre"])
    )

    pre_open_table: list[dict[str, Any]] = []
    for fname, arr_pt, arr_tw in [
        ("ret_5m_pre", feats_pt["ret_5m_pre"], feats_tw["ret_5m_pre"]),
        ("ret_15m_pre", feats_pt["ret_15m_pre"], feats_tw["ret_15m_pre"]),
        ("ret_60m_pre", feats_pt["ret_60m_pre"], feats_tw["ret_60m_pre"]),
        ("ret_240m_pre", feats_pt["ret_240m_pre"], feats_tw["ret_240m_pre"]),
        ("ofi_spot_15m", feats_pt["ofi_spot_15m"], feats_tw["ofi_spot_15m"]),
        ("ofi_spot_60m", feats_pt["ofi_spot_60m"], feats_tw["ofi_spot_60m"]),
        ("ofi_perp_15m", feats_pt["ofi_perp_15m"], feats_tw["ofi_perp_15m"]),
        ("basis_bps", feats_pt["basis_bps"], feats_tw["basis_bps"]),
        ("MR_Price_Comp", mr_pt_comp, mr_price),
    ]:
        row: dict[str, Any] = {"feature": fname}
        for label, arr, target in [("pt", arr_pt, y_close), ("tw", arr_tw, y_twap)]:
            for sp_key, mask in [("tr", ~is_oos), ("oos", is_oos)]:
                ok = mask & np.isfinite(arr)
                xv = arr[ok]
                yv = target[ok] - 0.5
                q20, q80 = np.percentile(xv, [20, 80])
                row[f"{label}_{sp_key}_q5_q1_c"] = (
                    float(yv[xv >= q80].mean() - yv[xv <= q20].mean()) * 100.0
                )
                xc = np.clip(xv, *np.percentile(xv, [0.5, 99.5]))
                xc = (xc - xc.mean()) / (xc.std() + 1e-12)
                b = float(np.mean(xc * yv))
                se = float(np.std(xc * (yv - b * xc))) / math.sqrt(len(xc))
                row[f"{label}_{sp_key}_t"] = b / (se + 1e-12)
        pre_open_table.append(row)

    # 4. Fit HAR-Parkinson + Intra-5m TWAP + Merton Jump strictly on Train Year 1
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
    tr_mask = ~cp_oos
    x_tr = x_vol[tr_mask]
    r_tr = cp_r[tr_mask]
    y_tr = cp_y[tr_mask]
    sq_tau_tr = np.sqrt(cp_tau_eff[tr_mask])

    def _loss_har_merton(params: np.ndarray) -> float:
        w = params[:-2]
        q_j = float(1.0 / (1.0 + np.exp(-np.clip(params[-2], -12.0, 12.0))))
        s_j = float(1.0 + np.exp(np.clip(params[-1], -8.0, 4.0)))
        sig = np.exp(np.clip(x_tr @ w, -14.0, -2.0))
        z = r_tr / (sig * sq_tau_tr)
        return log_loss(y_tr, merton_cdf(z, q_j, s_j)) + 1e-4 * float(np.sum(w[1:] ** 2))

    res_hm = minimize(
        _loss_har_merton,
        np.array([-1.0, 0.25, 0.0, 0.0, 0.10, 0.45, 0.15, 0.25, -2.5, 0.8]),
        method="BFGS",
    )
    w_har_m = res_hm.x[:-2].astype(np.float64)
    q_jump = float(1.0 / (1.0 + np.exp(-res_hm.x[-2])))
    s_jump = float(1.0 + np.exp(res_hm.x[-1]))

    sig_har = np.exp(x_vol @ w_har_m)
    z_m1 = cp_r / (sig_har * np.sqrt(cp_tau_eff))
    p_m1 = merton_cdf(z_m1, q_jump, s_jump)

    # 5. Fit 1-parameter Pre-Open MR drift strictly on Train Year 1
    mr_p_cp = np.tile(mr_price, len(CHECKPOINTS_MIN))
    mr_o_cp = np.tile(mr_ofi, len(CHECKPOINTS_MIN))
    tau_frac = np.sqrt(cp_tau_eff / 5.0)

    res_mr_p = minimize(
        lambda b: log_loss(
            y_tr,
            merton_cdf(z_m1[tr_mask] + b[0] * mr_p_cp[tr_mask] * tau_frac[tr_mask], q_jump, s_jump),
        ),
        [-0.03],
        method="Nelder-Mead",
    )
    beta_mr_price = float(res_mr_p.x[0])
    p_m2 = merton_cdf(z_m1 + beta_mr_price * mr_p_cp * tau_frac, q_jump, s_jump)

    res_mr_o = minimize(
        lambda b: log_loss(
            y_tr,
            merton_cdf(z_m1[tr_mask] + b[0] * mr_o_cp[tr_mask] * tau_frac[tr_mask], q_jump, s_jump),
        ),
        [-0.03],
        method="Nelder-Mead",
    )
    beta_mr_ofi = float(res_mr_o.x[0])
    p_m2_ofi = merton_cdf(z_m1 + beta_mr_ofi * mr_o_cp * tau_frac, q_jump, s_jump)

    # 6. Baselines M0 (Naive BS raw tau) & M0_twap (BS TWAP tau)
    rv60_cp = vols["rv_60m"][cp_idx]
    p_m0 = norm.cdf(cp_r / (rv60_cp * np.sqrt(cp_tau_raw)))
    p_m0_twap = norm.cdf(cp_r / (rv60_cp * np.sqrt(cp_tau_twap_unif)))

    ll_m0_oo = log_loss_vec(cp_y[cp_oos], p_m0[cp_oos])
    ll_m1_oo = log_loss_vec(cp_y[cp_oos], p_m1[cp_oos])
    wpos_oo = cp_wpos[cp_oos]

    ablation: list[dict[str, Any]] = []
    for name, p_arr, ref_ll, ref_lbl in [
        ("M0: Naive BS(RV60, raw tau)", p_m0, ll_m0_oo, "self"),
        ("M0t: BS(RV60, TWAP tau)", p_m0_twap, ll_m0_oo, "vs M0"),
        ("M1: HAR-PK + Intra5m-TWAP + Merton", p_m1, ll_m0_oo, "vs M0"),
        ("M2: M1 + Price-Only Pre-Open MR", p_m2, ll_m1_oo, "vs M1"),
        ("M2_OFI: M1 + Price+OFI Pre-Open MR", p_m2_ofi, ll_m1_oo, "vs M1"),
    ]:
        # Also evaluate specifically in the [0.50, 0.85] favorite probability band on OOS
        p_fav_oo = np.maximum(p_arr[cp_oos], 1.0 - p_arr[cp_oos])
        low_mask = p_fav_oo <= 0.85
        ablation.append(
            {
                "model": name,
                "tr_brier": brier_score(cp_y[tr_mask], p_arr[tr_mask]),
                "tr_ll": log_loss(cp_y[tr_mask], p_arr[tr_mask]),
                "oos_brier": brier_score(cp_y[cp_oos], p_arr[cp_oos]),
                "oos_ll": log_loss(cp_y[cp_oos], p_arr[cp_oos]),
                "oos_ece": ece_score(cp_y[cp_oos], p_arr[cp_oos]),
                "oos_brier_50_85": brier_score(cp_y[cp_oos][low_mask], p_arr[cp_oos][low_mask]),
                "oos_dm_t": dm_tstat_clustered(
                    ref_ll, log_loss_vec(cp_y[cp_oos], p_arr[cp_oos]), wpos_oo
                ),
                "dm_ref": ref_lbl,
            }
        )

    cal_curve = _folded_calibration_table(
        cp_y[cp_oos], p_m0[cp_oos], p_m2[cp_oos], cp_r[cp_oos] >= 0.0
    )

    fitted = Fitted5mModel(
        w_har_merton=w_har_m,
        q_jump=q_jump,
        s_jump=s_jump,
        hr_mult=hr_mult,
        min_var_ratio=min_var_ratio,
        eff_tau_by_m=eff_tau_by_m,
        mr_stats=mr_stats,
        beta_mr_price=beta_mr_price,
        beta_mr_ofi=beta_mr_ofi,
        train_med_rv60=float(np.median(vols["rv_60m"][starts[~is_oos]])),
    )

    diag = {
        "n_train_windows": int((~is_oos).sum()),
        "n_oos_windows": int(is_oos.sum()),
        "twap_vs_close_agreement_pct": float((y_twap == y_close).mean()) * 100.0,
        "w_har_merton": [round(float(x), 4) for x in w_har_m],
        "q_jump": round(q_jump, 4),
        "s_jump": round(s_jump, 4),
        "beta_mr_price": round(beta_mr_price, 5),
        "beta_mr_ofi": round(beta_mr_ofi, 5),
        "min_var_ratio_train": [round(float(x), 4) for x in min_var_ratio],
        "min_var_ratio_oos": [round(float(x), 4) for x in min_var_ratio_oo],
        "eff_tau_by_m": [round(float(x), 4) for x in eff_tau_by_m],
        "pre_open_table": pre_open_table,
        "ablation": ablation,
        "folded_cal_oos": cal_curve,
    }
    return fitted, diag


# =============================================================================
# SECTION 2: LOAD LIVE POLYMARKET 5m TAPES + STRICTLY CAUSAL 1m FEATURE ENGINE
# =============================================================================


def classify_session(start_epoch: int) -> str:
    dt = datetime.fromtimestamp(start_epoch, UTC)
    if dt.month == 11 and dt.day == 29 and dt.hour < 16:
        return "S1_Nov29_AM"
    if dt.month == 11 and dt.day == 29 and dt.hour >= 16:
        return "S2_Nov29_PM"
    if dt.month == 11 and dt.day == 30:
        return "S3_Nov30"
    return "S4_Dec7"


class CausalMinuteBarEngine:
    """Strictly causal 1m OHLC feature & HAR-Parkinson volatility lookup."""

    def __init__(
        self,
        min_epochs: np.ndarray,
        o: np.ndarray,
        h: np.ndarray,
        lo: np.ndarray,
        c: np.ndarray,
        model: Fitted5mModel,
        pk_scale_adj: float = 1.0,
    ) -> None:
        self.min_epochs = min_epochs.astype(np.int64)
        self.c = c.astype(np.float64)
        self.model = model
        n = len(c)
        lr = np.zeros(n, dtype=np.float64)
        # Only compute return between consecutive 60s bars (no fake gap returns!)
        consec = np.zeros(n, dtype=bool)
        consec[1:] = (self.min_epochs[1:] - self.min_epochs[:-1]) == 60
        lr[1:] = np.where(consec[1:], np.log(c[1:] / np.maximum(c[:-1], 1e-9)), 0.0)
        lr2 = lr * lr
        ln_hl = np.log(np.maximum(h, 1e-12) / np.maximum(lo, 1e-12)) * pk_scale_adj
        pk_var = (ln_hl**2) / (4.0 * np.log(2.0))

        # Expanding/rolling strictly causal variances (with graceful warmup fallback)
        def _causal_rv(var_arr: np.ndarray, win: int, min_p: int) -> np.ndarray:
            s = pd.Series(var_arr).rolling(win, min_periods=min_p).mean().to_numpy(np.float64)
            return np.sqrt(np.maximum(s, 1e-12))

        rv5 = _causal_rv(lr2, 5, 3)
        rv15 = _causal_rv(lr2, 15, 5)
        rv60 = _causal_rv(lr2, 60, 10)
        rv240 = _causal_rv(lr2, 240, 20)
        rv1440 = _causal_rv(lr2, 1440, 30)
        pk15 = _causal_rv(pk_var, 15, 5)
        pk60 = _causal_rv(pk_var, 60, 10)
        pk240 = _causal_rv(pk_var, 240, 20)

        med = model.train_med_rv60
        self.rv15 = np.where(np.isfinite(rv15), rv15, np.where(np.isfinite(rv5), rv5, med))
        self.rv60 = np.where(np.isfinite(rv60), rv60, self.rv15)
        self.rv240 = np.where(np.isfinite(rv240), rv240, self.rv60)
        self.rv1440 = np.where(np.isfinite(rv1440), rv1440, self.rv240)
        self.pk60 = np.where(
            np.isfinite(pk60), pk60, np.where(np.isfinite(pk15), pk15, self.rv60 * 0.8)
        )
        self.pk240 = np.where(np.isfinite(pk240), pk240, self.pk60)

        self._idx_map = {int(ep): i for i, ep in enumerate(self.min_epochs)}

    def lookup_vol(self, abs_t: float) -> tuple[float, float]:
        """Return (rv_60m, sig_har) using strictly completed 1m bars <= abs_t - 60."""
        bar_ep = (int(abs_t) // 60 - 1) * 60
        pos = bisect.bisect_right(self.min_epochs, bar_ep) - 1
        if pos < 0:
            med = self.model.train_med_rv60
            return med, med
        rv15 = float(self.rv15[pos])
        rv60 = float(self.rv60[pos])
        rv240 = float(self.rv240[pos])
        rv1440 = float(self.rv1440[pos])
        pk60 = float(self.pk60[pos])
        pk240 = float(self.pk240[pos])
        hr = datetime.fromtimestamp(abs_t, UTC).hour
        h_mult = float(self.model.hr_mult[hr])
        x = np.array(
            [
                1.0,
                math.log(max(rv15, 1e-7)),
                math.log(max(rv60, 1e-7)),
                math.log(max(rv240, 1e-7)),
                math.log(max(rv1440, 1e-7)),
                math.log(max(pk60, 1e-7)),
                math.log(max(pk240, 1e-7)),
                math.log(max(h_mult, 1e-3)),
            ]
        )
        sig_har = float(math.exp(float(x @ self.model.w_har_merton)))
        return rv60, sig_har

    def lookup_pre_open_mr(self, start_epoch: int) -> float:
        """Strictly causal price-only Pre-Open MR composite ending at start_epoch - 120s."""
        # End at bar start_epoch - 120s (strictly BEFORE opening TWAP minute [ws-60, ws])
        end_ep = start_epoch - 120
        pos_end = self._idx_map.get(end_ep)
        if pos_end is None:
            pos_end = bisect.bisect_right(self.min_epochs, end_ep) - 1
        if pos_end < 5:
            return 0.0
        sig_pre = float(self.rv240[pos_end])
        c_end = float(self.c[pos_end])

        def _ret_z(lookback_min: int, key: str) -> float:
            target_ep = int(self.min_epochs[pos_end]) - lookback_min * 60
            p0 = bisect.bisect_right(self.min_epochs, target_ep) - 1
            if p0 < 0 or abs(int(self.min_epochs[p0]) - target_ep) > 180:
                return 0.0
            raw = float(
                np.clip(
                    math.log(c_end / max(float(self.c[p0]), 1e-9))
                    / (sig_pre * math.sqrt(float(lookback_min))),
                    -3.5,
                    3.5,
                )
            )
            mu, sd = self.model.mr_stats[key]
            return float(np.clip((raw - mu) / sd, -3.0, 3.0))

        raw_comp = (
            0.30 * _ret_z(5, "ret_5m_pre")
            + 0.25 * _ret_z(15, "ret_15m_pre")
            + 0.25 * _ret_z(60, "ret_60m_pre")
            + 0.20 * _ret_z(240, "ret_240m_pre")
        )
        mu_c, sd_c = self.model.mr_stats["mr_price"]
        return float(np.clip((raw_comp - mu_c) / sd_c, -3.0, 3.0))


def _build_nov_minute_engine(
    panel: dict[str, Any], model: Fitted5mModel
) -> tuple[CausalMinuteBarEngine, float]:
    """Stitch btc_1m.parquet (<= 2026-11-29 15:00Z) + resampled 1s decision_tape bars."""
    df_pq = panel["df_ohlc"].copy()
    df_pq["min_ep"] = (df_pq["open_time"].astype("int64") // 10**9).astype(np.int64)
    # Keep last 7 days of parquet (>= 2026-11-22) for speed & full 24h warmup
    cutoff_ep = int(pd.Timestamp("2026-11-22 00:00:00+00:00").value // 10**9)
    df_pq = df_pq[df_pq["min_ep"] >= cutoff_ep].copy()
    max_pq_ep = int(df_pq["min_ep"].max())

    # Collect all BTC 1s spot ticks from fresh_audit (spans Nov 28 09:02 .. Nov 30 10:50Z)
    fa_dsn = dict(NOV_DSNS).get("fresh_audit")
    if fa_dsn:
        conn = pg_connect(resolve_dsn(fa_dsn))
        sp = pd.read_sql_query(
            "SELECT ts, spot_now FROM decision_tape "
            "WHERE symbol='BTC' AND spot_now > 0 ORDER BY ts",
            conn,
        )
        conn.close()
    else:
        sp = pd.DataFrame(columns=["ts", "spot_now"])
    sp["min_ep"] = (sp["ts"].astype(np.int64) // 60) * 60
    bars_dt = (
        sp.groupby("min_ep")["spot_now"]
        .agg(open="first", high="max", low="min", close="last", n="count")
        .reset_index()
    )
    bars_dt = bars_dt[bars_dt["n"] >= 5].copy()

    # Measure Parkinson H/L ratio between exchange 1m OHLC and 1s-resampled OHLC on overlap
    ov = df_pq.merge(bars_dt, on="min_ep", suffixes=("_ex", "_1s"))
    if len(ov) >= 30:
        hl_ex = np.log(ov["high_ex"] / ov["low_ex"]).mean()
        hl_1s = np.log(ov["high_1s"] / ov["low_1s"]).mean()
        pk_ratio = float(hl_ex / max(hl_1s, 1e-9))
    else:
        pk_ratio = 1.0

    # Stitch: use exact exchange parquet bars <= max_pq_ep, then 1s-resampled bars after
    after = bars_dt[bars_dt["min_ep"] > max_pq_ep][
        ["min_ep", "open", "high", "low", "close"]
    ].copy()
    # Adjust H/L range slightly on 1s-resampled bars to match exchange Parkinson scale
    if pk_ratio > 1.0 and len(after):
        mid_a = 0.5 * (after["high"] + after["low"])
        half_a = 0.5 * (after["high"] - after["low"]) * pk_ratio
        after["high"] = mid_a + half_a
        after["low"] = np.maximum(1.0, mid_a - half_a)

    comb = (
        pd.concat([df_pq[["min_ep", "open", "high", "low", "close"]], after], ignore_index=True)
        .sort_values("min_ep")
        .drop_duplicates("min_ep")
        .reset_index(drop=True)
    )
    eng = CausalMinuteBarEngine(
        comb["min_ep"].to_numpy(),
        comb["open"].to_numpy(),
        comb["high"].to_numpy(),
        comb["low"].to_numpy(),
        comb["close"].to_numpy(),
        model=model,
        pk_scale_adj=1.0,
    )
    return eng, pk_ratio


def _build_dec7_minute_engine(model: Fitted5mModel, pk_ratio: float) -> CausalMinuteBarEngine:
    """Resample all BTC 1s ticks in gcp_live_latest.db into strictly causal 1m OHLC."""
    if not DEC7_DSN:
        return (
            CausalMinuteBarEngine(
                np.array([], dtype=np.int64),
                np.array([], dtype=np.float64),
                np.array([], dtype=np.float64),
                np.array([], dtype=np.float64),
                np.array([], dtype=np.float64),
                model=model,
                pk_scale_adj=1.0,
            ),
            1.0,
        )
    conn = pg_connect(resolve_dsn(DEC7_DSN))
    sp = pd.read_sql_query(
        "SELECT ts_ms, btc_mid FROM market_tape WHERE symbol='BTC' AND btc_mid > 0 ORDER BY ts_ms",
        conn,
    )
    conn.close()
    sp["min_ep"] = ((sp["ts_ms"].astype(np.int64) // 1000) // 60) * 60
    bars = (
        sp.groupby("min_ep")["btc_mid"]
        .agg(open="first", high="max", low="min", close="last", n="count")
        .reset_index()
    )
    bars = bars[bars["n"] >= 3].sort_values("min_ep").reset_index(drop=True)
    return CausalMinuteBarEngine(
        bars["min_ep"].to_numpy(),
        bars["open"].to_numpy(),
        bars["high"].to_numpy(),
        bars["low"].to_numpy(),
        bars["close"].to_numpy(),
        model=model,
        pk_scale_adj=pk_ratio,
    )


def _clean_book(ub: Any, ua: Any, db: Any, da: Any) -> tuple[float, float, float, float] | None:
    ub_f = 0.0 if (ub is None or not np.isfinite(ub)) else float(ub)
    ua_f = 1.0 if (ua is None or not np.isfinite(ua)) else float(ua)
    db_f = 0.0 if (db is None or not np.isfinite(db)) else float(db)
    da_f = 1.0 if (da is None or not np.isfinite(da)) else float(da)
    if ub_f < 0.0 or ua_f > 1.0 or db_f < 0.0 or da_f > 1.0:
        return None
    if ua_f < ub_f - 1e-6 or da_f < db_f - 1e-6:
        return None
    if ub_f == 0.0 and ua_f == 1.0 and db_f == 0.0 and da_f == 1.0:
        return None
    return ub_f, ua_f, db_f, da_f


def _build_live_ticks(
    start_epoch: int,
    fallback_spot_open: float,
    raw_rows: list[tuple[float, float, float, float, float, float, float]],
    bar_eng: CausalMinuteBarEngine,
    model: Fitted5mModel,
    mr_comp: float,
) -> tuple[LiveTick, ...]:
    """Attach strictly causal vol, tick-level spot_open, TWAP spot, and model probs."""
    out: list[LiveTick] = []
    twap_sum = 0.0
    twap_cnt = 0
    last_lead: Outcome | None = None
    lead_flips = 0
    lead_deadband = 0.04
    cur_so = fallback_spot_open

    for t_rel, ub, ua, db, da, spot_now, tick_so in raw_rows:
        if tick_so > 0.0:
            cur_so = tick_so
        tau = max(0.0, 300.0 - t_rel)
        abs_t = start_epoch + t_rel
        up_mid = 0.25 * (ub + ua + 2.0 - db - da)
        dn_mid = 1.0 - up_mid

        if up_mid >= 0.50 + lead_deadband:
            cur_lead: Outcome | None = "Up"
        elif dn_mid >= 0.50 + lead_deadband:
            cur_lead = "Down"
        else:
            cur_lead = None
        if cur_lead is not None:
            if last_lead is not None and cur_lead != last_lead:
                lead_flips += 1
            last_lead = cur_lead

        # Causal final-60s TWAP lock-in accumulator
        if t_rel >= 240.0 and spot_now > 0.0:
            twap_sum += spot_now
            twap_cnt += 1
            u = min(60.0, max(0.0, t_rel - 240.0))
            twap_so_far = twap_sum / twap_cnt
            spot_eff = (u / 60.0) * twap_so_far + ((60.0 - u) / 60.0) * spot_now
        else:
            spot_eff = spot_now

        rv60, sig_har = bar_eng.lookup_vol(abs_t)
        if spot_now > 0.0 and cur_so > 0.0 and tau > 0.0:
            r_raw = math.log(spot_now / cur_so)
            r_eff = math.log(spot_eff / cur_so)
            tau_raw_min = max(1.0 / 60.0, tau / 60.0)
            tau_twap_unif = (
                max(1e-4, (tau - 40.0) / 60.0)
                if tau >= 60.0
                else max(1e-4, (tau**3) / (3.0 * 60.0**3))
            )
            tau_eff = twap_eff_tau_min(tau, model.min_var_ratio)

            p_m0 = float(norm.cdf(r_raw / (rv60 * math.sqrt(tau_raw_min))))
            p_m0_twap = float(norm.cdf(r_eff / (rv60 * math.sqrt(tau_twap_unif))))
            z_m1 = r_eff / (sig_har * math.sqrt(tau_eff))
            p_m1 = float(merton_cdf(z_m1, model.q_jump, model.s_jump))
            mr_drift = model.beta_mr_price * mr_comp * math.sqrt(tau_eff / 5.0)
            p_m2 = float(merton_cdf(z_m1 + mr_drift, model.q_jump, model.s_jump))
            # CLOB-IV-anchored MR model (uses live CLOB mid z-score + causal Pre-Open MR tilt!)
            z_clob = float(norm.ppf(min(0.995, max(0.005, up_mid))))
            p_clob_mr = float(norm.cdf(z_clob + mr_drift))
        else:
            p_m0 = p_m0_twap = p_m1 = p_m2 = p_clob_mr = up_mid

        out.append(
            LiveTick(
                abs_t=abs_t,
                t_rel=t_rel,
                tau=tau,
                up_bid=ub,
                up_ask=ua,
                dn_bid=db,
                dn_ask=da,
                up_mid=up_mid,
                spot_now=spot_now,
                spot_eff=spot_eff,
                rv_60m=rv60,
                sig_har=sig_har,
                p_m0=p_m0,
                p_m0_twap=p_m0_twap,
                p_m1=p_m1,
                p_m2=p_m2,
                p_clob_mr=p_clob_mr,
                lead_flips=lead_flips,
            )
        )
    return tuple(out)


def load_all_live_5m_windows(
    panel: dict[str, Any], model: Fitted5mModel
) -> tuple[list[LiveWindow], list[LiveWindow], dict[str, Any]]:
    """Load all deduplicated Nov 29-30 & Dec 7 Polymarket BTC 5m windows.

    Returns:
      - spot_windows: all 422 settled windows with exact 1s synchronized Binance spot
        (324 Nov 29-30 + 98 Dec 7 POLY-MM-BTC5M).
      - book_only_windows: the 38 additional settled Dec 7 POLY-PURE-BTC5M windows
        (for full-sample Pure-5m-FAK audit).
      - inventory metadata dict.
    """
    nov_eng, pk_ratio = _build_nov_minute_engine(panel, model)
    dec7_eng = _build_dec7_minute_engine(model, pk_ratio)

    # 1. Nov 29-30 deduplicated by start_epoch (retaining richest 1s stream)
    nov_best: dict[
        int,
        tuple[
            int,
            str,
            str,
            Outcome,
            float,
            list[tuple[float, float, float, float, float, float, float]],
        ],
    ] = {}
    for db_name, dsn in NOV_DSNS:
        conn = pg_connect(resolve_dsn(dsn))
        w_rows = conn.execute(
            "SELECT slug, start_epoch, spot_open, up_won FROM windows "
            "WHERE symbol='BTC' AND horizon_min=5 AND up_won IS NOT NULL"
        ).fetchall()
        for slug, start_ep, w_so, up_won in w_rows:
            t_rows = conn.execute(
                "SELECT ts, yes_bid, yes_ask, no_bid, no_ask, spot_now, spot_open "
                "FROM decision_tape WHERE slug=%s ORDER BY ts",
                (slug,),
            ).fetchall()
            if len(t_rows) < 20:
                continue
            cleaned: list[tuple[float, float, float, float, float, float, float]] = []
            so_fb = float(w_so) if (w_so is not None and float(w_so) > 0.0) else 0.0
            first_so = 0.0
            for ts, yb, ya, nb, na, s_now, d_so in t_rows:
                t_so = float(d_so) if (d_so is not None and float(d_so) > 0.0) else 0.0
                if first_so <= 0.0 and t_so > 0.0:
                    first_so = t_so
                bk = _clean_book(yb, ya, nb, na)
                if bk is None or s_now is None or float(s_now) <= 0.0:
                    continue
                t_rel = float(ts) - float(start_ep)
                if -2.0 <= t_rel <= 302.0:
                    cleaned.append(
                        (max(0.0, t_rel), bk[0], bk[1], bk[2], bk[3], float(s_now), t_so)
                    )
            so_eff = first_so if first_so > 0.0 else so_fb
            if len(cleaned) < 20 or so_eff <= 0.0:
                continue
            ep_i = int(start_ep)
            winner: Outcome = "Up" if int(up_won) == 1 else "Down"
            if ep_i not in nov_best or len(cleaned) > nov_best[ep_i][0]:
                nov_best[ep_i] = (len(cleaned), db_name, str(slug), winner, so_eff, cleaned)
        conn.close()

    spot_windows: list[LiveWindow] = []
    for ep_i in sorted(nov_best.keys()):
        _, db_name, slug, winner, so, cleaned = nov_best[ep_i]
        mr_c = nov_eng.lookup_pre_open_mr(ep_i)
        ticks = _build_live_ticks(ep_i, so, cleaned, nov_eng, model, mr_c)
        spot_windows.append(
            LiveWindow(
                window_id=slug,
                start_epoch=ep_i,
                session=classify_session(ep_i),
                source_db=db_name,
                winner=winner,
                spot_open=so,
                has_1s_spot=True,
                mr_comp=mr_c,
                ticks=ticks,
            )
        )

    # 2. Dec 7 snapshot (POLY-MM-BTC5M exact 1s spot + POLY-PURE-BTC5M book-only)
    dec7_spot_cnt = 0
    book_only_windows: list[LiveWindow] = []
    if DEC7_DSN:
        conn = pg_connect(resolve_dsn(DEC7_DSN))
        wr_rows = conn.execute(
            "SELECT condition_id, MAX(winner), MAX(spot_open) FROM window_results "
            "WHERE symbol='BTC' AND interval_mins=5 AND winner IN ('Up','Down') "
            "GROUP BY condition_id"
        ).fetchall()
        wr_map = {str(cid): (str(w), float(so or 0.0)) for cid, w, so in wr_rows}

        # POLY-MM-BTC5M (1s direct spot)
        mm_cids = [
            r[0]
            for r in conn.execute(
                "SELECT condition_id FROM market_tape "
                "WHERE strategy_id='POLY-MM-BTC5M' "
                "GROUP BY condition_id ORDER BY MIN(window_start_sec)"
            ).fetchall()
        ]
        for cid in mm_cids:
            if cid not in wr_map:
                continue
            winner_s, wr_so = wr_map[cid]
            rows = conn.execute(
                "SELECT window_start_sec, t_rel, up_bid, up_ask, dn_bid, dn_ask, "
                "btc_mid, spot_open FROM market_tape "
                "WHERE strategy_id='POLY-MM-BTC5M' AND condition_id=%s ORDER BY ts_ms",
                (cid,),
            ).fetchall()
            if len(rows) < 20:
                continue
            ws = int(rows[0][0])
            first_so = 0.0
            cleaned = []
            for _, tr, ub, ua, db, da, bm, mso in rows:
                t_so = float(mso) if (mso is not None and float(mso) > 0.0) else 0.0
                if first_so <= 0.0 and t_so > 0.0:
                    first_so = t_so
                bk = _clean_book(ub, ua, db, da)
                if bk is None or bm is None or float(bm) <= 0.0:
                    continue
                tr_f = float(tr)
                if 0.0 <= tr_f <= 302.0:
                    cleaned.append((tr_f, bk[0], bk[1], bk[2], bk[3], float(bm), t_so))
            so = first_so if first_so > 0.0 else wr_so
            if len(cleaned) < 20 or so <= 0.0:
                continue
            mr_c = dec7_eng.lookup_pre_open_mr(ws)
            ticks = _build_live_ticks(ws, so, cleaned, dec7_eng, model, mr_c)
            spot_windows.append(
                LiveWindow(
                    window_id=str(cid),
                    start_epoch=ws,
                    session="S4_Dec7",
                    source_db="dec7:POLY-MM-BTC5M",
                    winner="Up" if winner_s == "Up" else "Down",
                    spot_open=so,
                    has_1s_spot=True,
                    mr_comp=mr_c,
                    ticks=ticks,
                )
            )
            dec7_spot_cnt += 1

        # POLY-PURE-BTC5M (book-only; check HAR-60M 5s spot overlap separately)
        pure_cids = [
            r[0]
            for r in conn.execute(
                "SELECT condition_id FROM market_tape "
                "WHERE strategy_id='POLY-PURE-BTC5M' "
                "GROUP BY condition_id ORDER BY MIN(window_start_sec)"
            ).fetchall()
        ]
        for cid in pure_cids:
            if cid not in wr_map:
                continue
            winner_s, _ = wr_map[cid]
            rows = conn.execute(
                "SELECT window_start_sec, t_rel, up_bid, up_ask, dn_bid, dn_ask "
                "FROM market_tape WHERE strategy_id='POLY-PURE-BTC5M' "
                "AND condition_id=%s ORDER BY ts_ms",
                (cid,),
            ).fetchall()
            if len(rows) < 20:
                continue
            ws = int(rows[0][0])
            cleaned = []
            for _, tr, ub, ua, db, da in rows:
                bk = _clean_book(ub, ua, db, da)
                if bk is None:
                    continue
                tr_f = float(tr)
                if 0.0 <= tr_f <= 302.0:
                    cleaned.append((tr_f, bk[0], bk[1], bk[2], bk[3], 0.0, 0.0))
            if len(cleaned) < 20:
                continue
            ticks = _build_live_ticks(ws, 0.0, cleaned, dec7_eng, model, 0.0)
            book_only_windows.append(
                LiveWindow(
                    window_id=str(cid),
                    start_epoch=ws,
                    session="S4_Dec7",
                    source_db="dec7:POLY-PURE-BTC5M",
                    winner="Up" if winner_s == "Up" else "Down",
                    spot_open=0.0,
                    has_1s_spot=False,
                    mr_comp=0.0,
                    ticks=ticks,
                )
            )
        conn.close()

    spot_windows.sort(key=lambda w: w.start_epoch)
    sess_counts = {s: sum(1 for w in spot_windows if w.session == s) for s in SESSIONS}
    inv = {
        "n_spot_windows": len(spot_windows),
        "n_nov_spot": len(nov_best),
        "n_dec7_1s_spot": dec7_spot_cnt,
        "n_dec7_book_only": len(book_only_windows),
        "session_counts": sess_counts,
        "pk_1s_to_exchange_ratio": round(pk_ratio, 4),
    }
    return spot_windows, book_only_windows, inv


# =============================================================================
# SECTION 3: EXPERIMENT 1 — LIVE 5m CLOB MICROSTRUCTURE VS SPOT
# =============================================================================


def analyze_live_5m_microstructure(spot_windows: list[LiveWindow]) -> dict[str, Any]:
    """Measure spread/fee, IV/RV by tau (raw & TWAP), 1s distributed lag, and shock impulse."""
    # 1. Spread & theta=0.05 taker economics by favorite price band
    band_edges = [
        (0.50, 0.60),
        (0.60, 0.70),
        (0.70, 0.80),
        (0.80, 0.85),
        (0.85, 0.90),
        (0.90, 0.95),
        (0.95, 0.995),
    ]
    band_spr: dict[str, list[float]] = {
        f"[{lo:.2f},{min(hi, 1.0):.2f})": [] for lo, hi in band_edges
    }
    band_mid: dict[str, list[float]] = {
        f"[{lo:.2f},{min(hi, 1.0):.2f})": [] for lo, hi in band_edges
    }

    # 2. IV/RV across tau buckets (raw tau vs exact 60s-TWAP tau)
    tau_buckets = [(0, 60), (60, 120), (120, 180), (180, 240), (240, 300)]
    iv_records: list[dict[str, Any]] = []

    # 3. 1s distributed lag & shock impulse response
    dl_rows: list[tuple[float, list[float]]] = []
    shock_rows: list[dict[str, float]] = []

    for w in spot_windows:
        is_dec7 = w.session == "S4_Dec7"
        # Build clean 1-second grid inside the window for exact lag alignment
        sec_map: dict[int, LiveTick] = {}
        for tk in w.ticks:
            if tk.up_bid > 0.0 and tk.up_ask < 1.0 and tk.dn_bid > 0.0 and tk.dn_ask < 1.0:
                fav_m = max(tk.up_mid, 1.0 - tk.up_mid)
                fav_s = (tk.up_ask - tk.up_bid) if tk.up_mid >= 0.5 else (tk.dn_ask - tk.dn_bid)
                for lo, hi in band_edges:
                    if lo <= fav_m < hi:
                        k = f"[{lo:.2f},{min(hi, 1.0):.2f})"
                        band_spr[k].append(fav_s)
                        band_mid[k].append(fav_m)
                        break

                # IV inversion on non-extreme informative ticks
                r_raw = math.log(tk.spot_now / w.spot_open)
                r_eff = math.log(tk.spot_eff / w.spot_open)
                if (
                    0.06 <= tk.up_mid <= 0.94
                    and abs(r_raw) > 1.5e-4
                    and tk.tau >= 5.0
                    and ((r_raw > 0.0) == (tk.up_mid > 0.5))
                ):
                    z_inv = float(norm.ppf(tk.up_mid))
                    if abs(z_inv) > 0.10:
                        iv_raw = (r_raw / (z_inv * math.sqrt(tk.tau / 60.0))) * 1e4
                        tau_tw = (
                            max(1e-4, (tk.tau - 40.0) / 60.0)
                            if tk.tau >= 60.0
                            else max(1e-4, (tk.tau**3) / (3.0 * 60.0**3))
                        )
                        iv_twap = (r_eff / (z_inv * math.sqrt(tau_tw))) * 1e4
                        rv60_bps = tk.rv_60m * 1e4
                        if 0.5 <= iv_raw <= 250.0 and rv60_bps > 0.5:
                            iv_records.append(
                                {
                                    "tau": tk.tau,
                                    "is_dec7": is_dec7,
                                    "iv_raw": iv_raw,
                                    "iv_twap": iv_twap,
                                    "rv60": rv60_bps,
                                    "ratio_raw": iv_raw / rv60_bps,
                                    "ratio_twap": iv_twap / rv60_bps,
                                }
                            )
            sec_map[int(round(tk.t_rel))] = tk

        # 1-second distributed lag: regress d_clob(s) = mid(s) - mid(s-1) on d_fair(s-k), k=0..8
        secs = sorted(sec_map.keys())
        for s in secs:
            if s < 10 or s > 270:
                continue
            if (s - 1) not in sec_map:
                continue
            # Require contiguous 1s grid from s-9 .. s for exact distributed lag
            if all((s - k) in sec_map for k in range(10)):
                d_clob = sec_map[s].up_mid - sec_map[s - 1].up_mid
                # Use p_m1 (calibrated fair) delta at constant tau_ref = sec_map[s].tau
                d_fairs = [sec_map[s - k].p_m1 - sec_map[s - k - 1].p_m1 for k in range(9)]
                if abs(d_clob) < 0.45 and max(abs(x) for x in d_fairs) < 0.45:
                    dl_rows.append((d_clob, d_fairs))

            # Shock impulse: 1s fair jump >= 2.0c with future 1, 2, 3, 5s quotes available
            t0 = sec_map[s]
            tm1 = sec_map[s - 1]
            dfair = t0.p_m1 - tm1.p_m1
            if abs(dfair) >= 0.02 and all((s + h) in sec_map for h in (1, 2, 3, 5)):
                sgn = 1.0 if dfair > 0.0 else -1.0
                base_mid = tm1.up_mid
                rec: dict[str, float] = {"abs_dfair_c": abs(dfair) * 100.0}
                for h in (0, 1, 2, 3, 5):
                    th = sec_map[s + h]
                    ask_h = th.up_ask if sgn > 0.0 else th.dn_ask
                    fair_h = th.p_m1 if sgn > 0.0 else (1.0 - th.p_m1)
                    fee_h = float(taker_fee_unit(ask_h))
                    rec[f"clob_move_{h}s_c"] = sgn * (th.up_mid - base_mid) * 100.0
                    rec[f"fair_minus_ask_{h}s_c"] = (fair_h - ask_h) * 100.0
                    rec[f"net_ev_{h}s_c"] = (fair_h - ask_h - fee_h) * 100.0
                shock_rows.append(rec)

    spread_table = []
    for lo, hi in band_edges:
        k = f"[{lo:.2f},{min(hi, 1.0):.2f})"
        sp_arr = band_spr[k]
        m_arr = band_mid[k]
        if sp_arr:
            mspr = float(np.mean(sp_arr))
            pm = float(np.mean(m_arr))
            fee = float(taker_fee_unit(pm))
            spread_table.append(
                {
                    "band": k,
                    "n": len(sp_arr),
                    "mean_spr_c": round(mspr * 100.0, 2),
                    "med_spr_c": round(float(np.median(sp_arr)) * 100.0, 2),
                    "taker_fee_c": round(fee * 100.0, 2),
                    "all_in_cross_c": round((0.5 * mspr + fee) * 100.0, 2),
                }
            )

    iv_df = pd.DataFrame(iv_records)
    iv_by_tau: list[dict[str, Any]] = []
    for lo, hi in tau_buckets:
        sub = iv_df[(iv_df["tau"] >= lo) & (iv_df["tau"] < hi)]
        sub_nov = sub[~sub["is_dec7"]]
        sub_d7 = sub[sub["is_dec7"]]
        if len(sub):
            iv_by_tau.append(
                {
                    "tau_band": f"[{lo:3d},{hi:3d})s",
                    "n": len(sub),
                    "iv_raw_med": round(float(sub["iv_raw"].median()), 2),
                    "iv_twap_med": round(float(sub["iv_twap"].median()), 2),
                    "rv60_med": round(float(sub["rv60"].median()), 2),
                    "iv_rv_raw": round(float(sub["ratio_raw"].median()), 3),
                    "iv_rv_twap": round(float(sub["ratio_twap"].median()), 3),
                    "nov_iv_rv_twap": round(float(sub_nov["ratio_twap"].median()), 3)
                    if len(sub_nov)
                    else float("nan"),
                    "dec7_iv_rv_twap": round(float(sub_d7["ratio_twap"].median()), 3)
                    if len(sub_d7)
                    else float("nan"),
                }
            )

    # Distributed lag OLS (lags k = 0..8s)
    y_dl = np.array([r[0] for r in dl_rows], dtype=np.float64)
    x_dl = np.array([r[1] for r in dl_rows], dtype=np.float64)
    betas_1s = np.linalg.lstsq(x_dl, y_dl, rcond=None)[0]
    cum_betas = np.cumsum(betas_1s)

    sh_df = pd.DataFrame(shock_rows)
    shock_summary = {k: round(float(v), 3) for k, v in sh_df.mean().items()} if len(sh_df) else {}

    return {
        "spread_by_band": spread_table,
        "iv_by_tau": iv_by_tau,
        "iv_overall": {
            "n": len(iv_df),
            "nov_rv60_med": round(float(iv_df[~iv_df["is_dec7"]]["rv60"].median()), 2),
            "dec7_rv60_med": round(float(iv_df[iv_df["is_dec7"]]["rv60"].median()), 2),
            "all_iv_rv_raw": round(float(iv_df["ratio_raw"].median()), 3),
            "all_iv_rv_twap": round(float(iv_df["ratio_twap"].median()), 3),
        },
        "dl_n": len(dl_rows),
        "dl_betas_0_to_8s": [round(float(x), 4) for x in betas_1s],
        "dl_cum_0_to_8s": [round(float(x), 4) for x in cum_betas],
        "shock_n": len(sh_df),
        "shock_summary": shock_summary,
    }


# =============================================================================
# SECTION 4: EXPERIMENT 2B — LIVE POLYMARKET 5m TAPE MODEL VS CLOB CALIBRATION
# =============================================================================


def evaluate_models_vs_clob_on_live_tape(spot_windows: list[LiveWindow]) -> dict[str, Any]:
    """Compare M0, M0_twap, M1, M2, CLOB_MR vs live Polymarket 5m CLOB mid on real tape."""
    checkpoints = (30, 60, 90, 120, 150, 180, 210, 240)
    rows: list[dict[str, Any]] = []
    for wi, w in enumerate(spot_windows):
        y = 1.0 if w.winner == "Up" else 0.0
        t_rels = [tk.t_rel for tk in w.ticks]
        for cp in checkpoints:
            pos = bisect.bisect_left(t_rels, float(cp))
            if pos >= len(w.ticks):
                continue
            tk = w.ticks[pos]
            if abs(tk.t_rel - cp) > 5.0:
                continue
            if not (tk.up_bid > 0.0 and tk.up_ask < 1.0 and tk.dn_bid > 0.0 and tk.dn_ask < 1.0):
                continue
            fav_up = tk.up_mid >= 0.5
            fav_ask = tk.up_ask if fav_up else tk.dn_ask
            fav_bid = tk.up_bid if fav_up else tk.dn_bid
            fav_mid = tk.up_mid if fav_up else (1.0 - tk.up_mid)
            p_m2_fav = tk.p_m2 if fav_up else (1.0 - tk.p_m2)
            rows.append(
                {
                    "w_idx": wi,
                    "session": w.session,
                    "cp": cp,
                    "y": y,
                    "y_fav": y if fav_up else (1.0 - y),
                    "clob": tk.up_mid,
                    "m0": tk.p_m0,
                    "m0_twap": tk.p_m0_twap,
                    "m1": tk.p_m1,
                    "m2": tk.p_m2,
                    "clob_mr": tk.p_clob_mr,
                    "fav_mid": fav_mid,
                    "fav_ask": fav_ask,
                    "fav_bid": fav_bid,
                    "fav_ask_eff": fav_ask + float(taker_fee_unit(fav_ask)),
                    "m2_edge_eff": p_m2_fav - (fav_ask + float(taker_fee_unit(fav_ask))),
                }
            )

    df = pd.DataFrame(rows)
    w_ids = df["w_idx"].to_numpy()
    y_all = df["y"].to_numpy()
    clob_all = df["clob"].to_numpy()
    b_clob_all = brier_vec(y_all, clob_all)
    ll_clob_all = log_loss_vec(y_all, clob_all)

    # Low-cost subset: CLOB favorite mid in [0.50, 0.85]
    m_low = (df["fav_mid"] >= 0.50) & (df["fav_mid"] <= 0.85)
    y_low = y_all[m_low]
    w_low = w_ids[m_low]
    b_clob_low = brier_vec(y_low, clob_all[m_low])

    # Split Nov vs Dec 7
    m_nov = df["session"] != "S4_Dec7"
    m_d7 = df["session"] == "S4_Dec7"

    model_scores = []
    for col, label in [
        ("clob", "Live Polymarket CLOB Mid"),
        ("m0", "M0: Naive BS(RV60, raw tau)"),
        ("m0_twap", "M0t: BS(RV60, TWAP tau)"),
        ("m1", "M1: HAR-PK + Intra5m-TWAP + Merton"),
        ("m2", "M2: M1 + Pre-Open MR"),
        ("clob_mr", "CLOB_MR: Live CLOB + Pre-Open MR"),
    ]:
        p = df[col].to_numpy()
        model_scores.append(
            {
                "model": label,
                "all_n": len(df),
                "all_brier": round(brier_score(y_all, p), 5),
                "all_ll": round(log_loss(y_all, p), 5),
                "all_ece": round(ece_score(y_all, p), 5),
                "dm_brier_vs_clob": round(
                    dm_tstat_clustered(b_clob_all, brier_vec(y_all, p), w_ids), 2
                ),
                "dm_ll_vs_clob": round(
                    dm_tstat_clustered(ll_clob_all, log_loss_vec(y_all, p), w_ids), 2
                ),
                "low_50_85_n": int(m_low.sum()),
                "low_50_85_brier": round(brier_score(y_low, p[m_low]), 5),
                "low_50_85_ll": round(log_loss(y_low, p[m_low]), 5),
                "low_dm_brier_vs_clob": round(
                    dm_tstat_clustered(b_clob_low, brier_vec(y_low, p[m_low]), w_low), 2
                ),
                "nov_brier": round(brier_score(y_all[m_nov], p[m_nov]), 5),
                "dec7_brier": round(brier_score(y_all[m_d7], p[m_d7]), 5),
            }
        )

    # Edge-bucket diagnostic (Vol-Lag Trap check: when M2 thinks CLOB is cheap, who is right?)
    edge_buckets = [
        (-1.00, -0.05, "[-inf,-5)c"),
        (-0.05, -0.02, "[-5,-2)c"),
        (-0.02, 0.00, "[-2, 0)c"),
        (0.00, 0.02, "[0, +2)c"),
        (0.02, 0.04, "[+2,+4)c"),
        (0.04, 0.08, "[+4,+8)c"),
        (0.08, 1.00, "[+8,+inf)c"),
    ]
    edge_diag = []
    # Restrict to [0.50, 0.85] ask band to diagnose low-cost edge honesty directly
    sub_lc = df[(df["fav_ask"] >= 0.50) & (df["fav_ask"] <= 0.85)]
    for lo, hi, lbl in edge_buckets:
        b = sub_lc[(sub_lc["m2_edge_eff"] >= lo) & (sub_lc["m2_edge_eff"] < hi)]
        if len(b):
            p_emp = float(b["y_fav"].mean())
            ask_eff = float(b["fav_ask_eff"].mean())
            bid_m = float(b["fav_bid"].mean())
            p_m2_m = float((b["m2_edge_eff"] + b["fav_ask_eff"]).mean())
            edge_diag.append(
                {
                    "m2_edge_bucket": lbl,
                    "n": len(b),
                    "p_emp_pct": round(p_emp * 100.0, 1),
                    "p_m2_pct": round(p_m2_m * 100.0, 1),
                    "ask_eff_c": round(ask_eff * 100.0, 2),
                    "taker_ev_c": round((p_emp - ask_eff) * 100.0, 2),
                    "maker_ev_c": round((p_emp - bid_m) * 100.0, 2),
                }
            )

    return {
        "n_checkpoints": len(df),
        "n_low_50_85": int(m_low.sum()),
        "model_vs_clob": model_scores,
        "m2_edge_buckets_50_85": edge_diag,
    }


# =============================================================================
# SECTION 5: EXPERIMENT 3 & 4 — ZERO-MICRO-CANCEL EXECUTION SIMULATOR
# =============================================================================


def _model_prob_up(tk: LiveTick, kind: ModelKind) -> float:
    if kind == "M0":
        return tk.p_m0
    if kind == "M0_twap":
        return tk.p_m0_twap
    if kind == "M1":
        return tk.p_m1
    if kind == "CLOB_MR":
        return tk.p_clob_mr
    return tk.p_m2


def _side_book(tk: LiveTick, side: Outcome) -> tuple[float, float]:
    return (tk.up_bid, tk.up_ask) if side == "Up" else (tk.dn_bid, tk.dn_ask)


def simulate_window(
    w: LiveWindow,
    spec: StrategySpec,
    submit_lat: float,
    cancel_lat: float,
    fill_mode: FillMode = "strict",
) -> WindowResult:
    """Strictly causal tick-by-tick single-shot execution simulator (ZERO micro-cancels)."""
    up_sh = dn_sh = up_cost = dn_cost = total_fees = 0.0
    entry_side: Outcome | None = None
    entry_px = 0.0
    filled_build = False
    tp_locked = False
    adverse_inflight = False
    cancels = 0
    saf_posted = False

    active: _ActiveOrder | None = None
    pending_taker: _PendingTaker | None = None

    def _req_cancel(now_t: float) -> None:
        nonlocal active, cancels
        if active is None or active.cancel_req_t is not None:
            return
        active.cancel_req_t = now_t
        active.cancel_eff_t = max(now_t, active.live_t) + cancel_lat
        cancels += 1

    def _submit_maker(now_t: float, side: Outcome, px: float, sz: float, intent: str) -> None:
        nonlocal active, saf_posted
        active = _ActiveOrder(
            side=side,
            limit_px=px,
            size=sz,
            intent=intent,
            submit_t=now_t,
            live_t=now_t + submit_lat,
        )
        if intent == "BUILD" and spec.exec_mode == "saf_maker":
            saf_posted = True

    for tk in w.ticks:
        now_t = tk.t_rel

        # --- STEP A1: Process Active Maker Order (Causal Acceptance, Cancel, Fill) ---
        if active is not None:
            if not active.accepted and now_t >= active.live_t - 1e-9:
                _, arr_ask = _side_book(tk, active.side)
                if arr_ask <= active.limit_px + 1e-9:
                    # Post-only cross rejection on arrival
                    active = None
                else:
                    active.accepted = True

            if active is not None and active.accepted:
                if active.cancel_eff_t is not None and now_t >= active.cancel_eff_t - 1e-9:
                    active = None
                else:
                    o_bid, o_ask = _side_book(tk, active.side)
                    if fill_mode == "strict":
                        is_fill = 0.0 < o_ask <= active.limit_px + 1e-9
                    else:
                        is_fill = (0.0 < o_ask <= active.limit_px + 1e-9) or (
                            0.0 < o_bid < active.limit_px - 1e-9
                        )
                    if is_fill:
                        f_px = active.limit_px
                        f_sz = active.size
                        if active.side == "Up":
                            up_sh += f_sz
                            up_cost += f_sz * f_px
                        else:
                            dn_sh += f_sz
                            dn_cost += f_sz * f_px
                        if active.intent == "BUILD":
                            filled_build = True
                            entry_side = active.side
                            entry_px = f_px
                            if active.cancel_req_t is not None:
                                adverse_inflight = True
                        elif active.intent == "TP_LOCK":
                            tp_locked = True
                        active = None

        # --- STEP A2: Process Pending Taker FAK Execution ---
        if pending_taker is not None and now_t >= pending_taker.exec_t - 1e-9:
            _, t_ask = _side_book(tk, pending_taker.side)
            if 0.0 < t_ask <= pending_taker.max_px + 1e-9 and t_ask < 1.0:
                f_px = t_ask
                f_sz = pending_taker.shares
                fee = f_sz * float(taker_fee_unit(f_px, spec.taker_fee_theta))
                if pending_taker.side == "Up":
                    up_sh += f_sz
                    up_cost += f_sz * f_px
                else:
                    dn_sh += f_sz
                    dn_cost += f_sz * f_px
                total_fees += fee
                if pending_taker.intent == "BUILD":
                    filled_build = True
                    entry_side = pending_taker.side
                    entry_px = f_px
            pending_taker = None

        # --- STEP B: Position Management (SL=OFF; Optional Tail TP_LOCK Only) ---
        if filled_build and not tp_locked and entry_side is not None:
            if spec.tp_max_opp_price > 0.0 and tk.tau >= spec.tp_min_tau_sec - 1e-9:
                opp: Outcome = "Down" if entry_side == "Up" else "Up"
                opp_bid, opp_ask = _side_book(tk, opp)
                opp_peg = _post_only_bid(opp_bid, opp_ask, None, spec.tick_size)
                if (
                    opp_peg is not None
                    and opp_peg <= spec.tp_max_opp_price + 1e-9
                    and (1.0 - (entry_px + opp_peg)) >= spec.tp_min_margin - 1e-9
                ):
                    if active is None and pending_taker is None:
                        _submit_maker(now_t, opp, opp_peg, spec.clip_shares, "TP_LOCK")
                elif active is not None and active.intent == "TP_LOCK":
                    if active.cancel_req_t is None and now_t - active.submit_t >= 4.0:
                        _req_cancel(now_t)
            continue

        if filled_build:
            continue

        # --- STEP C: Entry Window Check ---
        if now_t < spec.entry_start_sec - 1e-9:
            continue
        if tk.tau < spec.entry_cutoff_sec - 1e-9:
            if active is not None and spec.exec_mode != "saf_maker":
                _req_cancel(now_t)
            continue

        # --- STEP D: Manage Resting Maker Order (STRICTLY ZERO SPOT MICRO-CANCELS!) ---
        if active is not None and active.intent == "BUILD":
            if spec.exec_mode == "saf_maker":
                continue
            # Sticky Maker: NEVER cancel on spot ticks; only lazy upward requote after >= min_rest
            if (
                active.cancel_req_t is None
                and now_t - active.submit_t >= spec.min_order_rest_sec - 1e-9
            ):
                cur_bid, cur_ask = _side_book(tk, active.side)
                p_up = _model_prob_up(tk, spec.model_kind)
                p_side = p_up if active.side == "Up" else (1.0 - p_up)
                fair_cap = p_side - spec.min_ev
                cur_peg = _post_only_bid(cur_bid, cur_ask, fair_cap, spec.tick_size)
                if (
                    cur_peg is not None
                    and cur_peg - active.limit_px >= spec.lazy_requote_ticks * spec.tick_size - 1e-9
                    and spec.entry_min_price - 1e-9 <= cur_peg <= spec.entry_max_price + 1e-9
                ):
                    _req_cancel(now_t)
            continue

        if active is not None or pending_taker is not None:
            continue
        if spec.exec_mode == "saf_maker" and saf_posted:
            continue
        if spec.max_lead_flips >= 0 and tk.lead_flips > spec.max_lead_flips:
            continue

        # --- STEP E: New Single-Shot Entry Signal ---
        if spec.exec_mode == "pure_fak":
            cand: Outcome = "Up" if tk.up_bid >= tk.dn_bid else "Down"
            cb, ca = _side_book(tk, cand)
            if cb <= 0.0 or ca >= 1.0 or (ca - cb) > spec.max_spread + 1e-9:
                continue
            if not (spec.entry_min_price - 1e-9 <= ca <= spec.entry_max_price + 1e-9):
                continue
            max_px = min(0.99, _round_up_tick(ca + spec.taker_slip_cap, spec.tick_size))
            if submit_lat <= 1e-9:
                fee = spec.clip_shares * float(taker_fee_unit(ca, spec.taker_fee_theta))
                if cand == "Up":
                    up_sh += spec.clip_shares
                    up_cost += spec.clip_shares * ca
                else:
                    dn_sh += spec.clip_shares
                    dn_cost += spec.clip_shares * ca
                total_fees += fee
                filled_build = True
                entry_side = cand
                entry_px = ca
            else:
                pending_taker = _PendingTaker(
                    side=cand,
                    shares=spec.clip_shares,
                    max_px=max_px,
                    intent="BUILD",
                    submit_t=now_t,
                    exec_t=now_t + submit_lat,
                )
            continue

        # Spot-Augmented Signal (select side with highest edge)
        p_up = _model_prob_up(tk, spec.model_kind)
        if spec.exec_mode == "taker_fak":
            eu = (
                p_up - tk.up_ask - float(taker_fee_unit(tk.up_ask, spec.taker_fee_theta))
                if 0.0 < tk.up_ask < 1.0
                else -9.0
            )
            ed = (
                (1.0 - p_up) - tk.dn_ask - float(taker_fee_unit(tk.dn_ask, spec.taker_fee_theta))
                if 0.0 < tk.dn_ask < 1.0
                else -9.0
            )
            cand = "Up" if eu >= ed else "Down"
            edge = eu if cand == "Up" else ed
            p_side = p_up if cand == "Up" else (1.0 - p_up)
            cb, ca = _side_book(tk, cand)
            if cb <= 0.0 or ca >= 1.0 or (ca - cb) > spec.max_spread + 1e-9:
                continue
            if not (spec.entry_min_price - 1e-9 <= ca <= spec.entry_max_price + 1e-9):
                continue
            if edge < spec.min_ev - 1e-9:
                continue
            slip_cap_px = min(0.99, _round_up_tick(ca + spec.taker_slip_cap, spec.tick_size))
            if spec.fair_cap_fak:
                fee_est = float(taker_fee_unit(ca, spec.taker_fee_theta))
                fair_lim = _round_down_tick(p_side - fee_est - spec.min_ev, spec.tick_size)
                max_px = min(spec.entry_max_price, slip_cap_px, max(ca, fair_lim))
            else:
                max_px = slip_cap_px
            if submit_lat <= 1e-9:
                fee = spec.clip_shares * float(taker_fee_unit(ca, spec.taker_fee_theta))
                if cand == "Up":
                    up_sh += spec.clip_shares
                    up_cost += spec.clip_shares * ca
                else:
                    dn_sh += spec.clip_shares
                    dn_cost += spec.clip_shares * ca
                total_fees += fee
                filled_build = True
                entry_side = cand
                entry_px = ca
            else:
                pending_taker = _PendingTaker(
                    side=cand,
                    shares=spec.clip_shares,
                    max_px=max_px,
                    intent="BUILD",
                    submit_t=now_t,
                    exec_t=now_t + submit_lat,
                )
        else:
            # Sticky Maker or Set-and-Forget Maker (post-only bid <= p_model - margin)
            eu = (p_up - tk.up_bid) if tk.up_bid > 0.0 else -9.0
            ed = ((1.0 - p_up) - tk.dn_bid) if tk.dn_bid > 0.0 else -9.0
            cand = "Up" if eu >= ed else "Down"
            p_side = p_up if cand == "Up" else (1.0 - p_up)
            cb, ca = _side_book(tk, cand)
            if cb <= 0.0 or ca >= 1.0 or (ca - cb) > spec.max_spread + 1e-9:
                continue
            fair_cap = p_side - spec.min_ev
            limit_px = _post_only_bid(cb, ca, fair_cap, spec.tick_size)
            if limit_px is None:
                continue
            if not (spec.entry_min_price - 1e-9 <= limit_px <= spec.entry_max_price + 1e-9):
                continue
            _submit_maker(now_t, cand, limit_px, spec.clip_shares, "BUILD")

    # Settlement accounting
    merged = min(up_sh, dn_sh)
    rem_up = up_sh - merged
    rem_dn = dn_sh - merged
    payout = merged + (rem_up if w.winner == "Up" else rem_dn)
    total_cost = up_cost + dn_cost + total_fees
    net_pnl = payout - total_cost
    return WindowResult(
        window_id=w.window_id,
        session=w.session,
        traded=filled_build,
        winner=w.winner,
        side=entry_side,
        entry_px=entry_px,
        total_cost=total_cost,
        total_fees=total_fees,
        payout=payout,
        net_pnl=net_pnl,
        win=filled_build and (net_pnl > 0.0),
        tp_locked=tp_locked,
        adverse_inflight=adverse_inflight,
        cancels=cancels,
    )


def summarize_results(
    results: list[WindowResult], name: str, lat: tuple[float, float]
) -> dict[str, Any]:
    traded = [r for r in results if r.traded]
    n_tr = len(traded)
    tot_cost = sum(r.total_cost for r in traded)
    tot_pnl = sum(r.net_pnl for r in traded)
    roi = (tot_pnl / tot_cost * 100.0) if tot_cost > 0.0 else 0.0
    wins = [r.net_pnl for r in traded if r.net_pnl > 0.0]
    losses = [-r.net_pnl for r in traded if r.net_pnl <= 0.0]
    wr = (len(wins) / n_tr * 100.0) if n_tr else 0.0
    avg_entry = float(np.mean([r.entry_px for r in traded])) if n_tr else 0.0
    avg_win = float(np.mean(wins)) if wins else 0.0
    avg_loss = float(np.mean(losses)) if losses else 0.0
    rr = (avg_win / avg_loss) if avg_loss > 1e-9 else float("inf")

    # Max drawdown & Sharpe
    eq = peak = max_dd = 0.0
    for r in traded:
        eq += r.net_pnl
        if eq > peak:
            peak = eq
        if peak - eq > max_dd:
            max_dd = peak - eq
    if n_tr >= 2:
        pnls = [r.net_pnl for r in traded]
        sd = statistics.stdev(pnls)
        sharpe = (statistics.mean(pnls) / sd * math.sqrt(n_tr)) if sd > 1e-9 else 0.0
    else:
        sharpe = 0.0

    adv_pct = (sum(1 for r in traded if r.adverse_inflight) / n_tr * 100.0) if n_tr else 0.0
    tp_cnt = sum(1 for r in traded if r.tp_locked)

    per_sess: dict[str, dict[str, Any]] = {}
    sess_pos = 0
    for s in SESSIONS:
        sr = [r for r in traded if r.session == s]
        sc = sum(r.total_cost for r in sr)
        sp = sum(r.net_pnl for r in sr)
        sroi = (sp / sc * 100.0) if sc > 0.0 else 0.0
        per_sess[s] = {"n": len(sr), "pnl": round(sp, 2), "roi": round(sroi, 2)}
        if len(sr) > 0 and sp > 0.0:
            sess_pos += 1

    return {
        "name": name,
        "lat": f"({int(lat[0])},{int(lat[1])})s",
        "n_traded": n_tr,
        "wr_pct": round(wr, 1),
        "avg_entry": round(avg_entry, 3),
        "win_loss_rr": round(rr, 2) if math.isfinite(rr) else 99.9,
        "pnl": round(tot_pnl, 2),
        "cost": round(tot_cost, 2),
        "roi_pct": round(roi, 2),
        "max_dd": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "adv_pct": round(adv_pct, 2),
        "tp_locks": tp_cnt,
        "sess_pos": sess_pos,
        "per_sess": per_sess,
    }


def bootstrap_roi_and_h2h(
    cand_res: list[WindowResult],
    base_res: list[WindowResult],
    n_draws: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """5,000-draw paired window-level bootstrap for P(ROI>0) and head-to-head vs baseline."""
    rng = np.random.default_rng(seed)
    n = len(cand_res)
    c_pnl = np.array([r.net_pnl for r in cand_res], dtype=np.float64)
    c_cost = np.array([r.total_cost for r in cand_res], dtype=np.float64)
    b_pnl = np.array([r.net_pnl for r in base_res], dtype=np.float64)
    b_cost = np.array([r.total_cost for r in base_res], dtype=np.float64)

    idx = rng.integers(0, n, size=(n_draws, n))
    cp_s = c_pnl[idx].sum(axis=1)
    cc_s = np.maximum(c_cost[idx].sum(axis=1), 1e-9)
    bp_s = b_pnl[idx].sum(axis=1)
    bc_s = np.maximum(b_cost[idx].sum(axis=1), 1e-9)

    c_roi = (cp_s / cc_s) * 100.0
    b_roi = (bp_s / bc_s) * 100.0
    dpnl = cp_s - bp_s
    droi = c_roi - b_roi
    return {
        "p_roi_gt_0": round(float((c_roi > 0.0).mean()) * 100.0, 1),
        "roi_ci_lo": round(float(np.percentile(c_roi, 2.5)), 2),
        "roi_ci_hi": round(float(np.percentile(c_roi, 97.5)), 2),
        "delta_pnl_mean": round(float(dpnl.mean()), 2),
        "delta_pnl_ci_lo": round(float(np.percentile(dpnl, 2.5)), 2),
        "delta_pnl_ci_hi": round(float(np.percentile(dpnl, 97.5)), 2),
        "p_beat_base_pnl": round(float((dpnl > 0.0).mean()) * 100.0, 1),
        "p_beat_base_roi": round(float((droi > 0.0).mean()) * 100.0, 1),
    }


def build_sweep_specs() -> list[StrategySpec]:
    """Construct systematic zero-micro-cancel sweep covering all prompt bands, timings & modes."""
    specs: list[StrategySpec] = []
    bands = [
        ("50_70", 0.50, 0.70),
        ("55_80", 0.55, 0.80),
        ("65_85", 0.65, 0.85),
        ("50_85", 0.50, 0.85),
        ("70_90", 0.70, 0.90),
    ]
    timings = [
        ("t0_60", 0.0, 240.0),
        ("t30_180", 30.0, 120.0),
        ("t60_240", 60.0, 60.0),
        ("t120_240", 120.0, 60.0),
    ]
    edges = (0.015, 0.020, 0.030, 0.040)

    # 1. Spot M2 Capped-FAK Taker (SL=OFF and TP_LOCK<=0.04)
    for b_lbl, pmin, pmax in bands:
        for t_lbl, tstart, tcut in timings:
            for ev in edges:
                for tp in (0.0, 0.04):
                    tp_lbl = "tp04" if tp > 0 else "hold"
                    specs.append(
                        StrategySpec(
                            name=f"M2_FAK_{b_lbl}_{t_lbl}_e{int(ev * 1000)}m_{tp_lbl}",
                            exec_mode="taker_fak",
                            model_kind="M2",
                            entry_start_sec=tstart,
                            entry_cutoff_sec=tcut,
                            entry_min_price=pmin,
                            entry_max_price=pmax,
                            min_ev=ev,
                            tp_max_opp_price=tp,
                        )
                    )

    # 2. Spot M2 Sticky Maker (min_rest=15s, 0 micro-cancels) & Set-and-Forget Maker
    for b_lbl, pmin, pmax in bands:
        for t_lbl, tstart, tcut in (
            ("t0_60", 0.0, 240.0),
            ("t30_180", 30.0, 120.0),
            ("t60_240", 60.0, 60.0),
            ("t120_240", 120.0, 60.0),
        ):
            for ev in (0.015, 0.020, 0.030, 0.040):
                for tp in (0.0, 0.04):
                    tp_lbl = "tp04" if tp > 0 else "hold"
                    specs.append(
                        StrategySpec(
                            name=f"M2_MK15_{b_lbl}_{t_lbl}_m{int(ev * 1000)}m_{tp_lbl}",
                            exec_mode="sticky_maker",
                            model_kind="M2",
                            entry_start_sec=tstart,
                            entry_cutoff_sec=tcut,
                            entry_min_price=pmin,
                            entry_max_price=pmax,
                            min_ev=ev,
                            min_order_rest_sec=15.0,
                            tp_max_opp_price=tp,
                        )
                    )

    # 3. Model Ablations on primary [0.50, 0.85] and [0.65, 0.85] bands (M0, M1, CLOB_MR)
    for m_kind in ("M0", "M0_twap", "M1", "CLOB_MR"):
        for b_lbl, pmin, pmax in (
            ("50_85", 0.50, 0.85),
            ("65_85", 0.65, 0.85),
            ("50_70", 0.50, 0.70),
        ):
            for t_lbl, tstart, tcut in (
                ("t0_60", 0.0, 240.0),
                ("t60_240", 60.0, 60.0),
                ("t120_240", 120.0, 60.0),
            ):
                for ev in (0.015, 0.020, 0.030):
                    specs.append(
                        StrategySpec(
                            name=f"{m_kind}_FAK_{b_lbl}_{t_lbl}_e{int(ev * 1000)}m_hold",
                            exec_mode="taker_fak",
                            model_kind=m_kind,
                            entry_start_sec=tstart,
                            entry_cutoff_sec=tcut,
                            entry_min_price=pmin,
                            entry_max_price=pmax,
                            min_ev=ev,
                            tp_max_opp_price=0.0,
                        )
                    )
                    specs.append(
                        StrategySpec(
                            name=f"{m_kind}_MK15_{b_lbl}_{t_lbl}_m{int(ev * 1000)}m_hold",
                            exec_mode="sticky_maker",
                            model_kind=m_kind,
                            entry_start_sec=tstart,
                            entry_cutoff_sec=tcut,
                            entry_min_price=pmin,
                            entry_max_price=pmax,
                            min_ev=ev,
                            min_order_rest_sec=15.0,
                            tp_max_opp_price=0.0,
                        )
                    )

    # 4. Pure-Poly Low-Cost FAK controls (no spot model, same bands) to isolate spot edge
    for b_lbl, pmin, pmax in bands:
        for t_lbl, tstart, tcut in (("t60_240", 60.0, 60.0), ("t120_240", 120.0, 60.0)):
            for tp in (0.0, 0.04):
                tp_lbl = "tp04" if tp > 0 else "hold"
                specs.append(
                    StrategySpec(
                        name=f"PureCtrl_FAK_{b_lbl}_{t_lbl}_{tp_lbl}",
                        exec_mode="pure_fak",
                        entry_start_sec=tstart,
                        entry_cutoff_sec=tcut,
                        entry_min_price=pmin,
                        entry_max_price=pmax,
                        max_lead_flips=1,
                        tp_max_opp_price=tp,
                    )
                )

    return specs


PURE_5M_FAK_LIVE = StrategySpec(
    name="Pure-5m-FAK_[0.88,0.96]_tp04",
    exec_mode="pure_fak",
    entry_start_sec=120.0,
    entry_cutoff_sec=60.0,
    entry_min_price=0.88,
    entry_max_price=0.96,
    max_spread=0.03,
    max_lead_flips=1,
    taker_slip_cap=0.04,
    tp_max_opp_price=0.04,
    tp_min_margin=0.03,
    tp_min_tau_sec=25.0,
)

PURE_5M_FAK_HOLD = StrategySpec(
    name="Pure-5m-FAK_[0.88,0.96]_hold",
    exec_mode="pure_fak",
    entry_start_sec=120.0,
    entry_cutoff_sec=60.0,
    entry_min_price=0.88,
    entry_max_price=0.96,
    max_spread=0.03,
    max_lead_flips=1,
    taker_slip_cap=0.04,
    tp_max_opp_price=0.0,
)


def run_execution_sweep(
    spot_windows: list[LiveWindow],
    book_only_windows: list[LiveWindow],
) -> dict[str, Any]:
    """Run full latency sweep, plateau diagnostics, and paired head-to-head vs Pure-5m-FAK."""
    specs = build_sweep_specs()

    # Screen all configs at realistic (2,3)s strict first, plus (0,0)s and (5,5)s
    screen_rows: list[dict[str, Any]] = []
    spec_map = {s.name: s for s in specs}

    # Evaluate Pure-5m-FAK baselines across all latencies (on 422 spot windows AND all 460 windows)
    pure_baselines: dict[str, Any] = {}
    pure_res_23_422: list[WindowResult] = []
    for base_spec in (PURE_5M_FAK_LIVE, PURE_5M_FAK_HOLD):
        lat_tbl = []
        for lat in LATENCIES:
            res = [simulate_window(w, base_spec, lat[0], lat[1], "strict") for w in spot_windows]
            row = summarize_results(res, base_spec.name, lat)
            if base_spec.name == PURE_5M_FAK_LIVE.name and lat == (2.0, 3.0):
                pure_res_23_422 = res
            bs = bootstrap_roi_and_h2h(res, res, n_draws=5000, seed=42)
            row["p_roi_gt_0"] = bs["p_roi_gt_0"]
            row["roi_ci"] = [bs["roi_ci_lo"], bs["roi_ci_hi"]]
            lat_tbl.append(row)
        # Also evaluate on all 460 windows (422 spot + 38 Dec 7 book-only) at (2,3)s
        all_460 = spot_windows + book_only_windows
        res_460 = [simulate_window(w, base_spec, 2.0, 3.0, "strict") for w in all_460]
        pure_baselines[base_spec.name] = {
            "lat_sweep_422": lat_tbl,
            "all_460_at_2_3s": summarize_results(res_460, base_spec.name + "_460w", (2.0, 3.0)),
        }

    # Screen entire sweep at (0,0)s, (2,3)s, and (5,5)s
    for spec in specs:
        r0 = [simulate_window(w, spec, 0.0, 0.0, "strict") for w in spot_windows]
        r23 = [simulate_window(w, spec, 2.0, 3.0, "strict") for w in spot_windows]
        r55 = [simulate_window(w, spec, 5.0, 5.0, "strict") for w in spot_windows]
        m0 = summarize_results(r0, spec.name, (0.0, 0.0))
        m23 = summarize_results(r23, spec.name, (2.0, 3.0))
        m55 = summarize_results(r55, spec.name, (5.0, 5.0))
        screen_rows.append(
            {
                "name": spec.name,
                "exec_mode": spec.exec_mode,
                "model_kind": spec.model_kind,
                "band": f"[{spec.entry_min_price:.2f},{spec.entry_max_price:.2f}]",
                "timing": f"{int(spec.entry_start_sec)}-{int(300 - spec.entry_cutoff_sec)}s",
                "min_ev_c": round(spec.min_ev * 100.0, 1),
                "tp": spec.tp_max_opp_price,
                "n_23": m23["n_traded"],
                "wr_23": m23["wr_pct"],
                "avg_entry_23": m23["avg_entry"],
                "rr_23": m23["win_loss_rr"],
                "pnl_0": m0["pnl"],
                "roi_0": m0["roi_pct"],
                "pnl_23": m23["pnl"],
                "roi_23": m23["roi_pct"],
                "dd_23": m23["max_dd"],
                "sh_23": m23["sharpe"],
                "sess_23": m23["sess_pos"],
                "pnl_55": m55["pnl"],
                "roi_55": m55["roi_pct"],
                "sess_55": m55["sess_pos"],
                "adv_23": m23["adv_pct"],
                "per_sess_23": m23["per_sess"],
            }
        )

    # Plateau survival statistics by family (requiring >= 30 trades at (2,3)s)
    families = [
        (
            "M2_FAK_lowcost_50_85",
            lambda r: r["name"].startswith("M2_FAK_") and r["band"] != "[0.70,0.90]",
        ),
        ("M2_FAK_70_90", lambda r: r["name"].startswith("M2_FAK_") and r["band"] == "[0.70,0.90]"),
        (
            "M2_MK15_lowcost_50_85",
            lambda r: r["name"].startswith("M2_MK15_") and r["band"] != "[0.70,0.90]",
        ),
        (
            "M2_MK15_70_90",
            lambda r: r["name"].startswith("M2_MK15_") and r["band"] == "[0.70,0.90]",
        ),
        ("M1_FAK_lowcost", lambda r: r["name"].startswith("M1_FAK_")),
        ("M0_twap_FAK_lowcost", lambda r: r["name"].startswith("M0_twap_FAK_")),
        ("CLOB_MR_FAK_lowcost", lambda r: r["name"].startswith("CLOB_MR_FAK_")),
        ("CLOB_MR_MK15_lowcost", lambda r: r["name"].startswith("CLOB_MR_MK15_")),
        (
            "PureCtrl_FAK_lowcost",
            lambda r: r["name"].startswith("PureCtrl_FAK_") and r["band"] != "[0.70,0.90]",
        ),
    ]
    plateau_summary = []
    for flbl, fn in families:
        sub = [r for r in screen_rows if fn(r)]
        active_sub = [r for r in sub if r["n_23"] >= 30]
        pos_all3 = [r for r in active_sub if r["roi_0"] > 0 and r["roi_23"] > 0 and r["roi_55"] > 0]
        pass_3_4 = [r for r in pos_all3 if r["sess_23"] >= 3 and r["sess_55"] >= 3]
        pass_4_4 = [r for r in pos_all3 if r["sess_23"] == 4 and r["sess_55"] == 4]
        best = max(active_sub, key=lambda r: r["sh_23"]) if active_sub else None
        plateau_summary.append(
            {
                "family": flbl,
                "total_grid": len(sub),
                "n_ge_30": len(active_sub),
                "pos_0_23_55": len(pos_all3),
                "pass_3of4_sess": len(pass_3_4),
                "pass_4of4_sess": len(pass_4_4),
                "best_name": best["name"] if best else None,
                "best_n_23": best["n_23"] if best else 0,
                "best_roi_23": best["roi_23"] if best else 0.0,
                "best_sh_23": best["sh_23"] if best else 0.0,
                "best_sess_23": best["sess_23"] if best else 0,
            }
        )

    # Band x Timing matrix for M2_FAK (edge>=2c, hold) and M2_MK15 (margin>=2c, hold) at (2,3)s
    band_timing_fak = [
        r
        for r in screen_rows
        if r["name"].startswith("M2_FAK_") and r["min_ev_c"] == 2.0 and r["tp"] == 0.0
    ]
    band_timing_mk = [
        r
        for r in screen_rows
        if r["name"].startswith("M2_MK15_") and r["min_ev_c"] == 2.0 and r["tp"] == 0.0
    ]

    # Select top candidates (n >= 30) for full 4-latency + bid_clear + 5,000-draw H2H bootstrap
    selected_names: list[str] = []
    for fn in (
        lambda r: (
            r["name"].startswith("M2_FAK_") and r["band"] != "[0.70,0.90]" and r["n_23"] >= 30
        ),
        lambda r: (
            r["name"].startswith("M2_FAK_") and r["band"] == "[0.70,0.90]" and r["n_23"] >= 30
        ),
        lambda r: (
            r["name"].startswith("M2_MK15_") and r["band"] != "[0.70,0.90]" and r["n_23"] >= 30
        ),
        lambda r: r["name"].startswith("M1_FAK_") and r["n_23"] >= 30,
        lambda r: r["name"].startswith("CLOB_MR_FAK_") and r["n_23"] >= 30,
        lambda r: r["name"].startswith("CLOB_MR_MK15_") and r["n_23"] >= 30,
        lambda r: (
            r["name"].startswith("PureCtrl_FAK_") and r["band"] != "[0.70,0.90]" and r["n_23"] >= 30
        ),
    ):
        sub = [r for r in screen_rows if fn(r)]
        sub.sort(key=lambda r: (r["sess_23"], r["sh_23"]), reverse=True)
        for cand in sub[:2]:
            if cand["name"] not in selected_names:
                selected_names.append(cand["name"])

    # Include canonical M2_FAK [0.50,0.85] t60_240 e20m hold/tp04 even if negative
    for must in (
        "M2_FAK_50_85_t60_240_e20m_hold",
        "M2_FAK_50_85_t60_240_e20m_tp04",
        "M2_FAK_65_85_t60_240_e20m_hold",
        "M2_FAK_50_70_t0_60_e20m_hold",
        "M2_MK15_50_85_t60_240_m20m_hold",
    ):
        if must in spec_map and must not in selected_names:
            selected_names.append(must)

    detailed_candidates = []
    for cname in selected_names:
        spec = spec_map[cname]
        lat_rows = []
        res_23_s: list[WindowResult] = []
        for lat in LATENCIES:
            res = [simulate_window(w, spec, lat[0], lat[1], "strict") for w in spot_windows]
            if lat == (2.0, 3.0):
                res_23_s = res
            lat_rows.append(summarize_results(res, cname, lat))
        res_23_bc = [simulate_window(w, spec, 2.0, 3.0, "bid_clear") for w in spot_windows]
        bs = bootstrap_roi_and_h2h(res_23_s, pure_res_23_422, n_draws=5000, seed=42)

        # Portfolio complementarity: Pure-5m-FAK + candidate on orthogonal windows
        ortho_pnl = sum(
            r_c.net_pnl
            for r_c, r_p in zip(res_23_s, pure_res_23_422, strict=True)
            if r_c.traded and not r_p.traded
        )
        ortho_cost = sum(
            r_c.total_cost
            for r_c, r_p in zip(res_23_s, pure_res_23_422, strict=True)
            if r_c.traded and not r_p.traded
        )
        ortho_n = sum(
            1
            for r_c, r_p in zip(res_23_s, pure_res_23_422, strict=True)
            if r_c.traded and not r_p.traded
        )
        # Also test fair_cap_fak=False sensitivity for taker_fak candidates
        uncapped_23: dict[str, Any] | None = None
        if spec.exec_mode == "taker_fak":
            spec_uc = StrategySpec(
                name=cname + "_uncapped",
                exec_mode=spec.exec_mode,
                model_kind=spec.model_kind,
                entry_start_sec=spec.entry_start_sec,
                entry_cutoff_sec=spec.entry_cutoff_sec,
                entry_min_price=spec.entry_min_price,
                entry_max_price=spec.entry_max_price,
                min_ev=spec.min_ev,
                max_spread=spec.max_spread,
                max_lead_flips=spec.max_lead_flips,
                taker_slip_cap=spec.taker_slip_cap,
                fair_cap_fak=False,
                tp_max_opp_price=spec.tp_max_opp_price,
            )
            res_uc = [simulate_window(w, spec_uc, 2.0, 3.0, "strict") for w in spot_windows]
            uncapped_23 = summarize_results(res_uc, spec_uc.name, (2.0, 3.0))

        up_r = [r for r in res_23_s if r.traded and r.side == "Up"]
        dn_r = [r for r in res_23_s if r.traded and r.side == "Down"]
        up_roi = sum(r.net_pnl for r in up_r) / max(sum(r.total_cost for r in up_r), 1e-9) * 100.0
        dn_roi = sum(r.net_pnl for r in dn_r) / max(sum(r.total_cost for r in dn_r), 1e-9) * 100.0

        detailed_candidates.append(
            {
                "name": cname,
                "lat_sweep": lat_rows,
                "bid_clear_2_3s": summarize_results(res_23_bc, cname, (2.0, 3.0)),
                "uncapped_fak_2_3s": uncapped_23,
                "side_symmetry_2_3s": {
                    "up_n": len(up_r),
                    "up_roi_pct": round(up_roi, 2),
                    "dn_n": len(dn_r),
                    "dn_roi_pct": round(dn_roi, 2),
                },
                "bootstrap_2_3s": bs,
                "orthogonal_to_pure_2_3s": {
                    "n": ortho_n,
                    "pnl": round(ortho_pnl, 2),
                    "roi_pct": round(
                        (ortho_pnl / ortho_cost * 100.0) if ortho_cost > 0 else 0.0, 2
                    ),
                },
            }
        )

    # Future-ask EV decay table on [0.50, 0.85] (0s..15s) to prove structural vs lag edge
    fa_rows = []
    for w in spot_windows:
        y_u = 1.0 if w.winner == "Up" else 0.0
        t_rels = [tk.t_rel for tk in w.ticks]
        for cp in (15, 30, 45, 60, 90, 120, 150, 180, 210):
            pos = bisect.bisect_left(t_rels, float(cp))
            if pos >= len(w.ticks) or abs(w.ticks[pos].t_rel - cp) > 3.0:
                continue
            tk = w.ticks[pos]
            if not (0.0 < tk.up_bid < tk.up_ask < 1.0 and 0.0 < tk.dn_bid < tk.dn_ask < 1.0):
                continue
            eu = tk.p_m2 - (tk.up_ask + float(taker_fee_unit(tk.up_ask)))
            ed = (1.0 - tk.p_m2) - (tk.dn_ask + float(taker_fee_unit(tk.dn_ask)))
            sd = "Up" if eu >= ed else "Down"
            e0 = eu if sd == "Up" else ed
            a0 = tk.up_ask if sd == "Up" else tk.dn_ask
            if not (0.50 <= a0 <= 0.85 and e0 >= 0.02):
                continue
            p_m5 = bisect.bisect_left(t_rels, tk.t_rel - 5.0)
            df5 = abs(tk.p_m2 - w.ticks[p_m5].p_m2) if p_m5 < pos else 0.0
            ys = y_u if sd == "Up" else (1.0 - y_u)
            rec_f: dict[str, Any] = {
                "is_dec7": w.session == "S4_Dec7",
                "cp": cp,
                "df5": df5,
                "ys": ys,
            }
            for d_sec in (0, 1, 2, 3, 5, 10, 15):
                pdi = bisect.bisect_left(t_rels, tk.t_rel + d_sec)
                if pdi < len(w.ticks) and abs(w.ticks[pdi].t_rel - (tk.t_rel + d_sec)) <= 3.0:
                    ad = w.ticks[pdi].up_ask if sd == "Up" else w.ticks[pdi].dn_ask
                    rec_f[f"ev_{d_sec}s"] = ys - (ad + float(taker_fee_unit(ad)))
                else:
                    rec_f[f"ev_{d_sec}s"] = float("nan")
            fa_rows.append(rec_f)
    fa_df = pd.DataFrame(fa_rows)
    future_ask_decay = []
    for slbl, ssub in [
        ("ALL (M2 edge >= +2c)", fa_df),
        ("QUIET 5s (|dFair_5s| < 2c)", fa_df[fa_df["df5"] < 0.02]),
        ("SHOCK 5s (|dFair_5s| >= 2c)", fa_df[fa_df["df5"] >= 0.02]),
        ("NOV 29-30 ONLY", fa_df[~fa_df["is_dec7"]]),
        ("DEC 7 ONLY", fa_df[fa_df["is_dec7"]]),
        ("EARLY (cp <= 60s)", fa_df[fa_df["cp"] <= 60]),
        ("MID/LATE (cp >= 90s)", fa_df[fa_df["cp"] >= 90]),
    ]:
        if len(ssub):
            future_ask_decay.append(
                {
                    "slice": slbl,
                    "n": len(ssub),
                    "wr_pct": round(float(ssub["ys"].mean()) * 100.0, 1),
                    **{
                        f"ev_{d_sec}s_c": round(float(ssub[f"ev_{d_sec}s"].mean()) * 100.0, 2)
                        for d_sec in (0, 1, 2, 3, 5, 10, 15)
                    },
                }
            )

    return {
        "n_configs_screened": len(specs),
        "pure_baselines": pure_baselines,
        "plateau_summary": plateau_summary,
        "band_timing_fak_e2c": band_timing_fak,
        "band_timing_mk_m2c": band_timing_mk,
        "detailed_candidates": detailed_candidates,
        "future_ask_decay": future_ask_decay,
    }


# =============================================================================
# MAIN CLI
# =============================================================================


def print_summary(out: dict[str, Any]) -> None:
    print("\n" + "=" * 88)
    print("BTC 5m SPOT-AUGMENTED FAIR-VALUE & LOW-COST (0.50-0.85) TIMING LAB")
    print("=" * 88)

    inv = out["inventory"]
    print(
        f"Live Tape Inventory: {inv['n_spot_windows']} exact 1s-spot windows "
        f"(Nov={inv['n_nov_spot']}, Dec7_1s={inv['n_dec7_1s_spot']}; "
        f"+ {inv['n_dec7_book_only']} Dec7 book-only) | Sessions={inv['session_counts']} | "
        f"PK 1s->Ex ratio={inv['pk_1s_to_exchange_ratio']}"
    )

    m = out["exp1_microstructure"]
    print("\n--- EXP 1: LIVE 5m CLOB MICROSTRUCTURE VS SPOT ---")
    print("IV/RV by tau:")
    for r in m["iv_by_tau"]:
        print(
            f"  {r['tau_band']} n={r['n']:5d} | IV_raw={r['iv_raw_med']:5.2f} "
            f"IV_twap={r['iv_twap_med']:5.2f} RV60={r['rv60_med']:5.2f} | "
            f"IV/RV raw={r['iv_rv_raw']:.3f} twap={r['iv_rv_twap']:.3f} "
            f"(Nov={r['nov_iv_rv_twap']:.3f} Dec7={r['dec7_iv_rv_twap']:.3f})"
        )
    print(f"1s Distributed Lag (n={m['dl_n']}) betas [0..8s]: {m['dl_betas_0_to_8s']}")
    print(f"1s Cumulative Impulse         [0..8s]: {m['dl_cum_0_to_8s']}")
    print(f"Shock Impulse (|dFair_1s|>=2c, n={m['shock_n']}): {m['shock_summary']}")

    c2 = out["exp2_2yr_calibration"]
    print(
        f"\n--- EXP 2A: 2-YEAR 5m CALIBRATION (Train={c2['n_train_windows']}w, "
        f"OOS={c2['n_oos_windows']}w, TWAP==Close {c2['twap_vs_close_agreement_pct']:.2f}%) ---"
    )
    print(
        f"HAR-Merton params: q_jump={c2['q_jump']}, s_jump={c2['s_jump']}, "
        f"beta_mr_price={c2['beta_mr_price']}, min_var_tr={c2['min_var_ratio_train']}"
    )
    for r in c2["ablation"]:
        print(
            f"  {r['model']:36s} | OOS Brier={r['oos_brier']:.5f} LL={r['oos_ll']:.5f} "
            f"ECE={r['oos_ece']:.5f} [50-85={r['oos_brier_50_85']:.5f}] DM={r['oos_dm_t']:+6.2f}"
        )

    lc = out["exp2_live_vs_clob"]
    print(
        f"\n--- EXP 2B: REAL POLYMARKET 5m TAPE — MODELS VS LIVE CLOB (n={lc['n_checkpoints']}) ---"
    )
    for r in lc["model_vs_clob"]:
        print(
            f"  {r['model']:36s} | All B={r['all_brier']:.5f} LL={r['all_ll']:.5f} "
            f"DM={r['dm_brier_vs_clob']:+5.2f} | [50-85] B={r['low_50_85_brier']:.5f} "
            f"DM={r['low_dm_brier_vs_clob']:+5.2f} | "
            f"Nov={r['nov_brier']:.5f} D7={r['dec7_brier']:.5f}"
        )
    print("M2 Edge Buckets on [0.50, 0.85] Live Tape (Vol-Lag Check):")
    for r in lc["m2_edge_buckets_50_85"]:
        print(
            f"  {r['m2_edge_bucket']:11s} n={r['n']:4d} | P_emp={r['p_emp_pct']:5.1f}% "
            f"P_m2={r['p_m2_pct']:5.1f}% ask_eff={r['ask_eff_c']:5.2f}c | "
            f"TakerEV={r['taker_ev_c']:+6.2f}c MakerEV={r['maker_ev_c']:+6.2f}c"
        )

    sw = out["exp3_4_execution"]
    print(f"\n--- EXP 3 & 4: ZERO-MICRO-CANCEL SWEEP ({sw['n_configs_screened']} configs) ---")
    for bname, bdata in sw["pure_baselines"].items():
        r23 = [r for r in bdata["lat_sweep_422"] if r["lat"] == "(2,3)s"][0]
        print(
            f"  BASELINE {bname:30s} @(2,3)s: n={r23['n_traded']:3d} WR={r23['wr_pct']:5.1f}% "
            f"Px={r23['avg_entry']:.3f} PnL=${r23['pnl']:+6.2f} ROI={r23['roi_pct']:+6.2f}% "
            f"DD=${r23['max_dd']:5.2f} Sh={r23['sharpe']:+5.2f} Sess={r23['sess_pos']}/4 "
            f"P(>0)={r23['p_roi_gt_0']:.1f}%"
        )
    print("Plateau Survival by Family:")
    for r in sw["plateau_summary"]:
        print(
            f"  {r['family']:24s} g={r['total_grid']:3d} n>=30:{r['n_ge_30']:3d} "
            f"pos3:{r['pos_0_23_55']:3d} 3/4:{r['pass_3of4_sess']:2d} "
            f"4/4:{r['pass_4of4_sess']:2d} | best={r['best_name']} "
            f"(n={r['best_n_23']}, ROI={r['best_roi_23']:+.2f}%, Sh={r['best_sh_23']:+.2f})"
        )
    print("Top Detailed Candidates @(2,3)s strict vs Pure-5m-FAK:")
    for c in sw["detailed_candidates"]:
        r23 = [x for x in c["lat_sweep"] if x["lat"] == "(2,3)s"][0]
        r55 = [x for x in c["lat_sweep"] if x["lat"] == "(5,5)s"][0]
        bs = c["bootstrap_2_3s"]
        og = c["orthogonal_to_pure_2_3s"]
        print(
            f"  {c['name']:36s} | n={r23['n_traded']:3d} WR={r23['wr_pct']:5.1f}% "
            f"Px={r23['avg_entry']:.3f} RR={r23['win_loss_rr']:4.2f} | "
            f"ROI 2-3s={r23['roi_pct']:+6.2f}% 5-5s={r55['roi_pct']:+6.2f}% "
            f"PnL=${r23['pnl']:+6.2f} DD=${r23['max_dd']:5.2f} Sh={r23['sharpe']:+5.2f} "
            f"S={r23['sess_pos']}/4 P(>0)={bs['p_roi_gt_0']:5.1f}% "
            f"P(bt)={bs['p_beat_base_pnl']:5.1f}% Ortho(n={og['n']},ROI={og['roi_pct']:+.2f}%)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="BTC 5m Spot-Augmented Fair-Value & Timing Lab")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    t0 = time.time()
    panel = load_2yr_5m_panel()
    fitted, diag_2yr = fit_and_eval_2yr_5m(panel)
    spot_windows, book_only_windows, inv = load_all_live_5m_windows(panel, fitted)
    exp1 = analyze_live_5m_microstructure(spot_windows)
    exp2_live = evaluate_models_vs_clob_on_live_tape(spot_windows)
    exp3_4 = run_execution_sweep(spot_windows, book_only_windows)

    out = {
        "runtime_sec": round(time.time() - t0, 2),
        "inventory": inv,
        "exp1_microstructure": exp1,
        "exp2_2yr_calibration": diag_2yr,
        "exp2_live_vs_clob": exp2_live,
        "exp3_4_execution": exp3_4,
    }
    print_summary(out)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2))
        print(f"\nSaved full JSON results to {args.out_json} (runtime {out['runtime_sec']}s)")


if __name__ == "__main__":
    main()
