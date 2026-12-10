#!/usr/bin/env python3
"""Macro/Intel Factor Discovery, 15m/1h/4h Horizon Alpha, and Optimal Kelly/Edge Sizing Lab.

Reproducible, strictly zero-lookahead research pipeline operating on the frozen
PostgreSQL snapshot ``data/research/pg_snapshot_20261210/``:

1. Market Intel Predictive Power Audit (zero-lookahead backward asof <= 180s):
   - Window-start & mid-window residualized IC, win-rate lift, and EV lift on BTC 5m/15m/1h.
   - Regime & volatility filter separation on ConvexRev (5m/15m) and HAR-MR (1h) entries,
     validated on strict chronological 60/40 train/test split + live fills audit.
2. 15m / 1h / 4h Deep Alpha & Fair-Value Calibration:
   - Brier / Log-Loss / ECE comparison across volatility estimators, CDF tails, and
     train-fitted Intel drift tilts.
   - Realistic latency (L500, L1500, L3000) and exact taker fee ``qty * 0.05 * p * (1 - p)``
     strategy evaluation including profit-lock (Buy-Opposite + MERGE) and early bid exit.
3. Maximum-Profit Sizing & Compounding Engine:
   - Binary Kelly mathematics (underdog vs favorite sizing distortion under flat shares).
   - Chronological replay + 5,000-path 6h-block bootstrap 30-day compounding at $100 and $200
     with Polymarket ``min_order_shares = 5``, L1 ``ask_sz`` caps, concurrent collateral lock,
     edge-uncertainty haircut, conviction tiers, and CPPI drawdown brake.

Run with:
    uv run python scripts/research_max_profit_macro_lab.py
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Allow importing exact production math from src/poly_mm
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from poly_mm.har_mr_1h import (
    Closed1mBar,
    HarMr1hTracker,
    eff_tau_min,
    merton_cdf,
    norm_cdf,
)
from poly_mm.intel import student_t_cdf_df12

DATA_DIR = REPO_ROOT / "data" / "research" / "pg_snapshot_20261210"
TAKER_THETA = 0.05
TAKER_THETA_1H_LIVE = 0.01
INTEL_STALE_MS = 180_000
MIN_ORDER_SHARES = 5.0
DEFAULT_FALLBACK_ASK_SZ = 50.0  # Conservative L1 cap when ask_sz is NaN in tape

INTEL_DIR_FEATURES: tuple[str, ...] = (
    "spot_ofi_5m",
    "spot_ofi_15m",
    "spot_ofi_1h",
    "perp_ofi_5m",
    "perp_ofi_15m",
    "perp_spot_basis_bps",
    "dbasis_5m_bps",
    "coinbase_prem_bps",
    "cb_prem_z_4h",
    "btc_ret_5m_bps",
)

INTEL_REGIME_FEATURES: tuple[str, ...] = (
    "iv_rv60_ratio",
    "dvol_pct",
    "dvol_1m_bps",
    "spot_rv_60m_bps",
)


# ---------------------------------------------------------------------------
# Pure math / statistics helpers (zero scipy dependency)
# ---------------------------------------------------------------------------


def eff_taker_ask(ask: float, theta: float = TAKER_THETA) -> float:
    if ask <= 0.0:
        return 0.0
    return min(0.999, ask + theta * ask * (1.0 - ask))


def taker_fee_per_share(ask: float, theta: float = TAKER_THETA) -> float:
    return theta * ask * (1.0 - ask)


def _student_t_two_sided_p(t_abs: float, df: int) -> float:
    """Accurate two-sided Student-t p-value via numerical Simpson integration / normal tail."""
    if not math.isfinite(t_abs):
        return 0.0
    if df <= 0:
        return 1.0
    if df >= 120:
        return math.erfc(t_abs / math.sqrt(2.0))
    # Regularized incomplete beta I_{df / (df + t^2)}(df/2, 1/2) via Lentz continued fraction
    x = df / (df + t_abs * t_abs)
    a = 0.5 * df
    b = 0.5
    return _reg_inc_beta(x, a, b)


def _reg_inc_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - lbeta)
    if x < (a + 1.0) / (a + b + 2.0):
        return min(1.0, max(0.0, front * _betacf(a, b, x) / a))
    return min(1.0, max(0.0, 1.0 - front * _betacf(b, a, 1.0 - x) / b))


def _betacf(a: float, b: float, x: float) -> float:
    max_iter = 200
    eps = 3e-12
    fpmin = 1e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def spearman_stats(x: np.ndarray | pd.Series, y: np.ndarray | pd.Series) -> tuple[float, float, int]:
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[mask], ya[mask]
    n = len(xa)
    if n < 6:
        return float("nan"), float("nan"), n
    rx = pd.Series(xa).rank().to_numpy(dtype=float, copy=True)
    ry = pd.Series(ya).rank().to_numpy(dtype=float, copy=True)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    den = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    if den <= 1e-12:
        return 0.0, 1.0, n
    rho = max(-0.999999, min(0.999999, float((rx * ry).sum() / den)))
    t_val = abs(rho) * math.sqrt((n - 2) / max(1e-12, 1.0 - rho * rho))
    pval = _student_t_two_sided_p(t_val, n - 2)
    return rho, pval, n


def utc_session_from_sec(ts_sec: int | float) -> str:
    hr = int((int(ts_sec) // 3600) % 24)
    if 0 <= hr < 8:
        return "Asia(00-08)"
    if 8 <= hr < 14:
        return "EU(08-14)"
    if 14 <= hr < 21:
        return "US(14-21)"
    return "LateUS(21-24)"


def brier_logloss_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> tuple[float, float, float]:
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    ya = np.asarray(y, dtype=float)
    mask = np.isfinite(p) & np.isfinite(ya)
    p, ya = p[mask], ya[mask]
    if len(p) == 0:
        return float("nan"), float("nan"), float("nan")
    brier = float(np.mean((p - ya) ** 2))
    ll = float(-np.mean(ya * np.log(p) + (1.0 - ya) * np.log(1.0 - p)))
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(m):
            ece += (np.sum(m) / len(p)) * abs(float(np.mean(p[m])) - float(np.mean(ya[m])))
    return brier, ll, float(ece)


def binary_kelly_f(q: float, c_eff: float) -> float:
    if c_eff >= 0.999 or q <= c_eff:
        return 0.0
    return max(0.0, (q - c_eff) / (1.0 - c_eff))


# ---------------------------------------------------------------------------
# 0. Canonical Zero-Lookahead Data Loader & Causal 1m Bar Builder
# ---------------------------------------------------------------------------


@dataclass
class CanonicalData:
    intel: pd.DataFrame
    wr: pd.DataFrame
    fills: pd.DataFrame
    spot_1m: pd.DataFrame
    har_tracker: HarMr1hTracker
    horizon_ticks: dict[int, pd.DataFrame]
    horizon_windows: dict[int, pd.DataFrame]


def build_causal_1m_bars(spot_stream: pd.DataFrame, intel: pd.DataFrame) -> tuple[pd.DataFrame, HarMr1hTracker]:
    """Synthesize strictly causal 1m OHLC bars from global BTC spot ticks + intel closes."""
    s = spot_stream[["ts_ms", "btc_mid"]].copy()
    s["open_ms"] = (s["ts_ms"] // 60_000) * 60_000
    bars = (
        s.groupby("open_ms", sort=True)["btc_mid"]
        .agg(open="first", high="max", low="min", close="last", n_ticks="count")
        .reset_index()
    )
    bars["close_ms"] = bars["open_ms"] + 60_000

    # Also fill any minute gaps from intel_snapshots spot_close (strictly causal)
    intel_1m = intel[["ts_ms", "spot_close"]].copy()
    intel_1m["open_ms"] = (intel_1m["ts_ms"] // 60_000) * 60_000
    ib = (
        intel_1m.groupby("open_ms", sort=True)["spot_close"]
        .agg(open="first", high="max", low="min", close="last")
        .reset_index()
    )
    ib["close_ms"] = ib["open_ms"] + 60_000
    ib["n_ticks"] = 1

    existing = set(bars["open_ms"].tolist())
    missing = ib[~ib["open_ms"].isin(existing)]
    if len(missing) > 0:
        bars = pd.concat([bars, missing], ignore_index=True).sort_values("open_ms").reset_index(drop=True)

    # Seed production HarMr1hTracker
    tracker = HarMr1hTracker()
    closed_bars = [
        Closed1mBar(
            open_ms=int(r.open_ms),
            open=float(r.open),
            high=float(r.high),
            low=float(r.low),
            close=float(r.close),
        )
        for r in bars.itertuples(index=False)
    ]
    tracker.seed_closed_1m_bars(closed_bars)

    # Compute strictly causal per-minute features at bar close_ms
    closes = bars["close"].to_numpy(dtype=float)
    n = len(closes)
    log_r = np.zeros(n, dtype=float)
    log_r[1:] = np.log(closes[1:] / closes[:-1])
    rv15 = np.full(n, np.nan)
    rv60 = np.full(n, np.nan)
    vr5 = np.full(n, np.nan)
    er30 = np.full(n, np.nan)
    har_sig = np.full(n, np.nan)

    for i in range(n):
        if i >= 6:
            sl = log_r[max(1, i - 14) : i + 1]
            rv15[i] = float(np.sqrt(np.mean(sl * sl)) * 1e4)
        if i >= 16:
            sl = log_r[max(1, i - 59) : i + 1]
            var1 = float(np.mean(sl * sl))
            rv60[i] = math.sqrt(max(var1, 1e-12)) * 1e4
            if i >= 20 and var1 > 1e-12:
                i0 = max(5, i - 55)
                r5 = np.log(closes[i0 : i + 1] / closes[i0 - 5 : i - 4])
                if len(r5) >= 10:
                    vr5[i] = float(np.mean(r5 * r5)) / (5.0 * var1)
        if i >= 30:
            path = float(np.sum(np.abs(log_r[i - 29 : i + 1])))
            net = abs(math.log(closes[i] / closes[i - 30]))
            er30[i] = max(0.0, min(1.0, net / path)) if path > 1e-12 else 0.0
        if i >= 15:
            ts_ns = int(bars.iloc[i]["close_ms"]) * 1_000_000
            har_sig[i] = tracker.estimate_sigma_1m_bps(ts_ns)

    bars["rv_15m_bps"] = rv15
    bars["rv_60m_bps"] = rv60
    bars["vr_5m"] = vr5
    bars["er_30m"] = er30
    bars["har_sigma_1m_bps"] = har_sig
    return bars, tracker


def load_canonical_btc_data() -> CanonicalData:
    intel = pd.read_csv(DATA_DIR / "intel_snapshots.csv.gz").sort_values("ts_ms").reset_index(drop=True)
    tape = pd.read_csv(DATA_DIR / "market_tape.csv.gz")
    wr = pd.read_csv(DATA_DIR / "window_results.csv.gz")
    fills = pd.read_csv(DATA_DIR / "fills.csv.gz")

    btc_tape = tape[tape["symbol"] == "BTC"].copy()
    # Global BTC spot stream (strictly causal)
    spot_stream = (
        btc_tape.dropna(subset=["btc_mid"])[["ts_ms", "btc_mid"]]
        .sort_values("ts_ms")
        .drop_duplicates("ts_ms", keep="last")
        .reset_index(drop=True)
    )
    # Precompute 10s backward spot return on global stream
    spot_10s = spot_stream[["ts_ms", "btc_mid"]].rename(columns={"btc_mid": "btc_mid_10s_ago"}).copy()
    spot_10s["ts_ms"] = spot_10s["ts_ms"] + 10_000
    spot_with_imp = pd.merge_asof(
        spot_stream,
        spot_10s,
        on="ts_ms",
        direction="backward",
        tolerance=5_000,
    )
    spot_with_imp["impulse_10s_up_bps"] = (
        np.log(spot_with_imp["btc_mid"] / spot_with_imp["btc_mid_10s_ago"]) * 1e4
    )

    spot_1m, har_tracker = build_causal_1m_bars(spot_stream, intel)
    bar_cols = ["close_ms", "rv_15m_bps", "rv_60m_bps", "vr_5m", "er_30m", "har_sigma_1m_bps"]
    bars_for_join = spot_1m[bar_cols].rename(columns={"close_ms": "ts_ms"}).sort_values("ts_ms")

    # Winners & window_results open price
    wr_btc = wr[wr["symbol"] == "BTC"].dropna(subset=["winner"])
    wmap = (
        wr_btc.groupby(["interval_mins", "condition_id"])
        .agg(
            winner=("winner", lambda s: s.mode().iloc[0]),
            wr_spot_open=("spot_open", "median"),
            wr_spot_close=("spot_close", "median"),
        )
        .reset_index()
    )

    intel_cols = [
        "ts_ms",
        "spot_close",
        "perp_close",
        "coinbase_close",
        "spot_rv_60m_bps",
        "btc_ret_5m_bps",
        "spot_ofi_5m",
        "spot_ofi_15m",
        "spot_ofi_1h",
        "perp_ofi_5m",
        "perp_ofi_15m",
        "perp_spot_basis_bps",
        "dbasis_5m_bps",
        "dvol_pct",
        "dvol_1m_bps",
        "iv_rv60_ratio",
        "coinbase_prem_bps",
        "cb_prem_z_4h",
    ]
    intel_join = intel[intel_cols].copy()
    intel_join["intel_ts_ms"] = intel_join["ts_ms"]

    horizon_ticks: dict[int, pd.DataFrame] = {}
    horizon_windows: dict[int, pd.DataFrame] = {}

    for iv in (5, 15, 60, 240):
        sub = btc_tape[btc_tape["interval_mins"] == iv].copy()
        # Keep only valid two-sided book ticks
        valid = (
            (sub["up_bid"] > 0.0)
            & (sub["up_ask"] > sub["up_bid"])
            & (sub["up_ask"] < 1.0)
            & (sub["dn_bid"] > 0.0)
            & (sub["dn_ask"] > sub["dn_bid"])
            & (sub["dn_ask"] < 1.0)
        )
        sub = sub[valid].copy()

        # Deduplicate across strategies recording same condition_id within 400ms bucket,
        # preferring rows that have L1 sizes + btc_mid + spot_open
        sub["has_sz"] = sub["up_ask_sz"].notna().astype(int) + sub["dn_ask_sz"].notna().astype(int)
        sub["has_spot"] = sub["btc_mid"].notna().astype(int)
        sub["has_open"] = sub["spot_open"].notna().astype(int)
        sub["bucket"] = sub["ts_ms"] // 400
        sub = (
            sub.sort_values(
                ["condition_id", "bucket", "has_sz", "has_spot", "has_open", "ts_ms"],
                ascending=[True, True, False, False, False, True],
            )
            .drop_duplicates(["condition_id", "bucket"], keep="first")
            .drop(columns=["has_sz", "has_spot", "has_open", "bucket"])
        )

        # Merge winners
        wm = wmap[wmap["interval_mins"] == iv][["condition_id", "winner", "wr_spot_open", "wr_spot_close"]]
        sub = sub.merge(wm, on="condition_id", how="inner")

        # Window-level metadata & causal spot_open recovery
        wdf = (
            sub.groupby("condition_id", sort=False)
            .agg(
                window_start_sec=("window_start_sec", "first"),
                window_end_sec=("window_end_sec", "first"),
                winner=("winner", "first"),
                tape_spot_open=("spot_open", "median"),
                wr_spot_open=("wr_spot_open", "first"),
                n_ticks=("ts_ms", "count"),
            )
            .reset_index()
            .sort_values("window_start_sec")
            .reset_index(drop=True)
        )
        # Recover missing spot_open strictly from global spot tick at [w_start, w_start+5s]
        starts = pd.DataFrame(
            {
                "condition_id": wdf["condition_id"],
                "ts_ms": (wdf["window_start_sec"] * 1000).astype("int64"),
            }
        ).sort_values("ts_ms")
        s_open_rec = pd.merge_asof(
            starts,
            spot_stream.rename(columns={"btc_mid": "rec_open"}),
            on="ts_ms",
            direction="forward",
            tolerance=5_000,
        )
        wdf = wdf.merge(s_open_rec[["condition_id", "rec_open"]], on="condition_id", how="left")
        wdf["spot_open_clean"] = (
            wdf["tape_spot_open"].combine_first(wdf["wr_spot_open"]).combine_first(wdf["rec_open"])
        )
        wdf["y_up"] = (wdf["winner"] == "Up").astype(float)
        wdf["utc_hour"] = ((wdf["window_start_sec"] // 3600) % 24).astype(int)
        wdf["session"] = wdf["window_start_sec"].map(utc_session_from_sec)
        # Compute strictly causal Pre-Open MR composite for each window
        wdf["mr_comp"] = [
            har_tracker.compute_pre_open_mr(int(ws) * 1_000_000_000) for ws in wdf["window_start_sec"]
        ]
        # Attach window-start intel (strictly backward <= window_start_ms, tolerance 180s)
        wdf["ts_ms"] = (wdf["window_start_sec"] * 1000).astype("int64")
        wdf = pd.merge_asof(
            wdf.sort_values("ts_ms"),
            intel_join,
            on="ts_ms",
            direction="backward",
            tolerance=INTEL_STALE_MS,
        )
        wdf["intel_age_sec"] = (wdf["ts_ms"] - wdf["intel_ts_ms"]) / 1000.0
        # Attach causal 1m bar regime at window start
        wdf = pd.merge_asof(
            wdf.sort_values("ts_ms"),
            bars_for_join,
            on="ts_ms",
            direction="backward",
            tolerance=120_000,
        )
        wdf = wdf.sort_values("window_start_sec").reset_index(drop=True)
        horizon_windows[iv] = wdf

        # Enrich ticks with clean spot_open, global causal btc_mid, impulse_10s, intel, and 1m bars
        sub = sub.drop(columns=["spot_open", "wr_spot_open", "wr_spot_close", "session"], errors="ignore")
        sub = sub.merge(
            wdf[["condition_id", "spot_open_clean", "y_up", "mr_comp", "utc_hour", "session"]],
            on="condition_id",
            how="inner",
        )
        sub = sub.rename(columns={"spot_open_clean": "spot_open"})
        sub["ts_ms"] = sub["ts_ms"].astype("int64")
        sub = sub.sort_values("ts_ms").reset_index(drop=True)

        # Fill btc_mid and impulse_10s strictly backward <= 3s
        sub = pd.merge_asof(
            sub,
            spot_with_imp[["ts_ms", "btc_mid", "impulse_10s_up_bps"]].rename(
                columns={"btc_mid": "global_btc_mid"}
            ),
            on="ts_ms",
            direction="backward",
            tolerance=3_000,
        )
        sub["btc_mid"] = sub["btc_mid"].combine_first(sub["global_btc_mid"])
        sub = sub.drop(columns=["global_btc_mid"])

        # Backward asof join intel_snapshots (strictly <= tick ts_ms, <= 180s)
        sub = pd.merge_asof(
            sub,
            intel_join,
            on="ts_ms",
            direction="backward",
            tolerance=INTEL_STALE_MS,
        )
        sub["intel_age_sec"] = (sub["ts_ms"] - sub["intel_ts_ms"]) / 1000.0

        # Backward asof join causal 1m bar stats
        sub = pd.merge_asof(
            sub,
            bars_for_join,
            on="ts_ms",
            direction="backward",
            tolerance=120_000,
        )

        # Derived tick features
        dur_sec = float(iv * 60)
        sub["t_rel"] = (sub["ts_ms"] / 1000.0) - sub["window_start_sec"]
        sub["tau_sec"] = np.maximum(0.0, sub["window_end_sec"] - (sub["ts_ms"] / 1000.0))
        sub["dist_up_bps"] = np.where(
            (sub["btc_mid"] > 0) & (sub["spot_open"] > 0),
            np.log(sub["btc_mid"] / sub["spot_open"]) * 1e4,
            np.nan,
        )
        sub["up_spread"] = sub["up_ask"] - sub["up_bid"]
        sub["dn_spread"] = sub["dn_ask"] - sub["dn_bid"]
        sub["comp_desync"] = np.abs(sub["up_bid"] + sub["dn_ask"] - 1.0)
        # Book OBI favoring Up
        up_tot = sub["up_bid_sz"].fillna(0.0) + sub["up_ask_sz"].fillna(0.0)
        dn_tot = sub["dn_bid_sz"].fillna(0.0) + sub["dn_ask_sz"].fillna(0.0)
        up_obi = np.where(up_tot > 1e-9, (sub["up_bid_sz"] - sub["up_ask_sz"]) / up_tot, np.nan)
        dn_obi = np.where(dn_tot > 1e-9, (sub["dn_bid_sz"] - sub["dn_ask_sz"]) / dn_tot, np.nan)
        sub["book_obi_up"] = np.where(
            np.isfinite(up_obi) & np.isfinite(dn_obi),
            0.5 * (up_obi - dn_obi),
            np.where(np.isfinite(up_obi), up_obi, -dn_obi),
        )
        # Keep strictly within window
        sub = sub[(sub["t_rel"] >= 0.0) & (sub["t_rel"] <= dur_sec)].copy()
        sub = sub.sort_values(["condition_id", "ts_ms"]).reset_index(drop=True)
        horizon_ticks[iv] = sub

    return CanonicalData(
        intel=intel,
        wr=wr,
        fills=fills,
        spot_1m=spot_1m,
        har_tracker=har_tracker,
        horizon_ticks=horizon_ticks,
        horizon_windows=horizon_windows,
    )


# ---------------------------------------------------------------------------
# Fair-Value Probability Models (Zero Lookahead)
# ---------------------------------------------------------------------------


def compute_p_up_vectorized(
    df: pd.DataFrame,
    iv: int,
    *,
    vol_mode: str = "har_blend_dvol",
    cdf_mode: str = "t12",
    beta_mr: float = -0.0681,
    drift_weights: dict[str, float] | None = None,
    drift_means: dict[str, float] | None = None,
    drift_stds: dict[str, float] | None = None,
) -> np.ndarray:
    """Compute vectorized strictly causal P(Up) across ticks."""
    dist_bps = df["dist_up_bps"].to_numpy(dtype=float)
    t_rel = df["t_rel"].to_numpy(dtype=float)
    tau_sec = df["tau_sec"].to_numpy(dtype=float)
    dur_sec = float(iv * 60)

    # Volatility estimate in bps/sqrt(min)
    har = df["har_sigma_1m_bps"].to_numpy(dtype=float)
    rv60_bar = df["rv_60m_bps"].to_numpy(dtype=float)
    rv60_int = df["spot_rv_60m_bps"].to_numpy(dtype=float)
    rv60 = np.where(np.isfinite(rv60_int) & (rv60_int > 0.5), rv60_int, rv60_bar)
    dvol = df["dvol_1m_bps"].to_numpy(dtype=float)
    tape_sig = df["sigma_1m_bps"].to_numpy(dtype=float)

    if vol_mode == "tape_sigma":
        sig = np.where(np.isfinite(tape_sig) & (tape_sig > 0.5), tape_sig, 8.0)
    elif vol_mode == "har":
        sig = np.where(np.isfinite(har) & (har > 0.5), har, 8.0)
    elif vol_mode == "rv60":
        sig = np.where(np.isfinite(rv60) & (rv60 > 0.5), rv60, np.where(np.isfinite(har), har, 8.0))
    elif vol_mode == "dvol":
        sig = np.where(np.isfinite(dvol) & (dvol > 0.5), dvol, np.where(np.isfinite(rv60), rv60, 8.0))
    elif vol_mode == "rv60_dvol_65_35":
        base_rv = np.where(np.isfinite(rv60) & (rv60 > 0.5), rv60, np.where(np.isfinite(har), har, 8.0))
        sig = np.where(np.isfinite(dvol) & (dvol > 0.5), 0.65 * base_rv + 0.35 * dvol, base_rv)
    elif vol_mode == "har_rv60floor_dvol25":
        base_h = np.where(np.isfinite(har) & (har > 0.5), har, 8.0)
        floored = np.where(np.isfinite(rv60) & (rv60 > 0.5), np.maximum(base_h, rv60), base_h)
        sig = np.where(
            np.isfinite(dvol) & (dvol > 0.5),
            np.exp(0.75 * np.log(np.maximum(floored, 0.5)) + 0.25 * np.log(dvol)),
            floored,
        )
    else:
        raise ValueError(f"Unknown vol_mode: {vol_mode}")

    sig = np.clip(sig, 2.0, 65.0)

    # Effective remaining time in minutes
    if iv in (60, 240):
        etau = np.array([max(1e-6, eff_tau_min(float(tr), duration_sec=dur_sec)) for tr in t_rel])
    else:
        etau = np.maximum(1e-6, tau_sec / 60.0)

    z = dist_bps / (sig * np.sqrt(etau))

    if abs(beta_mr) > 1e-9 and "mr_comp" in df.columns:
        mr = np.nan_to_num(df["mr_comp"].to_numpy(dtype=float), nan=0.0)
        z = z + beta_mr * mr * np.sqrt(np.minimum(60.0, etau) / 60.0)

    if drift_weights and drift_means and drift_stds:
        scale_t = np.sqrt(np.minimum(dur_sec / 60.0, etau) / (dur_sec / 60.0))
        tilt = np.zeros(len(df), dtype=float)
        for feat, w in drift_weights.items():
            if feat in df.columns and abs(w) > 1e-12:
                vals = df[feat].to_numpy(dtype=float)
                mu = drift_means[feat]
                sd = max(1e-9, drift_stds[feat])
                z_f = np.clip(np.where(np.isfinite(vals), (vals - mu) / sd, 0.0), -3.0, 3.0)
                tilt += w * z_f
        z = z + tilt * scale_t

    if cdf_mode == "normal":
        p = np.array([norm_cdf(float(v)) if math.isfinite(v) else np.nan for v in z])
    elif cdf_mode == "merton":
        p = np.array([merton_cdf(float(v)) if math.isfinite(v) else np.nan for v in z])
    elif cdf_mode == "t12":
        p = np.array([student_t_cdf_df12(float(v)) if math.isfinite(v) else np.nan for v in z])
    else:
        raise ValueError(f"Unknown cdf_mode: {cdf_mode}")
    return np.clip(p, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Latency-Exact Trade Simulator (1 trade per window)
# ---------------------------------------------------------------------------


@dataclass
class SimTrade:
    horizon_mins: int
    condition_id: str
    window_start_sec: int
    window_end_sec: int
    signal_ts_ms: int
    exec_ts_ms: int
    t_rel_sec: float
    side: str
    signal_ask: float
    exec_ask: float
    exec_ask_sz: float
    p_model: float
    ev_signal: float
    ev_exec: float
    won: int
    pnl_per_share: float
    locked_profit: bool
    lock_pair_cost: float
    mode: str
    session: str
    utc_hour: int
    # Intel snapshot values at signal time (zero lookahead)
    iv_rv60_ratio: float
    dvol_pct: float
    spot_rv_60m_bps: float
    sigma_1m_bps: float
    er_30m: float
    vr_5m: float
    spot_ofi_5m: float
    spot_ofi_15m: float
    spot_ofi_1h: float
    perp_ofi_5m: float
    perp_ofi_15m: float
    perp_spot_basis_bps: float
    dbasis_5m_bps: float
    coinbase_prem_bps: float
    cb_prem_z_4h: float
    btc_ret_5m_bps: float
    book_obi_side: float


def simulate_strategy(
    ticks: pd.DataFrame,
    iv: int,
    *,
    mode: str,
    p_up_col: str,
    entry_start_sec: float,
    entry_cutoff_sec: float,
    entry_min_price: float,
    entry_max_price: float,
    min_taker_ev: float,
    max_book_spread: float = 0.04,
    min_p_side: float = 0.0,
    min_impulse_bps: float = 0.0,
    max_vr_5m: float = 99.0,
    max_er_30m: float = 1.0,
    skip_utc_hours: tuple[int, ...] = (),
    skip_sessions: tuple[str, ...] = (),
    # Intel filters (strictly causal)
    max_iv_rv_ratio: float = 0.0,
    min_iv_rv_ratio: float = 0.0,
    max_rv60_bps: float = 0.0,
    min_side_basis_bps: float | None = None,
    min_side_dbasis_bps: float | None = None,
    max_side_perp_ofi_15m: float = 0.0,
    max_side_spot_ofi_15m: float = 0.0,
    min_side_cb_z: float | None = None,
    min_book_obi: float = -1.0,
    # Also add max_taker_ev guard to test adverse-selection cap on underdogs
    max_taker_ev: float = 0.99,
    # Execution & exit parameters
    latency_ms: int = 1500,
    slip_cap: float = 0.03,
    theta: float = TAKER_THETA,
    profit_lock_pair_cost: float | None = None,
    profit_lock_min_tau: float = 30.0,
    early_bid_tp_gain: float | None = None,
) -> tuple[list[SimTrade], int]:
    """Simulate causal 1-entry-per-window execution with exact latency & taker fee."""
    trades: list[SimTrade] = []
    signals_missed = 0
    dur_sec = float(iv * 60)

    for cid, g in ticks.groupby("condition_id", sort=False):
        if len(g) < 3:
            continue
        w_start = int(g["window_start_sec"].iloc[0])
        w_end = int(g["window_end_sec"].iloc[0])
        utc_hr = int(g["utc_hour"].iloc[0])
        sess = str(g["session"].iloc[0])
        if utc_hr in skip_utc_hours or sess in skip_sessions:
            continue
        winner_up = int(g["y_up"].iloc[0])

        ts_arr = g["ts_ms"].to_numpy(dtype=np.int64)
        t_rel_arr = g["t_rel"].to_numpy(dtype=float)
        tau_arr = g["tau_sec"].to_numpy(dtype=float)
        up_bid = g["up_bid"].to_numpy(dtype=float)
        up_ask = g["up_ask"].to_numpy(dtype=float)
        dn_bid = g["dn_bid"].to_numpy(dtype=float)
        dn_ask = g["dn_ask"].to_numpy(dtype=float)
        up_ask_sz = g["up_ask_sz"].to_numpy(dtype=float)
        dn_ask_sz = g["dn_ask_sz"].to_numpy(dtype=float)
        comp_desync = g["comp_desync"].to_numpy(dtype=float)
        p_up = g[p_up_col].to_numpy(dtype=float)
        imp_up = g["impulse_10s_up_bps"].to_numpy(dtype=float)
        vr5 = g["vr_5m"].to_numpy(dtype=float)
        er30 = g["er_30m"].to_numpy(dtype=float)
        iv_rv = g["iv_rv60_ratio"].to_numpy(dtype=float)
        dvol_pct = g["dvol_pct"].to_numpy(dtype=float)
        rv60 = g["spot_rv_60m_bps"].to_numpy(dtype=float)
        sig1m = g["har_sigma_1m_bps"].to_numpy(dtype=float)
        sofi5 = g["spot_ofi_5m"].to_numpy(dtype=float)
        sofi15 = g["spot_ofi_15m"].to_numpy(dtype=float)
        sofi1h = g["spot_ofi_1h"].to_numpy(dtype=float)
        pofi5 = g["perp_ofi_5m"].to_numpy(dtype=float)
        pofi15 = g["perp_ofi_15m"].to_numpy(dtype=float)
        basis = g["perp_spot_basis_bps"].to_numpy(dtype=float)
        dbasis = g["dbasis_5m_bps"].to_numpy(dtype=float)
        cb_prem = g["coinbase_prem_bps"].to_numpy(dtype=float)
        cb_z = g["cb_prem_z_4h"].to_numpy(dtype=float)
        ret5 = g["btc_ret_5m_bps"].to_numpy(dtype=float)
        obi_up = g["book_obi_up"].to_numpy(dtype=float)

        entered = False
        n_rows = len(ts_arr)
        for i in range(n_rows):
            tr = t_rel_arr[i]
            tau = tau_arr[i]
            if tr < entry_start_sec or tau <= entry_cutoff_sec:
                continue
            if comp_desync[i] >= 0.015:
                continue
            pu = p_up[i]
            if not math.isfinite(pu):
                continue

            # Regime gates
            if max_vr_5m < 50.0 and math.isfinite(vr5[i]) and vr5[i] > max_vr_5m:
                continue
            if max_er_30m < 0.999 and math.isfinite(er30[i]) and er30[i] > max_er_30m:
                continue
            if max_iv_rv_ratio > 0.0 and math.isfinite(iv_rv[i]) and iv_rv[i] > max_iv_rv_ratio:
                continue
            if min_iv_rv_ratio > 0.0 and math.isfinite(iv_rv[i]) and iv_rv[i] < min_iv_rv_ratio:
                continue
            if max_rv60_bps > 0.0 and math.isfinite(rv60[i]) and rv60[i] > max_rv60_bps:
                continue

            # Check both Up and Down candidates
            best_cand = None
            for side, ask, bid, p_side, sign in (
                ("Up", up_ask[i], up_bid[i], pu, 1.0),
                ("Down", dn_ask[i], dn_bid[i], 1.0 - pu, -1.0),
            ):
                if ask - bid > max_book_spread + 1e-9:
                    continue
                if ask < entry_min_price - 1e-9 or ask > entry_max_price + 1e-9:
                    continue
                if p_side < min_p_side - 1e-9:
                    continue
                if min_impulse_bps > 0.0:
                    imp_s = sign * imp_up[i] if math.isfinite(imp_up[i]) else -999.0
                    if imp_s < min_impulse_bps:
                        continue
                # Side-signed intel filters
                if min_side_basis_bps is not None and math.isfinite(basis[i]):
                    if sign * basis[i] < min_side_basis_bps:
                        continue
                if min_side_dbasis_bps is not None and math.isfinite(dbasis[i]):
                    if sign * dbasis[i] < min_side_dbasis_bps:
                        continue
                if max_side_perp_ofi_15m > 0.0 and math.isfinite(pofi15[i]):
                    if sign * pofi15[i] > max_side_perp_ofi_15m:
                        continue
                if max_side_spot_ofi_15m > 0.0 and math.isfinite(sofi15[i]):
                    if sign * sofi15[i] > max_side_spot_ofi_15m:
                        continue
                if min_side_cb_z is not None and math.isfinite(cb_z[i]):
                    if sign * cb_z[i] < min_side_cb_z:
                        continue
                obi_s = sign * obi_up[i] if math.isfinite(obi_up[i]) else np.nan
                if min_book_obi > -0.999 and math.isfinite(obi_s) and obi_s < min_book_obi:
                    continue

                c_eff = eff_taker_ask(ask, theta)
                ev = p_side - c_eff
                if min_taker_ev - 1e-9 <= ev <= max_taker_ev + 1e-9:
                    if best_cand is None or ev > best_cand[3]:
                        best_cand = (side, ask, p_side, ev, sign, obi_s)

            if best_cand is None:
                continue

            side, sig_ask, p_side, ev_sig, sign, obi_s = best_cand
            # Latency execution lookup: first tick >= ts_arr[i] + latency_ms
            target_ts = ts_arr[i] + latency_ms
            j = int(np.searchsorted(ts_arr, target_ts, side="left"))
            if j >= n_rows:
                signals_missed += 1
                break
            ex_ask = up_ask[j] if side == "Up" else dn_ask[j]
            ex_sz = up_ask_sz[j] if side == "Up" else dn_ask_sz[j]
            if not math.isfinite(ex_sz) or ex_sz <= 0.0:
                ex_sz = DEFAULT_FALLBACK_ASK_SZ
            if ex_ask > sig_ask + slip_cap + 1e-9 or ex_ask >= 0.99:
                signals_missed += 1
                continue  # FAK rejected; keep watching window

            ex_c_eff = eff_taker_ask(ex_ask, theta)
            ev_ex = p_side - ex_c_eff
            won = 1 if ((side == "Up" and winner_up == 1) or (side == "Down" and winner_up == 0)) else 0

            # Optional Profit-Lock (Buy-Opposite + MERGE, 100% Buy-Only) or Early Bid Exit
            locked = False
            lock_cost = 0.0
            pnl_ps = (1.0 if won else 0.0) - ex_c_eff

            if profit_lock_pair_cost is not None:
                opp_asks = dn_ask if side == "Up" else up_ask
                for k in range(j + 1, n_rows):
                    if tau_arr[k] < profit_lock_min_tau:
                        break
                    opp_c = eff_taker_ask(opp_asks[k], theta)
                    pair_c = ex_c_eff + opp_c
                    if pair_c <= profit_lock_pair_cost:
                        # Latency on lock leg too
                        lk = int(np.searchsorted(ts_arr, ts_arr[k] + latency_ms, side="left"))
                        if lk < n_rows:
                            opp_c_ex = eff_taker_ask(opp_asks[lk], theta)
                            if ex_c_eff + opp_c_ex <= profit_lock_pair_cost + 0.02:
                                locked = True
                                lock_cost = ex_c_eff + opp_c_ex
                                pnl_ps = 1.0 - lock_cost
                                break
            elif early_bid_tp_gain is not None:
                own_bids = up_bid if side == "Up" else dn_bid
                for k in range(j + 1, n_rows):
                    if tau_arr[k] < profit_lock_min_tau:
                        break
                    if own_bids[k] - ex_c_eff >= early_bid_tp_gain:
                        lk = int(np.searchsorted(ts_arr, ts_arr[k] + latency_ms, side="left"))
                        if lk < n_rows:
                            sell_px = own_bids[lk]
                            sell_fee = taker_fee_per_share(sell_px, theta)
                            locked = True
                            pnl_ps = (sell_px - sell_fee) - ex_c_eff
                            break

            trades.append(
                SimTrade(
                    horizon_mins=iv,
                    condition_id=str(cid),
                    window_start_sec=w_start,
                    window_end_sec=w_end,
                    signal_ts_ms=int(ts_arr[i]),
                    exec_ts_ms=int(ts_arr[j]),
                    t_rel_sec=float(tr),
                    side=side,
                    signal_ask=float(sig_ask),
                    exec_ask=float(ex_ask),
                    exec_ask_sz=float(ex_sz),
                    p_model=float(p_side),
                    ev_signal=float(ev_sig),
                    ev_exec=float(ev_ex),
                    won=won,
                    pnl_per_share=float(pnl_ps),
                    locked_profit=locked,
                    lock_pair_cost=float(lock_cost),
                    mode=mode,
                    session=sess,
                    utc_hour=utc_hr,
                    iv_rv60_ratio=float(iv_rv[i]) if math.isfinite(iv_rv[i]) else float("nan"),
                    dvol_pct=float(dvol_pct[i]) if math.isfinite(dvol_pct[i]) else float("nan"),
                    spot_rv_60m_bps=float(rv60[i]) if math.isfinite(rv60[i]) else float("nan"),
                    sigma_1m_bps=float(sig1m[i]) if math.isfinite(sig1m[i]) else float("nan"),
                    er_30m=float(er30[i]) if math.isfinite(er30[i]) else float("nan"),
                    vr_5m=float(vr5[i]) if math.isfinite(vr5[i]) else float("nan"),
                    spot_ofi_5m=float(sofi5[i]) if math.isfinite(sofi5[i]) else float("nan"),
                    spot_ofi_15m=float(sofi15[i]) if math.isfinite(sofi15[i]) else float("nan"),
                    spot_ofi_1h=float(sofi1h[i]) if math.isfinite(sofi1h[i]) else float("nan"),
                    perp_ofi_5m=float(pofi5[i]) if math.isfinite(pofi5[i]) else float("nan"),
                    perp_ofi_15m=float(pofi15[i]) if math.isfinite(pofi15[i]) else float("nan"),
                    perp_spot_basis_bps=float(basis[i]) if math.isfinite(basis[i]) else float("nan"),
                    dbasis_5m_bps=float(dbasis[i]) if math.isfinite(dbasis[i]) else float("nan"),
                    coinbase_prem_bps=float(cb_prem[i]) if math.isfinite(cb_prem[i]) else float("nan"),
                    cb_prem_z_4h=float(cb_z[i]) if math.isfinite(cb_z[i]) else float("nan"),
                    btc_ret_5m_bps=float(ret5[i]) if math.isfinite(ret5[i]) else float("nan"),
                    book_obi_side=float(obi_s) if math.isfinite(obi_s) else float("nan"),
                )
            )
            entered = True
            break

        _ = entered

    return trades, signals_missed


def summarize_trades(trades: list[SimTrade], qty: float = 6.0, theta: float = TAKER_THETA) -> dict[str, Any]:
    n = len(trades)
    if n == 0:
        return {
            "n": 0,
            "wr": 0.0,
            "avg_px": 0.0,
            "avg_ev": 0.0,
            "pnl_1sh": 0.0,
            "pnl_qty": 0.0,
            "cost_qty": 0.0,
            "roi": 0.0,
            "sharpe_trade": 0.0,
            "locks": 0,
        }
    pnls = np.array([t.pnl_per_share for t in trades], dtype=float)
    costs = np.array([eff_taker_ask(t.exec_ask, theta) for t in trades], dtype=float)
    wins = np.array([1.0 if t.pnl_per_share > 0 else 0.0 for t in trades], dtype=float)
    tot_pnl_1 = float(pnls.sum())
    tot_cost_1 = float(costs.sum())
    sd = float(pnls.std(ddof=1)) if n > 1 else 0.0
    sh_t = (float(pnls.mean()) / sd * math.sqrt(n)) if sd > 1e-9 else 0.0
    return {
        "n": n,
        "wr": float(wins.mean()),
        "avg_px": float(np.mean([t.exec_ask for t in trades])),
        "avg_ev": float(np.mean([t.ev_exec for t in trades])),
        "pnl_1sh": tot_pnl_1,
        "pnl_qty": tot_pnl_1 * qty,
        "cost_qty": tot_cost_1 * qty,
        "roi": tot_pnl_1 / max(1e-9, tot_cost_1),
        "sharpe_trade": sh_t,
        "locks": sum(1 for t in trades if t.locked_profit),
    }


# ---------------------------------------------------------------------------
# Section 1: Market Intel Predictive Power Audit
# ---------------------------------------------------------------------------


def run_section_1(data: CanonicalData) -> dict[str, Any]:
    print("\n" + "=" * 96)
    print("SECTION 1: MARKET INTEL PREDICTIVE POWER AUDIT (ZERO LOOKAHEAD, ASOF <= 180s)")
    print("=" * 96)
    out: dict[str, Any] = {}

    # 1A. Window-Start Directional IC + Chronological 60/40 Split
    print("\n--- 1A. Window-Start Directional Predictors (Full vs Train 60% / Test 40%) ---")
    for iv in (5, 15, 60):
        wdf = data.horizon_windows[iv].dropna(subset=["spot_ofi_5m"]).sort_values("window_start_sec").reset_index(drop=True)
        n = len(wdf)
        split = int(0.60 * n)
        tr, te = wdf.iloc[:split], wdf.iloc[split:]
        print(f"\nBTC {iv}m (N={n}: Train={len(tr)}, Test={len(te)}, Base UP={wdf['y_up'].mean():.3f})")
        print(
            f"{'Feature':22s} | {'Full rho':>8s} {'p-val':>7s} | {'Q4-Q1 WR':>8s} | "
            f"{'Tr rho':>7s} {'Te rho':>7s} | {'Tr Q4-Q1':>8s} {'Te Q4-Q1':>8s} | {'SignCons':>8s}"
        )
        print("-" * 102)
        rows = []
        for f in INTEL_DIR_FEATURES + INTEL_REGIME_FEATURES:
            r_all, p_all, _ = spearman_stats(wdf[f], wdf["y_up"])
            r_tr, _, _ = spearman_stats(tr[f], tr["y_up"])
            r_te, _, _ = spearman_stats(te[f], te["y_up"])
            q_all = float(wdf[wdf[f] >= wdf[f].quantile(0.75)]["y_up"].mean() - wdf[wdf[f] <= wdf[f].quantile(0.25)]["y_up"].mean())
            q_tr = float(tr[tr[f] >= tr[f].quantile(0.75)]["y_up"].mean() - tr[tr[f] <= tr[f].quantile(0.25)]["y_up"].mean())
            q_te = float(te[te[f] >= te[f].quantile(0.75)]["y_up"].mean() - te[te[f] <= te[f].quantile(0.25)]["y_up"].mean())
            cons = "YES" if (r_tr * r_te > 0 and abs(r_tr) > 0.02 and abs(r_te) > 0.02) else "no"
            print(
                f"{f:22s} | {r_all:+8.4f} {p_all:7.4f} | {q_all:+8.3f} | "
                f"{r_tr:+7.4f} {r_te:+7.4f} | {q_tr:+8.3f} {q_te:+8.3f} | {cons:>8s}"
            )
            rows.append(
                {
                    "feature": f,
                    "full_rho": r_all,
                    "p": p_all,
                    "q4_q1": q_all,
                    "tr_rho": r_tr,
                    "te_rho": r_te,
                    "tr_q": q_tr,
                    "te_q": q_te,
                    "consistent": cons == "YES",
                }
            )
        out[f"win_start_{iv}m"] = rows

    # 1B. Mid-Window Residualized Alpha (ABOVE & BEYOND Spot Open Distance!)
    print("\n--- 1B. Mid-Window Residualized Alpha (y_up - p_base(spot_dist)) & EV Lift ---")
    for iv, target_frac in ((5, 0.40), (15, 0.40), (60, 0.50)):
        tdf = data.horizon_ticks[iv].copy()
        target_sec = iv * 60.0 * target_frac
        tdf["abs_dt"] = np.abs(tdf["t_rel"] - target_sec)
        mid_snap = (
            tdf.dropna(subset=["dist_up_bps", "spot_ofi_5m"])
            .sort_values(["condition_id", "abs_dt"])
            .drop_duplicates("condition_id", keep="first")
            .sort_values("window_start_sec")
            .reset_index(drop=True)
        )
        mid_snap["p_base"] = compute_p_up_vectorized(
            mid_snap, iv, vol_mode="har_rv60floor_dvol25", cdf_mode="t12", beta_mr=0.0
        )
        mid_snap["resid"] = mid_snap["y_up"] - mid_snap["p_base"]
        # Polymarket book mid
        mid_snap["mkt_mid_up"] = 0.25 * (
            mid_snap["up_bid"] + mid_snap["up_ask"] + 2.0 - mid_snap["dn_bid"] - mid_snap["dn_ask"]
        )
        mid_snap["mkt_resid"] = mid_snap["y_up"] - mid_snap["mkt_mid_up"]
        n = len(mid_snap)
        sp = int(0.60 * n)
        tr, te = mid_snap.iloc[:sp], mid_snap.iloc[sp:]
        print(
            f"\nBTC {iv}m @ t_rel≈{target_sec:.0f}s (N={n}, Tr={len(tr)}, Te={len(te)}, "
            f"Base Brier={np.mean(mid_snap['resid']**2):.4f}, Mkt Brier={np.mean(mid_snap['mkt_resid']**2):.4f})"
        )
        print(
            f"{'Feature':22s} | {'Res rho':>8s} {'p-val':>7s} | {'MktRes r':>8s} | "
            f"{'Tr Res':>7s} {'Te Res':>7s} | {'EV Lift(Q4-Q1)':>14s}"
        )
        print("-" * 92)
        for f in INTEL_DIR_FEATURES:
            r_res, p_res, _ = spearman_stats(mid_snap[f], mid_snap["resid"])
            r_mkt, _, _ = spearman_stats(mid_snap[f], mid_snap["mkt_resid"])
            r_tr, _, _ = spearman_stats(tr[f], tr["resid"])
            r_te, _, _ = spearman_stats(te[f], te["resid"])
            # EV lift: mean(y_up - up_ask_eff) in Q4 vs Q1
            q4 = mid_snap[mid_snap[f] >= mid_snap[f].quantile(0.75)]
            q1 = mid_snap[mid_snap[f] <= mid_snap[f].quantile(0.25)]
            ev_q4 = float((q4["y_up"] - q4["up_ask"].map(eff_taker_ask)).mean())
            ev_q1 = float((q1["y_up"] - q1["up_ask"].map(eff_taker_ask)).mean())
            print(
                f"{f:22s} | {r_res:+8.4f} {p_res:7.4f} | {r_mkt:+8.4f} | "
                f"{r_tr:+7.4f} {r_te:+7.4f} | {ev_q4 - ev_q1:+14.4f}"
            )

    # 1C. Regime / Intel Separation on ConvexRev (5m/15m) & HAR-MR (1h) + Live Fills Audit
    print("\n--- 1C. Regime & Intel Separation on Strategy Entries (Simulated + Actual Live Fills) ---")
    # Prepare baseline p_up columns
    for iv in (5, 15, 60, 240):
        data.horizon_ticks[iv]["p_har_t12"] = compute_p_up_vectorized(
            data.horizon_ticks[iv], iv, vol_mode="har", cdf_mode="t12", beta_mr=0.0
        )
        data.horizon_ticks[iv]["p_har_mr_live"] = compute_p_up_vectorized(
            data.horizon_ticks[iv], iv, vol_mode="har_rv60floor_dvol25", cdf_mode="t12", beta_mr=-0.0681
        )

    # Generate canonical ConvexRev 5m, ConvexRev 15m, and HAR-MR 1h trade sets (unfiltered by intel!)
    crev5_trades, _ = simulate_strategy(
        data.horizon_ticks[5],
        5,
        mode="ConvexRev-5m",
        p_up_col="p_har_t12",
        entry_start_sec=45.0,
        entry_cutoff_sec=45.0,
        entry_min_price=0.18,
        entry_max_price=0.45,
        min_taker_ev=0.06,
        min_impulse_bps=3.5,
        max_vr_5m=1.45,
        max_er_30m=0.45,
        latency_ms=1500,
        slip_cap=0.04,
        theta=TAKER_THETA,
    )
    crev15_trades, _ = simulate_strategy(
        data.horizon_ticks[15],
        15,
        mode="ConvexRev-15m",
        p_up_col="p_har_t12",
        entry_start_sec=135.0,
        entry_cutoff_sec=135.0,
        entry_min_price=0.18,
        entry_max_price=0.45,
        min_taker_ev=0.06,
        min_impulse_bps=3.5,
        max_vr_5m=1.45,
        max_er_30m=0.45,
        latency_ms=1500,
        slip_cap=0.04,
        theta=TAKER_THETA,
    )
    har1h_trades, _ = simulate_strategy(
        data.horizon_ticks[60],
        60,
        mode="HAR-MR-1h",
        p_up_col="p_har_mr_live",
        entry_start_sec=1800.0,
        entry_cutoff_sec=120.0,
        entry_min_price=0.66,
        entry_max_price=0.94,
        min_p_side=0.68,
        min_taker_ev=0.02,
        max_book_spread=0.03,
        skip_utc_hours=(0, 8, 16),
        latency_ms=1500,
        slip_cap=0.02,
        theta=TAKER_THETA,
    )

    for name, trs in (
        ("ConvexRev-5m (L1500, theta=0.05)", crev5_trades),
        ("ConvexRev-15m (L1500, theta=0.05)", crev15_trades),
        ("HAR-MR-1h (L1500, theta=0.05)", har1h_trades),
    ):
        tdf = pd.DataFrame([t.__dict__ for t in trs]).sort_values("window_start_sec").reset_index(drop=True)
        s = summarize_trades(trs)
        print(
            f"\n{name}: N={s['n']}, WR={s['wr']:.1%}, avg_px={s['avg_px']:.3f}, "
            f"PnL/1sh={s['pnl_1sh']:+.3f}, ROI={s['roi']:+.1%}"
        )
        if len(tdf) < 10:
            continue
        # Signed directional intel aligned with traded side
        sign = np.where(tdf["side"] == "Up", 1.0, -1.0)
        tdf["side_spot_ofi_15m"] = sign * tdf["spot_ofi_15m"]
        tdf["side_perp_ofi_15m"] = sign * tdf["perp_ofi_15m"]
        tdf["side_basis_bps"] = sign * tdf["perp_spot_basis_bps"]
        tdf["side_dbasis_5m"] = sign * tdf["dbasis_5m_bps"]
        tdf["side_cb_prem_z"] = sign * tdf["cb_prem_z_4h"]
        tdf["side_ret_5m"] = sign * tdf["btc_ret_5m_bps"]

        # Chronological 60/40 split on intel-covered trades
        idf = tdf.dropna(subset=["iv_rv60_ratio"]).reset_index(drop=True)
        sp = int(0.60 * len(idf))
        tr_i, te_i = idf.iloc[:sp], idf.iloc[sp:]
        print(f"  Intel-covered trades: N={len(idf)} (Train={len(tr_i)}, Test={len(te_i)})")
        print(
            f"  {'Factor':20s} | {'WinMean':>8s} {'LossMean':>8s} | {'PnL rho':>8s} {'p-val':>7s} | "
            f"{'Tr rho':>7s} {'Te rho':>7s}"
        )
        print("  " + "-" * 78)
        check_cols = [
            "iv_rv60_ratio",
            "dvol_pct",
            "spot_rv_60m_bps",
            "sigma_1m_bps",
            "er_30m",
            "vr_5m",
            "side_spot_ofi_15m",
            "side_perp_ofi_15m",
            "side_basis_bps",
            "side_dbasis_5m",
            "side_cb_prem_z",
            "side_ret_5m",
            "book_obi_side",
        ]
        for col in check_cols:
            sub_c = idf.dropna(subset=[col])
            if len(sub_c) < 8:
                continue
            w_m = sub_c[sub_c["pnl_per_share"] > 0][col].mean()
            l_m = sub_c[sub_c["pnl_per_share"] <= 0][col].mean()
            r_all, p_all, _ = spearman_stats(sub_c[col], sub_c["pnl_per_share"])
            r_tr, _, _ = spearman_stats(tr_i[col], tr_i["pnl_per_share"])
            r_te, _, _ = spearman_stats(te_i[col], te_i["pnl_per_share"])
            print(
                f"  {col:20s} | {w_m:+8.3f} {l_m:+8.3f} | {r_all:+8.4f} {p_all:7.4f} | "
                f"{r_tr:+7.4f} {r_te:+7.4f}"
            )

        # Session breakdown
        print("  Session breakdown (all simulated entries):")
        for sess, sg in tdf.groupby("session"):
            wr_s = (sg["pnl_per_share"] > 0).mean()
            cost_s = sg["exec_ask"].map(eff_taker_ask).sum()
            roi_s = sg["pnl_per_share"].sum() / max(1e-9, cost_s)
            print(f"    {sess:14s}: N={len(sg):3d}, WR={wr_s:5.1%}, PnL/1sh={sg['pnl_per_share'].sum():+6.3f}, ROI={roi_s:+6.1%}")

    # 1D. Actual Live Fills joined backward to Intel Snapshots
    print("\n--- 1D. Actual Live Fills Forensic Join with Intel Snapshots ---")
    intel_j = data.intel.sort_values("ts_ms").copy()
    live_fills = data.fills[data.fills["mode"] == "LIVE"].copy()
    live_fills["ts_ms"] = (
        pd.to_datetime(live_fills["ts_utc"], utc=True).dt.as_unit("ns").astype("int64") // 1_000_000
    )
    wr_live = data.wr[(data.wr["mode"] == "LIVE") & (data.wr["total_cost"] > 0)][
        ["strategy_id", "condition_id", "winner", "net_pnl", "total_cost"]
    ]
    lf = live_fills.merge(wr_live, on=["strategy_id", "condition_id"], how="inner").sort_values("ts_ms")
    lf = pd.merge_asof(lf, intel_j, on="ts_ms", direction="backward", tolerance=INTEL_STALE_MS)
    for sid in ("POLY-LIVE-CREV15M", "POLY-LIVE-CREV5M", "POLY-HAR-BTC60M", "POLY-HAR-BTC4H"):
        sub = lf[lf["strategy_id"] == sid].drop_duplicates("condition_id")
        with_int = sub.dropna(subset=["iv_rv60_ratio"]).copy()
        sign = np.where(with_int["outcome"] == "Up", 1.0, -1.0)
        print(
            f"  {sid:18s}: total_live={len(sub):2d}, intel_matched={len(with_int):2d}, "
            f"wins={(sub['net_pnl']>0).sum():2d}/{len(sub):2d}, live_PnL=${sub['net_pnl'].sum():+.2f}"
        )
        if len(with_int) >= 4:
            w = with_int[with_int["net_pnl"] > 0]
            l = with_int[with_int["net_pnl"] <= 0]
            s_w = sign[with_int["net_pnl"] > 0]
            s_l = sign[with_int["net_pnl"] <= 0]
            if len(w) > 0 and len(l) > 0:
                print(
                    f"    Winners(n={len(w)}) vs Losers(n={len(l)}): "
                    f"iv_rv={w['iv_rv60_ratio'].mean():.3f} vs {l['iv_rv60_ratio'].mean():.3f} | "
                    f"rv60={w['spot_rv_60m_bps'].mean():.2f} vs {l['spot_rv_60m_bps'].mean():.2f} | "
                    f"side_sofi15={(s_w*w['spot_ofi_15m']).mean():+.3f} vs {(s_l*l['spot_ofi_15m']).mean():+.3f} | "
                    f"side_basis={(s_w*w['perp_spot_basis_bps']).mean():+.2f} vs {(s_l*l['perp_spot_basis_bps']).mean():+.2f} | "
                    f"side_cb_z={(s_w*w['cb_prem_z_4h']).mean():+.2f} vs {(s_l*l['cb_prem_z_4h']).mean():+.2f}"
                )

    # 1E. Strict Chronological 60/40 OOS Validation of Top Intel Filters on ConvexRev-5m & 15m
    print("\n--- 1E. Strict OOS 60/40 Validation of Candidate Intel Filters (L1500, theta=0.05) ---")
    for name, iv, base_kw, filt_name, filt_kw in (
        (
            "ConvexRev-5m",
            5,
            dict(
                mode="CREV5", p_up_col="p_har_t12", entry_start_sec=45.0, entry_cutoff_sec=45.0,
                entry_min_price=0.18, entry_max_price=0.45, min_taker_ev=0.06, min_impulse_bps=3.5,
                max_vr_5m=1.45, max_er_30m=0.45, latency_ms=1500, slip_cap=0.04, theta=TAKER_THETA,
            ),
            "side_spot_ofi_15m <= 0.02",
            dict(max_side_spot_ofi_15m=0.02),
        ),
        (
            "ConvexRev-5m",
            5,
            dict(
                mode="CREV5", p_up_col="p_har_t12", entry_start_sec=45.0, entry_cutoff_sec=45.0,
                entry_min_price=0.18, entry_max_price=0.45, min_taker_ev=0.06, min_impulse_bps=3.5,
                max_vr_5m=1.45, max_er_30m=0.45, latency_ms=1500, slip_cap=0.04, theta=TAKER_THETA,
            ),
            "Skip EU+US (Asia+LateUS only)",
            dict(skip_sessions=("EU(08-14)", "US(14-21)")),
        ),
        (
            "ConvexRev-15m",
            15,
            dict(
                mode="CREV15", p_up_col="p_har_t12", entry_start_sec=135.0, entry_cutoff_sec=135.0,
                entry_min_price=0.18, entry_max_price=0.45, min_taker_ev=0.06, min_impulse_bps=3.5,
                max_vr_5m=1.45, max_er_30m=0.45, latency_ms=1500, slip_cap=0.04, theta=TAKER_THETA,
            ),
            "side_spot_ofi_15m <= 0.02",
            dict(max_side_spot_ofi_15m=0.02),
        ),
    ):
        cids_all = data.horizon_windows[iv]["condition_id"].tolist()
        tr_c = set(cids_all[: int(0.60 * len(cids_all))])
        te_c = set(cids_all[int(0.60 * len(cids_all)) :])
        t_base, _ = simulate_strategy(data.horizon_ticks[iv], iv, **base_kw)
        kw2 = dict(base_kw)
        kw2.update(filt_kw)
        t_filt, _ = simulate_strategy(data.horizon_ticks[iv], iv, **kw2)
        sb_tr = summarize_trades([t for t in t_base if t.condition_id in tr_c])
        sb_te = summarize_trades([t for t in t_base if t.condition_id in te_c])
        sf_tr = summarize_trades([t for t in t_filt if t.condition_id in tr_c])
        sf_te = summarize_trades([t for t in t_filt if t.condition_id in te_c])
        print(
            f"  {name:14s} | {filt_name:30s} | "
            f"Base Tr={sb_tr['n']:3d}/{sb_tr['roi']:+6.1%} Te={sb_te['n']:3d}/{sb_te['roi']:+6.1%} -> "
            f"Filt Tr={sf_tr['n']:3d}/{sf_tr['roi']:+6.1%} Te={sf_te['n']:3d}/{sf_te['roi']:+6.1%}"
        )

    return out


# ---------------------------------------------------------------------------
# Section 2: 15m / 1h / 4h Deep Alpha & Fair-Value Calibration
# ---------------------------------------------------------------------------


def fit_intel_drift_tilt(
    train_df: pd.DataFrame,
    iv: int,
    vol_mode: str,
    features: tuple[str, ...],
    l2_reg: float = 15.0,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Strictly causal train-only ridge fit of intel drift tilt on z-score residual."""
    sub = train_df.dropna(subset=["dist_up_bps", *features]).copy()
    if len(sub) < 30:
        return {}, {}, {}
    p_base = compute_p_up_vectorized(sub, iv, vol_mode=vol_mode, cdf_mode="t12", beta_mr=0.0)
    resid = sub["y_up"].to_numpy(dtype=float) - p_base
    # Convert probability residual to approximate z-score residual via local density ~ 0.35
    # Standardize features on train only
    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    X_cols = []
    for f in features:
        v = sub[f].to_numpy(dtype=float)
        mu = float(np.mean(v))
        sd = float(np.std(v))
        if sd < 1e-9:
            sd = 1.0
        means[f] = mu
        stds[f] = sd
        X_cols.append(np.clip((v - mu) / sd, -3.0, 3.0))
    X = np.column_stack(X_cols)
    # Ridge regression for residual p -> scale to z-shift (clipped to prevent overfit)
    XtX = X.T @ X + l2_reg * np.eye(X.shape[1])
    w_p = np.linalg.solve(XtX, X.T @ resid)
    # Convert prob shift to z-shift (~ * 2.5) and clamp each weight to [-0.25, +0.25]
    weights = {f: float(np.clip(w_p[k] * 2.5, -0.25, 0.25)) for k, f in enumerate(features)}
    return weights, means, stds


def run_section_2(data: CanonicalData) -> dict[str, Any]:
    print("\n" + "=" * 96)
    print("SECTION 2: 15m / 1h / 4h DEEP ALPHA & FAIR-VALUE CALIBRATION (L500/L1500/L3000, theta=0.05)")
    print("=" * 96)

    # 2A. Fair-Probability Calibration Benchmark (Sample 5 evenly spaced points per window)
    print("\n--- 2A. Fair-Value Probability Calibration (Brier / Log-Loss / ECE) ---")
    drift_feats = ("perp_spot_basis_bps", "dbasis_5m_bps", "spot_ofi_15m", "cb_prem_z_4h")
    fitted_tilts: dict[int, tuple[dict[str, float], dict[str, float], dict[str, float]]] = {}

    for iv in (15, 60, 240):
        tdf = data.horizon_ticks[iv]
        dur = iv * 60.0
        # Pick 5 deterministic timestamps per window (20%, 35%, 50%, 65%, 80% of duration)
        snaps = []
        for frac in (0.20, 0.35, 0.50, 0.65, 0.80):
            target = dur * frac
            tmp = tdf.dropna(subset=["dist_up_bps"]).copy()
            tmp["adt"] = np.abs(tmp["t_rel"] - target)
            s = tmp.sort_values(["condition_id", "adt"]).drop_duplicates("condition_id", keep="first")
            s = s[s["adt"] <= max(30.0, dur * 0.08)]
            snaps.append(s)
        cal = pd.concat(snaps, ignore_index=True).sort_values("window_start_sec").reset_index(drop=True)
        # Strict chronological 60/40 split by window
        cids_ord = data.horizon_windows[iv]["condition_id"].tolist()
        sp_w = int(0.60 * len(cids_ord))
        tr_cids = set(cids_ord[:sp_w])
        te_cids = set(cids_ord[sp_w:])
        cal_tr = cal[cal["condition_id"].isin(tr_cids)]
        cal_te = cal[cal["condition_id"].isin(te_cids)]

        # Fit intel drift tilt on train only (for 15m and 60m; 4h has only 15 windows so reuse 60m)
        if iv in (15, 60):
            w_d, m_d, s_d = fit_intel_drift_tilt(cal_tr, iv, "rv60_dvol_65_35", drift_feats, l2_reg=25.0)
            fitted_tilts[iv] = (w_d, m_d, s_d)
        else:
            fitted_tilts[iv] = fitted_tilts.get(60, ({}, {}, {}))

        print(f"\nBTC {iv}m Calibration (Total snaps={len(cal)}, Train={len(cal_tr)}, Test={len(cal_te)}):")
        if iv in (15, 60):
            print(f"  Train-fitted Intel Tilt weights (z-units): { {k: round(v, 4) for k, v in fitted_tilts[iv][0].items()} }")
        print(
            f"  {'Model':30s} | {'All Brier':>9s} {'All LL':>7s} {'All ECE':>7s} | "
            f"{'OOS Brier':>9s} {'OOS LL':>7s} {'OOS ECE':>7s}"
        )
        print("  " + "-" * 92)

        # Market mid benchmark
        mkt_mid = 0.25 * (cal["up_bid"] + cal["up_ask"] + 2.0 - cal["dn_bid"] - cal["dn_ask"])
        b_a, l_a, e_a = brier_logloss_ece(mkt_mid, cal["y_up"])
        m_te = cal["condition_id"].isin(te_cids)
        b_o, l_o, e_o = brier_logloss_ece(mkt_mid[m_te], cal.loc[m_te, "y_up"])
        print(f"  {'Polymarket Book Mid':30s} | {b_a:9.5f} {l_a:7.4f} {e_a:7.4f} | {b_o:9.5f} {l_o:7.4f} {e_o:7.4f}")

        models = [
            ("Tape sigma + Normal", "tape_sigma", "normal", 0.0, None),
            ("HAR + Merton (old baseline)", "har", "merton", -0.0681 if iv >= 60 else 0.0, None),
            ("HAR + Student-t12", "har", "t12", -0.0681 if iv >= 60 else 0.0, None),
            ("RV60 + Student-t12", "rv60", "t12", 0.0, None),
            ("DVOL + Student-t12", "dvol", "t12", 0.0, None),
            ("HAR+RV60fl+0.25DVOL + t12", "har_rv60floor_dvol25", "t12", -0.0681 if iv >= 60 else 0.0, None),
            ("Blend(65%RV60+35%DVOL)+t12", "rv60_dvol_65_35", "t12", -0.0681 if iv >= 60 else 0.0, None),
            ("Blend65/35 + IntelTilt(OOS)", "rv60_dvol_65_35", "t12", -0.0681 if iv >= 60 else 0.0, fitted_tilts[iv]),
        ]
        for label, vm, cm, bmr, tilt in models:
            kw = {}
            if tilt is not None:
                kw = {"drift_weights": tilt[0], "drift_means": tilt[1], "drift_stds": tilt[2]}
            p_all = compute_p_up_vectorized(cal, iv, vol_mode=vm, cdf_mode=cm, beta_mr=bmr, **kw)
            b_a, l_a, e_a = brier_logloss_ece(p_all, cal["y_up"])
            b_o, l_o, e_o = brier_logloss_ece(p_all[m_te], cal.loc[m_te, "y_up"])
            print(f"  {label:30s} | {b_a:9.5f} {l_a:7.4f} {e_a:7.4f} | {b_o:9.5f} {l_o:7.4f} {e_o:7.4f}")

        # Precompute key model columns on full tick dataframe for strategy sweeps
        tdf = data.horizon_ticks[iv]
        tdf["p_har_merton"] = compute_p_up_vectorized(tdf, iv, vol_mode="har", cdf_mode="merton", beta_mr=-0.0681 if iv >= 60 else 0.0)
        tdf["p_har_t12"] = compute_p_up_vectorized(tdf, iv, vol_mode="har", cdf_mode="t12", beta_mr=0.0)
        tdf["p_blend_t12"] = compute_p_up_vectorized(
            tdf, iv, vol_mode="rv60_dvol_65_35", cdf_mode="t12", beta_mr=-0.0681 if iv >= 60 else 0.0
        )
        tdf["p_har_dvol_t12"] = compute_p_up_vectorized(
            tdf, iv, vol_mode="har_rv60floor_dvol25", cdf_mode="t12", beta_mr=-0.0681 if iv >= 60 else 0.0
        )
        tdf["p_dvol_t12"] = compute_p_up_vectorized(tdf, iv, vol_mode="dvol", cdf_mode="t12", beta_mr=0.0)
        w_d, m_d, s_d = fitted_tilts[iv]
        tdf["p_blend_tilt"] = compute_p_up_vectorized(
            tdf,
            iv,
            vol_mode="rv60_dvol_65_35",
            cdf_mode="t12",
            beta_mr=-0.0681 if iv >= 60 else 0.0,
            drift_weights=w_d,
            drift_means=m_d,
            drift_stds=s_d,
        )

    # 2B. BTC 15m Strategy Sweep (Underdog ConvexRev, Profit-Lock, Favorite HAR-MR, Intel Filters)
    print("\n--- 2B. BTC 15m Strategy Sweep (295 Windows, L500 / L1500 / L3000, theta=0.05) ---")
    cids_15 = data.horizon_windows[15]["condition_id"].tolist()
    tr_15 = set(cids_15[: int(0.60 * len(cids_15))])
    te_15 = set(cids_15[int(0.60 * len(cids_15)) :])

    configs_15m: list[tuple[str, dict[str, Any]]] = [
        (
            "1. CREV-15m Live Baseline (HAR, EV>=0.06)",
            dict(
                mode="CREV15",
                p_up_col="p_har_t12",
                entry_start_sec=135.0,
                entry_cutoff_sec=135.0,
                entry_min_price=0.18,
                entry_max_price=0.45,
                min_taker_ev=0.06,
                min_impulse_bps=3.5,
                max_vr_5m=1.45,
                max_er_30m=0.45,
                slip_cap=0.04,
            ),
        ),
        (
            "2. CREV-15m Blend(RV60+DVOL) EV>=0.06",
            dict(
                mode="CREV15",
                p_up_col="p_blend_t12",
                entry_start_sec=135.0,
                entry_cutoff_sec=135.0,
                entry_min_price=0.18,
                entry_max_price=0.45,
                min_taker_ev=0.06,
                min_impulse_bps=3.5,
                max_vr_5m=1.45,
                max_er_30m=0.45,
                slip_cap=0.04,
            ),
        ),
        (
            "3. CREV-15m Blend + EV>=0.08 + Band[0.20-0.46]",
            dict(
                mode="CREV15",
                p_up_col="p_blend_t12",
                entry_start_sec=120.0,
                entry_cutoff_sec=150.0,
                entry_min_price=0.20,
                entry_max_price=0.46,
                min_taker_ev=0.08,
                min_impulse_bps=3.0,
                max_vr_5m=1.45,
                max_er_30m=0.45,
                slip_cap=0.04,
            ),
        ),
        (
            "4. CREV-15m Blend + IntelTilt(OOS)",
            dict(
                mode="CREV15",
                p_up_col="p_blend_tilt",
                entry_start_sec=120.0,
                entry_cutoff_sec=150.0,
                entry_min_price=0.18,
                entry_max_price=0.46,
                min_taker_ev=0.06,
                min_impulse_bps=3.0,
                max_vr_5m=1.45,
                max_er_30m=0.45,
                slip_cap=0.04,
            ),
        ),
        (
            "5. CREV-15m Blend + SpotOFI15<=0.02 + EV<=0.18",
            dict(
                mode="CREV15",
                p_up_col="p_blend_t12",
                entry_start_sec=135.0,
                entry_cutoff_sec=135.0,
                entry_min_price=0.18,
                entry_max_price=0.45,
                min_taker_ev=0.06,
                max_taker_ev=0.18,
                min_impulse_bps=3.5,
                max_vr_5m=1.45,
                max_er_30m=0.45,
                max_side_spot_ofi_15m=0.02,
                slip_cap=0.04,
            ),
        ),
        (
            "6. CREV-15m Blend + ProfitLock(pair<=0.72)",
            dict(
                mode="CREV15",
                p_up_col="p_blend_t12",
                entry_start_sec=135.0,
                entry_cutoff_sec=135.0,
                entry_min_price=0.18,
                entry_max_price=0.45,
                min_taker_ev=0.06,
                min_impulse_bps=3.5,
                max_vr_5m=1.45,
                max_er_30m=0.45,
                slip_cap=0.04,
                profit_lock_pair_cost=0.72,
            ),
        ),
        (
            "7. CREV-15m Blend + ProfitLock(pair<=0.82)",
            dict(
                mode="CREV15",
                p_up_col="p_blend_t12",
                entry_start_sec=135.0,
                entry_cutoff_sec=135.0,
                entry_min_price=0.18,
                entry_max_price=0.45,
                min_taker_ev=0.06,
                min_impulse_bps=3.5,
                max_vr_5m=1.45,
                max_er_30m=0.45,
                slip_cap=0.04,
                profit_lock_pair_cost=0.82,
            ),
        ),
        (
            "8. CREV-15m Blend + EarlyBidTP(+0.22)",
            dict(
                mode="CREV15",
                p_up_col="p_blend_t12",
                entry_start_sec=135.0,
                entry_cutoff_sec=135.0,
                entry_min_price=0.18,
                entry_max_price=0.45,
                min_taker_ev=0.06,
                min_impulse_bps=3.5,
                max_vr_5m=1.45,
                max_er_30m=0.45,
                slip_cap=0.04,
                early_bid_tp_gain=0.22,
            ),
        ),
        (
            "9. CREV-15m NoImpulse PureEV(Blend>=0.07)",
            dict(
                mode="CREV15",
                p_up_col="p_blend_t12",
                entry_start_sec=120.0,
                entry_cutoff_sec=150.0,
                entry_min_price=0.18,
                entry_max_price=0.46,
                min_taker_ev=0.07,
                min_impulse_bps=0.0,
                max_vr_5m=1.45,
                max_er_30m=0.45,
                slip_cap=0.04,
            ),
        ),
        (
            "10. HAR-Fav-15m (0.62-0.88, t>=360s, EV>=0.03)",
            dict(
                mode="FAV15",
                p_up_col="p_blend_t12",
                entry_start_sec=360.0,
                entry_cutoff_sec=60.0,
                entry_min_price=0.62,
                entry_max_price=0.88,
                min_p_side=0.68,
                min_taker_ev=0.03,
                max_book_spread=0.03,
                slip_cap=0.02,
            ),
        ),
        (
            "11. HAR-Fav-15m Late (0.68-0.90, t>=480s, EV>=0.03)",
            dict(
                mode="FAV15",
                p_up_col="p_blend_t12",
                entry_start_sec=480.0,
                entry_cutoff_sec=45.0,
                entry_min_price=0.68,
                entry_max_price=0.90,
                min_p_side=0.72,
                min_taker_ev=0.03,
                max_book_spread=0.03,
                slip_cap=0.02,
            ),
        ),
    ]

    print(
        f"{'BTC 15m Candidate':50s} | {'L500 N/ROI':>12s} | {'L1500 N/WR/PnL1/ROI':>26s} | "
        f"{'L3000 N/ROI':>12s} | {'Tr/Te ROI(L1500)':>17s}"
    )
    print("-" * 128)
    best_15m_trades: dict[str, list[SimTrade]] = {}
    for label, kw in configs_15m:
        t500, _ = simulate_strategy(data.horizon_ticks[15], 15, latency_ms=500, theta=TAKER_THETA, **kw)
        t1500, _ = simulate_strategy(data.horizon_ticks[15], 15, latency_ms=1500, theta=TAKER_THETA, **kw)
        t3000, _ = simulate_strategy(data.horizon_ticks[15], 15, latency_ms=3000, theta=TAKER_THETA, **kw)
        s5, s15, s30 = summarize_trades(t500), summarize_trades(t1500), summarize_trades(t3000)
        s_tr = summarize_trades([t for t in t1500 if t.condition_id in tr_15])
        s_te = summarize_trades([t for t in t1500 if t.condition_id in te_15])
        best_15m_trades[label] = t1500
        print(
            f"{label:50s} | {s5['n']:3d}/{s5['roi']:+7.1%} | "
            f"{s15['n']:3d}/{s15['wr']:4.0%}/{s15['pnl_1sh']:+6.2f}/{s15['roi']:+6.1%} | "
            f"{s30['n']:3d}/{s30['roi']:+7.1%} | {s_tr['roi']:+6.1%}/{s_te['roi']:+6.1%}"
        )

    # 2C. BTC 1h Strategy Sweep (74 Windows, L500/L1500/L3000, theta=0.05 & theta=0.01 note)
    print("\n--- 2C. BTC 1h Strategy Sweep (74 Windows, L500 / L1500 / L3000, theta=0.05) ---")
    cids_60 = data.horizon_windows[60]["condition_id"].tolist()
    tr_60 = set(cids_60[: int(0.60 * len(cids_60))])
    te_60 = set(cids_60[int(0.60 * len(cids_60)) :])

    configs_1h: list[tuple[str, dict[str, Any]]] = [
        (
            "1. HAR-1h Live Spec (HAR+DVOL25+t12, t>=1800)",
            dict(
                mode="HAR1H",
                p_up_col="p_har_dvol_t12",
                entry_start_sec=1800.0,
                entry_cutoff_sec=120.0,
                entry_min_price=0.66,
                entry_max_price=0.94,
                min_p_side=0.68,
                min_taker_ev=0.02,
                max_book_spread=0.03,
                skip_utc_hours=(0, 8, 16),
                max_iv_rv_ratio=1.45,
                max_side_perp_ofi_15m=0.22,
                min_book_obi=-0.55,
                slip_cap=0.02,
            ),
        ),
        (
            "2. HAR-1h Old Merton (no DVOL/intel)",
            dict(
                mode="HAR1H",
                p_up_col="p_har_merton",
                entry_start_sec=1440.0,
                entry_cutoff_sec=120.0,
                entry_min_price=0.65,
                entry_max_price=0.94,
                min_p_side=0.65,
                min_taker_ev=0.02,
                max_book_spread=0.03,
                skip_utc_hours=(0, 8, 16),
                slip_cap=0.02,
            ),
        ),
        (
            "3. HAR-1h Blend65/35 + t12 (0.60-0.92, t>=1500)",
            dict(
                mode="HAR1H",
                p_up_col="p_blend_t12",
                entry_start_sec=1500.0,
                entry_cutoff_sec=120.0,
                entry_min_price=0.60,
                entry_max_price=0.92,
                min_p_side=0.65,
                min_taker_ev=0.025,
                max_book_spread=0.03,
                skip_utc_hours=(0, 8, 16),
                slip_cap=0.02,
            ),
        ),
        (
            "4. HAR-1h Blend65/35 + EV>=0.04 (0.55-0.90, t>=1200)",
            dict(
                mode="HAR1H",
                p_up_col="p_blend_t12",
                entry_start_sec=1200.0,
                entry_cutoff_sec=120.0,
                entry_min_price=0.55,
                entry_max_price=0.90,
                min_p_side=0.62,
                min_taker_ev=0.04,
                max_book_spread=0.03,
                skip_utc_hours=(0, 8, 16),
                slip_cap=0.02,
            ),
        ),
        (
            "5. HAR-1h Blend65/35 + IntelTilt(OOS)",
            dict(
                mode="HAR1H",
                p_up_col="p_blend_tilt",
                entry_start_sec=1500.0,
                entry_cutoff_sec=120.0,
                entry_min_price=0.60,
                entry_max_price=0.92,
                min_p_side=0.65,
                min_taker_ev=0.03,
                max_book_spread=0.03,
                skip_utc_hours=(0, 8, 16),
                slip_cap=0.02,
            ),
        ),
        (
            "6. HAR-1h Blend65/35 + ProfitLock(pair<=0.93)",
            dict(
                mode="HAR1H",
                p_up_col="p_blend_t12",
                entry_start_sec=1500.0,
                entry_cutoff_sec=120.0,
                entry_min_price=0.60,
                entry_max_price=0.92,
                min_p_side=0.65,
                min_taker_ev=0.025,
                max_book_spread=0.03,
                skip_utc_hours=(0, 8, 16),
                slip_cap=0.02,
                profit_lock_pair_cost=0.93,
            ),
        ),
        (
            "7. HAR-1h Blend65/35 + NoFundingSkip(all hrs)",
            dict(
                mode="HAR1H",
                p_up_col="p_blend_t12",
                entry_start_sec=1500.0,
                entry_cutoff_sec=120.0,
                entry_min_price=0.60,
                entry_max_price=0.92,
                min_p_side=0.65,
                min_taker_ev=0.03,
                max_book_spread=0.03,
                skip_utc_hours=(),
                slip_cap=0.02,
            ),
        ),
        (
            "8. CREV-1h Underdog (0.18-0.48, Blend EV>=0.05)",
            dict(
                mode="CREV1H",
                p_up_col="p_blend_t12",
                entry_start_sec=600.0,
                entry_cutoff_sec=300.0,
                entry_min_price=0.18,
                entry_max_price=0.48,
                min_taker_ev=0.05,
                min_impulse_bps=0.0,
                max_book_spread=0.04,
                slip_cap=0.03,
            ),
        ),
    ]

    print(
        f"{'BTC 1h Candidate':52s} | {'L500 N/ROI':>12s} | {'L1500 N/WR/PnL1/ROI':>26s} | "
        f"{'L3000 N/ROI':>12s} | {'Tr/Te ROI(L1500)':>17s}"
    )
    print("-" * 130)
    best_1h_trades: dict[str, list[SimTrade]] = {}
    for label, kw in configs_1h:
        t500, _ = simulate_strategy(data.horizon_ticks[60], 60, latency_ms=500, theta=TAKER_THETA, **kw)
        t1500, _ = simulate_strategy(data.horizon_ticks[60], 60, latency_ms=1500, theta=TAKER_THETA, **kw)
        t3000, _ = simulate_strategy(data.horizon_ticks[60], 60, latency_ms=3000, theta=TAKER_THETA, **kw)
        s5, s15, s30 = summarize_trades(t500), summarize_trades(t1500), summarize_trades(t3000)
        s_tr = summarize_trades([t for t in t1500 if t.condition_id in tr_60])
        s_te = summarize_trades([t for t in t1500 if t.condition_id in te_60])
        best_1h_trades[label] = t1500
        print(
            f"{label:52s} | {s5['n']:3d}/{s5['roi']:+7.1%} | "
            f"{s15['n']:3d}/{s15['wr']:4.0%}/{s15['pnl_1sh']:+6.2f}/{s15['roi']:+6.1%} | "
            f"{s30['n']:3d}/{s30['roi']:+7.1%} | {s_tr['roi']:+6.1%}/{s_te['roi']:+6.1%}"
        )

    # Also show 1h live fee tier (theta=0.01) sensitivity on key 1h model
    t1h_live_fee, _ = simulate_strategy(
        data.horizon_ticks[60], 60, latency_ms=1500, theta=TAKER_THETA_1H_LIVE, **configs_1h[2][1]
    )
    s1h_lf = summarize_trades(t1h_live_fee, theta=TAKER_THETA_1H_LIVE)
    print(
        f"  [Fee Note] Candidate #3 under live 1h fee tier (theta=0.01): "
        f"N={s1h_lf['n']}, WR={s1h_lf['wr']:.1%}, PnL/1sh={s1h_lf['pnl_1sh']:+.3f}, ROI={s1h_lf['roi']:+.1%}"
    )

    # 2D. BTC 4h Strategy Sweep (15 Resolved Windows)
    print("\n--- 2D. BTC 4h Strategy Sweep (15 Resolved Windows, L500 / L1500 / L3000, theta=0.05) ---")
    configs_4h: list[tuple[str, dict[str, Any]]] = [
        (
            "1. HAR-4h Live Spec (HAR+DVOL25+t12, t>=7200)",
            dict(
                mode="HAR4H",
                p_up_col="p_har_dvol_t12",
                entry_start_sec=7200.0,
                entry_cutoff_sec=180.0,
                entry_min_price=0.68,
                entry_max_price=0.94,
                min_p_side=0.70,
                min_taker_ev=0.025,
                max_book_spread=0.03,
                skip_utc_hours=(0, 20, 21),
                max_iv_rv_ratio=1.60,
                max_side_perp_ofi_15m=0.24,
                min_book_obi=-0.55,
                slip_cap=0.02,
            ),
        ),
        (
            "2. HAR-4h Blend65/35 + t12 (0.60-0.92, t>=5400)",
            dict(
                mode="HAR4H",
                p_up_col="p_blend_t12",
                entry_start_sec=5400.0,
                entry_cutoff_sec=180.0,
                entry_min_price=0.60,
                entry_max_price=0.92,
                min_p_side=0.65,
                min_taker_ev=0.025,
                max_book_spread=0.04,
                skip_utc_hours=(0,),
                slip_cap=0.02,
            ),
        ),
        (
            "3. HAR-4h Blend65/35 AllHrs (0.58-0.92, t>=3600)",
            dict(
                mode="HAR4H",
                p_up_col="p_blend_t12",
                entry_start_sec=3600.0,
                entry_cutoff_sec=180.0,
                entry_min_price=0.58,
                entry_max_price=0.92,
                min_p_side=0.62,
                min_taker_ev=0.03,
                max_book_spread=0.04,
                skip_utc_hours=(),
                slip_cap=0.02,
            ),
        ),
        (
            "4. CREV-4h Underdog (0.18-0.48, Blend EV>=0.05)",
            dict(
                mode="CREV4H",
                p_up_col="p_blend_t12",
                entry_start_sec=1800.0,
                entry_cutoff_sec=900.0,
                entry_min_price=0.18,
                entry_max_price=0.48,
                min_taker_ev=0.05,
                max_book_spread=0.04,
                slip_cap=0.03,
            ),
        ),
    ]
    print(f"{'BTC 4h Candidate':50s} | {'L500 N/ROI':>12s} | {'L1500 N/WR/PnL1/ROI':>26s} | {'L3000 N/ROI':>12s}")
    print("-" * 108)
    best_4h_trades: dict[str, list[SimTrade]] = {}
    for label, kw in configs_4h:
        t500, _ = simulate_strategy(data.horizon_ticks[240], 240, latency_ms=500, theta=TAKER_THETA, **kw)
        t1500, _ = simulate_strategy(data.horizon_ticks[240], 240, latency_ms=1500, theta=TAKER_THETA, **kw)
        t3000, _ = simulate_strategy(data.horizon_ticks[240], 240, latency_ms=3000, theta=TAKER_THETA, **kw)
        s5, s15, s30 = summarize_trades(t500), summarize_trades(t1500), summarize_trades(t3000)
        best_4h_trades[label] = t1500
        print(
            f"{label:50s} | {s5['n']:3d}/{s5['roi']:+7.1%} | "
            f"{s15['n']:3d}/{s15['wr']:4.0%}/{s15['pnl_1sh']:+6.2f}/{s15['roi']:+6.1%} | "
            f"{s30['n']:3d}/{s30['roi']:+7.1%}"
        )

    return {
        "trades_15m": best_15m_trades,
        "trades_1h": best_1h_trades,
        "trades_4h": best_4h_trades,
    }


# ---------------------------------------------------------------------------
# Section 3: Maximum-Profit Sizing & Compounding Engine
# ---------------------------------------------------------------------------


def conviction_multiplier(t: SimTrade) -> float:
    """Causal conviction tier multiplier based on OOS-validated Intel regime & flow exhaustion."""
    mult = 1.0
    sign = 1.0 if t.side == "Up" else -1.0
    # Underdog modes benefit from prior 15m seller exhaustion (side_spot_ofi_15m <= 0) & moderate DVOL
    if t.mode.startswith("CREV"):
        sofi_exh = math.isfinite(t.spot_ofi_15m) and (sign * t.spot_ofi_15m <= 0.0)
        sofi_chase = math.isfinite(t.spot_ofi_15m) and (sign * t.spot_ofi_15m > 0.03)
        basis_ok = math.isfinite(t.perp_spot_basis_bps) and (sign * t.perp_spot_basis_bps > -1.0)
        if sofi_exh and basis_ok:
            mult *= 1.30
        elif sofi_exh:
            mult *= 1.15
        elif sofi_chase:
            mult *= 0.65
    else:
        # Favorite HAR-MR modes benefit from low ER (non-whipsaw) & non-exhausted CB premium
        calm_er = math.isfinite(t.er_30m) and (t.er_30m <= 0.20)
        cb_chase = math.isfinite(t.cb_prem_z_4h) and (sign * t.cb_prem_z_4h > 1.2)
        if cb_chase:
            mult *= 0.65
        elif calm_er:
            mult *= 1.20
    if math.isfinite(t.iv_rv60_ratio) and t.iv_rv60_ratio > 1.45:
        mult *= 0.70
    return mult


def calibrated_kelly_f(
    trade: SimTrade,
    *,
    c_eff: float,
    calibrated: bool = True,
    edge_shrink: float = 0.65,
) -> float:
    """Compute binary Kelly fraction: either raw naive model-EV or Capped-Edge Bayesian Calibrated."""
    raw_ev = max(0.0, trade.p_model - c_eff)
    if not calibrated:
        # Naive unbounded model Kelly (vulnerable to extreme-EV adverse selection)
        q_est = min(0.985, c_eff + edge_shrink * raw_ev)
        return binary_kelly_f(q_est, c_eff)
    # Capped-Edge Calibrated Probability:
    # Prevents over-betting extreme-EV adverse-selection outliers (e.g. ask=0.28, p_model=0.65)
    # while preserving monotonic edge scaling on clean signals (edge <= cap).
    edge_cap = 0.075 if trade.mode.startswith("CREV") else 0.095
    # Discount extreme "too-good-to-be-true" model gaps > 0.16 on underdogs
    if trade.mode.startswith("CREV") and raw_ev > 0.16:
        eff_edge = 0.035
    else:
        eff_edge = min(edge_cap, edge_shrink * raw_ev)
    q_cal = min(0.985, c_eff + eff_edge)
    return binary_kelly_f(q_cal, c_eff)


def size_trade_shares(
    *,
    policy: str,
    bankroll: float,
    free_usdc: float,
    peak_bankroll: float,
    trade: SimTrade,
    edge_shrink: float = 0.65,
    max_single_risk_pct: float = 0.12,
    theta: float = TAKER_THETA,
) -> float:
    """Compute realistic integer share count obeying min_order_shares=5, ask_sz cap, free cash, and DD brake."""
    c_eff = eff_taker_ask(trade.exec_ask, theta)
    if c_eff <= 0.02 or c_eff >= 0.98:
        return 0.0

    is_naive = policy == "naive_k025"
    f_star = calibrated_kelly_f(trade, c_eff=c_eff, calibrated=not is_naive, edge_shrink=edge_shrink)

    # CPPI Drawdown Brake (shared by Kelly policies)
    dd = max(0.0, (peak_bankroll - bankroll) / max(1e-9, peak_bankroll))
    if dd >= 0.22:
        dd_mult = 0.40
    elif dd >= 0.14:
        dd_mult = 0.65
    elif dd >= 0.08:
        dd_mult = 0.85
    else:
        dd_mult = 1.0

    if policy == "flat_6sh":
        raw_shares = 6.0
    elif policy == "const_5usd":
        raw_shares = 5.0 / c_eff
    elif policy == "prop_4pct":
        raw_shares = (0.04 * bankroll) / c_eff
    elif policy in ("naive_k025", "kelly_015", "kelly_025", "kelly_035", "kelly_050", "kelly_tiered"):
        k_map = {
            "naive_k025": 0.25,
            "kelly_015": 0.15,
            "kelly_025": 0.25,
            "kelly_035": 0.35,
            "kelly_050": 0.50,
            "kelly_tiered": 0.25,
        }
        k_frac = k_map[policy]
        conv = conviction_multiplier(trade) if policy == "kelly_tiered" else 1.0
        target_f = min(max_single_risk_pct, k_frac * conv * dd_mult * f_star)
        target_usd = target_f * bankroll
        raw_shares = target_usd / c_eff
    else:
        raise ValueError(f"Unknown policy: {policy}")

    # Enforce liquidity cap and free cash cap (keep 5% reserve)
    usable_cash = max(0.0, free_usdc - 0.05 * bankroll)
    max_cash_sh = usable_cash / c_eff
    max_liq_sh = max(0.0, trade.exec_ask_sz)
    shares = math.floor(min(raw_shares, max_cash_sh, max_liq_sh))

    if shares < MIN_ORDER_SHARES:
        if (
            policy != "flat_6sh"
            and f_star > 0.0
            and MIN_ORDER_SHARES <= max_cash_sh
            and MIN_ORDER_SHARES <= max_liq_sh
            and (MIN_ORDER_SHARES * c_eff) <= 0.10 * bankroll
            and raw_shares >= 2.5
        ):
            shares = int(MIN_ORDER_SHARES)
        elif policy == "flat_6sh" and MIN_ORDER_SHARES <= max_cash_sh and MIN_ORDER_SHARES <= max_liq_sh:
            shares = int(min(6, math.floor(min(max_cash_sh, max_liq_sh))))
        else:
            return 0.0
    return float(shares)


def replay_portfolio(
    trades: list[SimTrade],
    *,
    init_bankroll: float,
    policy: str,
    edge_shrink: float = 0.60,
    max_portfolio_heat: float = 0.35,
    theta: float = TAKER_THETA,
) -> dict[str, Any]:
    """Chronological event-driven replay respecting concurrent open-window collateral locks."""
    ordered = sorted(trades, key=lambda t: t.exec_ts_ms)
    free_usdc = float(init_bankroll)
    peak = float(init_bankroll)
    max_dd = 0.0
    open_pos: list[tuple[int, float, float]] = []  # (settle_ts_ms, locked_cost, pnl_usd)
    n_taken = 0
    total_cost = 0.0
    total_shares = 0.0

    def settle_until(now_ms: int) -> None:
        nonlocal free_usdc, peak, max_dd, open_pos
        still_open = []
        settled_any = False
        for s_ms, locked_c, pnl_u in open_pos:
            if s_ms <= now_ms:
                free_usdc += locked_c + pnl_u
                settled_any = True
            else:
                still_open.append((s_ms, locked_c, pnl_u))
        open_pos = still_open
        if settled_any:
            eq = free_usdc + sum(p[1] for p in open_pos)
            peak = max(peak, eq)
            if peak > 1e-9:
                max_dd = max(max_dd, (peak - eq) / peak)

    for tr in ordered:
        settle_until(tr.exec_ts_ms)
        locked_now = sum(p[1] for p in open_pos)
        equity = free_usdc + locked_now
        if equity <= 5.0:
            break
        # Portfolio heat cap across concurrent multi-horizon BTC exposure
        heat_avail = max(0.0, max_portfolio_heat * equity - locked_now)
        eff_free = min(free_usdc, heat_avail + 0.05 * equity)

        sh = size_trade_shares(
            policy=policy,
            bankroll=equity,
            free_usdc=eff_free,
            peak_bankroll=peak,
            trade=tr,
            edge_shrink=edge_shrink,
            theta=theta,
        )
        if sh < MIN_ORDER_SHARES:
            continue
        c_eff = eff_taker_ask(tr.exec_ask, theta)
        cost = sh * c_eff
        if cost > free_usdc + 1e-9:
            continue
        free_usdc -= cost
        pnl_usd = sh * tr.pnl_per_share
        open_pos.append((tr.window_end_sec * 1000, cost, pnl_usd))
        n_taken += 1
        total_cost += cost
        total_shares += sh

    settle_until(10**18)
    end_eq = free_usdc
    return {
        "init": init_bankroll,
        "end": end_eq,
        "profit": end_eq - init_bankroll,
        "ret_pct": (end_eq - init_bankroll) / init_bankroll,
        "max_dd": max_dd,
        "n_taken": n_taken,
        "avg_sh": total_shares / max(1, n_taken),
        "turnover": total_cost,
    }


def block_bootstrap_30d(
    trades: list[SimTrade],
    *,
    init_bankroll: float,
    policy: str,
    n_paths: int = 5000,
    block_hours: float = 6.0,
    horizon_days: float = 30.0,
    edge_shrink: float = 0.60,
    max_portfolio_heat: float = 0.35,
    theta: float = TAKER_THETA,
    seed: int = 20261210,
) -> dict[str, Any]:
    """Stationary 6-hour block bootstrap preserving intraday regimes & cross-horizon correlation."""
    if not trades:
        return {}
    ordered = sorted(trades, key=lambda t: t.exec_ts_ms)
    t0 = ordered[0].window_start_sec
    t1 = ordered[-1].window_end_sec
    span_hours = max(block_hours, (t1 - t0) / 3600.0)
    n_blocks_src = max(1, int(math.floor(span_hours / block_hours)))
    block_sec = int(block_hours * 3600)

    # Partition trades into contiguous time blocks (including empty blocks so trade frequency is exact!)
    blocks: list[list[SimTrade]] = [[] for _ in range(n_blocks_src)]
    for tr in ordered:
        b_idx = min(n_blocks_src - 1, max(0, int((tr.window_start_sec - t0) // block_sec)))
        blocks[b_idx].append(tr)

    blocks_per_30d = int(round((horizon_days * 24.0) / block_hours))
    rng = np.random.default_rng(seed)

    # Pre-extract per-block tuples for ultra-fast simulation
    is_naive = policy == "naive_k025"
    pre_blocks: list[list[tuple[int, int, float, float, float, float, float]]] = []
    for b in blocks:
        pb = []
        for tr in b:
            c_eff = eff_taker_ask(tr.exec_ask, theta)
            f_star = calibrated_kelly_f(tr, c_eff=c_eff, calibrated=not is_naive, edge_shrink=edge_shrink)
            conv = conviction_multiplier(tr)
            rel_start = tr.exec_ts_ms - (t0 + min(n_blocks_src - 1, max(0, int((tr.window_start_sec - t0) // block_sec))) * block_sec) * 1000
            rel_dur = max(1000, tr.window_end_sec * 1000 - tr.exec_ts_ms)
            pb.append((rel_start, rel_dur, c_eff, tr.pnl_per_share, tr.exec_ask_sz, f_star, conv))
        pre_blocks.append(pb)

    k_map = {
        "naive_k025": 0.25,
        "kelly_015": 0.15,
        "kelly_025": 0.25,
        "kelly_035": 0.35,
        "kelly_050": 0.50,
        "kelly_tiered": 0.25,
    }
    k_frac = k_map.get(policy, 0.0)
    is_kelly = policy in k_map
    is_tiered = policy == "kelly_tiered"

    profits = np.empty(n_paths, dtype=float)
    max_dds = np.empty(n_paths, dtype=float)
    doubled = 0
    dd30_hits = 0

    for p_i in range(n_paths):
        idx_seq = rng.integers(0, n_blocks_src, size=blocks_per_30d)
        free = float(init_bankroll)
        peak = float(init_bankroll)
        mdd = 0.0
        # Open positions: list of (settle_ms, cost, pnl)
        open_pos: list[tuple[int, float, float]] = []
        block_ms = block_sec * 1000

        for step, b_idx in enumerate(idx_seq):
            base_ms = step * block_ms
            for rel_s, rel_d, c_eff, pnl_ps, ask_sz, f_star, conv in pre_blocks[int(b_idx)]:
                now_ms = base_ms + rel_s
                if open_pos:
                    still = []
                    settled = False
                    for s_ms, lc, pu in open_pos:
                        if s_ms <= now_ms:
                            free += lc + pu
                            settled = True
                        else:
                            still.append((s_ms, lc, pu))
                    open_pos = still
                    if settled:
                        eq_s = free + sum(x[1] for x in open_pos)
                        if eq_s > peak:
                            peak = eq_s
                        elif peak > 1e-9:
                            dd_now = (peak - eq_s) / peak
                            if dd_now > mdd:
                                mdd = dd_now

                locked_now = sum(x[1] for x in open_pos)
                eq = free + locked_now
                if eq <= 5.0:
                    continue
                heat_avail = max(0.0, max_portfolio_heat * eq - locked_now)
                eff_free = min(free, heat_avail + 0.05 * eq)
                usable = max(0.0, eff_free - 0.05 * eq)

                if policy == "flat_6sh":
                    raw_sh = 6.0
                elif policy == "const_5usd":
                    raw_sh = 5.0 / c_eff
                elif policy == "prop_4pct":
                    raw_sh = (0.04 * eq) / c_eff
                else:
                    dd_c = max(0.0, (peak - eq) / peak) if peak > 1e-9 else 0.0
                    dd_m = 0.40 if dd_c >= 0.22 else (0.65 if dd_c >= 0.14 else (0.85 if dd_c >= 0.08 else 1.0))
                    tf = min(0.12, k_frac * (conv if is_tiered else 1.0) * dd_m * f_star)
                    raw_sh = (tf * eq) / c_eff

                max_sh = min(usable / c_eff, ask_sz)
                sh = math.floor(min(raw_sh, max_sh))
                if sh < MIN_ORDER_SHARES:
                    if (
                        is_kelly
                        and f_star > 0.0
                        and MIN_ORDER_SHARES <= max_sh
                        and (MIN_ORDER_SHARES * c_eff) <= 0.10 * eq
                        and raw_sh >= 2.5
                    ):
                        sh = int(MIN_ORDER_SHARES)
                    elif policy == "flat_6sh" and MIN_ORDER_SHARES <= max_sh:
                        sh = int(min(6, math.floor(max_sh)))
                    else:
                        continue
                cost = sh * c_eff
                if cost > free + 1e-9:
                    continue
                free -= cost
                open_pos.append((now_ms + rel_d, cost, sh * pnl_ps))

        # Final settle
        for _, lc, pu in open_pos:
            free += lc + pu
        if free > peak:
            peak = free
        elif peak > 1e-9:
            dd_now = (peak - free) / peak
            if dd_now > mdd:
                mdd = dd_now

        profits[p_i] = free - init_bankroll
        max_dds[p_i] = mdd
        if free >= 2.0 * init_bankroll:
            doubled += 1
        if mdd >= 0.30:
            dd30_hits += 1

    med_prof = float(np.median(profits))
    p90_dd = float(np.percentile(max_dds, 90))
    return {
        "policy": policy,
        "init": init_bankroll,
        "med_profit": med_prof,
        "mean_profit": float(np.mean(profits)),
        "p25_profit": float(np.percentile(profits, 25)),
        "p75_profit": float(np.percentile(profits, 75)),
        "med_ret_pct": med_prof / init_bankroll,
        "med_dd": float(np.median(max_dds)),
        "p90_dd": p90_dd,
        "p95_dd": float(np.percentile(max_dds, 95)),
        "p_2x": doubled / n_paths,
        "p_dd30": dd30_hits / n_paths,
        "p_pos": float(np.mean(profits > 0)),
        "calmar": (med_prof / init_bankroll) / max(0.01, p90_dd),
    }


def run_section_3(sec2_out: dict[str, Any]) -> None:
    print("\n" + "=" * 96)
    print("SECTION 3: MAXIMUM-PROFIT SIZING & COMPOUNDING ENGINE (KELLY + LIQUIDITY + DD BRAKE)")
    print("=" * 96)

    # 3A. Mathematical Contrast: Underdog vs Favorite under Flat Shares vs Kelly
    print("\n--- 3A. Mathematical Sizing Distortion: Flat 6 Shares vs Binary Kelly ($100 Bankroll) ---")
    examples = [
        ("High-EV Underdog", 0.30, 0.45),
        ("Core Underdog (CREV15)", 0.35, 0.50),
        ("Mid Underdog", 0.42, 0.55),
        ("Balanced Fav (HAR-1h)", 0.70, 0.78),
        ("Late Favorite", 0.80, 0.84),
        ("Heavy Favorite", 0.88, 0.905),
    ]
    print(
        f"{'Profile':24s} | {'Ask':>5s} {'c_eff':>6s} {'q':>5s} {'Edge':>6s} | "
        f"{'f*':>6s} | {'Flat6 $Risk':>11s} {'Flat6 EV$':>9s} | {'0.25xK Sh':>9s} {'0.25xK $':>8s} {'0.25xK EV$':>10s}"
    )
    print("-" * 116)
    for name, p, q in examples:
        c = eff_taker_ask(p, TAKER_THETA)
        edge = q - c
        f_st = binary_kelly_f(q, c)
        f6_risk = 6.0 * c
        f6_ev = 6.0 * edge
        k_usd = 0.25 * f_st * 100.0
        k_sh = math.floor(k_usd / c)
        k_ev = k_sh * edge
        print(
            f"{name:24s} | {p:5.2f} {c:6.4f} {q:5.3f} {edge:+6.4f} | "
            f"{f_st:6.1%} | ${f6_risk:10.2f} ${f6_ev:+8.3f} | {k_sh:9d} ${k_sh*c:7.2f} ${k_ev:+9.3f}"
        )

    # Build two OOS-validated multi-horizon portfolios at L1500, theta=0.05:
    # (A) Flagship Core Portfolio (strictly 1 trade per window per horizon):
    #     BTC 15m CREV Blend + BTC 1h HAR-MR Blend (EV>=0.04) + BTC 4h HAR-MR Live Spec
    # (B) High-Profit Dual-Mode 1h Upgrade: adds non-overlapping BTC 1h CREV Underdog on 1h windows
    #     where HAR-1h Favorite did not already trigger!
    t15 = sec2_out["trades_15m"]["2. CREV-15m Blend(RV60+DVOL) EV>=0.06"]
    t1h_fav = sec2_out["trades_1h"]["4. HAR-1h Blend65/35 + EV>=0.04 (0.55-0.90, t>=1200)"]
    t1h_und = sec2_out["trades_1h"]["8. CREV-1h Underdog (0.18-0.48, Blend EV>=0.05)"]
    t4h = sec2_out["trades_4h"]["1. HAR-4h Live Spec (HAR+DVOL25+t12, t>=7200)"]

    # Strict max-1-entry-per-1h-window unified 1h stream (whichever triggers first chronologically)
    by_cid_1h: dict[str, SimTrade] = {}
    for tr in sorted(t1h_fav + t1h_und, key=lambda x: x.exec_ts_ms):
        if tr.condition_id not in by_cid_1h:
            by_cid_1h[tr.condition_id] = tr
    t1h_dual = sorted(by_cid_1h.values(), key=lambda x: x.exec_ts_ms)

    core_combined = sorted(t15 + t1h_fav + t4h, key=lambda t: t.exec_ts_ms)
    dual_combined = sorted(t15 + t1h_dual + t4h, key=lambda t: t.exec_ts_ms)
    span_hrs = (dual_combined[-1].window_end_sec - dual_combined[0].window_start_sec) / 3600.0

    print(
        f"\n--- 3B. Multi-Horizon Portfolio Streams (L1500, theta=0.05, Span={span_hrs:.1f}h = {span_hrs/24:.2f}d) ---"
    )
    for lbl, sub in (
        ("BTC 15m CREV (Blend)", t15),
        ("BTC 1h HAR-MR Fav (EV>=0.04)", t1h_fav),
        ("BTC 1h Dual-Mode (1/win)", t1h_dual),
        ("BTC 4h HAR-MR Live Spec", t4h),
        ("CORE (15m + 1hFav + 4h)", core_combined),
        ("FLAGSHIP (15m + 1hDual + 4h)", dual_combined),
    ):
        s = summarize_trades(sub)
        print(
            f"  {lbl:30s}: N={s['n']:3d} ({s['n']/(span_hrs/24):.1f}/day), WR={s['wr']:.1%}, "
            f"avg_px={s['avg_px']:.3f}, PnL/1sh={s['pnl_1sh']:+.3f}, ROI={s['roi']:+.1%}"
        )

    # 3C. Chronological Replay + 5,000-path 30-Day Block Bootstrap on CORE and FLAGSHIP
    policies = [
        "flat_6sh",
        "const_5usd",
        "prop_4pct",
        "naive_k025",
        "kelly_015",
        "kelly_025",
        "kelly_035",
        "kelly_050",
        "kelly_tiered",
    ]

    for port_name, port_trades in (("CORE (15m+1hFav+4h)", core_combined), ("FLAGSHIP (15m+1hDual+4h)", dual_combined)):
        for init_b in (100.0, 200.0):
            print(
                f"\n--- 3C. [{port_name}] Starting Bankroll = ${init_b:.0f} "
                f"(Capped-Edge Calibrated Kelly, min_sh=5, L1 ask_sz cap, 35% Heat) ---"
            )
            print(
                f"{'Policy':14s} | {'Replay End/PnL/DD':>22s} | "
                f"{'30d Med$/Mean$':>18s} | {'P25..P75 $':>18s} | "
                f"{'MedDD/P90DD':>12s} | {'P(2x)':>6s} {'P(DD30)':>7s} {'Calmar':>7s}"
            )
            print("-" * 122)
            for pol in policies:
                rep = replay_portfolio(port_trades, init_bankroll=init_b, policy=pol, edge_shrink=0.65)
                boot = block_bootstrap_30d(
                    port_trades, init_bankroll=init_b, policy=pol, n_paths=5000, block_hours=6.0, edge_shrink=0.65
                )
                print(
                    f"{pol:14s} | ${rep['end']:6.1f} ({rep['profit']:+6.1f}) {rep['max_dd']:5.1%} | "
                    f"${boot['med_profit']:+7.1f}/${boot['mean_profit']:+7.1f} | "
                    f"${boot['p25_profit']:+6.1f}..${boot['p75_profit']:+7.1f} | "
                    f"{boot['med_dd']:5.1%}/{boot['p90_dd']:5.1%} | "
                    f"{boot['p_2x']:6.1%} {boot['p_dd30']:7.1%} {boot['calmar']:7.2f}"
                )

    # 3D. Haircut Sensitivity Stress Test ($100 Bankroll, CORE Portfolio)
    print("\n--- 3D. Haircut Sensitivity Stress Test ($100 Bankroll, CORE 15m+1hFav+4h) ---")
    for shrink in (0.45, 0.55, 0.65, 0.80):
        for pol in ("kelly_025", "kelly_tiered"):
            boot = block_bootstrap_30d(
                core_combined, init_bankroll=100.0, policy=pol, n_paths=3000, block_hours=6.0, edge_shrink=shrink
            )
            print(
                f"  shrink={shrink:.2f} {pol:13s}: 30d Med=${boot['med_profit']:+7.1f}, "
                f"P90_DD={boot['p90_dd']:5.1%}, P(2x)={boot['p_2x']:5.1%}, P(DD30)={boot['p_dd30']:5.1%}, "
                f"Calmar={boot['calmar']:.2f}"
            )


def main() -> None:
    print("Loading canonical zero-lookahead BTC dataset from", DATA_DIR)
    data = load_canonical_btc_data()
    for iv in (5, 15, 60, 240):
        w = data.horizon_windows[iv]
        t = data.horizon_ticks[iv]
        print(
            f"  BTC {iv:3d}m: {len(w):4d} resolved windows ({w['spot_ofi_5m'].notna().sum():4d} w/ intel), "
            f"{len(t):6d} deduplicated book ticks"
        )
    run_section_1(data)
    sec2_out = run_section_2(data)
    run_section_3(sec2_out)


if __name__ == "__main__":
    main()
