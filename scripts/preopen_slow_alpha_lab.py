#!/usr/bin/env python3
"""PreOpen-5m slow-variable / cross-asset / regime alpha lab (BTC & ETH sleeves).

Research script (does NOT touch production code). Investigates slow, cheap,
strictly causal signals for the Polymarket BTC/ETH 5m pre-open window.

CAUSALITY (corrected in v2): for a target window whose first 1m bar sits at
index ``idx`` (open_time a multiple of 300s), the production probe evaluates at
t = -65s, i.e. ``signal_ts = ts[idx] - 65``. A 1m bar ``j`` (open ts[j],
close ts[j]+60) is strictly closed at the probe iff ``ts[j] + 60 <= ts[idx] - 65``,
which for contiguous 1m bars is exactly ``ref = idx - 3`` (bar idx-2 closes at
t = -60s and is NOT yet closed at -65s; the previous iteration of this lab
used ref = idx-2, which is NOT strictly causal and whose numbers are VOID).
``load_sleeve`` asserts the equivalence ``ref == searchsorted(close_ts, signal_ts) - 1``.

Validation protocol (fixed a priori):
  Train   = window open in [2024-11-26, 2025-11-30]
  Val     = window open in [2025-12-01, 2026-05-31]
  Holdout = window open in [2026-06-01, 2026-11-29]
Feature directions, lambdas and thresholds are selected on Train(+Val) only.

HOLDOUT HONESTY (corrected in v2): this script evaluates the Holdout split for
EVERY candidate (all univariates, gates, augmentations, composites) in a single
batch run. The Holdout numbers are therefore NOT a one-shot evaluation of a few
frozen candidates; they are post-hoc research evaluation with a real (if mild)
selection-lookahead, and must be read accordingly. The previous report's
"one-shot / pristine" language was wrong and is retracted.

Labels (both reported; primary = twap4):
  y_twap4 = twap4[idx+4] >= twap4[idx-1]   (Regime-2 matched, window TWAP direction)
  y_spot  = close[idx+4] >= open[idx]      (spot direction robustness)
Labels are future outcomes (settlement), not causal inputs.

EV convention: Buy-Only Capped-FAK taker at ask 0.51 with the real 2026
dynamic taker fee fee = theta * p * (1-p), theta = 0.05  ->  fee(0.51) = 1.2495c.
EV per share (cents) = WR% - (51 + fee*100) = WR% - 52.2495.

PRODUCTION PARITY: v3_ma_score / v2_score replicate src/poly_mm/preopen_mr_5m.py
formula-by-formula: VWAP = sum(quote_volume)/sum(max(0,volume)) with the
quote_volume<=0 & volume>0 -> volume*close backfill; ATR = Wilder(14) over the
trailing max(14*6, 84) bars with first-window TR = max(0, high-low) and floor
max(atr, close*1.5e-4). parity_check.py verifies against the real production
functions on fixed time slices (run with the project venv).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("/Users/elysioneins/orca/workspaces/predict/predict/data")
OUT_DIR = Path(
    "/Users/elysioneins/Library/Application Support/orca/chat-scratch/"
    "75e6237d069caf6e2b132b8551cde60b/slow-alpha"
)

TRAIN_END_TS = int(pd.Timestamp("2025-12-01 00:00:00+00:00").timestamp())
VAL_END_TS = int(pd.Timestamp("2026-06-01 00:00:00+00:00").timestamp())
HOLD_END_TS = int(pd.Timestamp("2026-11-30 00:00:00+00:00").timestamp())

FEE_THETA = 0.05
ASK = 0.51
COST_C = (ASK + FEE_THETA * ASK * (1 - ASK)) * 100.0  # 52.2495 cents
MIN_HIST = 3100  # bars of contiguous history (V3 EMA50 on 60m closes needs 3000)
BOOT_REPS = 400
RNG = np.random.default_rng(42)

# ---------------------------------------------------------------------------
# Production-frozen V2 constants (copied verbatim from src/poly_mm/preopen_mr_5m.py)
# ---------------------------------------------------------------------------
_V2_5M_WEIGHTS_SPOT = {
    "r_0_1m": -0.12,
    "r_0_5m": -0.18,
    "r_5_15m": -0.20,
    "r_15_60m": -0.16,
    "r_60_240m": -0.06,
    "vwap_60m": -0.14,
    "pos_60m": -0.08,
    "s_ofi_15m": -0.06,
}
_V2_5M_WEIGHTS_FULL = {
    "r_0_1m": -0.0936,
    "r_0_5m": -0.1404,
    "r_5_15m": -0.156,
    "r_15_60m": -0.1248,
    "r_60_240m": -0.0468,
    "vwap_60m": -0.1092,
    "pos_60m": -0.0624,
    "s_ofi_15m": -0.0468,
    "p_ofi_15m": -0.10,
    "basis_chg_5m": 0.06,
    "peer_p_ofi_15m": -0.06,
}
_V2_SLEEVE_STATS = {
    ("BTC", "v2_5m"): {
        "r_0_1m": (0.004471, 0.989222),
        "r_0_5m": (-0.000257, 1.02313),
        "r_5_15m": (0.001392, 0.990783),
        "r_15_60m": (0.015797, 0.911256),
        "r_60_240m": (0.050173, 1.014168),
        "vwap_60m": (0.015424, 0.854777),
        "pos_60m": (0.007198, 0.307361),
        "s_ofi_15m": (-0.039612, 0.235071),
        "p_ofi_15m": (-0.010746, 0.178772),
        "basis_chg_5m": (-0.000095, 0.869399),
        "peer_p_ofi_15m": (-0.012955, 0.128092),
    },
    ("ETH", "v2_5m"): {
        "r_0_1m": (0.00512, 0.99369),
        "r_0_5m": (-0.000029, 1.001927),
        "r_5_15m": (0.002214, 0.968469),
        "r_15_60m": (0.022352, 0.8857),
        "r_60_240m": (0.050658, 1.027439),
        "vwap_60m": (0.027037, 0.806238),
        "pos_60m": (0.01501, 0.286057),
        "s_ofi_15m": (-0.010468, 0.196949),
        "p_ofi_15m": (-0.010599, 0.151401),
        "basis_chg_5m": (-0.00009, 1.126235),
        "peer_p_ofi_15m": (-0.013029, 0.138802),
    },
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def taker_fee_5m(p: float) -> float:
    return FEE_THETA * p * (1 - p)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (50.0, 50.0)
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return ((center - half) * 100.0, (center + half) * 100.0)


def ema_series(x: np.ndarray, period: int) -> np.ndarray:
    """EMA with production seeding (SMA of first `period` values)."""
    out = np.full(len(x), np.nan)
    if len(x) < period:
        return out
    alpha = 2.0 / (period + 1.0)
    val = float(np.mean(x[:period]))
    out[period - 1] = val
    for i in range(period, len(x)):
        val = alpha * float(x[i]) + (1.0 - alpha) * val
        out[i] = val
    return out


def qv_backfill(qv: np.ndarray, v: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Production backfill: quote_volume if >0; volume*close if qv<=0 and volume>0; else 0."""
    return np.where(qv > 0.0, qv, np.where(v > 0.0, v * c, 0.0))


def prod_atr14(h: np.ndarray, lo: np.ndarray, c: np.ndarray, period: int = 14) -> np.ndarray:
    """EXACT vectorized replica of production _wilder_atr_1m.

    Window = trailing max(period*6, 84) bars; first TR of the window = max(0, hi-lo);
    remaining TRs vs in-window previous close; seed = mean(first `period` TRs of the
    window); Wilder recursion; floor max(atr, close*1.5e-4). Implemented as a fixed
    kernel convolution (the recursion is linear) plus a first-TR correction.
    """
    n = len(c)
    tr = np.empty(n, dtype=np.float64)
    tr[0] = max(0.0, h[0] - lo[0])
    tr[1:] = np.maximum(h[1:] - lo[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(lo[1:] - c[:-1])))
    win = max(period * 6, 84)
    decay = (period - 1.0) / period
    ii = np.arange(win)
    k = np.where(
        ii < period,
        (1.0 / period) * decay ** (win - period),
        (1.0 / period) * decay ** (win - 1 - ii),
    )
    conv = np.convolve(tr, k[::-1])[:n]  # conv[ref] = sum_i k[i]*tr[ref-win+1+i]
    j0 = np.arange(n) - win + 1  # first window bar for each position
    valid = j0 >= 0
    corr = np.zeros(n)
    corr[valid] = k[0] * (np.maximum(0.0, h[j0[valid]] - lo[j0[valid]]) - tr[j0[valid]])
    atr = conv + corr
    return np.maximum(atr, c * 1.5e-4)


def trail_sum(a: np.ndarray, end: np.ndarray, k: int) -> np.ndarray:
    cs = np.concatenate([[0.0], np.cumsum(a)])
    return cs[end + 1] - cs[end + 1 - k]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


class SleeveData:
    pass


def load_sleeve(sym: str, peers: list[str]) -> SleeveData:
    spot = pd.read_parquet(DATA_DIR / f"{sym.lower()}_1m.parquet").sort_values("open_time")
    perp = pd.read_parquet(DATA_DIR / f"{sym.lower()}_perp_1m.parquet").sort_values("open_time")
    cols = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "taker_buy_base",
        "taker_buy_quote",
    ]
    df = spot[cols].copy()
    df = df.merge(
        perp[["open_time", "close", "volume", "taker_buy_base"]].rename(
            columns={"close": "p_close", "volume": "p_vol", "taker_buy_base": "p_tbb"}
        ),
        on="open_time",
        how="left",
    )
    peer_cols = {}
    for p in peers:
        pdf = pd.read_parquet(DATA_DIR / f"{p.lower()}_1m.parquet")[["open_time", "close"]]
        df = df.merge(pdf.rename(columns={"close": f"{p}_close"}), on="open_time", how="left")
        peer_cols[p] = df[f"{p}_close"].to_numpy(dtype=np.float64)

    ts_sec = (df["open_time"].astype("int64") // 10**9).to_numpy()
    d = SleeveData()
    d.sym = sym
    d.ts = ts_sec
    d.o = df["open"].to_numpy(np.float64)
    d.h = df["high"].to_numpy(np.float64)
    d.l = df["low"].to_numpy(np.float64)
    d.c = df["close"].to_numpy(np.float64)
    d.v = df["volume"].to_numpy(np.float64)
    d.qv = df["quote_volume"].to_numpy(np.float64)
    d.tbb = df["taker_buy_base"].to_numpy(np.float64)
    # Perp parquets start a few minutes later than spot -> left-merge leaves
    # leading NaNs. Without a fill, one NaN permanently poisons every
    # downstream cumsum-based trail_sum (NaN propagation), silently zeroing
    # p_ofi/peer_p_ofi for ALL windows. Eval-range perp data is contiguous
    # (verified: NaN only in the first 5 rows), so 0-fill for volumes and
    # bfill for close reproduces production's contiguous-klines semantics
    # exactly on every eval window.
    d.pc = df["p_close"].bfill().to_numpy(np.float64)
    d.pv = df["p_vol"].fillna(0.0).to_numpy(np.float64)
    d.ptbb = df["p_tbb"].fillna(0.0).to_numpy(np.float64)
    if not (np.isfinite(d.pc).all() and np.isfinite(d.pv).all() and np.isfinite(d.ptbb).all()):
        raise AssertionError("perp merge left non-finite values inside the eval range")
    d.peers = peer_cols
    d.peer_names = peers

    dt_diff = np.diff(ts_sec, prepend=ts_sec[0] - 60)
    bad = (dt_diff != 60).astype(np.int64)
    bad_cs = np.concatenate([[0], np.cumsum(bad)])
    idx_all = np.where(ts_sec % 300 == 0)[0]
    idx = idx_all[(idx_all >= MIN_HIST) & (idx_all + 4 < len(df))]
    idx = idx[(bad_cs[idx + 5] - bad_cs[idx - (MIN_HIST - 5)]) == 0]
    d.idx = idx
    # Strict causality: at the production probe (t = -65s) only bars with
    # close_time = ts + 60 <= ts[idx] - 65 are closed -> ref = idx - 3
    # (idx-2 closes at t=-60s, after the probe). Asserted against an explicit
    # searchsorted on close timestamps so the invariant is checked, not assumed.
    close_ts = ts_sec + 60
    signal_ts = ts_sec[idx] - 65
    ref_explicit = np.searchsorted(close_ts, signal_ts, side="right") - 1
    if not (ref_explicit == idx - 3).all():
        raise AssertionError("contiguous-bar assumption broken: ref != idx-3")
    d.ref = idx - 3

    twap4 = 0.25 * (d.o + d.h + d.l + d.c)
    d.twap4 = twap4
    d.y_twap4 = (twap4[idx + 4] >= twap4[idx - 1]).astype(np.float64)
    d.y_spot = (d.c[idx + 4] >= d.o[idx]).astype(np.float64)

    wopen = ts_sec[idx]
    d.split = np.where(wopen < TRAIN_END_TS, 0, np.where(wopen < VAL_END_TS, 1, 2))
    d.months = pd.to_datetime(wopen, unit="s", utc=True).strftime("%Y-%m").to_numpy()
    d.days = pd.to_datetime(wopen, unit="s", utc=True).strftime("%Y-%m-%d").to_numpy()
    d.hours = (wopen % 86400) // 3600
    d.dow = pd.to_datetime(wopen, unit="s", utc=True).dayofweek.to_numpy()
    return d


# ---------------------------------------------------------------------------
# Baseline replicas (production-faithful, vectorized)
# ---------------------------------------------------------------------------


def tf_close_positions(ts: np.ndarray, tf_s: int) -> np.ndarray:
    return np.where((ts + 60) % tf_s == 0)[0]


def v3_ma_score(d: SleeveData) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized replica of compute_preopen_v3_ma_score (weights 0.35/0.30/0.20/0.15)."""
    ref = d.ref
    c, h, lo = d.c, d.h, d.l
    atr = prod_atr14(h, lo, c, 14)[ref]

    lr1 = np.zeros(len(c))
    lr1[1:] = np.log(c[1:] / c[:-1])
    lr1[~np.isfinite(lr1)] = 0.0
    rv60 = np.maximum(np.sqrt(trail_sum(lr1**2, ref, 60) / 60.0) * 1e4, 0.5)

    spot = c[ref]

    # 1m EMAs over all closes up to ref
    ema1_20 = ema_series(c, 20)[ref]
    ema1_50 = ema_series(c, 50)[ref]

    tf_series = {}
    for tf in (5, 15, 60):
        pos = tf_close_positions(d.ts, tf * 60)
        pos = pos[pos <= ref.max()]  # positions are absolute; will mask by <= ref later
        tf_series[tf] = (pos, c[pos])

    def ema_at(tf: int, period: int) -> np.ndarray:
        pos, vals = tf_series[tf]
        e = ema_series(vals, period)
        j = np.searchsorted(pos, ref, side="right") - 1  # last tf-close <= ref
        out = np.full(len(ref), np.nan)
        ok = j >= 0
        out[ok] = e[np.clip(j[ok], 0, len(e) - 1)]
        # invalidate where the tf series value at j is NaN (EMA not yet seeded)
        jj = np.clip(j[ok], 0, len(e) - 1)
        out[ok] = np.where(np.isnan(e[jj]), np.nan, out[ok])
        return out

    fast_vals = np.column_stack([ema1_20, ema1_50, ema_at(5, 7)])
    fast_diffs = np.clip((fast_vals - spot[:, None]) / atr[:, None], -6, 6)
    fast_mag = np.clip(np.nanmean(fast_diffs, axis=1) / 2.5, -3, 3)

    struct_vals = np.column_stack(
        [
            ema_at(5, 20),
            ema_at(5, 50),
            ema_at(15, 20),
            ema_at(15, 50),
            ema_at(60, 20),
            ema_at(60, 50),
        ]
    )
    struct_diffs = np.clip((struct_vals - spot[:, None]) / atr[:, None], -8, 8)
    with np.errstate(invalid="ignore"):
        struct_mean = np.nanmean(struct_diffs, axis=1)
    struct_mag = np.clip(struct_mean / 3.0, -3, 3)
    struct_mag = np.where(np.isnan(struct_mag), fast_mag, struct_mag)

    prev_5m = c[ref - 5]
    ret_5m_atr = (spot - prev_5m) / atr
    stretch = np.clip(-ret_5m_atr / 2.5, -3, 3)

    # vwap60 over bars ref-59..ref: production VWAP = sum(qv)/sum(max(0,volume))
    # with qv backfill; fallback = mean of last 60 closes when volume sum ~ 0
    vsum = trail_sum(np.maximum(d.v, 0.0), ref, 60)
    qsum = trail_sum(qv_backfill(d.qv, d.v, c), ref, 60)
    csum = trail_sum(c, ref, 60)
    vwap60 = np.where(vsum > 1e-12, qsum / np.maximum(vsum, 1e-12), csum / 60.0)
    vwap_grav = np.clip(((vwap60 - spot) / atr) / 3.0, -3, 3)

    score = 0.35 * fast_mag + 0.30 * struct_mag + 0.20 * stretch + 0.15 * vwap_grav
    valid = np.isfinite(score) & np.isfinite(atr) & (atr > 0)
    return np.where(valid, score, np.nan), rv60


def v2_score(
    d: SleeveData, rv60: np.ndarray, full: bool, peers_perp: dict[str, np.ndarray]
) -> np.ndarray:
    """Vectorized replica of compute_preopen_v2_score (v2_5m sleeve)."""
    ref = d.ref
    c, pc = d.c, d.pc
    stats = _V2_SLEEVE_STATS[(d.sym, "v2_5m")]
    weights = _V2_5M_WEIGHTS_FULL if full else _V2_5M_WEIGHTS_SPOT

    qv_eff = qv_backfill(d.qv, d.v, c)

    def vwap_dev(win: int) -> np.ndarray:
        vsum = trail_sum(np.maximum(d.v, 0.0), ref, win)
        qsum = trail_sum(qv_eff, ref, win)
        vwap = np.where(vsum > 1e-12, qsum / np.maximum(vsum, 1e-12), c[ref])
        return np.log(c[ref] / vwap) * 1e4 / (rv60 * math.sqrt(win / 3.0))

    def pos_rng(win: int) -> np.ndarray:
        hh = pd.Series(d.h).rolling(win).max().to_numpy()[ref]
        ll = pd.Series(d.l).rolling(win).min().to_numpy()[ref]
        rng = hh - ll
        out = np.where(rng > 1e-12, (c[ref] - ll) / rng - 0.5, 0.0)
        return out

    def ofi(vols: np.ndarray, tbbs: np.ndarray, win: int) -> np.ndarray:
        sv = trail_sum(np.maximum(vols, 0.0), ref, win)
        sb = trail_sum(np.maximum(tbbs, 0.0), ref, win)
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.clip((2.0 * sb - sv) / sv, -1, 1)
        out = np.where(sv > 1e-12, ratio, 0.0)
        return out

    def lr(k: int) -> np.ndarray:
        return np.log(c[ref] / c[ref - k]) * 1e4

    raw = {
        "r_0_1m": lr(1) / rv60,
        "r_0_5m": lr(5) / (rv60 * math.sqrt(5.0)),
        "r_5_15m": np.log(c[ref - 5] / c[ref - 15]) * 1e4 / (rv60 * math.sqrt(10.0)),
        "r_15_60m": np.log(c[ref - 15] / c[ref - 60]) * 1e4 / (rv60 * math.sqrt(45.0)),
        "r_60_240m": np.log(c[ref - 60] / c[ref - 240]) * 1e4 / (rv60 * math.sqrt(180.0)),
        "vwap_60m": vwap_dev(60),
        "pos_60m": pos_rng(60),
        "s_ofi_15m": ofi(d.v, d.tbb, 15),
    }
    if full:
        raw["p_ofi_15m"] = ofi(d.pv, d.ptbb, 15)
        basis_now = np.log(pc[ref] / c[ref]) * 1e4
        basis_prev = np.log(pc[ref - 5] / c[ref - 5]) * 1e4
        raw["basis_chg_5m"] = basis_now - basis_prev
        peer_ofis = []
        for _p, (pv, ptbb) in peers_perp.items():
            peer_ofis.append(ofi(pv, ptbb, 15))
        raw["peer_p_ofi_15m"] = np.nanmean(np.column_stack(peer_ofis), axis=1)

    score = np.zeros(len(ref))
    for k, w in weights.items():
        mu, sd = stats[k]
        z = np.clip((raw[k] - mu) / sd, -5, 5)
        score = score + w * z
    return score


# ---------------------------------------------------------------------------
# Candidate slow features (all strictly causal at ref)
# ---------------------------------------------------------------------------


def build_features(d: SleeveData, rv60: np.ndarray, atr14: np.ndarray) -> dict[str, np.ndarray]:
    ref = d.ref
    c, h, lo, o = d.c, d.h, d.l, d.o
    feats: dict[str, np.ndarray] = {}

    def lr_arr(off0: int, off1: int) -> np.ndarray:
        return np.log(c[ref - off0] / c[ref - off1]) * 1e4

    rv15 = np.sqrt(trail_sum(np.log(c[1:] / c[:-1]) ** 2, ref - 1, 15) / 15.0) * 1e4

    # --- trend / regime ---
    path60 = trail_sum(np.abs(np.diff(c, prepend=c[0])), ref, 60)
    er60 = np.abs(c[ref] - c[ref - 60]) / np.maximum(path60, 1e-12)
    path240 = trail_sum(np.abs(np.diff(c, prepend=c[0])), ref, 240)
    er240 = np.abs(c[ref] - c[ref - 240]) / np.maximum(path240, 1e-12)
    lr1 = np.zeros(len(c))
    lr1[1:] = np.log(c[1:] / c[:-1])
    drift_z = trail_sum(lr1, ref, 60) / 60.0 / (rv60 / 1e4 / math.sqrt(60.0)) * 1.0
    feats["er_60m"] = er60
    feats["er_240m"] = er240
    feats["drift_z_60m"] = drift_z

    # --- range position ---
    for win, tag in ((240, "240m"), (1440, "24h")):
        hh = pd.Series(h).rolling(win).max().to_numpy()[ref]
        ll = pd.Series(lo).rolling(win).min().to_numpy()[ref]
        rng = hh - ll
        feats[f"pos_{tag}"] = np.where(rng > 1e-12, (c[ref] - ll) / rng - 0.5, 0.0)

    # 5m EMA separation (trend direction & strength), rv-normalized
    pos5 = tf_close_positions(d.ts, 300)
    e5_20 = ema_series(c[pos5], 20)
    e5_50 = ema_series(c[pos5], 50)
    j5 = np.searchsorted(pos5, ref, side="right") - 1
    e20 = e5_20[np.clip(j5, 0, len(e5_20) - 1)]
    e50 = e5_50[np.clip(j5, 0, len(e5_50) - 1)]
    feats["ma_sep_5m"] = (e20 - e50) / c[ref] * 1e4 / (rv60 * math.sqrt(5.0))

    # --- vol ---
    feats["rv_15m"] = rv15
    feats["rv_60m"] = rv60
    feats["rv_ratio_15_60"] = rv15 / np.maximum(rv60, 0.5)
    # vol-of-vol: CV of last 12 five-minute RVs (window-sampled, all closed at ref)
    rv5_w = np.sqrt(trail_sum(lr1**2, ref, 5) / 5.0) * 1e4
    vov = (
        pd.Series(rv5_w).rolling(12, min_periods=8).std()
        / pd.Series(rv5_w).rolling(12, min_periods=8).mean()
    )
    feats["vov_12x5m"] = vov.to_numpy()
    # vol regime: rv60 vs its trailing 24h median (288 windows, strictly prior)
    rv60_w = pd.Series(rv60)
    med = rv60_w.shift(1).rolling(288, min_periods=100).median()
    feats["vol_regime_24h"] = (rv60_w / med.replace(0, np.nan)).to_numpy()

    # --- volume anomaly ---
    qv5_w = pd.Series(trail_sum(qv_backfill(d.qv, d.v, c), ref, 5))
    medq = qv5_w.shift(1).rolling(288, min_periods=100).median()
    feats["qv_z_5m"] = (qv5_w / medq.replace(0, np.nan)).to_numpy()

    # --- candle anatomy (last closed bars) ---
    rng1 = np.maximum(h[ref] - lo[ref], 1e-12)
    feats["close_loc_1m"] = (c[ref] - lo[ref]) / rng1 - 0.5
    h5 = pd.Series(h).rolling(5).max().to_numpy()[ref]
    l5 = pd.Series(lo).rolling(5).min().to_numpy()[ref]
    o5 = o[ref - 4]
    rng5 = np.maximum(h5 - l5, 1e-12)
    feats["close_loc_5m"] = (c[ref] - l5) / rng5 - 0.5
    feats["shadow_imb_5m"] = ((np.minimum(o5, c[ref]) - l5) - (h5 - np.maximum(o5, c[ref]))) / rng5

    # --- cross-asset ---
    own_r15 = lr_arr(0, 15)
    signs = []
    for p in d.peer_names:
        pc_ = d.peers[p]
        peer_r15 = np.log(pc_[ref] / pc_[ref - 15]) * 1e4
        feats[f"rel_{p}_15m"] = peer_r15 - own_r15
        signs.append(np.sign(peer_r15))
    breadth = np.nanmean(np.column_stack(signs), axis=1)
    feats["breadth_15m"] = breadth
    feats["align_peer_15m"] = np.sign(own_r15) * breadth

    # lead-lag corr (60m rolling, 1m log returns) with first peer
    p0 = d.peers[d.peer_names[0]]
    lr_p0 = np.full(len(c), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        lr_p0[1:] = np.log(p0[1:] / p0[:-1])
    corr_w = (
        pd.Series(lr1).rolling(60, min_periods=40).corr(pd.Series(np.nan_to_num(lr_p0, nan=np.nan)))
    )
    feats["corr_peer_60m"] = corr_w.to_numpy()[ref]

    # --- session (conditioning only) ---
    feats["funding_flag"] = np.isin(d.hours, [0, 8, 16]).astype(np.float64)
    feats["weekend"] = (d.dow >= 5).astype(np.float64)
    feats["hour_utc"] = d.hours.astype(np.float64)

    # --- trend alignment of rv-normalized multi-TF returns ---
    r5 = lr_arr(0, 5) / (rv60 * math.sqrt(5.0))
    r15 = np.log(c[ref - 5] / c[ref - 15]) * 1e4 / (rv60 * math.sqrt(10.0))
    r60 = np.log(c[ref - 15] / c[ref - 60]) * 1e4 / (rv60 * math.sqrt(45.0))
    r240 = np.log(c[ref - 60] / c[ref - 240]) * 1e4 / (rv60 * math.sqrt(180.0))
    feats["trend_align"] = (np.sign(r5) + np.sign(r15) + np.sign(r60) + np.sign(r240)) / 4.0
    feats["mom_15_240"] = (r60 + r240) / 2.0  # slow momentum composite

    # V3 augmentation-ready base pieces
    feats["_r5z"] = r5
    feats["_r15z"] = r15
    feats["_r60z"] = r60
    return feats


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def day_bootstrap(wins: np.ndarray, ntrig: np.ndarray, day_ids: np.ndarray, reps: int = BOOT_REPS):
    """Block bootstrap over days. Returns (wr_p05, wr_p95, ev_p05, ev_p95) in pct/cents."""
    days = np.unique(day_ids)
    d_idx = {dd: np.where(day_ids == dd)[0] for dd in days}
    n_d = np.array([ntrig[d_idx[dd]].sum() for dd in days])
    w_d = np.array([wins[d_idx[dd]].sum() for dd in days])
    sel = RNG.integers(0, len(days), size=(reps, len(days)))
    n_rep = n_d[sel].sum(axis=1)
    w_rep = w_d[sel].sum(axis=1)
    ok = n_rep > 0
    wr = np.full(reps, np.nan)
    wr[ok] = w_rep[ok] / n_rep[ok] * 100.0
    wr = np.nan_to_num(wr, nan=50.0)
    ev = wr - COST_C
    return (
        float(np.percentile(wr, 5)),
        float(np.percentile(wr, 95)),
        float(np.percentile(ev, 5)),
        float(np.percentile(ev, 95)),
    )


def eval_signal(
    score: np.ndarray,
    y: np.ndarray,
    d: SleeveData,
    cutoffs: tuple[float, float],
    split_mask: np.ndarray,
    day_ids: np.ndarray,
) -> dict:
    lo, hi = cutoffs
    m_up = (score >= hi) & split_mask & np.isfinite(score)
    m_dn = (score <= lo) & split_mask & np.isfinite(score)
    yv = y
    n_up, n_dn = int(m_up.sum()), int(m_dn.sum())
    n = n_up + n_dn
    if n == 0:
        return {"n": 0}
    k = float(yv[m_up].sum() + (1.0 - yv[m_dn]).sum())
    wr = k / n * 100.0
    wl = wilson_ci(int(k), n)
    wins_vec = np.where(m_up, yv, np.where(m_dn, 1.0 - yv, 0.0))
    day_of = pd.factorize(day_ids)[0]
    b5, b95, e5, e95 = day_bootstrap(wins_vec, (m_up | m_dn).astype(np.float64), day_of)
    # monthly EV
    months = pd.Series(pd.factorize(d.months)[0])
    mon_rows = []
    trig = m_up | m_dn
    fm = months.to_numpy()
    for mcode in np.unique(fm[split_mask & trig]):
        mm = (fm == mcode) & trig
        kk = float(yv[mm & m_up].sum() + (1.0 - yv[mm & m_dn]).sum())
        nn = int(mm.sum())
        mon_rows.append(
            {
                "month": str(d.months[mm][0]),
                "n": nn,
                "wr_pct": round(kk / nn * 100.0, 3),
                "ev_c": round(kk / nn * 100.0 - COST_C, 3),
            }
        )
    pos_m = sum(1 for r in mon_rows if r["ev_c"] > 0)
    return {
        "n": n,
        "coverage_pct": round(n / max(int(split_mask.sum()), 1) * 100.0, 2),
        "wr_pct": round(wr, 3),
        "wilson_lo": round(wl[0], 3),
        "wilson_hi": round(wl[1], 3),
        "boot_wr_p05": round(b5, 3),
        "boot_wr_p95": round(b95, 3),
        "ev_51c_tak_c": round(wr - COST_C, 3),
        "boot_ev_p05": round(e5, 3),
        "boot_ev_p95": round(e95, 3),
        "n_up": n_up,
        "n_dn": n_dn,
        "up_wr_pct": round(float(yv[m_up].mean()) * 100.0, 3) if n_up else None,
        "dn_wr_pct": round(float((1.0 - yv[m_dn]).mean()) * 100.0, 3) if n_dn else None,
        "months": mon_rows,
        "pos_months": f"{pos_m}/{len(mon_rows)}",
    }


def ladder(
    score: np.ndarray,
    y: np.ndarray,
    d: SleeveData,
    train_mask: np.ndarray,
    names=("Q20/Q80 (40%)", "P05/P95 (10%)"),
    qs=((0.2, 0.8), (0.05, 0.95)),
) -> dict:
    out = {}
    s_tr = score[train_mask & np.isfinite(score)]
    day_ids = d.days
    for name, (q_lo, q_hi) in zip(names, qs, strict=False):
        # freeze at 8 decimals and evaluate EXACTLY those stored numbers
        lo, hi = (round(float(x), 8) for x in np.quantile(s_tr, [q_lo, q_hi]))
        row = {"lo": lo, "hi": hi}
        for si, sname in ((0, "train"), (1, "val"), (2, "holdout")):
            sm = d.split == si
            row[sname] = eval_signal(score, y, d, (lo, hi), sm, day_ids)
        out[name] = row
    return out


def ic_stats(score: np.ndarray, y: np.ndarray, mask: np.ndarray) -> dict:
    m = mask & np.isfinite(score)
    if m.sum() < 100:
        return {}
    s = score[m]
    yy = y[m]
    ic = np.corrcoef(s, yy)[0, 1]
    # rank IC
    sr = pd.Series(s).rank().to_numpy()
    ric = np.corrcoef(sr, yy)[0, 1]
    return {
        "n": int(m.sum()),
        "ic": round(float(ic), 5),
        "rank_ic": round(float(ric), 5),
        "p_up_pct": round(float(yy.mean()) * 100.0, 3),
    }


def zscore_train(x: np.ndarray, train_mask: np.ndarray, clip: float = 4.0) -> np.ndarray:
    xt = x[train_mask & np.isfinite(x)]
    mu, sd = float(xt.mean()), float(xt.std()) + 1e-12
    return np.clip((np.nan_to_num(x, nan=mu) - mu) / sd, -clip, clip)


def raw_trigger_spec(direction: float, lo: float, hi: float) -> dict:
    """Map (direction, lo, hi) on the direction-flipped score x*direction back to
    explicit thresholds on the RAW feature x, so the reported trigger is exactly
    the evaluated trigger set (x is centered/affine as stored in `feats`)."""
    if direction > 0:
        return {"up_op": ">=", "up_val": round(hi, 8), "dn_op": "<=", "dn_val": round(lo, 8)}
    return {"up_op": "<=", "up_val": round(-hi, 8), "dn_op": ">=", "dn_val": round(-lo, 8)}


def assert_trigger_parity(
    x: np.ndarray, direction: float, lo: float, hi: float, name: str, tier: str
) -> None:
    """The ladder trades on xf = nan_to_num(x*direction). Prove the raw-x trigger
    spec selects the identical mask (finite subset exact; NaN windows untriggered)."""
    spec = raw_trigger_spec(direction, lo, hi)
    xf_raw = x * direction
    med = float(np.nanmedian(xf_raw[np.isfinite(xf_raw)]))
    xf = np.nan_to_num(xf_raw, nan=med)
    m_up_l = xf >= hi
    m_dn_l = xf <= lo
    m_up_r = (x >= spec["up_val"]) if spec["up_op"] == ">=" else (x <= spec["up_val"])
    m_dn_r = (x <= spec["dn_val"]) if spec["dn_op"] == "<=" else (x >= spec["dn_val"])
    fin = np.isfinite(x)
    if not ((m_up_l[fin] == m_up_r[fin]).all() and (m_dn_l[fin] == m_dn_r[fin]).all()):
        raise AssertionError(f"trigger parity fail {name} {tier}: flipped vs raw masks differ")
    if (m_up_l & ~fin).any() or (m_dn_l & ~fin).any():
        raise AssertionError(f"trigger parity fail {name} {tier}: NaN window triggered")
    if int((m_up_l | m_dn_l).sum()) != int((m_up_r | m_dn_r).sum()):
        raise AssertionError(f"trigger parity fail {name} {tier}: trigger counts differ")


def eval_augmentation(
    base: np.ndarray,
    feat_z: np.ndarray,
    y: np.ndarray,
    d: SleeveData,
    lam_grid=(0.1, 0.2, 0.3, 0.4, 0.6),
) -> dict:
    """Pick lambda on Train EV@P05/P95, freeze, then evaluate Val (Holdout done by caller once)."""
    train = d.split == 0
    base_z = zscore_train(base, train)
    best = None
    for lam in lam_grid:
        aug = base_z + lam * feat_z
        ev = eval_signal(
            aug, y, d, tuple(np.quantile(aug[train], [0.05, 0.95])), train, d.days[train]
        )
        if ev.get("n", 0) > 0 and (best is None or ev["ev_51c_tak_c"] > best[1]["ev_51c_tak_c"]):
            best = (lam, ev, aug)
    if best is None:
        return {}
    lam, tr_ev, aug = best
    lo, hi = (round(float(x), 8) for x in np.quantile(aug[train], [0.05, 0.95]))
    val = eval_signal(aug, y, d, (lo, hi), d.split == 1, d.days)
    ho = eval_signal(aug, y, d, (lo, hi), d.split == 2, d.days)
    aug_l = ladder(aug, y, d, train, names=("P05/P95 (10%)",), qs=((0.05, 0.95),))
    # keep the baseline ladder call: it anchors the RNG stream so reruns of this
    # script reproduce the published bootstrap CIs exactly (result intentionally
    # unused here — the Val diff below re-derives the baseline via base_z).
    _base_l = ladder(base, y, d, train, names=("P05/P95 (10%)",), qs=((0.05, 0.95),))
    # bootstrap diff of daily EV (aug - base) on Val
    lo_b, hi_b = (round(float(x), 8) for x in np.quantile(base_z[train], [0.05, 0.95]))
    bl = eval_signal(base_z, y, d, (lo_b, hi_b), d.split == 1, d.days)
    av = aug_l["P05/P95 (10%)"].get("val", {})
    bv = bl.get("ev_51c_tak_c")
    diff = round(av["ev_51c_tak_c"] - bv, 3) if (av.get("n", 0) and bv is not None) else None
    return {
        "lambda": lam,
        "cutoffs": [lo, hi],
        "train": tr_ev,
        "val": val,
        "holdout": ho,
        "base_val_ev_c": bv,
        "aug_minus_base_val_ev_c": diff,
    }


def eval_gating(
    score: np.ndarray, gate: np.ndarray, y: np.ndarray, d: SleeveData, which: str = "bottom"
) -> dict:
    """Evaluate score P05/P95 ladder inside bottom/top half of `gate` (Train-median split)."""
    train = d.split == 0
    med = round(float(np.nanmedian(gate[train])), 8)
    gm = gate <= med if which == "bottom" else gate > med
    out = {}
    for si, sname in ((0, "train"), (1, "val"), (2, "holdout")):
        sm = (d.split == si) & gm
        if sm.sum() < 500:
            out[sname] = {"n": 0}
            continue
        s_tr = score[train & gm & np.isfinite(score)]
        lo, hi = (round(float(x), 8) for x in np.quantile(s_tr, [0.05, 0.95]))
        out[sname] = eval_signal(score, y, d, (lo, hi), sm, d.days)
    return {"gate_median": med, **out}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run(out_path: Path) -> dict:
    t0 = time.perf_counter()
    results: dict = {
        "meta": {
            "version": "v2-corrected (supersedes v1 ref=idx-2 results, which are VOID: idx-2 "
            "is not closed at the -65s probe and is not strictly causal)",
            "protocol": "Train 2024-11-26..2025-11-30 / Val 2025-12-01..2026-05-31 / "
            "Holdout 2026-06-01..2026-11-29; feature direction/lambda/threshold "
            "selection on Train(+Val) only.",
            "holdout_honesty": "Holdout is evaluated in-batch for EVERY candidate (univariates, "
            "gates, augmentations, composites) => post-hoc research evaluation, "
            "NOT one-shot, NOT pristine; selection-lookahead is real though mild.",
            "ref": "idx-3 == last bar with close_time <= window_start - 65s (asserted via "
            "searchsorted in load_sleeve); strictly causal at the production probe",
            "label_primary": "y_twap4 = twap4[idx+4] >= twap4[idx-1]",
            "label_secondary": "y_spot = close[idx+4] >= open[idx]"
            "  (labels are outcomes, not inputs)",
            "cost": f"ask 0.51 + dynamic taker fee theta=0.05 -> {COST_C:.4f}c break-even WR",
            "parity": "v3_ma/v2 replicas aligned to production VWAP=sum(qv)/sum(vol) and "
            "Wilder-ATR(14) trailing-84 first-TR=high-low; see scratch parity_check.py",
        }
    }

    sleeves = {}
    peer_perp_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for p in ("btc", "eth", "sol"):
        pdf = pd.read_parquet(DATA_DIR / f"{p}_perp_1m.parquet")[
            ["open_time", "volume", "taker_buy_base"]
        ]
        peer_perp_cache[p.upper()] = (
            pdf["volume"].to_numpy(np.float64),
            pdf["taker_buy_base"].to_numpy(np.float64),
        )

    for sym, peers in (("BTC", ["eth", "sol", "bnb"]), ("ETH", ["btc", "sol", "bnb"])):
        d = load_sleeve(sym, peers)
        # align peer perp arrays to sleeve timeline (they share the open_time grid for btc/eth/sol)
        spot = pd.read_parquet(DATA_DIR / f"{sym.lower()}_1m.parquet").sort_values("open_time")
        perp_map = {}
        for p in peers:
            if p.upper() not in peer_perp_cache:
                continue
            pdf = pd.read_parquet(DATA_DIR / f"{p}_perp_1m.parquet")[
                ["open_time", "volume", "taker_buy_base"]
            ]
            merged = spot[["open_time"]].merge(pdf, on="open_time", how="left")
            perp_map[p.upper()] = (
                merged["volume"].fillna(0.0).to_numpy(np.float64),
                merged["taker_buy_base"].fillna(0.0).to_numpy(np.float64),
            )

        v3, rv60 = v3_ma_score(d)
        v2f = v2_score(d, rv60, full=True, peers_perp=perp_map)
        v2s = v2_score(d, rv60, full=False, peers_perp=perp_map)
        feats = build_features(d, rv60, None)

        y = d.y_twap4
        y_spot = d.y_spot
        train = d.split == 0

        sleeve_res: dict = {
            "n_windows": int(len(d.idx)),
            "splits": {
                s: int((d.split == i).sum()) for i, s in enumerate(("train", "val", "holdout"))
            },
            "base_p_up_twap4_pct": round(float(y.mean()) * 100.0, 3),
            "base_p_up_spot_pct": round(float(y_spot.mean()) * 100.0, 3),
            "agree_twap4_spot_pct": round(float((y == y_spot).mean()) * 100.0, 3),
        }

        # --- baselines ---
        sleeve_res["baselines"] = {
            "v3_ma": ladder(np.nan_to_num(v3, nan=np.nan), y, d, train),
            "v2_full": ladder(v2f, y, d, train),
            "v2_spot": ladder(v2s, y, d, train),
        }
        # robustness of v3 on spot label
        sleeve_res["v3_ma_spot_label"] = ladder(np.nan_to_num(v3, nan=np.nan), y_spot, d, train)

        # --- univariate scan (direction frozen on Train IC sign) ---
        scan = {}
        directions = {}
        for name, x in feats.items():
            if name.startswith("_"):
                continue
            finite = np.isfinite(x)
            if finite[train].sum() < 10000:
                continue
            ic_tr = ic_stats(x, y, train).get("ic", 0.0)
            direction = -1.0 if ic_tr < 0 else 1.0
            directions[name] = direction
            xf = np.nan_to_num(x * direction, nan=np.nanmedian((x * direction)[train]))
            disp = {
                s: round(float(np.nanstd(x[d.split == i])), 4)
                for i, s in ((0, "train"), (1, "val"), (2, "holdout"))
            }
            lad = ladder(xf, y, d, train)
            for tname, trow in lad.items():
                trow["raw_trigger"] = raw_trigger_spec(direction, trow["lo"], trow["hi"])
                assert_trigger_parity(x, direction, trow["lo"], trow["hi"], name, tname)
            row = {
                "direction": int(direction),
                "disp_std_bps": disp,
                "ic_train": ic_stats(x, y, train),
                "ic_val": ic_stats(x, y, d.split == 1),
                "ic_holdout": ic_stats(x, y, d.split == 2),
                "ladder": lad,
            }
            scan[name] = row
        sleeve_res["univariate"] = scan
        sleeve_res["feature_directions"] = directions

        # --- gating of V3 by regime features ---
        gates = {}
        for g in (
            "er_60m",
            "er_240m",
            "rv_60m",
            "vol_regime_24h",
            "vov_12x5m",
            "qv_z_5m",
            "corr_peer_60m",
            "trend_align",
        ):
            if g not in feats:
                continue
            gz = np.nan_to_num(feats[g], nan=np.nanmedian(feats[g][train]))
            gates[g] = {
                "bottom_half": eval_gating(
                    np.nan_to_num(v3, nan=np.nanmedian(v3[train])), gz, y, d, "bottom"
                ),
                "top_half": eval_gating(
                    np.nan_to_num(v3, nan=np.nanmedian(v3[train])), gz, y, d, "top"
                ),
            }
        sleeve_res["v3_gating"] = gates

        # --- augmentation of V3 and V2 by candidate features (Train-frozen direction) ---
        v3n = np.nan_to_num(v3, nan=np.nanmedian(v3[train]))
        aug_v3, aug_v2 = {}, {}
        for name, x in feats.items():
            if name.startswith("_") or name in ("hour_utc", "funding_flag", "weekend"):
                continue
            finite = np.isfinite(x)
            if finite[train].sum() < 10000:
                continue
            xz = zscore_train(x * directions.get(name, 1.0), train)
            aug_v3[name] = eval_augmentation(v3n, xz, y, d)
            aug_v2[name] = eval_augmentation(v2s, xz, y, d)
        sleeve_res["augment_v3"] = aug_v3
        sleeve_res["augment_v2"] = aug_v2

        # --- pre-specified composites (equal-weight z of direction-flipped members) ---
        comp_specs = {
            "range_fade": ["pos_240m", "pos_24h"],
            "drift_fade": ["drift_z_60m", "trend_align"],
            "peer_rel_mom": [f"rel_{'eth' if sym == 'BTC' else 'btc'}_15m", "breadth_15m"],
        }
        comps = {}
        for cname, members in comp_specs.items():
            zs = []
            for mname in members:
                if mname not in feats or mname not in directions:
                    zs = None
                    break
                zs.append(zscore_train(feats[mname] * directions[mname], train))
            if zs is None:
                continue
            comp = np.mean(zs, axis=0)
            comps[cname] = {
                "members": members,
                "standalone": ladder(comp, y, d, train),
                "augment_v3": eval_augmentation(v3n, comp, y, d),
                "augment_v2": eval_augmentation(v2s, comp, y, d),
            }
        sleeve_res["composites"] = comps

        # --- session conditioning (P(Up) by UTC hour / weekend / funding) ---
        sess = {}
        for hh in range(24):
            m = d.hours == hh
            if m.sum() < 1000:
                continue
            sess[f"h{hh:02d}"] = {
                "n": int(m.sum()),
                "p_up_pct": round(float(y[m].mean()) * 100.0, 3),
            }
        sess["weekend"] = {
            "n": int((d.dow >= 5).sum()),
            "p_up_pct": round(float(y[d.dow >= 5].mean()) * 100.0, 3),
        }
        sess["weekday"] = {
            "n": int((d.dow < 5).sum()),
            "p_up_pct": round(float(y[d.dow < 5].mean()) * 100.0, 3),
        }
        sess["funding_hour"] = {
            "n": int(np.isin(d.hours, [0, 8, 16]).sum()),
            "p_up_pct": round(float(y[np.isin(d.hours, [0, 8, 16])].mean()) * 100.0, 3),
        }
        sess["non_funding_hour"] = {
            "n": int((~np.isin(d.hours, [0, 8, 16])).sum()),
            "p_up_pct": round(float(y[~np.isin(d.hours, [0, 8, 16])].mean()) * 100.0, 3),
        }
        sleeve_res["session"] = sess

        sleeves[sym] = sleeve_res
        results[sym] = sleeve_res
        print(
            f"[{sym}] windows={len(d.idx)} train={(d.split == 0).sum()} "
            f"val={(d.split == 1).sum()} holdout={(d.split == 2).sum()} "
            f"({time.perf_counter() - t0:.0f}s)",
            flush=True,
        )

    results["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=1, default=str))
    print(f"wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB) in {results['elapsed_sec']}s")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_DIR / "preopen_slow_alpha_results.json")
    args = ap.parse_args()
    run(args.out)
