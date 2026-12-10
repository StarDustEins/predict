#!/usr/bin/env python3
"""PreOpen 5m Micro-Alpha Lab — order flow / perp / basis / climax / frozen ensembles.

Research question: can BTC/ETH 5m pre-open microstructure signals (taker-buy
imbalance, OFI dynamics, perp-lead/basis, spot-perp flow divergence, peer
confirmation, relative volume, realized semivariance, kline climax, nonlinear
tail reversal) beat the deployed V2 (spot+perp+peer MR) and V3 (MA gravity)
direction accuracy on identical, strictly-causal samples?

Strict protocol (frozen a priori):
  - Features use ONLY closed 1m bars. Primary reference bar is ref = idx-3
    (bar closing at T-120s): at the production entry cutoff t_rel=-65s the
    state machine's strictly-closed-bar policy (`close_ns <= ts_ns`) can only
    see bars closed at <= T-120s. (Robustness at ref=idx-2 can be re-run by
    editing REF_LAG.)
  - Windows: 5m boundaries with >= MIN_REF contiguous prior 1m bars and 5 after.
  - Label: y_ohlc4_twap = 1m OHLC4 PROXY of the closing 60s TWAP vs the opening
    60s TWAP (twap4[idx+4] >= twap4[idx-1]). This Binance OHLC PROXY is NOT the
    real Chainlink TWAP used for settlement.
  - Splits: Train 2024-11-26..2025-11-30 | Val 2025-12-01..2026-05-31 |
    Holdout 2026-06-01..2026-11-29. Signs/thresholds/models chosen on Train/Val
    ONLY. Holdout is evaluated exactly once, pre-registered.
  - Cost model: 0.51 ask + dynamic taker fee theta*p*(1-p), theta=0.05
    => total cost 52.2495c, break-even WR 52.25%.
  - BTC and ETH evaluated separately (peers: BTC<-{ETH,SOL}, ETH<-{BTC,SOL}).

Pre-registered rules (no exhaustive search):
  - Candidate signs = sign of Train Pearson corr with y.
  - Threshold tiers = Train quantiles (Q20/Q80, D10/D90, P05/P95); one tier per
    signal chosen on Val by daily-clustered t (coverage >= 2%).
  - Validation gates (Train AND Val): daily |t| >= 2.0, taker EV > 0, cov >= 2%.
  - Ensembles (Train-z space, frozen): ENS1 = zV2+zV3; ENS2 = zV2+zV3+mean(new);
    ENS3 = ridge([zV2, zV3, new...], lambda=5000). One final model chosen on
    Val; its no-new-signal counterpart is the ablation; both + V2 + V3 get a
    single Holdout pass. Paired day-clustered bootstrap (B=2000, seed 42) and
    exact McNemar decide whether improvements exceed noise.

Usage:
    python scripts/preopen_micro_alpha_lab.py --symbol BTC --out-dir <dir>
    python scripts/preopen_micro_alpha_lab.py --symbol ETH --out-dir <dir>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_SRC = Path(__file__).resolve().parent.parent / "src"
DATA_DIR = Path("/Users/elysioneins/orca/workspaces/predict/predict/data")

TRAIN_END = 1761436800  # 2025-12-01 00:00:00 UTC
VAL_END = 1780272000  # 2026-06-01 00:00:00 UTC
TAKER_ASK = 0.51
TAKER_THETA = 0.05
COST = TAKER_ASK + TAKER_THETA * TAKER_ASK * (1.0 - TAKER_ASK)  # 0.522495
COST_C = COST * 100.0
Z_CLIP = 5.0
MIN_REF = 1500  # EMA/ATR warmup: first ~12.5h excluded from all window sets
REF_LAG = 3  # ref = idx - REF_LAG; idx = 1m bar opening at window start T
B_BOOT = 2000
BOOT_SEED = 42
RIDGE_LAMBDA = 5000.0
TIERS = (("Q20/Q80", 0.20, 0.80), ("D10/D90", 0.10, 0.90), ("P05/P95", 0.05, 0.95))
GATE_T = 2.0
GATE_COV_PCT = 2.0


# ---------------------------------------------------------------------------
# Production module loader (isolated; heavy deps stubbed out)
# ---------------------------------------------------------------------------


def load_production_preopen():
    """Load src/poly_mm/preopen_mr_5m.py with a minimal state_machine stub.

    Only the frozen constant tables and ``compute_preopen_v2_score`` /
    ``compute_preopen_v3_ma_score`` are used; neither touches state_machine
    at runtime, so a stub with the two imported enums is faithful.
    """
    pkg = types.ModuleType("poly_mm")
    pkg.__path__ = [str(REPO_SRC / "poly_mm")]
    sm = types.ModuleType("poly_mm.state_machine")
    from enum import StrEnum

    class WindowPhase(StrEnum):
        IDLE = "IDLE"
        BUILDING = "BUILDING"
        EXPIRED = "EXPIRED"

    class OrderIntent(StrEnum):
        BUILD = "BUILD"

    sm.WindowPhase = WindowPhase
    sm.OrderIntent = OrderIntent
    pkg.state_machine = sm
    sys.modules["poly_mm"] = pkg
    sys.modules["poly_mm.state_machine"] = sm

    spec = importlib.util.spec_from_file_location(
        "poly_mm.preopen_mr_5m", REPO_SRC / "poly_mm" / "preopen_mr_5m.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["poly_mm.preopen_mr_5m"] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

SPOT_COLS = [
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
PERP_COLS = [
    "open_time",
    "close",
    "volume",
    "quote_volume",
    "taker_buy_base",
    "taker_buy_quote",
]


def load_symbol_frame(sym: str, data_dir: Path) -> pd.DataFrame:
    """Spot + own perp + peer spot closes + peer perp, exact merge on open_time."""
    low = sym.lower()
    df = pd.read_parquet(data_dir / f"{low}_1m.parquet")[SPOT_COLS].copy()
    perp = pd.read_parquet(data_dir / f"{low}_perp_1m.parquet")[PERP_COLS].rename(
        columns={
            "close": "p_close",
            "volume": "p_vol",
            "quote_volume": "p_qv",
            "taker_buy_base": "p_tbb",
            "taker_buy_quote": "p_tbq",
        }
    )
    df = df.merge(perp, on="open_time", how="left")
    for p in [q for q in ("BTC", "ETH", "SOL") if q != sym]:
        plow = p.lower()
        ps = pd.read_parquet(data_dir / f"{plow}_1m.parquet")[["open_time", "close"]].rename(
            columns={"close": f"{plow}_close"}
        )
        pp = pd.read_parquet(data_dir / f"{plow}_perp_1m.parquet")[PERP_COLS].rename(
            columns={
                "close": f"{plow}_p_close",
                "volume": f"{plow}_p_vol",
                "quote_volume": f"{plow}_p_qv",
                "taker_buy_base": f"{plow}_p_tbb",
                "taker_buy_quote": f"{plow}_p_tbq",
            }
        )
        df = df.merge(ps, on="open_time", how="left").merge(pp, on="open_time", how="left")
    return df.sort_values("open_time").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Exact vectorized replication of production V3 / V2 scores
# ---------------------------------------------------------------------------


def _ema_series(arr: np.ndarray, period: int) -> np.ndarray:
    """Production `_ema_last` seeded with SMA(period) over the full history."""
    out = np.full(len(arr), np.nan)
    if len(arr) < period:
        return out
    alpha = 2.0 / (period + 1.0)
    out[period - 1] = arr[:period].mean()
    for i in range(period, len(arr)):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


def _tf_close_positions(open_ms: np.ndarray, tf_min: int) -> np.ndarray:
    """Positions of strictly-closed higher-TF closes (production _closed_tf_closes)."""
    tf_ms = tf_min * 60_000
    bucket = (open_ms // tf_ms) * tf_ms
    return np.where(open_ms + 60_000 == bucket + tf_ms)[0]


def wilder_atr14_local(tr: np.ndarray) -> np.ndarray:
    """Production `_wilder_atr_1m(bars, 14)`: local 84-bar window ending at j,
    SMA14 seed, 70 Wilder steps. Closed form:
        ATR[j] = (13/14)^70 * seed[j] + sum_{p=j-69}^{j} (1/14)(13/14)^(j-p) tr[p]
    """
    n = len(tr)
    out = np.full(n, np.nan)
    if n < 84:
        return out
    kern = (1.0 / 14.0) * (13.0 / 14.0) ** np.arange(0, 70)
    conv = np.convolve(tr, kern)  # conv[j] = sum_d kern[d]*tr[j-d], d=0..69
    cs = np.concatenate([[0.0], np.cumsum(tr)])
    j = np.arange(83, n)
    seed = (cs[j - 69] - cs[j - 83]) / 14.0  # mean tr[j-83..j-70]
    out[j] = (13.0 / 14.0) ** 70 * seed + conv[j]
    return out


def wilder_atr14_exact(tr: np.ndarray) -> np.ndarray:
    """Slow reference implementation (validation only)."""
    n = len(tr)
    out = np.full(n, np.nan)
    for j in range(83, n):
        sl = tr[j - 83 : j + 1]
        atr = sl[:14].mean()
        for x in sl[14:]:
            atr = (atr * 13.0 + x) / 14.0
        out[j] = atr
    return out


def vectorized_v3_scores(df: pd.DataFrame, ref: np.ndarray) -> np.ndarray:
    """Exact replication of compute_preopen_v3_ma_score (warm-history regime)."""
    o_hlc = {k: df[k].to_numpy(np.float64) for k in ("open", "high", "low", "close")}
    c, h, lo_arr = o_hlc["close"], o_hlc["high"], o_hlc["low"]
    vol = df["volume"].to_numpy(np.float64)
    qv = df["quote_volume"].to_numpy(np.float64)
    open_ms = (df["open_time"].astype("int64") // 1_000_000).to_numpy()

    n = len(c)
    pc = np.empty(n)
    pc[0] = c[0]
    pc[1:] = c[:-1]
    tr = np.maximum(h - lo_arr, np.maximum(np.abs(h - pc), np.abs(lo_arr - pc)))
    atr = wilder_atr14_local(tr)
    atr = np.where(np.isfinite(atr), np.maximum(atr, c * 1.5e-4), np.nan)

    ema20_1m = _ema_series(c, 20)
    ema50_1m = _ema_series(c, 50)
    tf: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for tfmin in (5, 15, 60):
        pos = _tf_close_positions(open_ms, tfmin)
        tf[tfmin] = (
            pos,
            _ema_series(c[pos], 20),
            _ema_series(c[pos], 50),
            _ema_series(c[pos], 7),
        )

    spot = c[ref]
    j5 = np.searchsorted(tf[5][0], ref, side="right") - 1
    j15 = np.searchsorted(tf[15][0], ref, side="right") - 1
    j60 = np.searchsorted(tf[60][0], ref, side="right") - 1

    fast_vals = np.column_stack([ema20_1m[ref], ema50_1m[ref], tf[5][3][j5]])
    fast_diffs = np.clip((fast_vals - spot[:, None]) / atr[ref, None], -6.0, 6.0)
    fast_diffs[~np.isfinite(fast_vals)] = np.nan
    with np.errstate(invalid="ignore"):
        fast_mag = np.clip(np.nanmean(fast_diffs, axis=1) / 2.5, -3.0, 3.0)

    struct_cols = []
    for jj, tfmin in ((j5, 5), (j15, 15), (j60, 60)):
        struct_cols.append(tf[tfmin][1][jj])
        struct_cols.append(tf[tfmin][2][jj])
    struct_vals = np.column_stack(struct_cols)
    struct_diffs = np.clip((struct_vals - spot[:, None]) / atr[ref, None], -8.0, 8.0)
    struct_diffs[~np.isfinite(struct_vals)] = np.nan
    with np.errstate(invalid="ignore"):
        struct_mean = np.nanmean(struct_diffs, axis=1)
    n_avail = np.isfinite(struct_diffs).sum(axis=1)
    struct_mag = np.where(n_avail > 0, np.clip(struct_mean / 3.0, -3.0, 3.0), fast_mag)

    ret_5m_atr = (spot - c[ref - 5]) / atr[ref]

    vol_s = pd.Series(vol)
    qv_s = pd.Series(qv)
    vol60 = vol_s.rolling(60, min_periods=60).sum().to_numpy()
    qv60 = qv_s.rolling(60, min_periods=60).sum().to_numpy()
    c60 = pd.Series(c).rolling(60, min_periods=60).mean().to_numpy()
    vwap60 = np.where(vol60 > 1e-12, qv60 / np.where(vol60 > 1e-12, vol60, 1.0), c60)
    vwap_grav = np.clip(((vwap60[ref] - spot) / atr[ref]) / 3.0, -3.0, 3.0)

    return (
        0.35 * fast_mag
        + 0.30 * struct_mag
        + 0.20 * np.clip(-ret_5m_atr / 2.5, -3.0, 3.0)
        + 0.15 * vwap_grav
    )


def vectorized_v2_scores(
    df: pd.DataFrame, ref: np.ndarray, sym: str, prod_mod: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Exact replication of compute_preopen_v2_score (v2_5m, full+spot modes).

    Returns (score, mode) with mode in {"full", "spot"} per window. Uses
    production-faithful base-volume taker imbalances (volume/taker_buy_base).
    """
    c = df["close"].to_numpy(np.float64)
    h = df["high"].to_numpy(np.float64)
    lo_arr = df["low"].to_numpy(np.float64)
    vol = df["volume"].to_numpy(np.float64)
    qv = df["quote_volume"].to_numpy(np.float64)
    tbb = df["taker_buy_base"].to_numpy(np.float64)
    p_close = df["p_close"].to_numpy(np.float64)
    p_vol = df["p_vol"].to_numpy(np.float64)
    p_tbb = df["p_tbb"].to_numpy(np.float64)

    lr1 = np.zeros(len(c))
    lr1[1:] = np.log(c[1:] / c[:-1])
    lr1_cs = np.concatenate([[0.0], np.cumsum(lr1 * lr1)])
    rv60 = np.maximum(np.sqrt((lr1_cs[ref + 1] - lr1_cs[ref + 1 - 60]) / 60.0) * 1e4, 0.5)

    def roll_sum_all(arr: np.ndarray) -> np.ndarray:
        cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(arr, nan=0.0))])
        return cs

    vol_cs = roll_sum_all(vol)
    qv_cs = roll_sum_all(qv)
    tbb_cs = roll_sum_all(tbb)
    pv_cs = roll_sum_all(p_vol)
    ptb_cs = roll_sum_all(p_tbb)

    def win_cs(cs: np.ndarray, k: int) -> np.ndarray:
        return cs[ref + 1] - cs[ref + 1 - k]

    raw: dict[str, np.ndarray] = {}
    raw["r_0_1m"] = np.log(c[ref] / c[ref - 1]) * 1e4 / rv60
    raw["r_0_5m"] = np.log(c[ref] / c[ref - 5]) * 1e4 / (rv60 * math.sqrt(5.0))
    raw["r_5_15m"] = np.log(c[ref - 5] / c[ref - 15]) * 1e4 / (rv60 * math.sqrt(10.0))
    raw["r_15_60m"] = np.log(c[ref - 15] / c[ref - 60]) * 1e4 / (rv60 * math.sqrt(45.0))
    raw["r_60_240m"] = np.log(c[ref - 60] / c[ref - 240]) * 1e4 / (rv60 * math.sqrt(180.0))

    for win, key in ((60, "vwap_60m"), (240, "vwap_240m")):
        v_s = win_cs(vol_cs, win)
        q_s = win_cs(qv_cs, win)
        q_eff = np.where(q_s > 0.0, q_s, v_s * c[ref])
        vwap = np.where(v_s > 1e-12, q_eff / np.where(v_s > 1e-12, v_s, 1.0), c[ref])
        raw[key] = np.log(c[ref] / vwap) * 1e4 / (rv60 * math.sqrt(win / 3.0))

    hh60 = pd.Series(h).rolling(60, min_periods=60).max().to_numpy()[ref]
    ll60 = pd.Series(lo_arr).rolling(60, min_periods=60).min().to_numpy()[ref]
    hh240 = pd.Series(h).rolling(240, min_periods=240).max().to_numpy()[ref]
    ll240 = pd.Series(lo_arr).rolling(240, min_periods=240).min().to_numpy()[ref]
    rng60 = hh60 - ll60
    rng240 = hh240 - ll240
    raw["pos_60m"] = np.where(
        rng60 > 1e-12,
        (c[ref] - ll60) / np.where(rng60 > 1e-12, rng60, 1.0) - 0.5,
        0.0,
    )
    raw["pos_240m"] = np.where(
        rng240 > 1e-12,
        (c[ref] - ll240) / np.where(rng240 > 1e-12, rng240, 1.0) - 0.5,
        0.0,
    )

    sv15 = win_cs(vol_cs, 15)
    sb15 = win_cs(tbb_cs, 15)
    raw["s_ofi_15m"] = np.clip(
        np.where(sv15 > 1e-12, (2.0 * sb15 - sv15) / np.where(sv15 > 1e-12, sv15, 1.0), 0.0),
        -1.0,
        1.0,
    )

    def complete15(base_arr: np.ndarray) -> np.ndarray:
        fin = np.isfinite(base_arr).astype(np.float64)
        cnt = pd.Series(fin).rolling(15, min_periods=15).sum().to_numpy()
        return cnt[ref] >= 15.0

    p_sv15 = win_cs(pv_cs, 15)
    p_sb15 = win_cs(ptb_cs, 15)
    p_ofi = np.where(
        complete15(p_vol) & (p_sv15 > 1e-12),
        np.clip((2.0 * p_sb15 - p_sv15) / np.where(p_sv15 > 1e-12, p_sv15, 1.0), -1.0, 1.0),
        np.nan,
    )
    # production formula: (log(p_now/s_now) - log(p_prev/s_prev)) * 1e4 on exact
    # open_ms alignment (grid-aligned merge => ref and ref-5)
    basis_now = np.where(np.isfinite(p_close[ref]), np.log(p_close[ref] / c[ref]) * 1e4, np.nan)
    basis_prev = np.where(
        np.isfinite(p_close[ref - 5]), np.log(p_close[ref - 5] / c[ref - 5]) * 1e4, np.nan
    )
    basis_chg = basis_now - basis_prev

    peer_ofis = []
    for plow in sorted({q.lower() for q in ("BTC", "ETH", "SOL") if q != sym}):
        pq_cs = roll_sum_all(df[f"{plow}_p_vol"].to_numpy(np.float64))
        pt_cs = roll_sum_all(df[f"{plow}_p_tbb"].to_numpy(np.float64))
        pqv15 = win_cs(pq_cs, 15)
        ptb15 = win_cs(pt_cs, 15)
        ok = complete15(df[f"{plow}_p_vol"].to_numpy(np.float64)) & (pqv15 > 1e-12)
        peer_ofis.append(
            np.where(
                ok,
                np.clip(
                    (2.0 * ptb15 - pqv15) / np.where(pqv15 > 1e-12, pqv15, 1.0),
                    -1.0,
                    1.0,
                ),
                np.nan,
            )
        )
    peer_stack = np.column_stack(peer_ofis)
    with np.errstate(invalid="ignore"):
        peer_p_ofi = np.where(
            np.isfinite(peer_stack).any(axis=1),
            np.nanmean(np.where(np.isfinite(peer_stack), peer_stack, np.nan), axis=1),
            np.nan,
        )

    stats = prod_mod._V2_SLEEVE_STATS[(sym, "v2_5m")]
    w_full = prod_mod._V2_5M_WEIGHTS_FULL
    w_spot = prod_mod._V2_5M_WEIGHTS_SPOT

    def zed(key: str) -> np.ndarray:
        mu, sd = stats[key]
        return np.clip((raw[key] - mu) / sd, -Z_CLIP, Z_CLIP)

    score_spot = sum(w * zed(k) for k, w in w_spot.items())
    raw["p_ofi_15m"] = p_ofi
    raw["basis_chg_5m"] = basis_chg
    raw["peer_p_ofi_15m"] = peer_p_ofi
    score_full = sum(w * zed(k) for k, w in w_full.items())
    full_mask = np.isfinite(p_ofi) & np.isfinite(basis_chg) & np.isfinite(peer_p_ofi)
    score = np.where(full_mask, score_full, score_spot)
    mode = np.where(full_mask, "full", "spot")
    return score, mode


def v2_factor_z(
    df: pd.DataFrame, ref: np.ndarray, sym: str, prod_mod: Any
) -> tuple[dict[str, np.ndarray], dict[str, float], np.ndarray]:
    """Additive helper for the pre-registered ablation lab: returns the per-factor
    clipped z-scores of the V2 full-mode sleeve (exact same code path as
    ``vectorized_v2_scores``, which is verified against production to ~1e-8), the
    frozen full-mode weights, and the full-mode mask. Score = sum(w[k]*z[k]).
    """
    c = df["close"].to_numpy(np.float64)
    h = df["high"].to_numpy(np.float64)
    lo_arr = df["low"].to_numpy(np.float64)
    vol = df["volume"].to_numpy(np.float64)
    qv = df["quote_volume"].to_numpy(np.float64)
    tbb = df["taker_buy_base"].to_numpy(np.float64)
    p_close = df["p_close"].to_numpy(np.float64)
    p_vol = df["p_vol"].to_numpy(np.float64)
    p_tbb = df["p_tbb"].to_numpy(np.float64)

    lr1 = np.zeros(len(c))
    lr1[1:] = np.log(c[1:] / c[:-1])
    lr1_cs = np.concatenate([[0.0], np.cumsum(lr1 * lr1)])
    rv60 = np.maximum(np.sqrt((lr1_cs[ref + 1] - lr1_cs[ref + 1 - 60]) / 60.0) * 1e4, 0.5)

    def roll_sum_all(arr: np.ndarray) -> np.ndarray:
        return np.concatenate([[0.0], np.cumsum(np.nan_to_num(arr, nan=0.0))])

    vol_cs = roll_sum_all(vol)
    qv_cs = roll_sum_all(qv)
    tbb_cs = roll_sum_all(tbb)
    pv_cs = roll_sum_all(p_vol)
    ptb_cs = roll_sum_all(p_tbb)

    def win_cs(cs: np.ndarray, k: int) -> np.ndarray:
        return cs[ref + 1] - cs[ref + 1 - k]

    raw: dict[str, np.ndarray] = {}
    raw["r_0_1m"] = np.log(c[ref] / c[ref - 1]) * 1e4 / rv60
    raw["r_0_5m"] = np.log(c[ref] / c[ref - 5]) * 1e4 / (rv60 * math.sqrt(5.0))
    raw["r_5_15m"] = np.log(c[ref - 5] / c[ref - 15]) * 1e4 / (rv60 * math.sqrt(10.0))
    raw["r_15_60m"] = np.log(c[ref - 15] / c[ref - 60]) * 1e4 / (rv60 * math.sqrt(45.0))
    raw["r_60_240m"] = np.log(c[ref - 60] / c[ref - 240]) * 1e4 / (rv60 * math.sqrt(180.0))
    for win, key in ((60, "vwap_60m"), (240, "vwap_240m")):
        v_s = win_cs(vol_cs, win)
        q_s = win_cs(qv_cs, win)
        q_eff = np.where(q_s > 0.0, q_s, v_s * c[ref])
        vwap = np.where(v_s > 1e-12, q_eff / np.where(v_s > 1e-12, v_s, 1.0), c[ref])
        raw[key] = np.log(c[ref] / vwap) * 1e4 / (rv60 * math.sqrt(win / 3.0))
    hh60 = pd.Series(h).rolling(60, min_periods=60).max().to_numpy()[ref]
    ll60 = pd.Series(lo_arr).rolling(60, min_periods=60).min().to_numpy()[ref]
    rng60 = hh60 - ll60
    raw["pos_60m"] = np.where(
        rng60 > 1e-12, (c[ref] - ll60) / np.where(rng60 > 1e-12, rng60, 1.0) - 0.5, 0.0
    )
    sv15 = win_cs(vol_cs, 15)
    sb15 = win_cs(tbb_cs, 15)
    raw["s_ofi_15m"] = np.clip(
        np.where(sv15 > 1e-12, (2.0 * sb15 - sv15) / np.where(sv15 > 1e-12, sv15, 1.0), 0.0),
        -1.0,
        1.0,
    )

    def complete15(base_arr: np.ndarray) -> np.ndarray:
        fin = np.isfinite(base_arr).astype(np.float64)
        cnt = pd.Series(fin).rolling(15, min_periods=15).sum().to_numpy()
        return cnt[ref] >= 15.0

    p_sv15 = win_cs(pv_cs, 15)
    p_sb15 = win_cs(ptb_cs, 15)
    raw["p_ofi_15m"] = np.where(
        complete15(p_vol) & (p_sv15 > 1e-12),
        np.clip((2.0 * p_sb15 - p_sv15) / np.where(p_sv15 > 1e-12, p_sv15, 1.0), -1.0, 1.0),
        np.nan,
    )
    basis_now = np.where(np.isfinite(p_close[ref]), np.log(p_close[ref] / c[ref]) * 1e4, np.nan)
    basis_prev = np.where(
        np.isfinite(p_close[ref - 5]), np.log(p_close[ref - 5] / c[ref - 5]) * 1e4, np.nan
    )
    raw["basis_chg_5m"] = basis_now - basis_prev
    peer_ofis = []
    for plow in sorted({q.lower() for q in ("BTC", "ETH", "SOL") if q != sym}):
        pq_cs = roll_sum_all(df[f"{plow}_p_vol"].to_numpy(np.float64))
        pt_cs = roll_sum_all(df[f"{plow}_p_tbb"].to_numpy(np.float64))
        pqv15 = win_cs(pq_cs, 15)
        ptb15 = win_cs(pt_cs, 15)
        ok = complete15(df[f"{plow}_p_vol"].to_numpy(np.float64)) & (pqv15 > 1e-12)
        peer_ofis.append(
            np.where(
                ok,
                np.clip((2.0 * ptb15 - pqv15) / np.where(pqv15 > 1e-12, pqv15, 1.0), -1.0, 1.0),
                np.nan,
            )
        )
    peer_stack = np.column_stack(peer_ofis)
    with np.errstate(invalid="ignore"):
        raw["peer_p_ofi_15m"] = np.where(
            np.isfinite(peer_stack).any(axis=1),
            np.nanmean(np.where(np.isfinite(peer_stack), peer_stack, np.nan), axis=1),
            np.nan,
        )

    stats = prod_mod._V2_SLEEVE_STATS[(sym, "v2_5m")]
    w_full = dict(prod_mod._V2_5M_WEIGHTS_FULL)
    z = {k: np.clip((raw[k] - stats[k][0]) / stats[k][1], -Z_CLIP, Z_CLIP) for k in w_full}
    full_mask = (
        np.isfinite(raw["p_ofi_15m"])
        & np.isfinite(raw["basis_chg_5m"])
        & np.isfinite(raw["peer_p_ofi_15m"])
    )
    return z, w_full, full_mask


# ---------------------------------------------------------------------------
# Candidate microstructure features (strictly causal at ref)
# ---------------------------------------------------------------------------


def _tbi_all(tb: np.ndarray, q: np.ndarray, k: int) -> np.ndarray:
    """Taker-buy quote imbalance over trailing k bars at EVERY position."""
    q_cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(q, nan=0.0))])
    t_cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(tb, nan=0.0))])
    qs = q_cs[k:] - q_cs[:-k]
    ts = t_cs[k:] - t_cs[:-k]
    out = np.full(len(q), np.nan)
    out[k - 1 :] = np.where(qs > 1e-9, 2.0 * ts / np.where(qs > 1e-9, qs, 1.0) - 1.0, np.nan)
    return out


def build_candidates(df: pd.DataFrame, ref: np.ndarray, sym: str) -> dict[str, np.ndarray]:
    c = df["close"].to_numpy(np.float64)
    o = df["open"].to_numpy(np.float64)
    h = df["high"].to_numpy(np.float64)
    lo_arr = df["low"].to_numpy(np.float64)
    qv = df["quote_volume"].to_numpy(np.float64)
    tbq = df["taker_buy_quote"].to_numpy(np.float64)
    p_close = df["p_close"].to_numpy(np.float64)
    p_qv = df["p_qv"].to_numpy(np.float64)
    p_tbq = df["p_tbq"].to_numpy(np.float64)

    n = len(c)
    lr1 = np.zeros(n)
    lr1[1:] = np.log(c[1:] / c[:-1])
    pc = np.empty(n)
    pc[0] = c[0]
    pc[1:] = c[:-1]
    tr = np.maximum(h - lo_arr, np.maximum(np.abs(h - pc), np.abs(lo_arr - pc)))
    atr = wilder_atr14_local(tr)

    lr1_cs = np.concatenate([[0.0], np.cumsum(lr1 * lr1)])
    rv60 = np.maximum(np.sqrt((lr1_cs[ref + 1] - lr1_cs[ref + 1 - 60]) / 60.0) * 1e4, 0.5)

    feats: dict[str, np.ndarray] = {}
    s_tbi, p_tbi = {}, {}
    for k in (1, 3, 5, 15):
        s_tbi[k] = _tbi_all(tbq, qv, k)
        p_tbi[k] = _tbi_all(p_tbq, p_qv, k)
        feats[f"s_tbi_{k}m"] = s_tbi[k][ref]
        feats[f"p_tbi_{k}m"] = p_tbi[k][ref]

    # OFI dynamics (change / acceleration)
    feats["s_ofi_chg5"] = s_tbi[5][ref] - s_tbi[5][ref - 5]
    p_chg5 = p_tbi[5][ref] - p_tbi[5][ref - 5]
    feats["p_ofi_chg5"] = p_chg5
    p_chg5_all = p_tbi[5][:] - np.concatenate([np.full(5, np.nan), p_tbi[5][:-5]])
    feats["p_ofi_accel"] = p_chg5 - p_chg5_all[ref - 5]

    # spot-perp order flow divergence
    div15_all = s_tbi[15][:] - p_tbi[15][:]
    feats["ofi_div_15m"] = div15_all[ref]
    feats["ofi_div_chg5"] = div15_all[ref] - div15_all[ref - 5]

    # perp lead (perp return minus spot return)
    for k in (1, 5):
        rp = np.log(p_close[ref] / p_close[ref - k]) * 1e4
        rs = np.log(c[ref] / c[ref - k]) * 1e4
        feats[f"lead_{k}m"] = np.where(np.isfinite(rp), rp - rs, np.nan)

    # basis level / change / 24h z-score (mean-reversion)
    basis = (p_close - c) / c * 1e4
    feats["basis_bps"] = basis[ref]
    feats["basis_chg_5m"] = basis[ref] - basis[ref - 5]
    feats["basis_chg_15m"] = basis[ref] - basis[ref - 15]
    b_s = pd.Series(basis)
    b_mu = b_s.rolling(1440, min_periods=720).mean().to_numpy()
    b_sd = b_s.rolling(1440, min_periods=720).std().to_numpy()
    b_z = np.where(
        np.isfinite(b_mu) & (b_sd > 1e-12),
        (basis - b_mu) / np.where(b_sd > 1e-12, b_sd, 1.0),
        np.nan,
    )
    feats["basis_z24"] = b_z[ref]
    feats["basis_mrev"] = -b_z[ref]

    # peers
    peers = sorted({q.lower() for q in ("BTC", "ETH", "SOL") if q != sym})
    peer_ret_cols, peer_ofi_cols = [], []
    for plow in peers:
        psc = df[f"{plow}_close"].to_numpy(np.float64)
        peer_ret_cols.append(np.log(psc[ref] / psc[ref - 5]) * 1e4)
        peer_ofi_cols.append(
            _tbi_all(
                df[f"{plow}_p_tbq"].to_numpy(np.float64),
                df[f"{plow}_p_qv"].to_numpy(np.float64),
                15,
            )[ref]
        )
    feats["peer_ret_5m"] = np.nanmean(np.column_stack(peer_ret_cols), axis=1)
    peer_ofi_stack = np.column_stack(peer_ofi_cols)
    with np.errstate(invalid="ignore"):
        feats["peer_p_ofi_15m"] = np.where(
            np.isfinite(peer_ofi_stack).any(axis=1),
            np.nanmean(np.where(np.isfinite(peer_ofi_stack), peer_ofi_stack, np.nan), axis=1),
            np.nan,
        )
    own_ret5 = np.log(c[ref] / c[ref - 5]) * 1e4
    feats["peer_rel_5m"] = feats["peer_ret_5m"] - own_ret5

    # relative volume (5m quote volume vs trailing 24h mean)
    qv_cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(qv, nan=0.0))])
    qv5 = qv_cs[ref + 1] - qv_cs[ref - 4]
    span = np.clip(ref + 1, 0, 1440)
    qv_day = (qv_cs[ref + 1] - qv_cs[ref + 1 - span]) / span * 5.0
    feats["rvol_5m"] = np.where(qv_day > 1e-12, qv5 / np.where(qv_day > 1e-12, qv_day, 1.0), np.nan)

    # realized semivariance (60m)
    dn = pd.Series(np.minimum(lr1, 0.0) ** 2).rolling(60, min_periods=60).mean().to_numpy()
    up = pd.Series(np.maximum(lr1, 0.0) ** 2).rolling(60, min_periods=60).mean().to_numpy()
    dn_r, up_r = dn[ref], up[ref]
    feats["semi_ratio_60m"] = np.where(dn_r + up_r > 1e-16, dn_r / (dn_r + up_r), np.nan)
    rv60_sq = (rv60 / 1e4) ** 2
    feats["dvol_z_60m"] = np.where(rv60_sq > 1e-16, dn_r / rv60_sq, np.nan)

    # climax / kline microstructure
    rng1 = h - lo_arr
    feats["range_z_1m"] = rng1[ref] / atr[ref]
    cl1 = np.where(rng1 > 1e-12, (c - lo_arr) / np.where(rng1 > 1e-12, rng1, 1.0) - 0.5, 0.0)
    feats["pin_1m"] = cl1[ref] * np.minimum(feats["range_z_1m"], 6.0)
    body_hi = np.maximum(o, c)
    body_lo = np.minimum(o, c)
    feats["wick_1m"] = ((h - body_hi) - (body_lo - lo_arr))[ref] / atr[ref]
    h5 = pd.Series(h).rolling(5, min_periods=5).max().to_numpy()
    l5 = pd.Series(lo_arr).rolling(5, min_periods=5).min().to_numpy()
    rng5 = h5 - l5
    feats["range_z_5m"] = rng5[ref] / atr[ref]
    feats["pos_5m_cl"] = np.where(
        rng5[ref] > 1e-12,
        (c[ref] - l5[ref]) / np.where(rng5[ref] > 1e-12, rng5[ref], 1.0) - 0.5,
        0.0,
    )

    # nonlinear tail reversal (rv60-standardized returns)
    z5 = np.log(c[ref] / c[ref - 5]) * 1e4 / (rv60 * math.sqrt(5.0))
    z15 = np.log(c[ref] / c[ref - 15]) * 1e4 / (rv60 * math.sqrt(15.0))
    feats["nl_rev_5m"] = -np.sign(z5) * np.maximum(0.0, np.abs(z5) - 1.5) ** 2
    feats["nl_rev_15m"] = -np.sign(z15) * np.maximum(0.0, np.abs(z15) - 1.5) ** 2

    return feats


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def wilson_ci(p: float, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n <= 0:
        return (50.0, 50.0)
    d = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / d
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    return ((ctr - half) * 100.0, (ctr + half) * 100.0)


def max_loss_streak(wins: np.ndarray) -> int:
    best = cur = 0
    for w in wins:
        if w < 0.5:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def eval_trades(
    up_mask: np.ndarray,
    dn_mask: np.ndarray,
    y: np.ndarray,
    days: np.ndarray,
    months: np.ndarray,
) -> dict[str, Any]:
    n = int(up_mask.sum() + dn_mask.sum())
    if n == 0:
        return {"n": 0, "cov_pct": 0.0}
    wins = np.concatenate([y[up_mask], 1.0 - y[dn_mask]])
    wr = float(wins.mean())
    pnl = wins - COST
    d_days = np.concatenate([days[up_mask], days[dn_mask]])
    d_months = np.concatenate([months[up_mask], months[dn_mask]])
    ds = pd.Series(pnl).groupby(pd.Series(d_days)).sum()
    n_days = len(ds)
    d_mean = float(ds.mean())
    d_sd = float(ds.std(ddof=1)) if n_days > 1 else 0.0
    daily_t = d_mean / (d_sd / math.sqrt(max(n_days, 1)) + 1e-12)
    monthly = [
        {"month": m, "n": int(g.count()), "wr_pct": float((g > 0.0).mean() * 100.0)}
        for m, g in pd.Series(pnl).groupby(pd.Series(d_months))
    ]
    return {
        "n": n,
        "cov_pct": float(n / len(y) * 100.0),
        "wr_pct": wr * 100.0,
        "wr_ci95": list(wilson_ci(wr, n)),
        "ev_c": float(pnl.mean() * 100.0),
        "daily_t": float(daily_t),
        "ann_sharpe": float(d_mean / (d_sd + 1e-12) * math.sqrt(365.0)) if n_days > 1 else 0.0,
        "pos_day_pct": float((ds > 0.0).mean() * 100.0),
        "max_loss_streak": max_loss_streak(wins),
        "monthly": monthly,
    }


def side_masks(score: np.ndarray, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    return (score >= hi), (score <= lo)


def pearson_sign(feat: np.ndarray, y: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
    f, yy = feat[mask], y[mask]
    ok = np.isfinite(f) & np.isfinite(yy)
    f, yy = f[ok], yy[ok]
    if len(f) < 100:
        return (1.0, 0.0, float(len(f)))
    corr = float(np.corrcoef(f, yy)[0, 1])
    return (1.0 if corr >= 0 else -1.0, corr, float(len(f)))


# ---------------------------------------------------------------------------
# Paired statistics: day-clustered bootstrap + McNemar
# ---------------------------------------------------------------------------


def day_agg(up: np.ndarray, dn: np.ndarray, y: np.ndarray, days: np.ndarray):
    tr = up | dn
    d_u = pd.Series(np.where(up, y, 0.0)).groupby(pd.Series(days)).sum()
    d_d = pd.Series(np.where(dn, 1.0 - y, 0.0)).groupby(pd.Series(days)).sum()
    d_n = pd.Series(np.where(tr, 1.0, 0.0)).groupby(pd.Series(days)).sum()
    all_days = sorted(set(pd.Series(days)))
    w = np.array([float(d_u.get(dd, 0.0) + d_d.get(dd, 0.0)) for dd in all_days])
    n_ = np.array([float(d_n.get(dd, 0.0)) for dd in all_days])
    return w, n_


def paired_bootstrap_wr(
    models: dict[str, tuple[np.ndarray, np.ndarray]],
    y: np.ndarray,
    days: np.ndarray,
    b: int = B_BOOT,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    aggs = {k: day_agg(u, d, y, days) for k, (u, d) in models.items()}
    rng = np.random.default_rng(seed)
    keys = list(models.keys())
    w_mat = np.column_stack([aggs[k][0] for k in keys])
    n_mat = np.column_stack([aggs[k][1] for k in keys])
    n_days = w_mat.shape[0]
    wr_samples = np.zeros((b, len(keys)))
    for bi in range(b):
        idx = rng.integers(0, n_days, n_days)
        w_s = w_mat[idx].sum(axis=0)
        n_s = n_mat[idx].sum(axis=0)
        wr_samples[bi, :] = np.divide(w_s, np.where(n_s > 0, n_s, np.nan))
    out: dict[str, Any] = {}
    for i, k in enumerate(keys):
        out[k] = {
            "wr_mean_pct": float(np.nanmean(wr_samples[:, i]) * 100.0),
            "wr_ci95_pct": [
                float(np.nanpercentile(wr_samples[:, i], 2.5) * 100.0),
                float(np.nanpercentile(wr_samples[:, i], 97.5) * 100.0),
            ],
        }
    diffs: dict[str, Any] = {}
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            d = wr_samples[:, i] - wr_samples[:, j]
            lo = float(np.nanpercentile(d, 2.5) * 100.0)
            hi = float(np.nanpercentile(d, 97.5) * 100.0)
            diffs[f"{keys[i]}_minus_{keys[j]}"] = {
                "d_wr_mean_pct": float(np.nanmean(d) * 100.0),
                "d_wr_ci95_pct": [lo, hi],
                "exceeds_noise": bool(lo > 0.0 or hi < 0.0),
            }
    out["paired_diffs"] = diffs
    return out


def mcnemar_exact(
    m1: tuple[np.ndarray, np.ndarray], m2: tuple[np.ndarray, np.ndarray], y: np.ndarray
) -> dict[str, float]:
    from scipy.stats import binom

    u1, d1 = m1
    u2, d2 = m2
    t1, t2 = u1 | d1, u2 | d2
    w1 = np.where(u1, y, np.where(d1, 1.0 - y, np.nan))
    w2 = np.where(u2, y, np.where(d2, 1.0 - y, np.nan))
    both = t1 & t2
    b = int(np.nansum(np.where(both, ((w1 == 1.0) & (w2 == 0.0)).astype(float), 0.0)))
    c_ = int(np.nansum(np.where(both, ((w1 == 0.0) & (w2 == 1.0)).astype(float), 0.0)))
    n_disc = b + c_
    if n_disc == 0:
        return {"b": b, "c": c_, "n_discordant": 0, "p_two_sided": 1.0}
    p_two = min(1.0, 2.0 * float(binom.cdf(min(b, c_), n_disc, 0.5)))
    return {"b": b, "c": c_, "n_discordant": n_disc, "p_two_sided": p_two}


# ---------------------------------------------------------------------------
# Production equivalence verification
# ---------------------------------------------------------------------------


def _bar_ns(open_ms, o, h, lo_arr, c, vol, tbb, qv, k):
    from types import SimpleNamespace

    return SimpleNamespace(
        open_ms=int(open_ms[k]),
        open=float(o[k]),
        high=float(h[k]),
        low=float(lo_arr[k]),
        close=float(c[k]),
        volume=float(vol[k]),
        taker_buy_base=float(tbb[k]),
        quote_volume=float(qv[k]),
    )


def _verify_production(
    df: pd.DataFrame, prod_mod: Any, sym: str, ref: np.ndarray
) -> dict[str, Any]:
    c = df["close"].to_numpy(np.float64)
    o = df["open"].to_numpy(np.float64)
    h = df["high"].to_numpy(np.float64)
    lo_arr = df["low"].to_numpy(np.float64)
    vol = df["volume"].to_numpy(np.float64)
    qv = df["quote_volume"].to_numpy(np.float64)
    tbb = df["taker_buy_base"].to_numpy(np.float64)
    p_close = df["p_close"].to_numpy(np.float64)
    p_vol = df["p_vol"].to_numpy(np.float64)
    p_tbb = df["p_tbb"].to_numpy(np.float64)
    open_ms = (df["open_time"].astype("int64") // 1_000_000).to_numpy()

    # sanity: closed-form ATR == exact Wilder loop on a random slice
    tr = np.maximum(
        h - lo_arr,
        np.maximum(
            np.abs(h - np.concatenate([[c[0]], c[:-1]])),
            np.abs(lo_arr - np.concatenate([[c[0]], c[:-1]])),
        ),
    )
    sl = slice(5000, 6000)
    atr_fast = wilder_atr14_local(tr[sl.start - 100 : sl.stop])[100:]
    atr_slow = wilder_atr14_exact(tr[sl])
    atr_max_rel = float(np.nanmax(np.abs(atr_fast - atr_slow) / atr_slow))

    rng = np.random.default_rng(7)
    # V2: random refs across all splits; production gets bars[ref-259..ref] + perps
    pick_v2 = rng.choice(np.arange(100, len(ref) - 100), size=100, replace=False)
    max_d_v2, mode_mismatch = 0.0, 0
    for j in pick_v2:
        r = int(ref[j])
        bars = [_bar_ns(open_ms, o, h, lo_arr, c, vol, tbb, qv, k) for k in range(r - 259, r + 1)]
        own_perp = [
            (int(open_ms[k]), float(p_close[k]), float(p_vol[k]), float(p_tbb[k]))
            for k in range(r - 259, r + 1)
            if np.isfinite(p_close[k])
        ]
        peer_perp = {}
        for plow in sorted({q.lower() for q in ("BTC", "ETH", "SOL") if q != sym}):
            ppc = df[f"{plow}_p_close"].to_numpy(np.float64)
            ppv = df[f"{plow}_p_vol"].to_numpy(np.float64)
            ptb = df[f"{plow}_p_tbb"].to_numpy(np.float64)
            peer_perp[plow.upper()] = [
                (int(open_ms[k]), float(ppc[k]), float(ppv[k]), float(ptb[k]))
                for k in range(r - 259, r + 1)
                if np.isfinite(ppc[k])
            ]
        res = prod_mod.compute_preopen_v2_score(
            bars,
            symbol=sym,
            signal_version="v2_5m",
            perp_bars=own_perp,
            peer_perp_bars=peer_perp,
            use_perp_and_peers=True,
        )
        v2_vec, v2_mode = vectorized_v2_scores(df, np.array([r]), sym, prod_mod)
        if res is not None:
            max_d_v2 = max(max_d_v2, abs(res.score - float(v2_vec[0])))
            if res.mode != str(v2_mode[0]):
                mode_mismatch += 1

    # V3: first 12 windows (full history objects, refs ~ MIN_REF)
    max_d_v3 = 0.0
    for j in range(12):
        r = int(ref[j * max(1, len(ref) // 12)])
        bars = [_bar_ns(open_ms, o, h, lo_arr, c, vol, tbb, qv, k) for k in range(0, r + 1)]
        res = prod_mod.compute_preopen_v3_ma_score(bars, lo_cutoff=-1.15, hi_cutoff=1.15)
        v3_vec = vectorized_v3_scores(df, np.array([r]))
        if res is not None:
            max_d_v3 = max(max_d_v3, abs(res.score - float(v3_vec[0])))

    return {
        "atr_max_rel_diff": atr_max_rel,
        "v2_max_abs_score_diff": max_d_v2,
        "v2_mode_mismatches": mode_mismatch,
        "v2_checks": int(len(pick_v2)),
        "v3_max_abs_score_diff": max_d_v3,
        "v3_checks": 12,
    }


# ---------------------------------------------------------------------------
# Main per-symbol pipeline
# ---------------------------------------------------------------------------


def run_symbol(sym: str, data_dir: Path, prod_mod: Any, skip_verify: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    df = load_symbol_frame(sym, data_dir)
    n = len(df)
    ts_sec = (df["open_time"].astype("int64") // 10**9).to_numpy()
    ddiff = np.diff(ts_sec, prepend=ts_sec[0] - 60)
    bad_cs = np.concatenate([[0], np.cumsum((ddiff != 60).astype(np.int64))])

    idx_all = np.where(ts_sec % 300 == 0)[0]
    idx = idx_all[(idx_all >= MIN_REF + REF_LAG) & (idx_all + 4 < n)]
    idx = idx[(bad_cs[idx + 5] - bad_cs[idx - (MIN_REF + REF_LAG)]) == 0]
    ref = idx - REF_LAG  # bar closing at T-120s for REF_LAG=3

    T = ts_sec[idx]
    splits = {
        "train": T < TRAIN_END,
        "val": (T >= TRAIN_END) & (T < VAL_END),
        "holdout": T >= VAL_END,
    }
    trn, val, ho = splits["train"], splits["val"], splits["holdout"]

    twap4 = 0.25 * (
        df["open"].to_numpy(np.float64)
        + df["high"].to_numpy(np.float64)
        + df["low"].to_numpy(np.float64)
        + df["close"].to_numpy(np.float64)
    )
    y = (twap4[idx + 4] >= twap4[idx - 1]).astype(np.float64)
    times = df["open_time"].iloc[idx]
    days = times.dt.strftime("%Y-%m-%d").to_numpy()
    months = times.dt.strftime("%Y-%m").to_numpy()

    meta = {
        "symbol": sym,
        "n_1m_rows": int(n),
        "n_windows": int(len(idx)),
        "n_train": int(trn.sum()),
        "n_val": int(val.sum()),
        "n_holdout": int(ho.sum()),
        "ref_bar": f"idx-{REF_LAG} (bar closes at T-{60 * (REF_LAG - 1)}s; "
        "production -65s strictly-closed policy)",
        "label": "y_ohlc4_twap: 1m OHLC4 PROXY of closing vs opening 60s TWAP (NOT Chainlink)",
        "cost_c": COST_C,
        "breakeven_wr_pct": COST_C,
        "perp_avail_at_ref_pct": float(np.isfinite(df["p_close"].to_numpy()[ref]).mean() * 100.0),
        "base_p_up_pct": float(y.mean() * 100.0),
    }

    verify: dict[str, Any] = {"skipped": skip_verify}
    if not skip_verify:
        verify.update(_verify_production(df, prod_mod, sym, ref))

    # ---- baselines (frozen production parameters) ----
    v2_score, v2_mode = vectorized_v2_scores(df, ref, sym, prod_mod)
    v3_score = vectorized_v3_scores(df, ref)
    cut_full = prod_mod._V2_FROZEN_CUTOFFS[(sym, "v2_5m", "full")]
    cut_spot = prod_mod._V2_FROZEN_CUTOFFS[(sym, "v2_5m", "spot")]
    is_full = v2_mode == "full"
    v2_up = np.where(is_full, v2_score >= cut_full[1], v2_score >= cut_spot[1])
    v2_dn = np.where(is_full, v2_score <= cut_full[0], v2_score <= cut_spot[0])
    v3_up, v3_dn = side_masks(v3_score, -1.15, 1.15)

    baselines: dict[str, Any] = {
        "V2_mode_share_full_pct": float(is_full.mean() * 100.0),
        "models": {},
    }
    for name, (u, d) in {
        "V2_frozen": (v2_up, v2_dn),
        "V3_ma_frozen": (v3_up, v3_dn),
    }.items():
        baselines["models"][name] = {
            s: eval_trades(u[m], d[m], y[m], days[m], months[m]) for s, m in splits.items()
        }

    # ---- candidate screen ----
    feats = build_candidates(df, ref, sym)
    screen: dict[str, Any] = {}
    z_new: dict[str, np.ndarray] = {}
    for fname, f in feats.items():
        sign, corr, nfin = pearson_sign(f, y, trn)
        mu = float(np.nanmean(np.where(trn, f, np.nan)))
        sd = float(np.nanstd(np.where(trn, f, np.nan))) + 1e-12
        zs = sign * np.clip((f - mu) / sd, -Z_CLIP, Z_CLIP)
        entry: dict[str, Any] = {
            "train_corr": corr,
            "sign": sign,
            "n_finite": nfin,
            "train_mu": mu,
            "train_sd": sd,
            "formula_z": "z = clip((f - train_mu)/train_sd, -5, 5); traded score = sign * z",
        }
        best_val_t, best_tier = -1e9, None
        for tname, qlo, qhi in TIERS:
            lo, hi = (float(x) for x in np.nanquantile(zs[trn], [qlo, qhi]))
            row = {"lo": lo, "hi": hi}
            for s, m in splits.items():
                u, d = side_masks(zs[m], lo, hi)
                row[s] = eval_trades(u, d, y[m], days[m], months[m])
            entry[f"tier_{tname}"] = row
            v = row["val"]
            if v.get("cov_pct", 0.0) >= GATE_COV_PCT and v.get("daily_t", -9e9) > best_val_t:
                best_val_t, best_tier = v.get("daily_t", -9e9), tname
        entry["val_selected_tier"] = best_tier
        passed = False
        if best_tier:
            tr_row = entry[f"tier_{best_tier}"]["train"]
            v_row = entry[f"tier_{best_tier}"]["val"]
            passed = bool(
                abs(tr_row.get("daily_t", 0.0)) >= GATE_T
                and v_row.get("daily_t", -9e9) >= GATE_T
                and v_row.get("ev_c", -1.0) > 0.0
                and v_row.get("cov_pct", 0.0) >= GATE_COV_PCT
            )
        entry["passed_gates"] = passed
        screen[fname] = entry
        if passed:
            z_new[fname] = zs

    validated = sorted(z_new.keys())

    # ---- ensembles in Train-z space (frozen definitions) ----
    def z_of(score: np.ndarray) -> np.ndarray:
        mu = float(np.nanmean(score[trn]))
        sd = float(np.nanstd(score[trn])) + 1e-12
        return np.clip((score - mu) / sd, -Z_CLIP, Z_CLIP), mu, sd

    zV2, zV2_mu, zV2_sd = z_of(v2_score)
    zV3, zV3_mu, zV3_sd = z_of(v3_score)
    new_mean = (
        np.nanmean(np.column_stack(list(z_new.values())), axis=1) if z_new else np.zeros(len(y))
    )
    new_mean = np.clip(new_mean, -Z_CLIP, Z_CLIP)

    ens_scores: dict[str, dict[str, Any]] = {
        "ENS1_zV2+zV3": {"score": zV2 + zV3, "ablation": None},
        "ENS2_zV2+zV3+new": {"score": zV2 + zV3 + new_mean, "ablation": "zV2+zV3"},
    }
    cols = [zV2, zV3] + [z_new[k] for k in validated]
    X = np.column_stack(cols)
    ok_tr = trn & np.isfinite(X).all(axis=1)
    y_mu = float(y[trn].mean())
    w_ridge = np.linalg.solve(
        X[ok_tr].T @ X[ok_tr] + RIDGE_LAMBDA * np.eye(X.shape[1]), X[ok_tr].T @ (y[ok_tr] - y_mu)
    )
    ridge_score = np.where(np.isfinite(X).all(axis=1), X @ w_ridge, np.nan)
    X2 = np.column_stack([zV2, zV3])
    ok_tr2 = trn & np.isfinite(X2).all(axis=1)
    w2 = np.linalg.solve(
        X2[ok_tr2].T @ X2[ok_tr2] + RIDGE_LAMBDA * np.eye(2), X2[ok_tr2].T @ (y[ok_tr2] - y_mu)
    )
    ridge_ablation = np.where(np.isfinite(X2).all(axis=1), X2 @ w2, np.nan)
    ens_scores["ENS3_ridge"] = {
        "score": ridge_score,
        "ablation": "ridge_no_new",
        "ridge_weights": {
            "zV2": float(w_ridge[0]),
            "zV3": float(w_ridge[1]),
            **{k: float(w_ridge[2 + i]) for i, k in enumerate(validated)},
        },
    }

    ens_results: dict[str, Any] = {}
    val_rank: list[tuple[float, str, str]] = []
    for name, ed in ens_scores.items():
        sc = ed["score"]
        entry: dict[str, Any] = {}
        best = (-1e9, None)
        for tname, qlo, qhi in TIERS:
            lo, hi = (float(x) for x in np.nanquantile(sc[trn], [qlo, qhi]))
            row = {"lo": lo, "hi": hi}
            for s, m in splits.items():
                u, d = side_masks(sc[m], lo, hi)
                row[s] = eval_trades(u, d, y[m], days[m], months[m])
            entry[f"tier_{tname}"] = row
            v = row["val"]
            if v.get("cov_pct", 0.0) >= 5.0 and v.get("daily_t", -9e9) > best[0]:
                best = (v.get("daily_t", -9e9), tname)
        entry["val_selected_tier"] = best[1]
        entry["z_mu"], entry["z_sd"] = float(np.nanmean(sc[trn])), float(np.nanstd(sc[trn]) + 1e-12)
        ens_results[name] = entry
        if best[1]:
            val_rank.append((best[0], name, best[1]))

    final_name = max(val_rank)[1] if val_rank else None
    final_tier = next(ti for t, nm, ti in val_rank if nm == final_name) if final_name else None
    final_row = ens_results[final_name][f"tier_{final_tier}"] if final_name else None
    final_score = ens_scores[final_name]["score"] if final_name else None
    abl_kind = ens_scores[final_name].get("ablation") if final_name else None
    abl_score = {"zV2+zV3": zV2 + zV3, "ridge_no_new": ridge_ablation}.get(abl_kind)

    abl_choice: tuple[float, str, tuple[float, float]] | None = None
    if abl_score is not None:
        best = (-1e9, None, (0.0, 0.0))
        for tname, qlo, qhi in TIERS:
            lo, hi = (float(x) for x in np.nanquantile(abl_score[trn], [qlo, qhi]))
            u, d = side_masks(abl_score[val], lo, hi)
            v = eval_trades(u, d, y[val], days[val], months[val])
            if v.get("cov_pct", 0.0) >= 5.0 and v.get("daily_t", -9e9) > best[0]:
                best = (v.get("daily_t", -9e9), tname, (lo, hi))
        abl_choice = best

    # ---- single pre-registered Holdout pass ----
    ho_models: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "V2_frozen": (v2_up[ho], v2_dn[ho]),
        "V3_ma_frozen": (v3_up[ho], v3_dn[ho]),
    }
    holdout: dict[str, Any] = {"metrics": {}, "model_defs": {}}
    if final_name:
        lo, hi = final_row["lo"], final_row["hi"]
        ho_models[final_name] = side_masks(final_score[ho], lo, hi)
        holdout["model_defs"][final_name] = {
            "formula": _describe_ens(final_name, ens_scores, validated),
            "tier": final_tier,
            "cutoffs": {"lo": lo, "hi": hi},
            "val": final_row["val"],
        }
    if abl_score is not None and abl_choice[1] is not None:
        lo, hi = abl_choice[2]
        nm = f"{final_name}__ablation_no_new"
        ho_models[nm] = side_masks(abl_score[ho], lo, hi)
        holdout["model_defs"][nm] = {
            "formula": _describe_ens(final_name, ens_scores, validated, ablation=True),
            "tier": abl_choice[1],
            "cutoffs": {"lo": lo, "hi": hi},
        }

    for name, (u, d) in ho_models.items():
        holdout["metrics"][name] = eval_trades(u, d, y[ho], days[ho], months[ho])
    holdout["paired_bootstrap"] = paired_bootstrap_wr(ho_models, y[ho], days[ho])
    mm: dict[str, Any] = {}
    keys = list(ho_models.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            mm[f"{keys[i]}__vs__{keys[j]}"] = mcnemar_exact(
                ho_models[keys[i]], ho_models[keys[j]], y[ho]
            )
    holdout["mcnemar"] = mm

    return {
        "meta": meta,
        "verification": verify,
        "baselines": baselines,
        "screen": screen,
        "validated_new_signals": validated,
        "ensembles": ens_results,
        "ridge_weights": ens_scores["ENS3_ridge"].get("ridge_weights"),
        "z_score_stats_train": {
            "zV2": {"mu": zV2_mu, "sd": zV2_sd},
            "zV3": {"mu": zV3_mu, "sd": zV3_sd},
        },
        "final_choice": {
            "name": final_name,
            "tier": final_tier,
            "val_daily_t": next((t for t, nm, ti in val_rank if nm == final_name), None),
            "ablation": abl_kind,
        },
        "holdout": holdout,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _describe_ens(
    name: str, ens_scores: dict[str, Any], validated: list[str], ablation: bool = False
) -> str:
    if name == "ENS1_zV2+zV3":
        return "zV2 + zV3 (equal-weight sum of Train-standardized production scores)"
    if name == "ENS2_zV2+zV3+new":
        base = "zV2 + zV3" if ablation else "zV2 + zV3 + mean(new_z)"
        return base + ("" if ablation else " | new_z = {" + ", ".join(validated) + "}")
    if name == "ENS3_ridge":
        w = ens_scores["ENS3_ridge"].get("ridge_weights", {})
        keep = ("zV2", "zV3") if ablation else tuple(w.keys())
        return "ridge(lambda=5000, Train-only): " + " + ".join(
            f"{w[k]:+.4f}*{k}" for k in w if k in keep
        )
    return name


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _fmt(res: dict[str, Any], name: str, split: str) -> str:
    r = res["baselines"]["models"][name][split]
    if not r.get("n"):
        return f"{name:16s} {split:8s}: (no trades)"
    ci = r["wr_ci95"]
    return (
        f"{name:16s} {split:8s}: n={r['n']:6d} cov={r['cov_pct']:5.2f}% "
        f"WR={r['wr_pct']:5.2f}% [{ci[0]:5.2f},{ci[1]:5.2f}] EV={r['ev_c']:+5.2f}c "
        f"dt={r['daily_t']:+5.2f} streak={r['max_loss_streak']}"
    )


def print_summary(res: dict[str, Any]) -> None:
    m = res["meta"]
    print("=" * 92)
    print(
        f"[{m['symbol']}] PreOpen 5m Micro-Alpha Lab — {m['n_windows']:,} windows "
        f"(trn {m['n_train']:,} / val {m['n_val']:,} / ho {m['n_holdout']:,})"
    )
    print(f"ref={m['ref_bar']}")
    print(f"label={m['label']}")
    print(
        f"cost={m['cost_c']:.4f}c | perp avail at ref={m['perp_avail_at_ref_pct']:.2f}% "
        f"| base p_up={m['base_p_up_pct']:.2f}%"
    )
    v = res["verification"]
    if not v.get("skipped"):
        print(
            f"[verify] ATR max rel diff={v['atr_max_rel_diff']:.2e} | "
            f"V2 max|dscore|={v['v2_max_abs_score_diff']:.2e} (n={v['v2_checks']}, "
            f"mode mismatches={v['v2_mode_mismatches']}) | "
            f"V3 max|dscore|={v['v3_max_abs_score_diff']:.2e} (n={v['v3_checks']})"
        )
    print(
        f"\n--- Baselines (frozen production params; V2 full-mode share "
        f"{res['baselines']['V2_mode_share_full_pct']:.2f}%) ---"
    )
    for name in res["baselines"]["models"]:
        for s in ("train", "val", "holdout"):
            print(_fmt(res, name, s))
    print("\n--- Validated new signals (passed Train+Val gates) ---")
    for k in res["validated_new_signals"]:
        e = res["screen"][k]
        tier = e[f"tier_{e['val_selected_tier']}"]
        vv, tt = tier["val"], tier["train"]
        print(
            f"{k:16s} corr={e['train_corr']:+.4f} tier={e['val_selected_tier']}: "
            f"trn n={tt['n']:5d} WR={tt['wr_pct']:5.2f}% dt={tt['daily_t']:+5.2f} | "
            f"val n={vv['n']:5d} WR={vv['wr_pct']:5.2f}% EV={vv['ev_c']:+5.2f}c "
            f"dt={vv['daily_t']:+5.2f}"
        )
    if not res["validated_new_signals"]:
        print("  (none)")
    print("\n--- Ensemble selection on Val ---")
    for name, e in res["ensembles"].items():
        t = e.get("val_selected_tier")
        if t:
            vv = e[f"tier_{t}"]["val"]
            print(
                f"{name:22s} tier={t}: val n={vv['n']:5d} cov={vv['cov_pct']:5.2f}% "
                f"WR={vv['wr_pct']:5.2f}% EV={vv['ev_c']:+5.2f}c dt={vv['daily_t']:+5.2f}"
            )
    fc = res["final_choice"]
    print(f"\nFINAL (Val-chosen): {fc['name']} tier={fc['tier']} | ablation={fc['ablation']}")
    print("\n--- HOLDOUT (single pre-registered pass) ---")
    for name, r in res["holdout"]["metrics"].items():
        if r.get("n"):
            ci = r["wr_ci95"]
            mon = ", ".join(f"{x['month'][2:]}:{x['wr_pct']:.1f}" for x in r["monthly"])
            print(
                f"{name:30s}: n={r['n']:6d} cov={r['cov_pct']:5.2f}% "
                f"WR={r['wr_pct']:5.2f}% [{ci[0]:5.2f},{ci[1]:5.2f}] "
                f"EV={r['ev_c']:+5.2f}c dt={r['daily_t']:+5.2f} streak={r['max_loss_streak']} "
                f"posDay={r['pos_day_pct']:4.1f}%"
            )
            print(f"{'':30s}  monthly WR%: {mon}")
    print("\n--- Holdout paired bootstrap (day-clustered, B=2000) ---")
    for k, d in res["holdout"]["paired_bootstrap"]["paired_diffs"].items():
        flag = "BEYOND-NOISE" if d["exceeds_noise"] else "within-noise"
        print(
            f"{k:64s}: dWR={d['d_wr_mean_pct']:+.2f}% "
            f"CI95=[{d['d_wr_ci95_pct'][0]:+.2f},{d['d_wr_ci95_pct'][1]:+.2f}] {flag}"
        )
    print("\n--- Holdout McNemar (discordant traded windows) ---")
    for k, mm in res["holdout"]["mcnemar"].items():
        print(f"{k:64s}: b={mm['b']:4d} c={mm['c']:4d} p={mm.get('p_two_sided', 1.0):.4f}")
    print(f"\nElapsed {res['elapsed_sec']}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", choices=("BTC", "ETH"), required=True)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prod_mod = load_production_preopen()
    res = run_symbol(args.symbol, args.data_dir, prod_mod, args.skip_verify)
    print_summary(res)
    out_path = args.out_dir / f"{args.symbol.lower()}_micro_alpha_results.json"
    out_path.write_text(json.dumps(res, indent=2, default=str))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
