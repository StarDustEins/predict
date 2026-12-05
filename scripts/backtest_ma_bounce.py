"""Strictly causal empirical research & replay for 5m/15m MA bounce, chop filter, and early TP.

Part A: Multi-month 1m Binance OHLCV parquet study (BTC & ETH, 5m & 15m) with strict
chronological train/OOS split (last N days held out strictly for OOS evaluation).

Part B: Real Polymarket 5m & 15m live 1-second orderbook tape replay across deduplicated
``live_series/*.sqlite3`` snapshots, reconstructing strictly causal 1m/5m/15m MAs solely
from received ``feed_events`` (``kline_seed`` + ``spot_1s``) and walking real delayed
orderbooks (1.2s–2.5s ask walk for entry, 1.2s–2.5s bid walk for early exit) with exact
Polymarket fees and +1c/leg stress tests.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import sqlite3
import statistics
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from predict.strategies.reactive_inplay import polymarket_fee  # noqa: E402
from scripts.live_series import TapeRow, fill_snapshot  # noqa: E402
from scripts.reactive_framework import (  # noqa: E402
    BLACKOUT_HOURS_UTC,
    MAX_EV_THRESHOLD,
    P_MODEL_MIN,
    evaluate_dyn_exit,
    taker_entry_signal,
    taker_threshold,
)
from scripts.reactive_paper_service import (  # noqa: E402
    _calibrate_live_prob,
    walk_asks_usd,
    walk_bids_usd,
)

BJT = timezone(timedelta(hours=8))
DEFAULT_DATA_DIR = Path("/Users/elysioneins/orca/workspaces/predict/predict/data")
DEFAULT_LIVE_DBS = (
    "look-20261128T111220Z.sqlite3",
    "macmini-20261129T1218Z-tape.sqlite3",
    "macmini-v41-inc-20261129T1424Z.sqlite3",
    "macmini-tonight-20261129T1710Z.sqlite3",
    "macmini-overnight-20261130T0037Z.sqlite3",
)
TARGET_SYMBOLS = ("BTC", "ETH")
TARGET_HORIZONS = (5, 15)
MA_NAMES = (
    "1m_ema7",
    "1m_ema21",
    "1m_ema60",
    "5m_ema7",
    "5m_ema20",
    "5m_ema50",
    "5m_sma20",
    "15m_ema7",
    "15m_ema20",
)

# Live execution guards matching scripts/pareto_live_replay.py & reactive_paper_service.py
ASK_LO = 0.25
ASK_HI = 0.75
FILL_LO = 0.22
FILL_HI = 0.78
SLIP_CAP_CENTS = 1.05
REALIZED_EV_MIN = 0.008
MIN_FILL_USD = 5.0
FILL_DELAY_S = 1.2
FILL_MAX_LAG_S = 2.5


# ---------------------------------------------------------------------------
# Shared causal MA / ATR / chop indicator calculations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MAConfig:
    """Parameters for strictly causal MA bounce and chop detection."""

    touch_tol_atr: float = 0.25
    break_tol_atr: float = 0.15
    lookback_bars: int = 20
    clean_min_excursion_atr: float = 2.5
    clean_max_crosses: int = 1
    deep_min_excursion_atr: float = 3.5
    deep_min_ribbon_atr: float = 0.50
    chop_max_excursion_atr: float = 1.2
    chop_min_crosses: int = 3
    # General chop filter for gating directional entries (v37 + MA chop filter)
    gate_chop_dist_atr: float = 0.85
    gate_chop_ribbon_atr: float = 0.45
    gate_chop_min_crosses: int = 3
    gate_chop_max_range_atr: float = 2.8


def compute_causal_ma_frame(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute strictly causal closed-bar MAs, ATR14, and chop features on 1m OHLCV.

    At bar index ``i`` with ``open_time = ts[i]`` and ``close_time = ts[i] + 60s``,
    every indicator uses only bars with ``close_time <= ts[i] + 60s`` (zero lookahead).
    """
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    ts = (df["open_time"].astype("int64") // 10**9).to_numpy(dtype=np.int64)

    prev_c = np.roll(c, 1)
    prev_c[0] = c[0]
    tr = np.maximum(h - low, np.maximum(np.abs(h - prev_c), np.abs(low - prev_c)))
    atr14 = pd.Series(tr).ewm(alpha=1.0 / 14.0, adjust=False).mean().to_numpy(dtype=np.float64)
    atr14 = np.maximum(atr14, 1e-9)

    out: dict[str, np.ndarray] = {
        "open": o,
        "high": h,
        "low": low,
        "close": c,
        "ts": ts,
        "atr14": atr14,
    }

    s_c = pd.Series(c)
    for span in (7, 21, 60):
        out[f"1m_ema{span}"] = s_c.ewm(span=span, adjust=False).mean().to_numpy(dtype=np.float64)

    # Strictly causal closed 5m and 15m bars:
    # resample(..., label='right', closed='left') stamps each HTF bar at its exact close_time.
    # Reindexing onto close_times_1m = open_time + 60s with ffill guarantees we only see
    # HTF bars whose close_time <= current 1m bar close_time.
    dt_idx = pd.to_datetime(df["open_time"], utc=True)
    s_idx = pd.Series(c, index=dt_idx)
    close_times_1m = dt_idx + pd.Timedelta(seconds=60)

    res5 = s_idx.resample("300s", label="right", closed="left").last().dropna()
    for p in (7, 20, 50):
        htf = res5.ewm(span=p, adjust=False).mean()
        out[f"5m_ema{p}"] = htf.reindex(close_times_1m, method="ffill").to_numpy(dtype=np.float64)
    out["5m_sma20"] = (
        res5.rolling(20).mean().reindex(close_times_1m, method="ffill").to_numpy(dtype=np.float64)
    )

    res15 = s_idx.resample("900s", label="right", closed="left").last().dropna()
    for p in (7, 20):
        htf = res15.ewm(span=p, adjust=False).mean()
        out[f"15m_ema{p}"] = htf.reindex(close_times_1m, method="ffill").to_numpy(dtype=np.float64)

    # Ribbon & general 1m chop metrics (strictly closed up to bar i)
    out["ribbon_atr"] = np.abs(out["1m_ema7"] - out["1m_ema21"]) / atr14
    sign21 = np.sign(c - out["1m_ema21"])
    cross21 = (sign21 != np.roll(sign21, 1)).astype(np.float64)
    cross21[0] = 0.0
    out["cross_1m_ema21_15"] = pd.Series(cross21).rolling(15).sum().to_numpy(dtype=np.float64)
    out["max_dist_1m_ema21_15"] = (
        pd.Series(np.maximum(np.abs(h - out["1m_ema21"]), np.abs(low - out["1m_ema21"])) / atr14)
        .rolling(15)
        .max()
        .to_numpy(dtype=np.float64)
    )
    out["dist_1m_ema21_atr"] = np.abs(c - out["1m_ema21"]) / atr14

    return out


# ---------------------------------------------------------------------------
# Part A: Multi-month 1m Parquet Study
# ---------------------------------------------------------------------------


@dataclass
class BounceMetrics:
    n: int
    win_rate: float
    ci95_half: float
    mean_ret_bps: float
    median_mfe_bps: float
    median_mae_bps: float
    mean_mfe_bps: float
    mean_mae_bps: float
    mfe_mae_ratio: float
    tp_hit_rate: float
    sl_hit_rate: float
    swing_ev_bps: float


def _first_hit_swing(
    c: np.ndarray,
    h: np.ndarray,
    low: np.ndarray,
    atr14: np.ndarray,
    idxs: np.ndarray,
    sides: np.ndarray,
    horizon: int,
    tp_atr: float,
    sl_atr: float,
) -> tuple[float, float, float]:
    """Conservative intrawindow first-hit TP vs SL (SL wins ties within same 1m bar)."""
    n = len(idxs)
    if n == 0:
        return 0.0, 0.0, 0.0
    tp_hits = 0
    sl_hits = 0
    pnls = np.empty(n, dtype=np.float64)
    for k_i in range(n):
        i = int(idxs[k_i])
        s = int(sides[k_i])
        entry = c[i]
        tp_d = tp_atr * atr14[i]
        sl_d = sl_atr * atr14[i]
        outcome = 0
        for step in range(1, horizon + 1):
            if s == 1:
                fav = h[i + step] - entry
                adv = entry - low[i + step]
            else:
                fav = entry - low[i + step]
                adv = h[i + step] - entry
            if adv >= sl_d:
                outcome = -1
                break
            if fav >= tp_d:
                outcome = 1
                break
        if outcome == 1:
            tp_hits += 1
            pnls[k_i] = tp_d / entry * 1e4
        elif outcome == -1:
            sl_hits += 1
            pnls[k_i] = -sl_d / entry * 1e4
        else:
            pnls[k_i] = s * (c[i + horizon] - entry) / entry * 1e4
    return tp_hits / n, sl_hits / n, float(pnls.mean())


def _compute_bounce_metrics(
    c: np.ndarray,
    h: np.ndarray,
    low: np.ndarray,
    atr14: np.ndarray,
    fwd_c: np.ndarray,
    fwd_max: np.ndarray,
    fwd_min: np.ndarray,
    mask_up: np.ndarray,
    mask_dn: np.ndarray,
    horizon: int,
) -> BounceMetrics:
    iu = np.where(mask_up)[0]
    idn = np.where(mask_dn)[0]
    n = len(iu) + len(idn)
    if n == 0:
        return BounceMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    ret = np.concatenate(
        [
            (fwd_c[iu] - c[iu]) / c[iu] * 1e4,
            (c[idn] - fwd_c[idn]) / c[idn] * 1e4,
        ]
    )
    mfe = np.concatenate(
        [
            (fwd_max[iu] - c[iu]) / c[iu] * 1e4,
            (c[idn] - fwd_min[idn]) / c[idn] * 1e4,
        ]
    )
    mae = np.concatenate(
        [
            (c[iu] - fwd_min[iu]) / c[iu] * 1e4,
            (fwd_max[idn] - c[idn]) / c[idn] * 1e4,
        ]
    )
    mfe = np.maximum(mfe, 0.0)
    mae = np.maximum(mae, 0.0)
    wr = float((ret > 0.0).mean())
    ci95 = 1.96 * math.sqrt(max(wr * (1.0 - wr), 1e-9) / n)

    idxs = np.concatenate([iu, idn])
    sides = np.concatenate([np.ones(len(iu), dtype=np.int8), -np.ones(len(idn), dtype=np.int8)])
    tp_atr = 1.0 if horizon == 5 else 1.5
    tp_r, sl_r, swing_ev = _first_hit_swing(c, h, low, atr14, idxs, sides, horizon, tp_atr, tp_atr)

    med_mfe = float(np.median(mfe))
    med_mae = float(np.median(mae))
    return BounceMetrics(
        n=n,
        win_rate=wr,
        ci95_half=ci95,
        mean_ret_bps=float(ret.mean()),
        median_mfe_bps=med_mfe,
        median_mae_bps=med_mae,
        mean_mfe_bps=float(mfe.mean()),
        mean_mae_bps=float(mae.mean()),
        mfe_mae_ratio=med_mfe / max(med_mae, 1e-6),
        tp_hit_rate=tp_r,
        sl_hit_rate=sl_r,
        swing_ev_bps=swing_ev,
    )


def _mfe_time_profile(
    c: np.ndarray,
    h: np.ndarray,
    low: np.ndarray,
    iu: np.ndarray,
    idn: np.ndarray,
    horizon: int,
) -> dict[str, Any]:
    """Compute minute-by-minute cumulative favorable return & peak-MFE timing."""
    idxs = np.concatenate([iu, idn])
    sides = np.concatenate([np.ones(len(iu), dtype=np.int8), -np.ones(len(idn), dtype=np.int8)])
    n = len(idxs)
    if n == 0:
        return {"n": 0}
    step_fav = np.empty((n, horizon), dtype=np.float64)
    step_ret = np.empty((n, horizon), dtype=np.float64)
    for step in range(1, horizon + 1):
        hi_s = h[idxs + step]
        lo_s = low[idxs + step]
        cl_s = c[idxs + step]
        en = c[idxs]
        step_fav[:, step - 1] = np.where(sides == 1, (hi_s - en) / en, (en - lo_s) / en) * 1e4
        step_ret[:, step - 1] = sides * (cl_s - en) / en * 1e4
    peak_min = np.argmax(step_fav, axis=1) + 1  # 1..horizon
    early_cutoff = 2 if horizon == 5 else 5
    mid_cutoff = 4 if horizon == 5 else 10
    return {
        "n": n,
        "mean_ret_by_min_bps": [round(float(x), 3) for x in step_ret.mean(axis=0)],
        "peak_early_frac": round(float((peak_min <= early_cutoff).mean()), 4),
        "peak_mid_frac": round(
            float(((peak_min > early_cutoff) & (peak_min <= mid_cutoff)).mean()), 4
        ),
        "peak_late_frac": round(float((peak_min > mid_cutoff).mean()), 4),
        "mean_peak_min": round(float(peak_min.mean()), 2),
    }


def run_part_a(
    data_dir: Path,
    oos_days: int = 60,
    train_days: int = 0,
    cfg: MAConfig = MAConfig(),
) -> dict[str, Any]:
    """Run Part A multi-month 1m parquet study with strict chronological Train/OOS split."""
    results: dict[str, Any] = {
        "oos_days": oos_days,
        "train_days": train_days,
        "config": asdict(cfg),
        "symbols": {},
    }

    for sym in TARGET_SYMBOLS:
        path = data_dir / f"{sym.lower()}_1m.parquet"
        df = pd.read_parquet(path).sort_values("open_time").reset_index(drop=True)
        t_end = df["open_time"].iloc[-1]
        t_oos = t_end - pd.Timedelta(days=oos_days)
        if train_days > 0:
            t_train_start = t_oos - pd.Timedelta(days=train_days)
            df_sub = df[df["open_time"] >= t_train_start].reset_index(drop=True)
        else:
            df_sub = df

        # Compute strictly causal indicators across full series so OOS has full warmup
        feats = compute_causal_ma_frame(df_sub)
        o, h, low, c = feats["open"], feats["high"], feats["low"], feats["close"]
        atr14 = feats["atr14"]
        ribbon = feats["ribbon_atr"]
        n = len(c)

        oos_mask = (df_sub["open_time"] >= t_oos).to_numpy()
        train_mask = ~oos_mask
        idx_arr = np.arange(n)
        safe = (idx_arr >= 1500) & (idx_arr < n - 20)

        rng = np.maximum(h - low, 1e-9)
        lower_wick = (np.minimum(o, c) - low) / rng
        upper_wick = (h - np.maximum(o, c)) / rng

        # Precompute forward H=5 and H=15 targets (evaluated strictly after bar i)
        fwd: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        s_h = pd.Series(h)
        s_l = pd.Series(low)
        for H in TARGET_HORIZONS:
            fc = np.roll(c, -H)
            fmax = s_h.iloc[::-1].rolling(H).max().iloc[::-1].shift(-1).to_numpy(dtype=np.float64)
            fmin = s_l.iloc[::-1].rolling(H).min().iloc[::-1].shift(-1).to_numpy(dtype=np.float64)
            fwd[H] = (fc, fmax, fmin)

        sym_res: dict[str, Any] = {
            "train_range": [
                str(df_sub["open_time"][train_mask].iloc[0]),
                str(df_sub["open_time"][train_mask].iloc[-1]),
            ],
            "oos_range": [
                str(df_sub["open_time"][oos_mask].iloc[0]),
                str(df_sub["open_time"][oos_mask].iloc[-1]),
            ],
            "train_bars": int(train_mask.sum()),
            "oos_bars": int(oos_mask.sum()),
            "ma_comparison_train": {},
            "ma_comparison_oos": {},
            "timing_ablation_oos": {},
            "chop_ablation_oos": {},
            "mfe_profile_oos": {},
        }

        for ma_name in MA_NAMES:
            ma = feats[ma_name]
            valid_ma = safe & np.isfinite(ma)
            s_above = (
                pd.Series((h - ma) / atr14)
                .shift(1)
                .rolling(cfg.lookback_bars)
                .max()
                .to_numpy(dtype=np.float64)
            )
            s_below = (
                pd.Series((ma - low) / atr14)
                .shift(1)
                .rolling(cfg.lookback_bars)
                .max()
                .to_numpy(dtype=np.float64)
            )
            sign_c = np.sign(c - ma)
            cross = (sign_c != np.roll(sign_c, 1)).astype(np.float64)
            cross[0] = 0.0
            cross_lb = (
                pd.Series(cross)
                .shift(1)
                .rolling(cfg.lookback_bars)
                .sum()
                .to_numpy(dtype=np.float64)
            )

            # Touch masks: price dips into MA support from above, or rallies into MA resistance
            touch_up = (
                valid_ma
                & (low <= ma + cfg.touch_tol_atr * atr14)
                & (c >= ma - cfg.break_tol_atr * atr14)
            )
            touch_dn = (
                valid_ma
                & (h >= ma - cfg.touch_tol_atr * atr14)
                & (c <= ma + cfg.break_tol_atr * atr14)
            )

            # Primary clean dip-touch bounce (calibrated on Train)
            clean_dip_up = (
                touch_up
                & (c <= o)
                & (s_above >= cfg.clean_min_excursion_atr)
                & (cross_lb <= cfg.clean_max_crosses)
            )
            clean_dip_dn = (
                touch_dn
                & (c >= o)
                & (s_below >= cfg.clean_min_excursion_atr)
                & (cross_lb <= cfg.clean_max_crosses)
            )

            for H in TARGET_HORIZONS:
                fc, fmax, fmin = fwd[H]
                key = f"{ma_name}__{H}m"
                sym_res["ma_comparison_train"][key] = asdict(
                    _compute_bounce_metrics(
                        c, h, low, atr14, fc, fmax, fmin,
                        clean_dip_up & train_mask, clean_dip_dn & train_mask, H,
                    )
                )
                sym_res["ma_comparison_oos"][key] = asdict(
                    _compute_bounce_metrics(
                        c, h, low, atr14, fc, fmax, fmin,
                        clean_dip_up & oos_mask, clean_dip_dn & oos_mask, H,
                    )
                )

            # Detailed timing & chop ablations for core anchor MAs on OOS
            if ma_name in ("1m_ema21", "1m_ema60", "5m_ema20", "5m_ema50", "15m_ema7", "15m_ema20"):
                base_clean_up = (
                    touch_up
                    & (s_above >= cfg.clean_min_excursion_atr)
                    & (cross_lb <= cfg.clean_max_crosses)
                )
                base_clean_dn = (
                    touch_dn
                    & (s_below >= cfg.clean_min_excursion_atr)
                    & (cross_lb <= cfg.clean_max_crosses)
                )
                timing_variants = {
                    "dip_touch": (base_clean_up & (c <= o), base_clean_dn & (c >= o)),
                    "wick_reject": (
                        base_clean_up & (lower_wick >= 0.45) & (c > ma),
                        base_clean_dn & (upper_wick >= 0.45) & (c < ma),
                    ),
                    "confirm_bar": (
                        base_clean_up & (c > o) & (c > ma),
                        base_clean_dn & (c < o) & (c < ma),
                    ),
                }
                for t_lbl, (mu, md) in timing_variants.items():
                    for H in TARGET_HORIZONS:
                        fc, fmax, fmin = fwd[H]
                        sym_res["timing_ablation_oos"][f"{ma_name}__{t_lbl}__{H}m"] = asdict(
                            _compute_bounce_metrics(
                                c, h, low, atr14, fc, fmax, fmin, mu & oos_mask, md & oos_mask, H
                            )
                        )

                chop_variants = {
                    "chop_hugging": (
                        touch_up
                        & (c <= o)
                        & (s_above < cfg.chop_max_excursion_atr)
                        & (cross_lb >= cfg.chop_min_crosses),
                        touch_dn
                        & (c >= o)
                        & (s_below < cfg.chop_max_excursion_atr)
                        & (cross_lb >= cfg.chop_min_crosses),
                    ),
                    "shallow_mid": (
                        touch_up
                        & (c <= o)
                        & (s_above >= cfg.chop_max_excursion_atr)
                        & (s_above < cfg.clean_min_excursion_atr)
                        & (cross_lb <= 2),
                        touch_dn
                        & (c >= o)
                        & (s_below >= cfg.chop_max_excursion_atr)
                        & (s_below < cfg.clean_min_excursion_atr)
                        & (cross_lb <= 2),
                    ),
                    "clean_pullback": (clean_dip_up, clean_dip_dn),
                    "deep_ribbon": (
                        touch_up
                        & (c <= o)
                        & (s_above >= cfg.deep_min_excursion_atr)
                        & (cross_lb == 0)
                        & (ribbon >= cfg.deep_min_ribbon_atr),
                        touch_dn
                        & (c >= o)
                        & (s_below >= cfg.deep_min_excursion_atr)
                        & (cross_lb == 0)
                        & (ribbon >= cfg.deep_min_ribbon_atr),
                    ),
                }
                for c_lbl, (mu, md) in chop_variants.items():
                    for H in TARGET_HORIZONS:
                        fc, fmax, fmin = fwd[H]
                        sym_res["chop_ablation_oos"][f"{ma_name}__{c_lbl}__{H}m"] = asdict(
                            _compute_bounce_metrics(
                                c, h, low, atr14, fc, fmax, fmin, mu & oos_mask, md & oos_mask, H
                            )
                        )

                if ma_name in ("5m_ema20", "5m_ema50", "15m_ema7", "15m_ema20"):
                    iu_oos = np.where(clean_dip_up & oos_mask)[0]
                    idn_oos = np.where(clean_dip_dn & oos_mask)[0]
                    for H in TARGET_HORIZONS:
                        sym_res["mfe_profile_oos"][f"{ma_name}__{H}m"] = _mfe_time_profile(
                            c, h, low, iu_oos, idn_oos, H
                        )

        results["symbols"][sym] = sym_res

    return results


# ---------------------------------------------------------------------------
# Part B: Real Polymarket Live Orderbook Tape Replay
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WindowMeta:
    slug: str
    symbol: str
    horizon_min: int
    start_epoch: int
    end_epoch: int
    fee_rate: float
    up_won: int


@dataclass
class LiveWindow:
    meta: WindowMeta
    rows: list[TapeRow]


@dataclass
class CausalMASnapshot:
    """Strictly causal MA state as of closed bars <= tick.ts."""

    atr14: float
    ema7_1m: float
    ema21_1m: float
    ema60_1m: float
    ema7_5m: float
    ema20_5m: float
    ema50_5m: float
    ema7_15m: float
    ema20_15m: float
    ribbon_atr: float
    cross_1m_ema21_15: float
    max_dist_1m_ema21_15: float
    dist_1m_ema21_atr: float
    # Per anchor MA prior excursion (ATR) & cross count over last 20 closed 1m bars
    prior_above: dict[str, float]
    prior_below: dict[str, float]
    cross_20: dict[str, float]


@dataclass
class SimTrade:
    slug: str
    symbol: str
    horizon_min: int
    strategy: str
    source: str  # "v37" or "ma_bounce"
    side: str
    signal_ts: float
    fill_ts: float
    entry_ask: float
    entry_vwap: float
    entry_cost_px: float
    fee_rate: float
    spent_usd: float
    shares: float
    exit_type: str  # "hold", "tp_fixed", "tp_trail", "sl_loss", "sl_ma_break", "dyn_tp", "dyn_sl"
    exit_ts: float | None
    exit_bid_vwap: float | None
    pnl_usd: float
    hold_pnl_usd: float
    stress_pnl_usd: float
    stress_hold_pnl_usd: float
    won: bool
    hold_won: bool
    ma_anchor: str | None = None


@dataclass
class StrategySummary:
    name: str
    windows_total: int = 0
    trades: int = 0
    wins: int = 0
    early_exits: int = 0
    early_exit_wins: int = 0
    tp_exits: int = 0
    sl_exits: int = 0
    pnl_usd: float = 0.0
    hold_pnl_usd: float = 0.0
    stress_pnl_usd: float = 0.0
    stress_hold_pnl_usd: float = 0.0
    capital_usd: float = 0.0
    by_bucket: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def win_rate(self) -> float:
        return self.wins / self.trades if self.trades else 0.0

    @property
    def roi(self) -> float:
        return self.pnl_usd / self.capital_usd if self.capital_usd else 0.0

    @property
    def hold_roi(self) -> float:
        return self.hold_pnl_usd / self.capital_usd if self.capital_usd else 0.0

    @property
    def stress_roi(self) -> float:
        return self.stress_pnl_usd / self.capital_usd if self.capital_usd else 0.0


def _parse_levels(raw: str | None) -> tuple[tuple[float, float], ...]:
    if not raw or raw == "[]":
        return ()
    parsed = json.loads(raw)
    return tuple((float(p), float(s)) for p, s in parsed)


BarTuple = tuple[float, float, float, float, float]


def load_dedup_live_series(
    db_paths: list[Path],
) -> tuple[list[LiveWindow], dict[str, dict[int, BarTuple]], dict[str, Any]]:
    """Load & deduplicate settled windows, 1s tape, and causal 1m bars from feed_events."""
    win_meta: dict[str, WindowMeta] = {}
    # slug -> ts_key -> (has_depth, TapeRow)
    tape_dedup: dict[str, dict[int, tuple[bool, TapeRow]]] = defaultdict(dict)
    # Causal 1m bars per symbol from kline_seed + spot_1s: sym -> open_s -> (o, h, l, c, v)
    bars_1m: dict[str, dict[int, BarTuple]] = {
        "BTC": {},
        "ETH": {},
    }
    sec_agg: dict[tuple[str, int], dict[int, BarTuple]] = defaultdict(dict)

    per_db_audit: list[dict[str, Any]] = []
    next_id = 1

    for db_path in db_paths:
        con = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        db_settled_slugs: set[str] = set()
        db_tape_rows = 0

        if "windows" in tables:
            for slug, sym, h, st, end, fee, up_won in con.execute(
                """
                SELECT slug, symbol, horizon_min, start_epoch, end_epoch, taker_fee_rate, up_won
                FROM windows
                WHERE symbol IN ('BTC', 'ETH') AND horizon_min IN (5, 15)
                """
            ):
                if up_won is None:
                    continue
                s_slug = str(slug)
                db_settled_slugs.add(s_slug)
                if s_slug not in win_meta:
                    win_meta[s_slug] = WindowMeta(
                        slug=s_slug,
                        symbol=str(sym),
                        horizon_min=int(h),
                        start_epoch=int(st),
                        end_epoch=int(end),
                        fee_rate=float(fee or 0.0),
                        up_won=int(up_won),
                    )

        if "decision_tape" in tables:
            query = """
                SELECT ts, slug, symbol, horizon_min, secs_to_end, spot_now, spot_open,
                       open_source, p_model, p_entry, taker_p,
                       yes_bid, yes_ask, no_bid, no_ask,
                       yes_bids, yes_asks, no_bids, no_asks,
                       ret3_bps, d_slope_5s, eth_d_slope_5s, btc_tbi_15s, fee_rate
                FROM decision_tape
                WHERE symbol IN ('BTC', 'ETH') AND horizon_min IN (5, 15)
                ORDER BY ts, id
            """
            for raw in con.execute(query):
                db_tape_rows += 1
                ts = float(raw[0])
                slug = str(raw[1])
                ts_key = round(ts * 1000.0)
                has_depth = bool(raw[15] and raw[15] != "[]") and bool(raw[16] and raw[16] != "[]")
                existing = tape_dedup[slug].get(ts_key)
                if existing is not None and (existing[0] or not has_depth):
                    continue
                row = TapeRow(
                    id=next_id,
                    ts=ts,
                    slug=slug,
                    symbol=str(raw[2]),
                    horizon_min=int(raw[3]),
                    secs_to_end=float(raw[4]),
                    spot_now=float(raw[5]),
                    spot_open=None if raw[6] is None else float(raw[6]),
                    open_source=raw[7],
                    p_model=float(raw[8]),
                    p_entry=None if raw[9] is None else float(raw[9]),
                    taker_p=None if raw[10] is None else float(raw[10]),
                    yes_bid=None if raw[11] is None else float(raw[11]),
                    yes_ask=None if raw[12] is None else float(raw[12]),
                    no_bid=None if raw[13] is None else float(raw[13]),
                    no_ask=None if raw[14] is None else float(raw[14]),
                    yes_bids=_parse_levels(raw[15]),
                    yes_asks=_parse_levels(raw[16]),
                    no_bids=_parse_levels(raw[17]),
                    no_asks=_parse_levels(raw[18]),
                    ret3_bps=None if raw[19] is None else float(raw[19]),
                    d_slope_5s=None if raw[20] is None else float(raw[20]),
                    eth_d_slope_5s=None if raw[21] is None else float(raw[21]),
                    btc_tbi_15s=None if raw[22] is None else float(raw[22]),
                    fee_rate=None if raw[23] is None else float(raw[23]),
                )
                next_id += 1
                tape_dedup[slug][ts_key] = (has_depth, row)

        if "feed_events" in tables:
            for recv_ts, sym, payload in con.execute(
                """
                SELECT recv_ts, symbol, payload FROM feed_events
                WHERE kind = 'kline_seed' AND symbol IN ('BTCUSDT', 'ETHUSDT')
                """
            ):
                s = "BTC" if str(sym).startswith("BTC") else "ETH"
                p = json.loads(payload)
                if p.get("is_perp"):
                    continue
                for kr in p["rows"]:
                    open_s = int(kr[0]) // 1000
                    # Strictly closed before recv_ts
                    if open_s + 60 <= float(recv_ts):
                        bars_1m[s][open_s] = (
                            float(kr[1]),
                            float(kr[2]),
                            float(kr[3]),
                            float(kr[4]),
                            float(kr[5]),
                        )
            for sym, payload in con.execute(
                """
                SELECT symbol, payload FROM feed_events
                WHERE kind = 'spot_1s' AND symbol IN ('BTCUSDT', 'ETHUSDT')
                """
            ):
                s = "BTC" if str(sym).startswith("BTC") else "ETH"
                p = json.loads(payload)
                t_s = int(p["t"]) // 1000
                open_s = (t_s // 60) * 60
                sec_agg[(s, open_s)][t_s] = (
                    float(p["o"]),
                    float(p["h"]),
                    float(p["l"]),
                    float(p["c"]),
                    float(p["v"]),
                )

        con.close()
        per_db_audit.append(
            {
                "file": db_path.name,
                "settled_slugs_in_windows": len(db_settled_slugs),
                "tape_rows_btc_eth": db_tape_rows,
                "has_feed_events": "feed_events" in tables,
            }
        )

    # Finalize 1m bars from spot_1s (prefer full kline_seed if already present unless >=50s agg)
    for (s, open_s), secs in sec_agg.items():
        if open_s not in bars_1m[s] or len(secs) >= 50:
            keys = sorted(secs.keys())
            bars_1m[s][open_s] = (
                secs[keys[0]][0],
                max(secs[k][1] for k in keys),
                min(secs[k][2] for k in keys),
                secs[keys[-1]][3],
                sum(secs[k][4] for k in keys),
            )

    # Assemble deduplicated LiveWindows (settled + has tape)
    windows: list[LiveWindow] = []
    bucket_stats: dict[str, dict[str, Any]] = {}
    by_bucket: dict[tuple[str, int], list[LiveWindow]] = defaultdict(list)

    for slug, meta in win_meta.items():
        if slug not in tape_dedup:
            continue
        rows = [item[1] for item in tape_dedup[slug].values()]
        rows.sort(key=lambda r: (r.ts, r.id))
        if not rows:
            continue
        lw = LiveWindow(meta=meta, rows=rows)
        windows.append(lw)
        by_bucket[(meta.symbol, meta.horizon_min)].append(lw)

    windows.sort(key=lambda w: (w.meta.start_epoch, w.meta.slug))

    for (sym, h), wlist in sorted(by_bucket.items()):
        wlist.sort(key=lambda w: w.meta.start_epoch)
        gaps = []
        tot_ticks = 0
        depth_ticks = 0
        fees: set[float] = set()
        for lw in wlist:
            tot_ticks += len(lw.rows)
            fees.add(round(lw.meta.fee_rate, 4))
            for r in lw.rows:
                if r.yes_asks and r.no_asks and r.yes_bids and r.no_bids:
                    depth_ticks += 1
            for a, b in zip(lw.rows, lw.rows[1:], strict=False):
                if b.ts > a.ts:
                    gaps.append(b.ts - a.ts)
        t0 = datetime.fromtimestamp(wlist[0].meta.start_epoch, UTC)
        t1 = datetime.fromtimestamp(wlist[-1].meta.end_epoch, UTC)
        bucket_stats[f"{sym}_{h}m"] = {
            "windows": len(wlist),
            "ticks": tot_ticks,
            "depth_frac": round(depth_ticks / max(tot_ticks, 1), 4),
            "median_gap_s": round(statistics.median(gaps), 3) if gaps else None,
            "up_rate": round(sum(w.meta.up_won for w in wlist) / len(wlist), 4),
            "fee_rates": sorted(fees),
            "span_utc": [t0.strftime("%Y-%m-%d %H:%M"), t1.strftime("%Y-%m-%d %H:%M")],
            "span_bjt": [
                t0.astimezone(BJT).strftime("%Y-%m-%d %H:%M"),
                t1.astimezone(BJT).strftime("%Y-%m-%d %H:%M"),
            ],
            "hours": round((wlist[-1].meta.end_epoch - wlist[0].meta.start_epoch) / 3600.0, 2),
        }

    audit = {
        "per_db": per_db_audit,
        "total_unique_settled_windows": len(windows),
        "total_dedup_ticks": sum(len(w.rows) for w in windows),
        "buckets": bucket_stats,
        "causal_1m_bars": {s: len(v) for s, v in bars_1m.items()},
    }
    return windows, bars_1m, audit


def build_causal_ma_lookup(
    bars_1m: dict[str, dict[int, tuple[float, float, float, float, float]]],
    cfg: MAConfig,
) -> dict[str, tuple[np.ndarray, list[CausalMASnapshot]]]:
    """Precompute CausalMASnapshot indexed by closed 1m bar ``close_s = open_s + 60``.

    For any tick at timestamp ``ts``, we bisect ``close_s <= ts`` so ONLY closed bars
    completed at or before ``ts`` are ever visible (zero lookahead).
    """
    anchors = ("1m_ema60", "5m_ema20", "5m_ema50", "15m_ema7", "15m_ema20")
    lookup: dict[str, tuple[np.ndarray, list[CausalMASnapshot]]] = {}

    for sym in TARGET_SYMBOLS:
        sorted_opens = sorted(bars_1m[sym].keys())
        df = pd.DataFrame(
            [
                {
                    "open_time": pd.Timestamp(open_s, unit="s", tz="UTC"),
                    "open": bars_1m[sym][open_s][0],
                    "high": bars_1m[sym][open_s][1],
                    "low": bars_1m[sym][open_s][2],
                    "close": bars_1m[sym][open_s][3],
                    "volume": bars_1m[sym][open_s][4],
                }
                for open_s in sorted_opens
            ]
        )
        feats = compute_causal_ma_frame(df)
        h, low, c, atr14 = feats["high"], feats["low"], feats["close"], feats["atr14"]

        prior_above_map: dict[str, np.ndarray] = {}
        prior_below_map: dict[str, np.ndarray] = {}
        cross_20_map: dict[str, np.ndarray] = {}
        for an in anchors:
            ma = feats[an]
            # Strictly prior closed bars up to current closed bar i (for live minute i+1)
            # Note: during live minute [close_s, close_s+60), bar i IS a prior closed bar!
            prior_above_map[an] = (
                pd.Series((h - ma) / atr14)
                .rolling(cfg.lookback_bars)
                .max()
                .to_numpy(dtype=np.float64)
            )
            prior_below_map[an] = (
                pd.Series((ma - low) / atr14)
                .rolling(cfg.lookback_bars)
                .max()
                .to_numpy(dtype=np.float64)
            )
            sign_c = np.sign(c - ma)
            cr = (sign_c != np.roll(sign_c, 1)).astype(np.float64)
            cr[0] = 0.0
            cross_20_map[an] = (
                pd.Series(cr).rolling(cfg.lookback_bars).sum().to_numpy(dtype=np.float64)
            )

        close_s_arr = feats["ts"] + 60
        snaps: list[CausalMASnapshot] = []
        for i in range(len(df)):
            snaps.append(
                CausalMASnapshot(
                    atr14=float(atr14[i]),
                    ema7_1m=float(feats["1m_ema7"][i]),
                    ema21_1m=float(feats["1m_ema21"][i]),
                    ema60_1m=float(feats["1m_ema60"][i]),
                    ema7_5m=float(feats["5m_ema7"][i]),
                    ema20_5m=float(feats["5m_ema20"][i]),
                    ema50_5m=float(feats["5m_ema50"][i]),
                    ema7_15m=float(feats["15m_ema7"][i]),
                    ema20_15m=float(feats["15m_ema20"][i]),
                    ribbon_atr=float(feats["ribbon_atr"][i]),
                    cross_1m_ema21_15=float(feats["cross_1m_ema21_15"][i]),
                    max_dist_1m_ema21_15=float(feats["max_dist_1m_ema21_15"][i]),
                    dist_1m_ema21_atr=float(feats["dist_1m_ema21_atr"][i]),
                    prior_above={an: float(prior_above_map[an][i]) for an in anchors},
                    prior_below={an: float(prior_below_map[an][i]) for an in anchors},
                    cross_20={an: float(cross_20_map[an][i]) for an in anchors},
                )
            )
        lookup[sym] = (close_s_arr, snaps)

    return lookup


def get_causal_ma(
    lookup: dict[str, tuple[np.ndarray, list[CausalMASnapshot]]], sym: str, ts: float
) -> CausalMASnapshot | None:
    close_s_arr, snaps = lookup[sym]
    idx = int(np.searchsorted(close_s_arr, ts, side="right")) - 1
    if idx < 0:
        return None
    if close_s_arr[idx] > ts:
        raise AssertionError(f"Causality violation: bar close {close_s_arr[idx]} > tick {ts}")
    return snaps[idx]


def is_ma_chop(snap: CausalMASnapshot, spot_now: float, cfg: MAConfig) -> bool:
    """Detect near-MA small-amplitude oscillation (strictly causal)."""
    if not (math.isfinite(snap.atr14) and math.isfinite(snap.ema21_1m)):
        return False
    dist_now = abs(spot_now - snap.ema21_1m) / snap.atr14
    return (
        dist_now <= cfg.gate_chop_dist_atr
        and snap.ribbon_atr <= cfg.gate_chop_ribbon_atr
        and snap.cross_1m_ema21_15 >= cfg.gate_chop_min_crosses
        and snap.max_dist_1m_ema21_15 <= cfg.gate_chop_max_range_atr
    )


def _row_p_up(row: TapeRow) -> float | None:
    if row.taker_p is not None and math.isfinite(row.taker_p):
        return float(row.taker_p)
    p = float(_calibrate_live_prob(row.p_model, row.horizon_min))
    return p if math.isfinite(p) else None


def _compute_causal_dp_ob(
    rows: list[TapeRow], idx: int, side: str
) -> tuple[float | None, float | None]:
    """Causal ~60s p_model delta and orderbook imbalance matching reactive_paper_service."""
    cur = rows[idx]
    sign = 1.0 if side == "UP" else -1.0
    # Find tick ~60s earlier in same slug
    target_ts = cur.ts - 60.0
    j = idx - 1
    while j > 0 and rows[j].ts > target_ts:
        j -= 1
    if j < 0 or cur.ts - rows[j].ts < 10.0:
        return None, None
    dp = sign * (cur.p_model - rows[j].p_model)
    ob: float | None = None
    if cur.yes_bid is not None and cur.yes_ask is not None and cur.yes_bid > 0 and cur.yes_ask > 0:
        denom = cur.yes_bid + (1.0 - cur.yes_ask)
        if abs(denom) > 0.01:
            ob = sign * (cur.yes_bid - (1.0 - cur.yes_ask)) / denom
    return dp, ob


def _ma_bounce_signal(
    row: TapeRow,
    snap: CausalMASnapshot,
    live_min_low: float,
    live_min_high: float,
    cfg: MAConfig,
    anchors: tuple[str, ...],
    ev_guard_min: float | None = None,
    p_side_min: float | None = None,
) -> tuple[str, float, str] | None:
    """Strictly causal MA pullback/top-touch bounce signal on 1s tape.

    Returns ``(side, ask_t0, anchor_name)`` or ``None``.
    """
    if row.yes_ask is None or row.no_ask is None:
        return None
    if not math.isfinite(snap.atr14) or snap.atr14 <= 0:
        return None

    ma_vals = {
        "1m_ema60": snap.ema60_1m,
        "5m_ema20": snap.ema20_5m,
        "5m_ema50": snap.ema50_5m,
        "15m_ema7": snap.ema7_15m,
        "15m_ema20": snap.ema20_15m,
    }

    p_up = _row_p_up(row)
    fee = float(row.fee_rate or 0.0)

    for an in anchors:
        ma = ma_vals[an]
        if not math.isfinite(ma):
            continue
        p_above = snap.prior_above.get(an, 0.0)
        p_below = snap.prior_below.get(an, 0.0)
        x20 = snap.cross_20.get(an, 99.0)
        if x20 > cfg.clean_max_crosses:
            continue

        # Support pullback (UP bounce): was meaningfully above MA, dipped into touch zone,
        # has not broken deeply below MA
        if (
            p_above >= cfg.clean_min_excursion_atr
            and live_min_low <= ma + cfg.touch_tol_atr * snap.atr14
            and row.spot_now >= ma - cfg.break_tol_atr * snap.atr14
            and row.spot_now <= ma + 0.55 * snap.atr14
        ):
            ask = float(row.yes_ask)
            if ASK_LO <= ask <= ASK_HI:
                ok = True
                if p_up is not None:
                    if p_side_min is not None and p_up < p_side_min:
                        ok = False
                    if ev_guard_min is not None:
                        ev = p_up - ask - float(polymarket_fee(ask, fee))
                        if ev < ev_guard_min:
                            ok = False
                if ok:
                    return ("UP", ask, an)

        # Resistance touch (DOWN bounce): symmetric
        if (
            p_below >= cfg.clean_min_excursion_atr
            and live_min_high >= ma - cfg.touch_tol_atr * snap.atr14
            and row.spot_now <= ma + cfg.break_tol_atr * snap.atr14
            and row.spot_now >= ma - 0.55 * snap.atr14
        ):
            ask = float(row.no_ask)
            if ASK_LO <= ask <= ASK_HI:
                ok = True
                if p_up is not None:
                    p_dn = 1.0 - p_up
                    if p_side_min is not None and p_dn < p_side_min:
                        ok = False
                    if ev_guard_min is not None:
                        ev = p_dn - ask - float(polymarket_fee(ask, fee))
                        if ev < ev_guard_min:
                            ok = False
                if ok:
                    return ("DOWN", ask, an)

    return None


def _try_delayed_entry(
    rows: list[TapeRow],
    idx: int,
    side: str,
    ask_t0: float,
    fee: float,
    stake: float,
    check_realized_ev: bool,
) -> tuple[TapeRow, float, float, float, float] | None:
    """Walk real delayed ask book inside [t+1.2s, t+2.5s].

    Returns ``(fill_row, vwap, cost_px, spent, shares)`` or ``None``.
    """
    sig = rows[idx]
    book = fill_snapshot(rows[idx:], sig, delay=FILL_DELAY_S, max_lag=FILL_MAX_LAG_S)
    if book is None:
        return None
    asks = list(book.yes_asks if side == "UP" else book.no_asks)
    vwap, _raw_shares, spent = walk_asks_usd(asks, stake)
    if vwap is None or spent < MIN_FILL_USD or not (FILL_LO <= vwap <= FILL_HI):
        return None
    if (vwap - ask_t0) * 100.0 > SLIP_CAP_CENTS:
        return None
    cost_px = float(vwap) + float(polymarket_fee(float(vwap), fee))
    if cost_px <= 0.0:
        return None
    if check_realized_ev:
        p_up = _row_p_up(book)
        if p_up is None:
            return None
        p_side = p_up if side == "UP" else 1.0 - p_up
        if p_side - cost_px < REALIZED_EV_MIN:
            return None
    shares = float(spent) / cost_px
    return book, float(vwap), cost_px, float(spent), shares


def _try_delayed_exit(
    rows: list[TapeRow],
    idx: int,
    side: str,
    shares: float,
    fee: float,
) -> tuple[TapeRow, float, float] | None:
    """Walk real delayed bid book inside [t+1.2s, t+2.5s].

    Returns ``(exit_row, bid_vwap, net_usd)`` or ``None`` if insufficient bid depth.
    """
    sig = rows[idx]
    book = fill_snapshot(rows[idx:], sig, delay=FILL_DELAY_S, max_lag=FILL_MAX_LAG_S)
    if book is None:
        return None
    bids = list(book.yes_bids if side == "UP" else book.no_bids)
    # Check total available bid size covers shares
    total_sz = sum(sz for px, sz in bids if px > 0 and sz > 0)
    if total_sz < shares * 0.99:
        return None
    bid_vwap, proceeds = walk_bids_usd(bids, shares)
    if bid_vwap is None or proceeds <= 0.0:
        return None
    net_usd = shares * max(0.0, float(bid_vwap) - float(polymarket_fee(float(bid_vwap), fee)))
    return book, float(bid_vwap), float(net_usd)


def _current_net_bid(row: TapeRow, side: str, shares: float, fee: float) -> float | None:
    bids = list(row.yes_bids if side == "UP" else row.no_bids)
    if not bids:
        raw_bid = row.yes_bid if side == "UP" else row.no_bid
        if raw_bid is None or raw_bid <= 0:
            return None
        return float(raw_bid) - float(polymarket_fee(float(raw_bid), fee))
    bid_vwap, _ = walk_bids_usd(bids, shares)
    if bid_vwap is None:
        return None
    return float(bid_vwap) - float(polymarket_fee(float(bid_vwap), fee))


@dataclass(frozen=True)
class ExitPolicy:
    kind: str  # "hold", "v37_dyn", "fixed_tp", "trail_tp"
    tp_cents: float = 0.0  # net profit target in cents above cost_px
    trail_arm_cents: float = 0.0
    trail_drop_cents: float = 0.0
    sl_cents: float | None = None  # max loss in cents below cost_px
    ma_break_atr: float | None = None  # exit if spot breaks MA against us by > X ATR
    min_hold_s: float = 10.0


def _finalize_trade(
    meta: WindowMeta,
    strategy: str,
    source: str,
    side: str,
    signal_ts: float,
    fill_ts: float,
    entry_ask: float,
    entry_vwap: float,
    entry_cost_px: float,
    fee: float,
    spent: float,
    shares: float,
    exit_type: str,
    exit_ts: float | None,
    exit_bid_vwap: float | None,
    exit_net_usd: float | None,
    stress_cents: float,
    ma_anchor: str | None = None,
) -> SimTrade:
    hold_won = (side == "UP") == bool(meta.up_won)
    hold_pnl = shares * float(hold_won) - spent

    # Stress entry (+stress_cents on ask walk)
    stress = stress_cents / 100.0
    s_entry_px = min(0.99, entry_vwap + stress)
    s_cost_px = s_entry_px + float(polymarket_fee(s_entry_px, fee))
    s_shares = spent / s_cost_px
    s_hold_pnl = s_shares * float(hold_won) - spent

    if exit_net_usd is not None and exit_bid_vwap is not None:
        pnl = exit_net_usd - spent
        s_exit_px = max(0.001, exit_bid_vwap - stress)
        s_exit_net = s_shares * max(0.0, s_exit_px - float(polymarket_fee(s_exit_px, fee)))
        s_pnl = s_exit_net - spent
    else:
        pnl = hold_pnl
        s_pnl = s_hold_pnl

    return SimTrade(
        slug=meta.slug,
        symbol=meta.symbol,
        horizon_min=meta.horizon_min,
        strategy=strategy,
        source=source,
        side=side,
        signal_ts=signal_ts,
        fill_ts=fill_ts,
        entry_ask=entry_ask,
        entry_vwap=entry_vwap,
        entry_cost_px=entry_cost_px,
        fee_rate=fee,
        spent_usd=spent,
        shares=shares,
        exit_type=exit_type,
        exit_ts=exit_ts,
        exit_bid_vwap=exit_bid_vwap,
        pnl_usd=pnl,
        hold_pnl_usd=hold_pnl,
        stress_pnl_usd=s_pnl,
        stress_hold_pnl_usd=s_hold_pnl,
        won=pnl > 0.0,
        hold_won=hold_won,
        ma_anchor=ma_anchor,
    )


def simulate_window(
    lw: LiveWindow,
    lookup: dict[str, tuple[np.ndarray, list[CausalMASnapshot]]],
    *,
    strategy_name: str,
    mode: str,  # "v37", "v37_chop", "ma_bounce", "hybrid"
    v37_exit: ExitPolicy,
    ma_exit: ExitPolicy,
    cfg: MAConfig,
    stake: float = 10.0,
    stress_cents: float = 1.0,
    ma_ev_guard: float | None = -0.02,
    ma_p_side_min: float | None = 0.45,
    max_entries_v37: int = 2,
    max_entries_ma: int = 1,
    ma_anchors_override: tuple[str, ...] | None = None,
    ma_exit_15m: ExitPolicy | None = None,
) -> list[SimTrade]:
    """Strictly causal tick-by-tick simulation of one settled Polymarket window."""
    meta = lw.meta
    rows = lw.rows
    if not rows:
        return []

    trades: list[SimTrade] = []
    if ma_anchors_override is not None:
        anchors = ma_anchors_override
    else:
        anchors = (
            ("5m_ema20", "5m_ema50", "15m_ema7")
            if meta.horizon_min == 5
            else ("5m_ema20", "5m_ema50", "15m_ema7", "15m_ema20")
        )
    active_ma_exit = (
        ma_exit_15m if (meta.horizon_min >= 15 and ma_exit_15m is not None) else ma_exit
    )

    # Open position state (single open position at a time)
    open_pos: dict[str, Any] | None = None
    v37_entries = 0
    ma_entries = 0
    stopped_out = False
    last_close_ts = 0.0

    # Causal current-minute running high/low from tape ticks seen so far
    cur_min_bucket = -1
    live_min_low = math.inf
    live_min_high = -math.inf

    # Index lookup for fast forward jump after delayed fill
    row_ts = [r.ts for r in rows]

    i = 0
    n = len(rows)
    while i < n:
        row = rows[i]
        m_bucket = int(row.ts) // 60
        if m_bucket != cur_min_bucket:
            cur_min_bucket = m_bucket
            live_min_low = row.spot_now
            live_min_high = row.spot_now
        else:
            live_min_low = min(live_min_low, row.spot_now)
            live_min_high = max(live_min_high, row.spot_now)

        fee = float(row.fee_rate if row.fee_rate is not None else meta.fee_rate)
        snap = get_causal_ma(lookup, meta.symbol, row.ts)

        # 1. Manage open position (check exit causally)
        if open_pos is not None:
            held_s = row.ts - open_pos["fill_ts"]
            policy: ExitPolicy = open_pos["policy"]
            side: str = open_pos["side"]
            cost_px: float = open_pos["cost_px"]
            shares: float = open_pos["shares"]

            net_bid = _current_net_bid(row, side, shares, fee)
            if net_bid is not None:
                open_pos["peak_net_bid"] = max(open_pos["peak_net_bid"], net_bid)

            exit_reason: str | None = None
            if policy.kind == "v37_dyn" and net_bid is not None:
                p_side = row.p_model if side == "UP" else 1.0 - row.p_model
                slp = float(row.d_slope_5s or 0.0)
                side_slp = slp if side == "UP" else -slp
                dyn = evaluate_dyn_exit(
                    horizon_min=meta.horizon_min,
                    held_s=held_s,
                    secs_left=row.secs_to_end,
                    cost_px=cost_px,
                    net_bid=net_bid,
                    p_side=p_side,
                    side_d_slp=side_slp,
                )
                if dyn == "止盈":
                    exit_reason = "dyn_tp"
                elif dyn == "止损":
                    exit_reason = "dyn_sl"
            elif (
                policy.kind in ("fixed_tp", "trail_tp")
                and held_s >= policy.min_hold_s
                and net_bid is not None
            ):
                gain_c = (net_bid - cost_px) * 100.0
                peak_gain_c = (open_pos["peak_net_bid"] - cost_px) * 100.0
                drawdown_c = (open_pos["peak_net_bid"] - net_bid) * 100.0

                if policy.kind == "fixed_tp" and gain_c >= policy.tp_cents:
                    exit_reason = "tp_fixed"
                elif (
                    policy.kind == "trail_tp"
                    and peak_gain_c >= policy.trail_arm_cents
                    and drawdown_c >= policy.trail_drop_cents
                    and gain_c > 0.0
                ):
                    exit_reason = "tp_trail"

                if exit_reason is None and policy.sl_cents is not None and row.secs_to_end >= 30.0:
                    if gain_c <= -policy.sl_cents:
                        exit_reason = "sl_loss"

                if (
                    exit_reason is None
                    and policy.ma_break_atr is not None
                    and open_pos.get("anchor_ma") is not None
                    and snap is not None
                    and row.secs_to_end >= 30.0
                ):
                    ama = open_pos["anchor_ma"]
                    if side == "UP" and row.spot_now < ama - policy.ma_break_atr * snap.atr14:
                        exit_reason = "sl_ma_break"
                    elif side == "DOWN" and row.spot_now > ama + policy.ma_break_atr * snap.atr14:
                        exit_reason = "sl_ma_break"

            if exit_reason is not None:
                ex = _try_delayed_exit(rows, i, side, shares, fee)
                if ex is not None:
                    ex_row, bid_vwap, net_usd = ex
                    trades.append(
                        _finalize_trade(
                            meta=meta,
                            strategy=strategy_name,
                            source=open_pos["source"],
                            side=side,
                            signal_ts=open_pos["signal_ts"],
                            fill_ts=open_pos["fill_ts"],
                            entry_ask=open_pos["entry_ask"],
                            entry_vwap=open_pos["entry_vwap"],
                            entry_cost_px=cost_px,
                            fee=fee,
                            spent=open_pos["spent"],
                            shares=shares,
                            exit_type=exit_reason,
                            exit_ts=ex_row.ts,
                            exit_bid_vwap=bid_vwap,
                            exit_net_usd=net_usd,
                            stress_cents=stress_cents,
                            ma_anchor=open_pos.get("ma_anchor"),
                        )
                    )
                    last_close_ts = ex_row.ts
                    if exit_reason in ("dyn_sl", "sl_loss", "sl_ma_break"):
                        stopped_out = True
                    open_pos = None
                    # Advance cursor past fill of exit
                    i = bisect.bisect_right(row_ts, ex_row.ts)
                    continue
            i += 1
            continue

        # 2. Flat: check entry eligibility
        hour_utc = datetime.fromtimestamp(row.ts, UTC).hour
        in_window = 60.0 <= row.secs_to_end <= (meta.horizon_min * 60 - 30.0)
        if not in_window or hour_utc in BLACKOUT_HOURS_UTC or stopped_out:
            i += 1
            continue

        chop_now = snap is not None and is_ma_chop(snap, row.spot_now, cfg)

        # 2a. Try v37 entry if enabled
        entered = False
        if mode in ("v37", "v37_chop", "hybrid"):
            can_v37 = (
                v37_entries < max_entries_v37
                and (v37_entries == 0 or row.secs_to_end >= 240.0)
                and (last_close_ts == 0.0 or row.ts - last_close_ts >= 90.0)
                and row.yes_ask is not None
                and row.no_ask is not None
                and row.ret3_bps is not None
            )
            if mode in ("v37_chop", "hybrid") and chop_now:
                can_v37 = False

            if can_v37:
                p_up = _row_p_up(row)
                if p_up is not None:
                    pref = "UP" if p_up >= 0.5 else "DOWN"
                    dp, ob = _compute_causal_dp_ob(rows, i, pref)
                    thresh = taker_threshold(meta.symbol, last_close_ts > 0.0, 0.012)
                    sig = taker_entry_signal(
                        p_up=p_up,
                        up_ask=float(row.yes_ask),
                        down_ask=float(row.no_ask),
                        fee=fee,
                        threshold=thresh,
                        ret3=float(row.ret3_bps),
                        dp_model_60s=dp,
                        ob_imb=ob,
                        p_model_min=P_MODEL_MIN,
                        max_ev=MAX_EV_THRESHOLD,
                    )
                    if sig is not None:
                        side, ask_t0, _ev = sig
                        fill = _try_delayed_entry(
                            rows, i, side, ask_t0, fee, stake, check_realized_ev=True
                        )
                        if fill is not None:
                            f_row, vwap, cost_px, spent, shares = fill
                            v37_entries += 1
                            open_pos = {
                                "source": "v37",
                                "side": side,
                                "signal_ts": row.ts,
                                "fill_ts": f_row.ts,
                                "entry_ask": ask_t0,
                                "entry_vwap": vwap,
                                "cost_px": cost_px,
                                "spent": spent,
                                "shares": shares,
                                "policy": v37_exit,
                                "peak_net_bid": cost_px,
                                "ma_anchor": None,
                                "anchor_ma": None,
                            }
                            entered = True
                            i = bisect.bisect_right(row_ts, f_row.ts)
                            continue

        # 2b. Try MA bounce entry if enabled and still flat
        if not entered and mode in ("ma_bounce", "hybrid") and snap is not None:
            min_secs_ma = 60.0 if meta.horizon_min == 5 else 90.0
            can_ma = (
                ma_entries < max_entries_ma
                and not chop_now
                and row.secs_to_end >= min_secs_ma
                and (last_close_ts == 0.0 or row.ts - last_close_ts >= 60.0)
            )
            if can_ma:
                msig = _ma_bounce_signal(
                    row=row,
                    snap=snap,
                    live_min_low=live_min_low,
                    live_min_high=live_min_high,
                    cfg=cfg,
                    anchors=anchors,
                    ev_guard_min=ma_ev_guard,
                    p_side_min=ma_p_side_min,
                )
                if msig is not None:
                    side, ask_t0, anchor_name = msig
                    fill = _try_delayed_entry(
                        rows, i, side, ask_t0, fee, stake, check_realized_ev=False
                    )
                    if fill is not None:
                        f_row, vwap, cost_px, spent, shares = fill
                        ma_entries += 1
                        ama_val = {
                            "1m_ema60": snap.ema60_1m,
                            "5m_ema20": snap.ema20_5m,
                            "5m_ema50": snap.ema50_5m,
                            "15m_ema7": snap.ema7_15m,
                            "15m_ema20": snap.ema20_15m,
                        }[anchor_name]
                        open_pos = {
                            "source": "ma_bounce",
                            "side": side,
                            "signal_ts": row.ts,
                            "fill_ts": f_row.ts,
                            "entry_ask": ask_t0,
                            "entry_vwap": vwap,
                            "cost_px": cost_px,
                            "spent": spent,
                            "shares": shares,
                            "policy": active_ma_exit,
                            "peak_net_bid": cost_px,
                            "ma_anchor": anchor_name,
                            "anchor_ma": ama_val,
                        }
                        i = bisect.bisect_right(row_ts, f_row.ts)
                        continue

        i += 1

    # Settle remaining open position at expiry
    if open_pos is not None:
        trades.append(
            _finalize_trade(
                meta=meta,
                strategy=strategy_name,
                source=open_pos["source"],
                side=open_pos["side"],
                signal_ts=open_pos["signal_ts"],
                fill_ts=open_pos["fill_ts"],
                entry_ask=open_pos["entry_ask"],
                entry_vwap=open_pos["entry_vwap"],
                entry_cost_px=open_pos["cost_px"],
                fee=meta.fee_rate,
                spent=open_pos["spent"],
                shares=open_pos["shares"],
                exit_type="hold",
                exit_ts=None,
                exit_bid_vwap=None,
                exit_net_usd=None,
                stress_cents=stress_cents,
                ma_anchor=open_pos.get("ma_anchor"),
            )
        )

    return trades


def summarize_trades(
    name: str, trades: list[SimTrade], windows: list[LiveWindow]
) -> dict[str, Any]:
    """Aggregate overall and per-(symbol, horizon) metrics."""
    win_counts: dict[str, int] = defaultdict(int)
    for w in windows:
        win_counts[f"{w.meta.symbol}_{w.meta.horizon_min}m"] += 1

    def pack(tlist: list[SimTrade], w_cnt: int) -> dict[str, Any]:
        n = len(tlist)
        wins = sum(1 for t in tlist if t.won)
        hold_wins = sum(1 for t in tlist if t.hold_won)
        early = [t for t in tlist if t.exit_type != "hold"]
        tp_n = sum(1 for t in early if t.exit_type in ("tp_fixed", "tp_trail", "dyn_tp"))
        sl_n = sum(1 for t in early if t.exit_type in ("sl_loss", "sl_ma_break", "dyn_sl"))
        early_wins = sum(1 for t in early if t.won)
        pnl = sum(t.pnl_usd for t in tlist)
        hold_pnl = sum(t.hold_pnl_usd for t in tlist)
        stress_pnl = sum(t.stress_pnl_usd for t in tlist)
        stress_hold = sum(t.stress_hold_pnl_usd for t in tlist)
        cap = sum(t.spent_usd for t in tlist)
        return {
            "windows": w_cnt,
            "trades": n,
            "wins": wins,
            "win_rate": round(wins / n, 4) if n else 0.0,
            "hold_win_rate": round(hold_wins / n, 4) if n else 0.0,
            "early_exits": len(early),
            "early_exit_wins": early_wins,
            "early_exit_wr": round(early_wins / len(early), 4) if early else 0.0,
            "tp_exits": tp_n,
            "sl_exits": sl_n,
            "pnl_usd": round(pnl, 2),
            "hold_pnl_usd": round(hold_pnl, 2),
            "roi": round(pnl / cap, 4) if cap else 0.0,
            "hold_roi": round(hold_pnl / cap, 4) if cap else 0.0,
            "stress_pnl_usd": round(stress_pnl, 2),
            "stress_hold_pnl_usd": round(stress_hold, 2),
            "stress_roi": round(stress_pnl / cap, 4) if cap else 0.0,
            "capital_usd": round(cap, 2),
        }

    by_bucket: dict[str, list[SimTrade]] = defaultdict(list)
    by_horizon: dict[str, list[SimTrade]] = defaultdict(list)
    for t in trades:
        by_bucket[f"{t.symbol}_{t.horizon_min}m"].append(t)
        by_horizon[f"{t.horizon_min}m"].append(t)

    out = {"name": name, "overall": pack(trades, len(windows)), "by_horizon": {}, "by_bucket": {}}
    for h in (5, 15):
        h_key = f"{h}m"
        h_wins = sum(v for k, v in win_counts.items() if k.endswith(f"_{h}m"))
        out["by_horizon"][h_key] = pack(by_horizon[h_key], h_wins)
    for b_key in sorted(win_counts):
        out["by_bucket"][b_key] = pack(by_bucket[b_key], win_counts[b_key])
    return out


def run_part_b(
    db_paths: list[Path],
    cfg: MAConfig = MAConfig(),
    stake: float = 10.0,
    stress_cents: float = 1.0,
) -> dict[str, Any]:
    """Run Part B real Polymarket live orderbook tape replay."""
    windows, bars_1m, audit = load_dedup_live_series(db_paths)
    lookup = build_causal_ma_lookup(bars_1m, cfg)

    hold_pol = ExitPolicy(kind="hold")
    v37_dyn_pol = ExitPolicy(kind="v37_dyn")

    # Head-to-head strategy suite on the exact same settled windows
    specs: list[dict[str, Any]] = [
        {
            "name": "1a_v37_baseline_dyn",
            "mode": "v37",
            "v37_exit": v37_dyn_pol,
            "ma_exit": hold_pol,
        },
        {
            "name": "1b_v37_baseline_hold",
            "mode": "v37",
            "v37_exit": hold_pol,
            "ma_exit": hold_pol,
        },
        {
            "name": "2a_v37_chop_filter_dyn",
            "mode": "v37_chop",
            "v37_exit": v37_dyn_pol,
            "ma_exit": hold_pol,
        },
        {
            "name": "2b_v37_chop_filter_hold",
            "mode": "v37_chop",
            "v37_exit": hold_pol,
            "ma_exit": hold_pol,
        },
        {
            "name": "3a_ma_bounce_pure_hold",
            "mode": "ma_bounce",
            "v37_exit": hold_pol,
            "ma_exit": hold_pol,
            "ma_ev_guard": None,
            "ma_p_side_min": None,
        },
        {
            "name": "3b_ma_bounce_guarded_hold",
            "mode": "ma_bounce",
            "v37_exit": hold_pol,
            "ma_exit": hold_pol,
            "ma_ev_guard": -0.02,
            "ma_p_side_min": 0.45,
        },
        {
            "name": "4a_ma_bounce_tp5c",
            "mode": "ma_bounce",
            "v37_exit": hold_pol,
            "ma_exit": ExitPolicy(kind="fixed_tp", tp_cents=5.0, min_hold_s=10.0),
            "ma_ev_guard": -0.02,
            "ma_p_side_min": 0.45,
        },
        {
            "name": "4b_ma_bounce_tp6c",
            "mode": "ma_bounce",
            "v37_exit": hold_pol,
            "ma_exit": ExitPolicy(kind="fixed_tp", tp_cents=6.0, min_hold_s=10.0),
            "ma_ev_guard": -0.02,
            "ma_p_side_min": 0.45,
        },
        {
            "name": "4c_ma_bounce_tp8c",
            "mode": "ma_bounce",
            "v37_exit": hold_pol,
            "ma_exit": ExitPolicy(kind="fixed_tp", tp_cents=8.0, min_hold_s=10.0),
            "ma_ev_guard": -0.02,
            "ma_p_side_min": 0.45,
        },
        {
            "name": "4d_ma_bounce_trail_5c_2c",
            "mode": "ma_bounce",
            "v37_exit": hold_pol,
            "ma_exit": ExitPolicy(
                kind="trail_tp", trail_arm_cents=5.0, trail_drop_cents=2.0, min_hold_s=10.0
            ),
            "ma_ev_guard": -0.02,
            "ma_p_side_min": 0.45,
        },
        {
            "name": "4e_ma_bounce_tp6c_sl10c",
            "mode": "ma_bounce",
            "v37_exit": hold_pol,
            "ma_exit": ExitPolicy(kind="fixed_tp", tp_cents=6.0, sl_cents=10.0, min_hold_s=10.0),
            "ma_ev_guard": -0.02,
            "ma_p_side_min": 0.45,
        },
        {
            "name": "4f_ma_bounce_tp6c_mabreak",
            "mode": "ma_bounce",
            "v37_exit": hold_pol,
            "ma_exit": ExitPolicy(
                kind="fixed_tp", tp_cents=6.0, ma_break_atr=0.75, min_hold_s=15.0
            ),
            "ma_ev_guard": -0.02,
            "ma_p_side_min": 0.45,
        },
        {
            "name": "4g_ma_bounce_pure_tp6c",
            "mode": "ma_bounce",
            "v37_exit": hold_pol,
            "ma_exit": ExitPolicy(kind="fixed_tp", tp_cents=6.0, min_hold_s=10.0),
            "ma_ev_guard": None,
            "ma_p_side_min": None,
        },
        {
            "name": "4h_ma_bounce_tp10c",
            "mode": "ma_bounce",
            "v37_exit": hold_pol,
            "ma_exit": ExitPolicy(kind="fixed_tp", tp_cents=10.0, min_hold_s=10.0),
            "ma_ev_guard": -0.02,
            "ma_p_side_min": 0.45,
        },
        {
            "name": "4i_ma_bounce_tp12c",
            "mode": "ma_bounce",
            "v37_exit": hold_pol,
            "ma_exit": ExitPolicy(kind="fixed_tp", tp_cents=12.0, min_hold_s=10.0),
            "ma_ev_guard": -0.02,
            "ma_p_side_min": 0.45,
        },
        {
            "name": "4j_ma_bounce_htf_anchor_hold",
            "mode": "ma_bounce",
            "v37_exit": hold_pol,
            "ma_exit": hold_pol,
            "ma_ev_guard": -0.02,
            "ma_p_side_min": 0.45,
            "ma_anchors_override": ("5m_ema50", "15m_ema20"),
        },
        {
            "name": "4k_ma_bounce_htf_anchor_tp6c",
            "mode": "ma_bounce",
            "v37_exit": hold_pol,
            "ma_exit": ExitPolicy(kind="fixed_tp", tp_cents=6.0, min_hold_s=10.0),
            "ma_ev_guard": -0.02,
            "ma_p_side_min": 0.45,
            "ma_anchors_override": ("5m_ema50", "15m_ema20"),
        },
        {
            "name": "5a_hybrid_v37chop_mabounce_tp6c",
            "mode": "hybrid",
            "v37_exit": v37_dyn_pol,
            "ma_exit": ExitPolicy(kind="fixed_tp", tp_cents=6.0, min_hold_s=10.0),
            "ma_ev_guard": -0.02,
            "ma_p_side_min": 0.45,
        },
        {
            "name": "5b_hybrid_v37chop_mabounce_trail",
            "mode": "hybrid",
            "v37_exit": v37_dyn_pol,
            "ma_exit": ExitPolicy(
                kind="trail_tp", trail_arm_cents=5.0, trail_drop_cents=2.0, min_hold_s=10.0
            ),
            "ma_ev_guard": -0.02,
            "ma_p_side_min": 0.45,
        },
        {
            "name": "5c_hybrid_v37chop_mabounce_hold",
            "mode": "hybrid",
            "v37_exit": v37_dyn_pol,
            "ma_exit": hold_pol,
            "ma_ev_guard": -0.02,
            "ma_p_side_min": 0.45,
        },
        {
            "name": "5d_hybrid_horizon_adaptive",
            "mode": "hybrid",
            "v37_exit": v37_dyn_pol,
            "ma_exit": ExitPolicy(kind="fixed_tp", tp_cents=6.0, min_hold_s=10.0),
            "ma_exit_15m": hold_pol,
            "ma_ev_guard": -0.02,
            "ma_p_side_min": 0.45,
        },
    ]

    strategies_out: list[dict[str, Any]] = []
    trades_by_strat: dict[str, list[SimTrade]] = {}

    for sp in specs:
        all_trades: list[SimTrade] = []
        for lw in windows:
            ts = simulate_window(
                lw,
                lookup,
                strategy_name=sp["name"],
                mode=sp["mode"],
                v37_exit=sp["v37_exit"],
                ma_exit=sp["ma_exit"],
                cfg=cfg,
                stake=stake,
                stress_cents=stress_cents,
                ma_ev_guard=sp.get("ma_ev_guard", -0.02),
                ma_p_side_min=sp.get("ma_p_side_min", 0.45),
                ma_anchors_override=sp.get("ma_anchors_override"),
                ma_exit_15m=sp.get("ma_exit_15m"),
            )
            all_trades.extend(ts)
        trades_by_strat[sp["name"]] = all_trades
        strategies_out.append(summarize_trades(sp["name"], all_trades, windows))

    # Hourly-block paired bootstrap (10,000 resamples) for key comparisons
    def block_bootstrap(cand_name: str, base_name: str, n_boot: int = 10000) -> dict[str, Any]:
        slug_hour = {w.meta.slug: w.meta.start_epoch // 3600 for w in windows}
        hours = sorted(set(slug_hour.values()))
        cand_hr: dict[int, float] = defaultdict(float)
        base_hr: dict[int, float] = defaultdict(float)
        for t in trades_by_strat[cand_name]:
            cand_hr[slug_hour[t.slug]] += t.pnl_usd
        for t in trades_by_strat[base_name]:
            base_hr[slug_hour[t.slug]] += t.pnl_usd
        diffs = np.array([cand_hr[h] - base_hr[h] for h in hours], dtype=np.float64)
        rng = np.random.default_rng(20261205)
        idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
        totals = diffs[idx].sum(axis=1)
        return {
            "candidate": cand_name,
            "baseline": base_name,
            "n_hour_blocks": len(hours),
            "observed_delta_usd": round(float(diffs.sum()), 2),
            "ci95_usd": [
                round(float(np.percentile(totals, 2.5)), 2),
                round(float(np.percentile(totals, 97.5)), 2),
            ],
            "p_positive": round(float((totals > 0.0).mean()), 4),
        }

    bootstraps = [
        block_bootstrap("2a_v37_chop_filter_dyn", "1a_v37_baseline_dyn"),
        block_bootstrap("2b_v37_chop_filter_hold", "1b_v37_baseline_hold"),
        block_bootstrap("5a_hybrid_v37chop_mabounce_tp6c", "1a_v37_baseline_dyn"),
        block_bootstrap("5c_hybrid_v37chop_mabounce_hold", "1a_v37_baseline_dyn"),
        block_bootstrap("5d_hybrid_horizon_adaptive", "1a_v37_baseline_dyn"),
    ]

    # Chop filter diagnostic: compare v37 trades that WERE skipped vs KEPT
    v37_base = trades_by_strat["1a_v37_baseline_dyn"]
    v37_kept_keys = {
        (t.slug, round(t.signal_ts, 1)) for t in trades_by_strat["2a_v37_chop_filter_dyn"]
    }
    skipped = [t for t in v37_base if (t.slug, round(t.signal_ts, 1)) not in v37_kept_keys]
    kept = [t for t in v37_base if (t.slug, round(t.signal_ts, 1)) in v37_kept_keys]
    chop_diag = {
        "v37_total_trades": len(v37_base),
        "skipped_by_chop": {
            "trades": len(skipped),
            "wins": sum(1 for t in skipped if t.won),
            "win_rate": round(sum(1 for t in skipped if t.won) / len(skipped), 4)
            if skipped
            else 0.0,
            "pnl_usd": round(sum(t.pnl_usd for t in skipped), 2),
            "hold_pnl_usd": round(sum(t.hold_pnl_usd for t in skipped), 2),
        },
        "kept_after_chop": {
            "trades": len(kept),
            "wins": sum(1 for t in kept if t.won),
            "win_rate": round(sum(1 for t in kept if t.won) / len(kept), 4) if kept else 0.0,
            "pnl_usd": round(sum(t.pnl_usd for t in kept), 2),
            "hold_pnl_usd": round(sum(t.hold_pnl_usd for t in kept), 2),
        },
    }

    return {
        "audit": audit,
        "stake_usd": stake,
        "stress_cents": stress_cents,
        "chop_diagnostic": chop_diag,
        "bootstraps": bootstraps,
        "strategies": strategies_out,
    }


# ---------------------------------------------------------------------------
# Pretty Console Printing
# ---------------------------------------------------------------------------


def print_part_a(res: dict[str, Any]) -> None:
    print("\n" + "=" * 88)
    print(
        f"PART A: MULTI-MONTH 1m PARQUET STUDY "
        f"(OOS = LAST {res['oos_days']} DAYS, STRICTLY CAUSAL)"
    )
    print("=" * 88)
    for sym, sdata in res["symbols"].items():
        print(
            f"\n[{sym}] Train: {sdata['train_range'][0]} .. {sdata['train_range'][1]} "
            f"({sdata['train_bars']:,} bars) | "
            f"OOS: {sdata['oos_range'][0]} .. {sdata['oos_range'][1]} ({sdata['oos_bars']:,} bars)"
        )
        print("\n  A1. Clean Pullback/Top-Touch Bounce by MA (OOS):")
        print(
            f"  {'MA':10s} {'H':>3s} | {'N':>5s} {'WR%':>7s} {'±CI':>5s} {'Ret':>7s} "
            f"{'MedMFE':>7s} {'MedMAE':>7s} {'MFE/MAE':>7s} | {'TP/SL%':>11s} {'SwEV':>7s}"
        )
        for ma in MA_NAMES:
            for H in TARGET_HORIZONS:
                m = sdata["ma_comparison_oos"][f"{ma}__{H}m"]
                print(
                    f"  {ma:10s} {H:2d}m | {m['n']:5d} {m['win_rate']*100:6.2f}% "
                    f"{m['ci95_half']*100:4.2f}% {m['mean_ret_bps']:+6.2f}b "
                    f"{m['median_mfe_bps']:6.2f}b {m['median_mae_bps']:6.2f}b "
                    f"{m['mfe_mae_ratio']:7.2f} | "
                    f"{m['tp_hit_rate']*100:4.1f}/{m['sl_hit_rate']*100:4.1f}% "
                    f"{m['swing_ev_bps']:+6.2f}b"
                )

        print("\n  A2. Chop-Filter Ablation on Core Anchor MAs (OOS):")
        print(
            f"  {'MA':10s} {'Regime':15s} {'H':>3s} | {'N':>5s} {'WR%':>7s} {'Ret':>7s} "
            f"{'MFE/MAE':>11s} {'TP/SL%':>11s} {'SwEV':>7s}"
        )
        for ma in ("5m_ema20", "5m_ema50", "15m_ema7", "15m_ema20"):
            for reg in ("chop_hugging", "shallow_mid", "clean_pullback", "deep_ribbon"):
                for H in TARGET_HORIZONS:
                    m = sdata["chop_ablation_oos"][f"{ma}__{reg}__{H}m"]
                    print(
                        f"  {ma:10s} {reg:15s} {H:2d}m | {m['n']:5d} {m['win_rate']*100:6.2f}% "
                        f"{m['mean_ret_bps']:+6.2f}b "
                        f"{m['median_mfe_bps']:5.1f}/{m['median_mae_bps']:4.1f} "
                        f"{m['tp_hit_rate']*100:4.1f}/{m['sl_hit_rate']*100:4.1f}% "
                        f"{m['swing_ev_bps']:+6.2f}b"
                    )

        print("\n  A3. MFE Peak Timing Profile (OOS, Clean Pullback):")
        for k, prof in sdata["mfe_profile_oos"].items():
            if prof.get("n", 0) == 0:
                continue
            print(
                f"  {k:16s} n={prof['n']:4d} | peak early/mid/late = "
                f"{prof['peak_early_frac']*100:4.1f}% / {prof['peak_mid_frac']*100:4.1f}% / "
                f"{prof['peak_late_frac']*100:4.1f}% (avg min {prof['mean_peak_min']})"
            )


def print_part_b(res: dict[str, Any]) -> None:
    print("\n" + "=" * 88)
    print("PART B: REAL POLYMARKET LIVE ORDERBOOK TAPE REPLAY (DEDUP 5 SQLITE FILES)")
    print("=" * 88)
    aud = res["audit"]
    print(
        f"Unique settled windows: {aud['total_unique_settled_windows']} | "
        f"Dedup 1s ticks: {aud['total_dedup_ticks']:,} | "
        f"Causal 1m bars: {aud['causal_1m_bars']}"
    )
    for b_key, bs in aud["buckets"].items():
        print(
            f"  {b_key:8s}: {bs['windows']:3d} wins, {bs['ticks']:6d} ticks, "
            f"med_gap={bs['median_gap_s']}s, depth={bs['depth_frac']*100:.1f}%, "
            f"fee={bs['fee_rates']}, up={bs['up_rate']*100:.1f}%, "
            f"span_utc={bs['span_utc'][0]}..{bs['span_utc'][1]} ({bs['hours']}h)"
        )

    cd = res["chop_diagnostic"]
    sk = cd["skipped_by_chop"]
    kp = cd["kept_after_chop"]
    print(
        f"\nChop Filter Diagnostic on v37 ({cd['v37_total_trades']} total trades): "
        f"Skipped={sk['trades']} (WR={sk['win_rate']*100:.1f}%, "
        f"PnL=${sk['pnl_usd']:+.2f}, Hold=${sk['hold_pnl_usd']:+.2f}) | "
        f"Kept={kp['trades']} (WR={kp['win_rate']*100:.1f}%, PnL=${kp['pnl_usd']:+.2f})"
    )

    print("\n  B1. Overall Head-to-Head Comparison (All 982 Settled Windows):")
    print(
        f"  {'Strategy':34s} | {'N':>4s} {'WR%':>6s} {'Early(WR)':>11s} | "
        f"{'PnL':>8s} {'HoldPnL':>8s} {'ROI%':>7s} | {'Stress':>8s}"
    )
    for s in res["strategies"]:
        o = s["overall"]
        early_s = (
            f"{o['early_exits']:3d}({o['early_exit_wr']*100:4.0f}%)"
            if o["early_exits"]
            else "  0(  - )"
        )
        print(
            f"  {s['name']:34s} | {o['trades']:4d} {o['win_rate']*100:5.1f}% {early_s:>11s} | "
            f"{o['pnl_usd']:+8.2f} {o['hold_pnl_usd']:+8.2f} {o['roi']*100:+6.2f}% | "
            f"{o['stress_pnl_usd']:+8.2f}"
        )

    print("\n  B2. Per-Bucket Breakdown (BTC/ETH x 5m/15m) for Key Strategies:")
    key_names = {
        "1a_v37_baseline_dyn",
        "2a_v37_chop_filter_dyn",
        "2b_v37_chop_filter_hold",
        "3b_ma_bounce_guarded_hold",
        "4b_ma_bounce_tp6c",
        "4j_ma_bounce_htf_anchor_hold",
        "5a_hybrid_v37chop_mabounce_tp6c",
        "5d_hybrid_horizon_adaptive",
    }
    for s in res["strategies"]:
        if s["name"] not in key_names:
            continue
        print(f"\n  [{s['name']}]")
        for b_key, b in s["by_bucket"].items():
            early_s = (
                f"{b['early_exits']:3d}({b['early_exit_wr']*100:4.0f}%)"
                if b["early_exits"]
                else "  0(  - )"
            )
            print(
                f"    {b_key:8s} ({b['windows']:3d}w) | N={b['trades']:3d} "
                f"WR={b['win_rate']*100:5.1f}% Early={early_s} | "
                f"PnL={b['pnl_usd']:+7.2f} Hold={b['hold_pnl_usd']:+7.2f} "
                f"ROI={b['roi']*100:+6.2f}% Stress={b['stress_pnl_usd']:+7.2f}"
            )

    print("\n  B3. Paired Hourly-Block Bootstrap (10,000 resamples, seed=20261205):")
    for b in res.get("bootstraps", []):
        print(
            f"    {b['candidate']} vs {b['baseline']} ({b['n_hour_blocks']}h blocks): "
            f"delta=${b['observed_delta_usd']:+.2f}, 95% CI=[${b['ci95_usd'][0]:+.2f}, "
            f"${b['ci95_usd'][1]:+.2f}], P(delta>0)={b['p_positive']*100:.1f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Strictly causal empirical research & replay for 5m/15m MA pullback/bounce, "
            "MA-hugging chop filter, and early swing take-profit."
        )
    )
    parser.add_argument(
        "--part",
        choices=("all", "a", "b"),
        default="all",
        help="Run Part A (parquet OOS), Part B (live Polymarket tape), or both.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing btc_1m.parquet, eth_1m.parquet, and live_series/.",
    )
    parser.add_argument(
        "--oos-days",
        type=int,
        default=60,
        help="Number of trailing days reserved strictly for Part A OOS evaluation.",
    )
    parser.add_argument(
        "--train-days",
        type=int,
        default=0,
        help="Training days prior to OOS (0 = all available pre-OOS history).",
    )
    parser.add_argument(
        "--live-dbs",
        type=Path,
        nargs="*",
        default=None,
        help="Explicit list of SQLite live_series DBs (default: all 5 snapshots).",
    )
    parser.add_argument(
        "--stake",
        type=float,
        default=10.0,
        help="Notional USDC stake per trade in Part B replay.",
    )
    parser.add_argument(
        "--stress-cents",
        type=float,
        default=1.0,
        help="Extra adverse slippage in cents per leg for stress test.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save structured JSON output.",
    )
    args = parser.parse_args()

    cfg = MAConfig()
    output: dict[str, Any] = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "config": asdict(cfg),
    }

    if args.part in ("all", "a"):
        part_a = run_part_a(
            data_dir=args.data_dir,
            oos_days=args.oos_days,
            train_days=args.train_days,
            cfg=cfg,
        )
        output["part_a"] = part_a
        print_part_a(part_a)

    if args.part in ("all", "b"):
        db_paths = (
            args.live_dbs
            if args.live_dbs
            else [args.data_dir / "live_series" / name for name in DEFAULT_LIVE_DBS]
        )
        part_b = run_part_b(
            db_paths=db_paths,
            cfg=cfg,
            stake=args.stake,
            stress_cents=args.stress_cents,
        )
        output["part_b"] = part_b
        print_part_b(part_b)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
