#!/usr/bin/env python3
"""Audit of BTC 1h Strategies & 15m+1h Portfolio Synergy on pg_snapshot_20261210_1330.

Replays the actual production state machines:
  - Btc1hHarMrStateMachine (har_mr_1h live config + uplift variants)
  - ApexAlphaStateMachine (apex_alpha 1h & 15m configs)
  - ConvexReversalStateMachine (CREV-1h underdog variants & CREV-15m)
  - PurePolyStateMachine (pure_poly 1h canary)
  - TwapEndgameStateMachine (twap_endgame 1h)

Evaluates at both theta=0.01 (actual 1h Polymarket fee) and theta=0.05 (conservative
stress test) across L500 / L1500 / L3000 latencies, Train (60%) vs OOS (40%), plus
chronological cash-locked shared-collateral 15m + 1h portfolio synergy analysis.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from poly_mm.apex_alpha import ApexAlphaParams, ApexAlphaStateMachine
from poly_mm.config import load_params
from poly_mm.convex_reversal import ConvexReversalParams, ConvexReversalStateMachine
from poly_mm.har_mr_1h import (
    Btc1hHarMrParams,
    Btc1hHarMrStateMachine,
    Closed1mBar,
    HarMr1hTracker,
)
from poly_mm.intel import MarketIntelSnapshot
from poly_mm.pricing import RollingSubsampledVolEstimator, SpotTwapTracker
from poly_mm.pure_mm import PurePolyParams, PurePolyStateMachine
from poly_mm.state_machine import (
    BookTop,
    CancelOrder,
    OrderIntent,
    PlaceMakerBid,
    PlaceTakerBuy,
)
from poly_mm.twap_endgame import TwapEndgameParams, TwapEndgameStateMachine

DATA_DIR = REPO_ROOT / "data" / "research" / "pg_snapshot_20261210_1330"
OFFICIAL_CSV = REPO_ROOT / "data" / "research" / "convex495_20261209" / "official.csv"
CONFIG_DIR = REPO_ROOT / "config" / "research"

NS_PER_MS = 1_000_000
NS_PER_SEC = 1_000_000_000
MS_PER_MIN = 60_000

GT_PRIORITY = {
    "official_csv": 0,
    "onchain_position_closed": 1,
    "onchain_instrument_close": 1,
    "terminal_clob": 2,
    "book_bid_override": 3,
    "twap_close": 4,
    "book_bid": 5,
    "book_mid": 6,
}


@dataclass
class SimTrade:
    strategy: str
    horizon: str
    interval_mins: int
    condition_id: str
    window_start_sec: int
    window_end_sec: int
    entry_ts_ms: int
    outcome: str
    liquidity: str
    sig_px: float
    limit_px: float
    fill_px: float
    shares: float
    fee: float
    cost: float
    payout: float
    pnl: float
    won: bool
    is_oos: bool
    utc_day: str
    hour_bucket: int


@dataclass
class ActiveMakerOrder:
    cid: str
    outcome: str
    price: float
    shares: float
    intent: OrderIntent
    submit_ms: int
    ready_ms: int
    accepted: bool = False
    cancel_at_ms: int | None = None
    cross_ticks: int = 0
    last_cross_ms: int = 0


@dataclass
class ReplayStats:
    attempts: int = 0
    fills: int = 0
    rejects: int = 0
    depth_rejects: int = 0
    maker_attempts: int = 0
    maker_fills: int = 0
    blocked_top: dict[str, int] = field(default_factory=dict)


def _fval(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _safe_sz(val: float) -> float:
    return float(val) if (math.isfinite(val) and val > 0.0) else 0.0


def build_ground_truth(
    tape: pd.DataFrame,
    wr: pd.DataFrame,
    off: pd.DataFrame,
) -> dict[tuple[str, int, str], tuple[str, str]]:
    """Build canonical ground truth using strict reliability priority + terminal CLOB check."""
    rows: list[dict[str, Any]] = []
    for r in off.itertuples(index=False):
        rows.append(
            {
                "symbol": "BTC",
                "interval_mins": int(r.interval_mins),
                "condition_id": str(r.condition_id),
                "winner": str(r.winner),
                "resolution_source": "official_csv",
            }
        )

    wr_valid = wr[wr["winner"].isin(["Up", "Down"])]
    for r in wr_valid.itertuples(index=False):
        rows.append(
            {
                "symbol": str(r.symbol),
                "interval_mins": int(r.interval_mins),
                "condition_id": str(r.condition_id),
                "winner": str(r.winner),
                "resolution_source": str(r.resolution_source),
            }
        )

    # Terminal CLOB consensus near expiry (>= duration - 120s) catches disputed twap_close
    btc_tape = tape[(tape["symbol"] == "BTC") & (tape["interval_mins"].isin([15, 60]))]
    for (sym, iv, cid), grp in btc_tape.groupby(["symbol", "interval_mins", "condition_id"], sort=False):
        dur = int(iv) * 60
        tail = grp[grp["t_rel"] >= dur - 120.0].sort_values("ts_ms")
        if tail.empty:
            continue
        last = tail.iloc[-1]
        ub, db = _fval(last["up_bid"]), _fval(last["dn_bid"])
        if ub is not None and db is not None:
            if ub >= 0.90 and db <= 0.10:
                rows.append(
                    {
                        "symbol": str(sym),
                        "interval_mins": int(iv),
                        "condition_id": str(cid),
                        "winner": "Up",
                        "resolution_source": "terminal_clob",
                    }
                )
            elif db >= 0.90 and ub <= 0.10:
                rows.append(
                    {
                        "symbol": str(sym),
                        "interval_mins": int(iv),
                        "condition_id": str(cid),
                        "winner": "Down",
                        "resolution_source": "terminal_clob",
                    }
                )

    combined = pd.DataFrame(rows)
    combined["prio"] = combined["resolution_source"].map(GT_PRIORITY).fillna(99).astype(int)

    gt: dict[tuple[str, int, str], tuple[str, str]] = {}
    for (sym, iv, cid), grp in combined.groupby(["symbol", "interval_mins", "condition_id"]):
        min_p = int(grp["prio"].min())
        top = grp[grp["prio"] == min_p]
        winner = str(top["winner"].mode().iloc[0])
        src = str(top["resolution_source"].iloc[0])
        gt[(str(sym), int(iv), str(cid))] = (winner, src)
    return gt


def build_spot_bars(ts_ms: np.ndarray, px: np.ndarray) -> list[Closed1mBar]:
    if len(ts_ms) == 0:
        return []
    df = pd.DataFrame({"ts_ms": ts_ms, "px": px})
    df["open_ms"] = (df["ts_ms"] // MS_PER_MIN) * MS_PER_MIN
    agg = df.groupby("open_ms", sort=True)["px"].agg(["first", "max", "min", "last"])
    bars: list[Closed1mBar] = []
    for open_ms, row in agg.iterrows():
        bars.append(
            Closed1mBar(
                open_ms=int(open_ms),
                open=float(row["first"]),
                high=float(row["max"]),
                low=float(row["min"]),
                close=float(row["last"]),
            )
        )
    return bars


def build_intel_snapshots(intel_df: pd.DataFrame) -> tuple[np.ndarray, list[MarketIntelSnapshot]]:
    df = intel_df[intel_df["symbol"] == "BTC"].sort_values("ts_ms").drop_duplicates("ts_ms").reset_index(drop=True)
    ts_arr = df["ts_ms"].to_numpy(dtype=np.int64)
    snaps: list[MarketIntelSnapshot] = []
    for row in df.itertuples(index=False):
        tns = int(row.ts_ms) * NS_PER_MS
        rv60 = _fval(getattr(row, "spot_rv_60m_bps", None))
        dvol1m = _fval(getattr(row, "dvol_1m_bps", None))
        cb_z = _fval(getattr(row, "cb_prem_z_4h", None))
        snaps.append(
            MarketIntelSnapshot(
                ts_ns=tns,
                symbol="BTC",
                binance_ts_ns=tns if rv60 is not None else 0,
                dvol_ts_ns=tns if dvol1m is not None else 0,
                coinbase_ts_ns=tns if cb_z is not None else 0,
                spot_close=_fval(getattr(row, "spot_close", None)),
                perp_close=_fval(getattr(row, "perp_close", None)),
                coinbase_close=_fval(getattr(row, "coinbase_close", None)),
                spot_rv_60m_bps=rv60,
                btc_ret_5m_bps=_fval(getattr(row, "btc_ret_5m_bps", None)),
                spot_ofi_5m=_fval(getattr(row, "spot_ofi_5m", None)),
                spot_ofi_15m=_fval(getattr(row, "spot_ofi_15m", None)),
                spot_ofi_1h=_fval(getattr(row, "spot_ofi_1h", None)),
                perp_ofi_5m=_fval(getattr(row, "perp_ofi_5m", None)),
                perp_ofi_15m=_fval(getattr(row, "perp_ofi_15m", None)),
                perp_spot_basis_bps=_fval(getattr(row, "perp_spot_basis_bps", None)),
                dbasis_5m_bps=_fval(getattr(row, "dbasis_5m_bps", None)),
                dvol_pct=_fval(getattr(row, "dvol_pct", None)),
                dvol_1m_bps=dvol1m,
                iv_rv60_ratio=_fval(getattr(row, "iv_rv60_ratio", None)),
                coinbase_prem_bps=_fval(getattr(row, "coinbase_prem_bps", None)),
                cb_prem_z_4h=cb_z,
                eff_vol_bps=_fval(getattr(row, "eff_vol_bps", None)),
                er_30m=_fval(getattr(row, "er_30m", None)),
            )
        )
    return ts_arr, snaps


def prepare_windows(
    tape: pd.DataFrame,
    gt: dict[tuple[str, int, str], tuple[str, str]],
    symbol: str,
    interval_mins: int,
    spot_ts: np.ndarray,
    spot_px: np.ndarray,
    *,
    exclude_frozen: bool = True,
) -> tuple[list[dict[str, Any]], int, int]:
    sub = tape[(tape["symbol"] == symbol) & (tape["interval_mins"] == interval_mins)].copy()
    raw_count = int(sub["condition_id"].nunique())
    if sub.empty:
        return [], 0, 0
    sub["has_depth"] = sub["up_ask_sz"].notna().astype(int) + sub["dn_ask_sz"].notna().astype(int)
    sub = sub.sort_values(["condition_id", "ts_ms", "has_depth"], ascending=[True, True, False])
    sub = sub.drop_duplicates(["condition_id", "ts_ms"], keep="first")

    windows: list[dict[str, Any]] = []
    frozen_excluded = 0
    for cid, grp in sub.groupby("condition_id", sort=False):
        key = (symbol, interval_mins, str(cid))
        if key not in gt:
            continue
        winner, gt_src = gt[key]
        g = grp.sort_values("ts_ms")
        ua = g["up_ask"].to_numpy(dtype=np.float64)
        da = g["dn_ask"].to_numpy(dtype=np.float64)
        valid_ua = ua[np.isfinite(ua) & (ua > 0.0) & (ua < 1.0)]
        valid_da = da[np.isfinite(da) & (da > 0.0) & (da < 1.0)]
        if len(valid_ua) < 2 or len(valid_da) < 2:
            continue
        is_frozen = (
            len(np.unique(np.round(valid_ua, 4))) < 3
            or (
                float(np.max(valid_ua) - np.min(valid_ua)) < 0.04
                and float(np.max(valid_da) - np.min(valid_da)) < 0.04
            )
        )
        if exclude_frozen and is_frozen:
            frozen_excluded += 1
            continue

        ws_sec = int(g["window_start_sec"].iloc[0])
        we_sec = ws_sec + interval_mins * 60
        ts_arr = g["ts_ms"].to_numpy(dtype=np.int64)

        idx = np.searchsorted(spot_ts, ts_arr, side="right") - 1
        safe_idx = np.maximum(idx, 0)
        s_px = np.where((idx >= 0) & ((ts_arr - spot_ts[safe_idx]) <= 10_000), spot_px[safe_idx], np.nan)
        s_ts = np.where((idx >= 0) & ((ts_arr - spot_ts[safe_idx]) <= 10_000), spot_ts[safe_idx], 0)

        # Spot open at window start (causal backward lookup within 120s)
        idx0 = int(np.searchsorted(spot_ts, ws_sec * 1000, side="right") - 1)
        spot_open: float | None = None
        if idx0 >= 0 and (ws_sec * 1000 - int(spot_ts[idx0])) <= 120_000:
            spot_open = float(spot_px[idx0])
        elif len(s_px) > 0 and np.isfinite(s_px[0]) and abs(int(ts_arr[0]) - ws_sec * 1000) <= 30_000:
            spot_open = float(s_px[0])

        windows.append(
            {
                "symbol": symbol,
                "interval_mins": interval_mins,
                "condition_id": str(cid),
                "window_start_sec": ws_sec,
                "window_end_sec": we_sec,
                "winner": winner,
                "gt_src": gt_src,
                "spot_open": spot_open,
                "ts_ms": ts_arr,
                "up_bid": g["up_bid"].to_numpy(dtype=np.float64),
                "up_ask": ua,
                "dn_bid": g["dn_bid"].to_numpy(dtype=np.float64),
                "dn_ask": da,
                "up_bid_sz": g["up_bid_sz"].to_numpy(dtype=np.float64),
                "up_ask_sz": g["up_ask_sz"].to_numpy(dtype=np.float64),
                "dn_bid_sz": g["dn_bid_sz"].to_numpy(dtype=np.float64),
                "dn_ask_sz": g["dn_ask_sz"].to_numpy(dtype=np.float64),
                "spot_px": s_px,
                "spot_ts_ms": s_ts,
            }
        )

    windows.sort(key=lambda w: w["window_start_sec"])
    n_train = int(len(windows) * 0.60)
    for i, w in enumerate(windows):
        w["is_oos"] = i >= n_train
    return windows, raw_count, frozen_excluded


def summarize_trades(trades: list[SimTrade], total_windows: int, span_days_override: float | None = None) -> dict[str, Any]:
    if not trades:
        return {
            "n_trades": 0,
            "n_windows_traded": 0,
            "trade_rate_pct": 0.0,
            "wins": 0,
            "losses": 0,
            "wr": 0.0,
            "cost": 0.0,
            "fees": 0.0,
            "pnl": 0.0,
            "roi": 0.0,
            "avg_px": 0.0,
            "usd_day": 0.0,
            "max_dd": 0.0,
            "pf": 0.0,
        }
    n = len(trades)
    wins = sum(1 for t in trades if t.won)
    losses = n - wins
    wr = wins / n * 100.0
    cost = sum(t.cost for t in trades)
    fees = sum(t.fee for t in trades)
    pnl = sum(t.pnl for t in trades)
    roi = pnl / cost * 100.0 if cost > 0 else 0.0
    avg_px = sum(t.fill_px for t in trades) / n
    cids = len({t.condition_id for t in trades})
    trade_rate = (cids / total_windows * 100.0) if total_windows > 0 else 0.0

    # Max DD & Profit Factor chronologically
    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    gross_win = 0.0
    gross_loss = 0.0
    for t in sorted(trades, key=lambda x: x.window_end_sec):
        cum += t.pnl
        if cum > peak:
            peak = cum
        dd = peak - cum
        if dd > max_dd:
            max_dd = dd
        if t.pnl > 0:
            gross_win += t.pnl
        elif t.pnl < 0:
            gross_loss += abs(t.pnl)
    pf = (gross_win / gross_loss) if gross_loss > 1e-9 else (float("inf") if gross_win > 0 else 0.0)

    if span_days_override is not None and span_days_override > 0:
        span_d = span_days_override
    else:
        t_min = min(t.window_start_sec for t in trades)
        t_max = max(t.window_end_sec for t in trades)
        span_d = max(0.25, (t_max - t_min) / 86400.0)

    return {
        "n_trades": n,
        "n_windows_traded": cids,
        "trade_rate_pct": trade_rate,
        "wins": wins,
        "losses": losses,
        "wr": wr,
        "cost": cost,
        "fees": fees,
        "pnl": pnl,
        "roi": roi,
        "avg_px": avg_px,
        "usd_day": pnl / span_d,
        "max_dd": max_dd,
        "pf": pf,
    }


def replay_strategy(
    name: str,
    sm_builder: Any,
    windows: list[dict[str, Any]],
    spot_bars: list[Closed1mBar],
    spot_ts: np.ndarray,
    spot_px: np.ndarray,
    intel_ts: np.ndarray,
    intel_snaps: list[MarketIntelSnapshot],
    *,
    theta: float,
    latency_ms: int,
    equity_usdc: float = 100.0,
    min_order_shares: float = 5.0,
    require_preopen_spot: bool = False,
) -> tuple[list[SimTrade], ReplayStats]:
    """Generic realistic replay for any production state machine at given theta and latency."""
    tracker = HarMr1hTracker()
    vol_est = RollingSubsampledVolEstimator(
        default_sigma_1m_bps=12.0, lookback_sec=900.0, sample_sec=15.0,
        iv_scale=1.0, min_sigma_1m_bps=10.0, max_sigma_1m_bps=80.0,
    )
    twap_trk = SpotTwapTracker(window_sec=60.0, bucket_ms=200)

    bar_idx = 0
    spot_ptr = 0
    trades: list[SimTrade] = []
    stats = ReplayStats()
    order_seq = 0

    for w in windows:
        ws_ns = w["window_start_sec"] * NS_PER_SEC
        we_ns = w["window_end_sec"] * NS_PER_SEC

        # Advance bars and global spot up to window_start
        while bar_idx < len(spot_bars) and (spot_bars[bar_idx].open_ms + MS_PER_MIN) * NS_PER_MS <= ws_ns:
            tracker.seed_closed_1m_bars(
                [spot_bars[bar_idx]],
                now_ns=(spot_bars[bar_idx].open_ms + MS_PER_MIN) * NS_PER_MS,
            )
            bar_idx += 1

        # Seed TWAP & vol estimator with pre-window spot ticks (strictly causal)
        target_ms = w["window_start_sec"] * 1000
        pre_lo = int(np.searchsorted(spot_ts, target_ms - 900_000, side="left"))
        pre_hi = int(np.searchsorted(spot_ts, target_ms, side="right"))
        if pre_lo > spot_ptr:
            spot_ptr = pre_lo
        for k in range(spot_ptr, pre_hi):
            t_k = int(spot_ts[k])
            p_k = float(spot_px[k])
            vol_est.update(p_k, t_k)
            twap_trk.update(p_k, t_k)
        spot_ptr = max(spot_ptr, pre_hi)

        sm = sm_builder(w["condition_id"], ws_ns, we_ns, tracker, vol_est, twap_trk, theta)
        if hasattr(sm, "set_bankroll_context"):
            sm.set_bankroll_context(equity_usdc, equity_usdc, equity_usdc)
        if w["spot_open"] is not None and not require_preopen_spot:
            if hasattr(sm, "set_spot_open"):
                try:
                    sm.set_spot_open(w["spot_open"], clean=True)
                except TypeError:
                    sm.set_spot_open(w["spot_open"])

        # Seed last 20s of pre-open ticks into sm.on_spot_tick for impulse buffer
        imp_lo = int(np.searchsorted(spot_ts, target_ms - 20_000, side="left"))
        for k in range(imp_lo, pre_hi):
            sm.on_spot_tick(float(spot_px[k]), int(spot_ts[k]) * NS_PER_MS)

        ts_arr = w["ts_ms"]
        n_ticks = len(ts_arr)
        active_maker: ActiveMakerOrder | None = None
        window_filled_shares = 0.0
        window_cost = 0.0
        window_fees = 0.0
        window_fills: list[tuple[str, str, float, float, float, float, float, int]] = []

        for i in range(n_ticks):
            t_ms = int(ts_arr[i])
            t_ns = t_ms * NS_PER_MS

            while bar_idx < len(spot_bars) and (spot_bars[bar_idx].open_ms + MS_PER_MIN) <= t_ms:
                tracker.seed_closed_1m_bars(
                    [spot_bars[bar_idx]],
                    now_ns=(spot_bars[bar_idx].open_ms + MS_PER_MIN) * NS_PER_MS,
                )
                bar_idx += 1

            # Update shared vol & twap with causal spot up to t_ms
            while spot_ptr < len(spot_ts) and int(spot_ts[spot_ptr]) <= t_ms:
                t_k = int(spot_ts[spot_ptr])
                p_k = float(spot_px[spot_ptr])
                vol_est.update(p_k, t_k)
                twap_trk.update(p_k, t_k)
                spot_ptr += 1

            spx = float(w["spot_px"][i])
            sts_ms = int(w["spot_ts_ms"][i])
            if math.isfinite(spx) and spx > 0.0 and sts_ms > 0:
                sm.on_spot_tick(spx, sts_ms * NS_PER_MS)

            if hasattr(sm, "set_intel_snapshot"):
                i_idx = int(np.searchsorted(intel_ts, t_ms, side="right") - 1)
                if i_idx >= 0 and (t_ms - int(intel_ts[i_idx])) <= 180_000:
                    sm.set_intel_snapshot(intel_snaps[i_idx])
                else:
                    sm.set_intel_snapshot(None)

            if hasattr(sm, "set_bankroll_context"):
                sm.set_bankroll_context(equity_usdc, max(0.0, equity_usdc - window_cost), equity_usdc)

            ub, ua = float(w["up_bid"][i]), float(w["up_ask"][i])
            db, da = float(w["dn_bid"][i]), float(w["dn_ask"][i])
            if not (math.isfinite(ub) and math.isfinite(ua) and math.isfinite(db) and math.isfinite(da)):
                continue
            b_up = BookTop(bid=ub, ask=ua, bid_size=_safe_sz(w["up_ask_sz"][i]), ask_size=_safe_sz(w["up_ask_sz"][i]))
            b_dn = BookTop(bid=db, ask=da, bid_size=_safe_sz(w["dn_ask_sz"][i]), ask_size=_safe_sz(w["dn_ask_sz"][i]))

            # Step active resting maker order if any
            if active_maker is not None:
                sb = b_up if active_maker.outcome == "Up" else b_dn
                if not active_maker.accepted and t_ms >= active_maker.ready_ms:
                    if sb.ask <= active_maker.price + 1e-9:
                        # Post-only crossed on arrival
                        if hasattr(sm, "on_order_rejected"):
                            sm.on_order_rejected(active_maker.cid, reason="post_only_crossed", ts_ns=t_ns, intent=active_maker.intent)
                        else:
                            sm.on_order_canceled(active_maker.cid)
                        active_maker = None
                    else:
                        active_maker.accepted = True
                        sm.on_order_venue_accepted(active_maker.cid, t_ns)
                if active_maker is not None and active_maker.accepted:
                    in_cancel = active_maker.cancel_at_ms is not None
                    thr = active_maker.price + 1e-9 if in_cancel else active_maker.price - 0.01 + 1e-9
                    depth_ok = sb.ask_size <= 0.0 or sb.ask_size >= min_order_shares - 1e-9
                    if 0.0 < sb.ask <= thr and depth_ok:
                        fill_sh = active_maker.shares
                        if sb.ask_size > 0.0:
                            fill_sh = min(fill_sh, float(math.floor(sb.ask_size + 1e-9)))
                        if fill_sh >= min_order_shares - 1e-9:
                            stats.maker_fills += 1
                            stats.fills += 1
                            cost_m = fill_sh * active_maker.price
                            window_cost += cost_m
                            window_filled_shares += fill_sh
                            sm.on_fill(
                                active_maker.outcome, fill_sh, active_maker.price, False,
                                t_ns, fee=0.0, client_order_id=active_maker.cid,
                                intent=active_maker.intent, order_closed=True,
                            )
                            window_fills.append(
                                (active_maker.outcome, "MAKER", active_maker.price, active_maker.price, active_maker.price, fill_sh, 0.0, t_ms)
                            )
                            active_maker = None
                    elif in_cancel and t_ms >= active_maker.cancel_at_ms:
                        sm.on_order_canceled(active_maker.cid)
                        active_maker = None

            actions = sm.on_book_update(t_ns, b_up, b_dn)
            if not actions:
                continue

            for act in actions:
                if isinstance(act, CancelOrder):
                    if active_maker is not None and active_maker.cid == act.client_order_id and active_maker.cancel_at_ms is None:
                        active_maker.cancel_at_ms = t_ms + max(latency_ms, 500)
                elif isinstance(act, PlaceMakerBid):
                    if active_maker is None:
                        stats.maker_attempts += 1
                        order_seq += 1
                        cid_ord = f"MK-{order_seq}"
                        sm.on_order_acked(cid_ord, act.outcome, act.price, act.size, act.intent, t_ns)
                        active_maker = ActiveMakerOrder(
                            cid=cid_ord, outcome=act.outcome, price=act.price, shares=act.size,
                            intent=act.intent, submit_ms=t_ms, ready_ms=t_ms + latency_ms,
                        )
                elif isinstance(act, PlaceTakerBuy):
                    stats.attempts += 1
                    order_seq += 1
                    cid_ord = f"TK-{order_seq}"
                    sm.on_taker_submitted(cid_ord, t_ns, shares=act.shares, intent=act.intent)

                    j = int(np.searchsorted(ts_arr, t_ms + latency_ms, side="left"))
                    if j >= n_ticks:
                        stats.rejects += 1
                        if hasattr(sm, "on_order_rejected"):
                            sm.on_order_rejected(cid_ord, reason="no_match_eof", ts_ns=t_ns + latency_ms * NS_PER_MS, intent=act.intent)
                        else:
                            sm.on_order_canceled(cid_ord)
                        continue

                    exec_ts_ms = int(ts_arr[j])
                    exec_ts_ns = exec_ts_ms * NS_PER_MS
                    sig_ask = ua if act.outcome == "Up" else da
                    exec_ask = float(w["up_ask"][j] if act.outcome == "Up" else w["dn_ask"][j])
                    exec_sz = _safe_sz(w["up_ask_sz"][j] if act.outcome == "Up" else w["dn_ask_sz"][j])

                    if (
                        not math.isfinite(exec_ask)
                        or exec_ask < 0.14
                        or exec_ask >= 0.99
                        or exec_ask > act.max_price + 1e-9
                    ):
                        stats.rejects += 1
                        if hasattr(sm, "on_order_rejected"):
                            sm.on_order_rejected(cid_ord, reason="fak_no_match", ts_ns=exec_ts_ns, intent=act.intent)
                        else:
                            sm.on_order_canceled(cid_ord)
                        continue

                    fill_shares = act.shares
                    if exec_sz > 0.0:
                        fill_shares = min(fill_shares, float(math.floor(exec_sz + 1e-9)))
                        if fill_shares < min_order_shares - 1e-9:
                            stats.rejects += 1
                            stats.depth_rejects += 1
                            if hasattr(sm, "on_order_rejected"):
                                sm.on_order_rejected(cid_ord, reason="insufficient_liquidity", ts_ns=exec_ts_ns, intent=act.intent)
                            else:
                                sm.on_order_canceled(cid_ord)
                            continue

                    fee = fill_shares * theta * exec_ask * (1.0 - exec_ask)
                    cost_t = fill_shares * exec_ask + fee
                    window_cost += cost_t
                    window_fees += fee
                    window_filled_shares += fill_shares
                    stats.fills += 1
                    sm.on_fill(
                        act.outcome, fill_shares, exec_ask, True, exec_ts_ns,
                        fee=fee, client_order_id=cid_ord, intent=act.intent, order_closed=True,
                    )
                    window_fills.append(
                        (act.outcome, "TAKER", sig_ask, act.max_price, exec_ask, fill_shares, fee, exec_ts_ms)
                    )

        # Accumulate blocked reasons
        for r, c in getattr(sm, "blocked_by_reason", {}).items():
            stats.blocked_top[r] = stats.blocked_top.get(r, 0) + int(c)

        # Settle window fills (aggregate per window / per entry)
        for outc, liq, sig_p, lim_p, fill_p, sh, fee_v, entry_ms in window_fills:
            cost_f = sh * fill_p + fee_v
            won = outc == w["winner"]
            payout = sh if won else 0.0
            pnl = payout - cost_f
            utc_day = datetime.fromtimestamp(w["window_start_sec"], tz=UTC).strftime("%Y-%m-%d")
            hb = (w["window_start_sec"] // 3600) * 3600
            trades.append(
                SimTrade(
                    strategy=name,
                    horizon=f"{w['interval_mins']}m",
                    interval_mins=w["interval_mins"],
                    condition_id=w["condition_id"],
                    window_start_sec=w["window_start_sec"],
                    window_end_sec=w["window_end_sec"],
                    entry_ts_ms=entry_ms,
                    outcome=outc,
                    liquidity=liq,
                    sig_px=sig_p,
                    limit_px=lim_p,
                    fill_px=fill_p,
                    shares=sh,
                    fee=fee_v,
                    cost=cost_f,
                    payout=payout,
                    pnl=pnl,
                    won=won,
                    is_oos=bool(w["is_oos"]),
                    utc_day=utc_day,
                    hour_bucket=hb,
                )
            )

    return trades, stats


def replay_cash_locked_portfolio(
    sleeves: list[tuple[str, Any, list[dict[str, Any]], float]],
    spot_bars: list[Closed1mBar],
    spot_ts: np.ndarray,
    spot_px: np.ndarray,
    intel_ts: np.ndarray,
    intel_snaps: list[MarketIntelSnapshot],
    *,
    initial_bankroll: float,
    latency_ms: int = 1500,
    min_order_shares: float = 5.0,
) -> dict[str, Any]:
    """Chronological cash-locked shared-collateral replay across 15m + 1h sleeves."""
    tracker = HarMr1hTracker()
    vol_est = RollingSubsampledVolEstimator(
        default_sigma_1m_bps=12.0, lookback_sec=900.0, sample_sec=15.0,
        iv_scale=1.0, min_sigma_1m_bps=10.0, max_sigma_1m_bps=80.0,
    )
    twap_trk = SpotTwapTracker(window_sec=60.0, bucket_ms=200)

    all_wins: list[tuple[str, Any, dict[str, Any], float]] = []
    for s_name, builder, wins, theta in sleeves:
        for w in wins:
            all_wins.append((s_name, builder, w, theta))

    tick_tuples: list[tuple[int, int, int]] = []
    for w_idx, (_, _, w, _) in enumerate(all_wins):
        ts_arr = w["ts_ms"]
        for i in range(len(ts_arr)):
            tick_tuples.append((int(ts_arr[i]), w_idx, i))
    tick_tuples.sort(key=lambda x: x[0])

    free_cash = float(initial_bankroll)
    locked_cost = 0.0
    peak_equity = float(initial_bankroll)
    max_dd_pct = 0.0
    max_dd_usdc = 0.0
    open_positions: list[tuple[int, str, float, float]] = []
    created_sms: dict[int, Any] = {}
    trades: list[SimTrade] = []
    cash_skips = 0
    locked_samples: list[float] = []
    peak_locked_pct = 0.0

    bar_ptr = 0
    spot_ptr = 0
    order_seq = 0

    def _settle_up_to(cur_ms: int) -> None:
        nonlocal free_cash, locked_cost, peak_equity, max_dd_pct, max_dd_usdc
        still: list[tuple[int, str, float, float]] = []
        changed = False
        for settle_ms, wkey, cost, payout in open_positions:
            if settle_ms <= cur_ms:
                locked_cost = max(0.0, locked_cost - cost)
                free_cash += payout
                changed = True
            else:
                still.append((settle_ms, wkey, cost, payout))
        if changed:
            open_positions[:] = still
            eq = free_cash + locked_cost
            if eq > peak_equity:
                peak_equity = eq
            dd_u = peak_equity - eq
            dd_p = dd_u / max(peak_equity, 1e-9)
            if dd_u > max_dd_usdc:
                max_dd_usdc = dd_u
            if dd_p > max_dd_pct:
                max_dd_pct = dd_p

    for t_ms, w_idx, i in tick_tuples:
        s_name, builder, w, theta = all_wins[w_idx]
        sm = created_sms.get(w_idx)
        max_ent = getattr(getattr(sm, "params", None), "max_entries_per_window", 1) if sm is not None else 99
        if sm is not None and getattr(sm, "entries_count", 0) >= max_ent:
            continue

        _settle_up_to(t_ms)
        while bar_ptr < len(spot_bars) and (spot_bars[bar_ptr].open_ms + MS_PER_MIN) <= t_ms:
            tracker.seed_closed_1m_bars(
                [spot_bars[bar_ptr]],
                now_ns=(spot_bars[bar_ptr].open_ms + MS_PER_MIN) * NS_PER_MS,
            )
            bar_ptr += 1

        while spot_ptr < len(spot_ts) and int(spot_ts[spot_ptr]) <= t_ms:
            t_k = int(spot_ts[spot_ptr])
            p_k = float(spot_px[spot_ptr])
            vol_est.update(p_k, t_k)
            twap_trk.update(p_k, t_k)
            spot_ptr += 1

        if sm is None:
            ws_ns = w["window_start_sec"] * NS_PER_SEC
            we_ns = w["window_end_sec"] * NS_PER_SEC
            sm = builder(w["condition_id"], ws_ns, we_ns, tracker, vol_est, twap_trk, theta)
            if w["spot_open"] is not None and hasattr(sm, "set_spot_open"):
                try:
                    sm.set_spot_open(w["spot_open"], clean=True)
                except TypeError:
                    sm.set_spot_open(w["spot_open"])
            imp_lo = int(np.searchsorted(spot_ts, w["window_start_sec"] * 1000 - 20_000, side="left"))
            imp_hi = int(np.searchsorted(spot_ts, w["window_start_sec"] * 1000, side="right"))
            for k in range(imp_lo, imp_hi):
                sm.on_spot_tick(float(spot_px[k]), int(spot_ts[k]) * NS_PER_MS)
            created_sms[w_idx] = sm

        t_ns = t_ms * NS_PER_MS
        spx = float(w["spot_px"][i])
        sts_ms = int(w["spot_ts_ms"][i])
        if math.isfinite(spx) and spx > 0.0 and sts_ms > 0:
            sm.on_spot_tick(spx, sts_ms * NS_PER_MS)

        if hasattr(sm, "set_intel_snapshot"):
            i_idx = int(np.searchsorted(intel_ts, t_ms, side="right") - 1)
            if i_idx >= 0 and (t_ms - int(intel_ts[i_idx])) <= 180_000:
                sm.set_intel_snapshot(intel_snaps[i_idx])
            else:
                sm.set_intel_snapshot(None)

        eq_now = free_cash + locked_cost
        if eq_now > peak_equity:
            peak_equity = eq_now
        if eq_now > 0:
            l_pct = locked_cost / eq_now
            if i % 30 == 0:
                locked_samples.append(l_pct)
            if l_pct > peak_locked_pct:
                peak_locked_pct = l_pct

        if hasattr(sm, "set_bankroll_context"):
            sm.set_bankroll_context(eq_now, free_cash, peak_equity)

        ub, ua = float(w["up_bid"][i]), float(w["up_ask"][i])
        db, da = float(w["dn_bid"][i]), float(w["dn_ask"][i])
        if not (math.isfinite(ub) and math.isfinite(ua) and math.isfinite(db) and math.isfinite(da)):
            continue
        b_up = BookTop(bid=ub, ask=ua, bid_size=_safe_sz(w["up_ask_sz"][i]), ask_size=_safe_sz(w["up_ask_sz"][i]))
        b_dn = BookTop(bid=db, ask=da, bid_size=_safe_sz(w["dn_ask_sz"][i]), ask_size=_safe_sz(w["dn_ask_sz"][i]))

        actions = sm.on_book_update(t_ns, b_up, b_dn)
        if not actions:
            continue

        ts_arr = w["ts_ms"]
        n_ticks = len(ts_arr)
        for act in actions:
            if not isinstance(act, PlaceTakerBuy):
                continue
            order_seq += 1
            cid_ord = f"PORT-{order_seq}"
            sm.on_taker_submitted(cid_ord, t_ns, shares=act.shares, intent=act.intent)

            j = int(np.searchsorted(ts_arr, t_ms + latency_ms, side="left"))
            if j >= n_ticks:
                if hasattr(sm, "on_order_rejected"):
                    sm.on_order_rejected(cid_ord, reason="no_match_eof", ts_ns=t_ns + latency_ms * NS_PER_MS, intent=act.intent)
                else:
                    sm.on_order_canceled(cid_ord)
                continue

            exec_ts_ms = int(ts_arr[j])
            exec_ts_ns = exec_ts_ms * NS_PER_MS
            sig_ask = ua if act.outcome == "Up" else da
            exec_ask = float(w["up_ask"][j] if act.outcome == "Up" else w["dn_ask"][j])
            exec_sz = _safe_sz(w["up_ask_sz"][j] if act.outcome == "Up" else w["dn_ask_sz"][j])
            if not math.isfinite(exec_ask) or exec_ask < 0.14 or exec_ask >= 0.99 or exec_ask > act.max_price + 1e-9:
                if hasattr(sm, "on_order_rejected"):
                    sm.on_order_rejected(cid_ord, reason="fak_no_match", ts_ns=exec_ts_ns, intent=act.intent)
                else:
                    sm.on_order_canceled(cid_ord)
                continue

            fill_shares = act.shares
            if exec_sz > 0.0:
                fill_shares = min(fill_shares, float(math.floor(exec_sz + 1e-9)))
            c_eff_exec = exec_ask + theta * exec_ask * (1.0 - exec_ask)
            max_cash_sh = float(math.floor(free_cash / max(c_eff_exec, 1e-9) + 1e-9))
            if max_cash_sh < min_order_shares - 1e-9:
                cash_skips += 1
            fill_shares = min(fill_shares, max_cash_sh)
            if fill_shares < min_order_shares - 1e-9:
                if hasattr(sm, "on_order_rejected"):
                    sm.on_order_rejected(cid_ord, reason="insufficient_cash_or_liq", ts_ns=exec_ts_ns, intent=act.intent)
                else:
                    sm.on_order_canceled(cid_ord)
                continue

            fee = fill_shares * theta * exec_ask * (1.0 - exec_ask)
            cost = fill_shares * exec_ask + fee
            won = act.outcome == w["winner"]
            payout = fill_shares if won else 0.0
            pnl = payout - cost

            free_cash -= cost
            locked_cost += cost
            open_positions.append((w["window_end_sec"] * 1000, f"{s_name}:{w['condition_id']}", cost, payout))

            sm.on_fill(
                act.outcome, fill_shares, exec_ask, True, exec_ts_ns,
                fee=fee, client_order_id=cid_ord, intent=act.intent, order_closed=True,
            )
            utc_day = datetime.fromtimestamp(w["window_start_sec"], tz=UTC).strftime("%Y-%m-%d")
            hb = (w["window_start_sec"] // 3600) * 3600
            trades.append(
                SimTrade(
                    strategy=s_name,
                    horizon=f"{w['interval_mins']}m",
                    interval_mins=w["interval_mins"],
                    condition_id=w["condition_id"],
                    window_start_sec=w["window_start_sec"],
                    window_end_sec=w["window_end_sec"],
                    entry_ts_ms=exec_ts_ms,
                    outcome=act.outcome,
                    liquidity="TAKER",
                    sig_px=sig_ask,
                    limit_px=act.max_price,
                    fill_px=exec_ask,
                    shares=fill_shares,
                    fee=fee,
                    cost=cost,
                    payout=payout,
                    pnl=pnl,
                    won=won,
                    is_oos=bool(w["is_oos"]),
                    utc_day=utc_day,
                    hour_bucket=hb,
                )
            )

    _settle_up_to(10**18)
    end_eq = free_cash + locked_cost
    total_cost = sum(t.cost for t in trades)
    net_pnl = end_eq - initial_bankroll
    wins = sum(1 for t in trades if t.won)
    t_min = min((t.window_start_sec for t in trades), default=0)
    t_max = max((t.window_end_sec for t in trades), default=0)
    span_d = max(0.25, (t_max - t_min) / 86400.0) if t_max > t_min else 1.0

    return {
        "initial": initial_bankroll,
        "end_equity": end_eq,
        "net_pnl": net_pnl,
        "ret_pct": net_pnl / initial_bankroll * 100.0,
        "roi_pct": (net_pnl / total_cost * 100.0) if total_cost > 0 else 0.0,
        "total_cost": total_cost,
        "n_trades": len(trades),
        "wr_pct": (wins / len(trades) * 100.0) if trades else 0.0,
        "usd_day": net_pnl / span_d,
        "span_days": span_d,
        "max_dd_pct": max_dd_pct * 100.0,
        "max_dd_usdc": max_dd_usdc,
        "avg_locked_pct": (float(np.mean(locked_samples)) * 100.0) if locked_samples else 0.0,
        "peak_locked_pct": peak_locked_pct * 100.0,
        "cash_skips": cash_skips,
        "trades": trades,
    }


def main() -> None:
    print("Loading pg_snapshot_20261210_1330...")
    tape = pd.read_csv(DATA_DIR / "market_tape.csv.gz")
    wr = pd.read_csv(DATA_DIR / "window_results.csv.gz")
    intel = pd.read_csv(DATA_DIR / "intel_snapshots.csv.gz")
    off = pd.read_csv(OFFICIAL_CSV)

    gt = build_ground_truth(tape, wr, off)
    intel_ts, intel_snaps = build_intel_snapshots(intel)

    btc_raw = tape[(tape["symbol"] == "BTC") & (tape["btc_mid"] > 10_000)][["ts_ms", "btc_mid"]]
    btc_s = btc_raw.sort_values("ts_ms").drop_duplicates("ts_ms")
    btc_ts = btc_s["ts_ms"].to_numpy(dtype=np.int64)
    btc_px = btc_s["btc_mid"].to_numpy(dtype=np.float64)
    btc_bars = build_spot_bars(btc_ts, btc_px)

    span_days_total = (int(btc_ts[-1]) - int(btc_ts[0])) / 86_400_000.0

    w1h, raw_1h, frz_1h = prepare_windows(tape, gt, "BTC", 60, btc_ts, btc_px, exclude_frozen=True)
    w15m, raw_15m, frz_15m = prepare_windows(tape, gt, "BTC", 15, btc_ts, btc_px, exclude_frozen=True)
    n1h_tr = sum(1 for w in w1h if not w["is_oos"])
    n1h_oos = sum(1 for w in w1h if w["is_oos"])
    n15_tr = sum(1 for w in w15m if not w["is_oos"])
    n15_oos = sum(1 for w in w15m if w["is_oos"])

    span_1h_all = (w1h[-1]["window_end_sec"] - w1h[0]["window_start_sec"]) / 86400.0
    span_1h_tr = (w1h[n1h_tr - 1]["window_end_sec"] - w1h[0]["window_start_sec"]) / 86400.0
    span_1h_oos = (w1h[-1]["window_end_sec"] - w1h[n1h_tr]["window_start_sec"]) / 86400.0

    print(
        f"BTC 1h: raw={raw_1h}, live+gt={len(w1h)}, frozen_excl={frz_1h}, "
        f"train={n1h_tr} ({span_1h_tr:.2f}d), oos={n1h_oos} ({span_1h_oos:.2f}d), full_span={span_1h_all:.2f}d"
    )
    print(
        f"BTC 15m: raw={raw_15m}, live+gt={len(w15m)}, frozen_excl={frz_15m}, "
        f"train={n15_tr}, oos={n15_oos}"
    )

    # ---- Strategy Builders ----
    sp_har_live = load_params(CONFIG_DIR / "btc_1h_har_mr_taker.json")
    sp_apex_1h = load_params(CONFIG_DIR / "btc_1h_apex_alpha_paper.json")
    sp_pure_1h = load_params(CONFIG_DIR / "btc_1h_pure_poly_canary.json")
    sp_apex_15m = load_params(CONFIG_DIR / "btc_15m_apex_alpha_paper.json")
    sp_crev_15m = load_params(CONFIG_DIR / "btc_15m_convex_rev_live.json")
    sp_crev_15m_495 = load_params(CONFIG_DIR / "btc_15m_convex_ask495_paper.json")

    def build_har_live(cid: str, ws: int, we: int, trk: HarMr1hTracker, _v: Any, _tw: Any, theta: float) -> Btc1hHarMrStateMachine:
        hp = Btc1hHarMrParams(**{**(sp_har_live.har_mr_1h or {}), "taker_fee_theta": theta})
        return Btc1hHarMrStateMachine(cid, ws, we, hp, tracker=trk)

    def build_har_no_settle_skip(cid: str, ws: int, we: int, trk: HarMr1hTracker, _v: Any, _tw: Any, theta: float) -> Btc1hHarMrStateMachine:
        hp = Btc1hHarMrParams(**{
            **(sp_har_live.har_mr_1h or {}),
            "taker_fee_theta": theta,
            "skip_settlement_utc_hours": (),
        })
        return Btc1hHarMrStateMachine(cid, ws, we, hp, tracker=trk)

    def build_har_uplift(cid: str, ws: int, we: int, trk: HarMr1hTracker, _v: Any, _tw: Any, theta: float) -> Btc1hHarMrStateMachine:
        hp = Btc1hHarMrParams(**{
            **(sp_har_live.har_mr_1h or {}),
            "taker_fee_theta": theta,
            "skip_settlement_utc_hours": (),
            "entry_start_sec": 1440.0,
            "use_rv60_vol_floor": False,
            "dvol_vol_weight": 0.0,
        })
        return Btc1hHarMrStateMachine(cid, ws, we, hp, tracker=trk)

    def build_apex_1h(cid: str, ws: int, we: int, trk: HarMr1hTracker, _v: Any, _tw: Any, theta: float) -> ApexAlphaStateMachine:
        ap = ApexAlphaParams(**{
            **(sp_apex_1h.apex_alpha or {}),
            "taker_fee_theta": theta,
            "min_order_shares": 5.0,
            "max_order_shares": 8.0,
        })
        return ApexAlphaStateMachine(cid, ws, we, ap, har_tracker=trk)

    def build_crev_1h(cid: str, ws: int, we: int, trk: HarMr1hTracker, _v: Any, _tw: Any, theta: float) -> ConvexReversalStateMachine:
        cp = ConvexReversalParams(
            interval_mins=60,
            entry_start_sec=540.0,
            entry_cutoff_sec=360.0,
            skip_utc_hours=(0, 8, 16),
            entry_min_price=0.18,
            entry_max_price=0.45,
            max_book_spread=0.04,
            reject_complement_desync=True,
            impulse_lookback_sec=10.0,
            min_impulse_bps=3.5,
            vol_mode="har",
            min_taker_ev=0.06,
            default_sigma_1m_bps=6.0,
            min_sigma_1m_bps=2.0,
            max_sigma_1m_bps=65.0,
            max_vr_5m=1.45,
            max_er_30m=0.45,
            max_entries_per_window=1,
            order_size=8.0,
            max_net_shares=8.0,
            min_order_shares=5.0,
            taker_slip_cap=0.03,
            taker_fee_theta=theta,
        )
        return ConvexReversalStateMachine(cid, ws, we, cp, har_tracker=trk)

    def build_crev_1h_495(cid: str, ws: int, we: int, trk: HarMr1hTracker, _v: Any, _tw: Any, theta: float) -> ConvexReversalStateMachine:
        cp = ConvexReversalParams(
            interval_mins=60,
            entry_start_sec=540.0,
            entry_cutoff_sec=360.0,
            skip_utc_hours=(0, 8, 16),
            entry_min_price=0.18,
            entry_max_price=0.495,
            max_book_spread=0.04,
            reject_complement_desync=True,
            impulse_lookback_sec=10.0,
            min_impulse_bps=3.5,
            vol_mode="har",
            min_taker_ev=0.06,
            default_sigma_1m_bps=6.0,
            min_sigma_1m_bps=2.0,
            max_sigma_1m_bps=65.0,
            max_vr_5m=1.45,
            max_er_30m=0.45,
            max_entries_per_window=1,
            order_size=8.0,
            max_net_shares=8.0,
            min_order_shares=5.0,
            taker_slip_cap=0.03,
            taker_fee_theta=theta,
        )
        return ConvexReversalStateMachine(cid, ws, we, cp, har_tracker=trk)

    def build_pure_1h(cid: str, ws: int, we: int, _trk: Any, _v: Any, _tw: Any, theta: float) -> PurePolyStateMachine:
        pp = PurePolyParams.for_interval(
            60,
            **{
                **(sp_pure_1h.pure_poly or {}),
                "order_size": 8.0,
                "max_net_shares": 8.0,
                "taker_fee_theta": theta,
            },
        )
        return PurePolyStateMachine(cid, ws, we, pp)

    def build_twap_1h(cid: str, ws: int, we: int, _trk: Any, v: Any, tw: Any, theta: float) -> TwapEndgameStateMachine:
        tp = TwapEndgameParams(
            interval_mins=60,
            twap_window_sec=60.0,
            entry_last_sec=600.0,
            cancel_cutoff_sec=3.0,
            min_open_twap_coverage_sec=30.0,
            max_open_anchor_lag_sec=15.0,
            min_entry_price=0.95,
            max_entry_price=0.985,
            min_z_score=3.0,
            min_p_true=0.975,
            taker_fee_theta=theta,
            order_size=5.0,
            max_net_shares=5.0,
        )
        return TwapEndgameStateMachine(cid, ws, we, tp, vol_estimator=v, twap_tracker=tw)

    models_1h = [
        ("HAR_MR_1H_LIVE", build_har_live, False),
        ("HAR_MR_1H_NO_SETTLE_SKIP", build_har_no_settle_skip, False),
        ("HAR_MR_1H_UPLIFT", build_har_uplift, False),
        ("APEX_ALPHA_1H", build_apex_1h, False),
        ("CREV_1H_045", build_crev_1h, False),
        ("CREV_1H_495", build_crev_1h_495, False),
        ("PURE_POLY_1H", build_pure_1h, False),
        ("TWAP_ENDGAME_1H", build_twap_1h, True),
    ]

    print("\n=== BTC 1H REPLAY MATRIX (theta=0.01 vs theta=0.05; L500/L1500/L3000) ===")
    matrix_rows: list[dict[str, Any]] = []
    trades_1h_store: dict[tuple[str, float, int], list[SimTrade]] = {}

    for m_name, builder, req_preopen in models_1h:
        for theta in (0.01, 0.05):
            for lat in (500, 1500, 3000):
                tr, st = replay_strategy(
                    m_name,
                    builder,
                    w1h,
                    btc_bars,
                    btc_ts,
                    btc_px,
                    intel_ts,
                    intel_snaps,
                    theta=theta,
                    latency_ms=lat,
                    equity_usdc=100.0,
                    require_preopen_spot=req_preopen,
                )
                trades_1h_store[(m_name, theta, lat)] = tr
                s_tr = summarize_trades([t for t in tr if not t.is_oos], n1h_tr, span_1h_tr)
                s_oos = summarize_trades([t for t in tr if t.is_oos], n1h_oos, span_1h_oos)
                s_all = summarize_trades(tr, len(w1h), span_1h_all)
                top_blocks = sorted(st.blocked_top.items(), key=lambda x: -x[1])[:4]
                matrix_rows.append(
                    {
                        "model": m_name,
                        "theta": theta,
                        "latency_ms": lat,
                        "train": s_tr,
                        "oos": s_oos,
                        "full": s_all,
                        "attempts": st.attempts,
                        "fills": st.fills,
                        "rejects": st.rejects,
                        "maker_attempts": st.maker_attempts,
                        "maker_fills": st.maker_fills,
                        "top_blocks": top_blocks,
                    }
                )
                print(
                    f"{m_name:<24} th={theta:.2f} L{lat:<4d} | "
                    f"TR: {s_tr['n_trades']:2d} ({s_tr['trade_rate_pct']:4.1f}%) WR={s_tr['wr']:5.1f}% PnL=${s_tr['pnl']:+6.2f} ROI={s_tr['roi']:+6.1f}% | "
                    f"OOS: {s_oos['n_trades']:2d} ({s_oos['trade_rate_pct']:4.1f}%) WR={s_oos['wr']:5.1f}% PnL=${s_oos['pnl']:+6.2f} ROI={s_oos['roi']:+6.1f}% | "
                    f"FULL: {s_all['n_trades']:2d} ({s_all['trade_rate_pct']:4.1f}%) WR={s_all['wr']:5.1f}% avgPx={s_all['avg_px']:.3f} fee=${s_all['fees']:.2f} PnL=${s_all['pnl']:+6.2f} ROI={s_all['roi']:+6.1f}% $/d=${s_all['usd_day']:+5.2f} DD=${s_all['max_dd']:5.2f} PF={s_all['pf']:.2f} | blocks={top_blocks[:3]}"
                )

    # ---- BTC 15m Reference Replays & Portfolio Synergy ----
    def build_apex_15m(cid: str, ws: int, we: int, trk: HarMr1hTracker, _v: Any, _tw: Any, theta: float) -> ApexAlphaStateMachine:
        ap = ApexAlphaParams(**{**(sp_apex_15m.apex_alpha or {}), "taker_fee_theta": theta})
        return ApexAlphaStateMachine(cid, ws, we, ap, har_tracker=trk)

    def build_apex_15m_2tr(cid: str, ws: int, we: int, trk: HarMr1hTracker, _v: Any, _tw: Any, theta: float) -> ApexAlphaStateMachine:
        ap = ApexAlphaParams(**{
            **(sp_apex_15m.apex_alpha or {}),
            "taker_fee_theta": theta,
            "max_entries_per_window": 2,
            "scale_min_drop": 0.09,
            "max_window_risk_pct": 0.16,
        })
        return ApexAlphaStateMachine(cid, ws, we, ap, har_tracker=trk)

    def build_crev_15m_495(cid: str, ws: int, we: int, trk: HarMr1hTracker, _v: Any, _tw: Any, theta: float) -> ConvexReversalStateMachine:
        cp = ConvexReversalParams(**{**(sp_crev_15m_495.convex_reversal or {}), "taker_fee_theta": theta})
        return ConvexReversalStateMachine(cid, ws, we, cp, har_tracker=trk)

    print("\n=== BTC 15M REFERENCE REPLAYS (L1500, theta=0.05) ===")
    tr_apex15_1tr, _ = replay_strategy(
        "APEX_15M_1TR", build_apex_15m, w15m, btc_bars, btc_ts, btc_px, intel_ts, intel_snaps,
        theta=0.05, latency_ms=1500, equity_usdc=100.0,
    )
    tr_apex15_2tr, _ = replay_strategy(
        "APEX_15M_2TR", build_apex_15m_2tr, w15m, btc_bars, btc_ts, btc_px, intel_ts, intel_snaps,
        theta=0.05, latency_ms=1500, equity_usdc=100.0,
    )
    tr_crev15_495, _ = replay_strategy(
        "CREV_15M_495", build_crev_15m_495, w15m, btc_bars, btc_ts, btc_px, intel_ts, intel_snaps,
        theta=0.05, latency_ms=1500, equity_usdc=100.0,
    )
    for label, tr_list in (
        ("APEX_15M_1TR", tr_apex15_1tr),
        ("APEX_15M_2TR", tr_apex15_2tr),
        ("CREV_15M_495", tr_crev15_495),
    ):
        s_tr = summarize_trades([t for t in tr_list if not t.is_oos], n15_tr)
        s_oos = summarize_trades([t for t in tr_list if t.is_oos], n15_oos)
        s_all = summarize_trades(tr_list, len(w15m), span_1h_all)
        print(
            f"{label:<16} | TR: {s_tr['n_trades']:3d} WR={s_tr['wr']:5.1f}% PnL=${s_tr['pnl']:+7.2f} ROI={s_tr['roi']:+5.1f}% | "
            f"OOS: {s_oos['n_trades']:3d} WR={s_oos['wr']:5.1f}% PnL=${s_oos['pnl']:+7.2f} ROI={s_oos['roi']:+5.1f}% | "
            f"FULL: {s_all['n_trades']:3d} PnL=${s_all['pnl']:+7.2f} $/d=${s_all['usd_day']:+6.2f} DD=${s_all['max_dd']:5.2f}"
        )

    # ---- Hourly & Daily Correlation + Loss Diversification Audit ----
    def compute_correlation(tr_15m: list[SimTrade], tr_1h: list[SimTrade], tag: str) -> dict[str, Any]:
        # Group by hour_bucket (1h epoch) & utc_day
        all_hours = sorted({w["window_start_sec"] // 3600 * 3600 for w in w1h} | {t.hour_bucket for t in tr_15m} | {t.hour_bucket for t in tr_1h})
        h15: dict[int, float] = {}
        h1h: dict[int, float] = {}
        for t in tr_15m:
            h15[t.hour_bucket] = h15.get(t.hour_bucket, 0.0) + t.pnl
        for t in tr_1h:
            h1h[t.hour_bucket] = h1h.get(t.hour_bucket, 0.0) + t.pnl

        v15 = np.array([h15.get(h, 0.0) for h in all_hours], dtype=float)
        v1h = np.array([h1h.get(h, 0.0) for h in all_hours], dtype=float)
        both_active = [h for h in all_hours if (h in h15 and h in h1h)]
        v15_b = np.array([h15[h] for h in both_active], dtype=float)
        v1h_b = np.array([h1h[h] for h in both_active], dtype=float)

        corr_all = float(np.corrcoef(v15, v1h)[0, 1]) if np.std(v15) > 0 and np.std(v1h) > 0 else 0.0
        corr_both = float(np.corrcoef(v15_b, v1h_b)[0, 1]) if len(both_active) > 2 and np.std(v15_b) > 0 and np.std(v1h_b) > 0 else 0.0

        # Conditional loss check when both active
        n_15_loss_both = sum(1 for h in both_active if h15[h] < 0)
        n_both_loss = sum(1 for h in both_active if h15[h] < 0 and h1h[h] < 0)
        n_1h_uncond_loss = sum(1 for h in h1h if h1h[h] < 0)
        p_1h_loss_uncond = (n_1h_uncond_loss / len(h1h)) if h1h else 0.0
        p_1h_loss_given_15_loss = (n_both_loss / n_15_loss_both) if n_15_loss_both > 0 else 0.0

        # Daily PnL comparison
        days = sorted({t.utc_day for t in tr_15m} | {t.utc_day for t in tr_1h})
        daily = []
        for d_str in days:
            p15 = sum(t.pnl for t in tr_15m if t.utc_day == d_str)
            p1h = sum(t.pnl for t in tr_1h if t.utc_day == d_str)
            daily.append({"day": d_str, "pnl_15m": p15, "pnl_1h": p1h, "total": p15 + p1h})
        d15 = np.array([x["pnl_15m"] for x in daily], dtype=float)
        d1h = np.array([x["pnl_1h"] for x in daily], dtype=float)
        corr_daily = float(np.corrcoef(d15, d1h)[0, 1]) if len(days) > 2 and np.std(d15) > 0 and np.std(d1h) > 0 else 0.0

        print(
            f"\n[Correlation {tag}] hourly_all={corr_all:+.3f}, hourly_both_active(n={len(both_active)})={corr_both:+.3f}, "
            f"daily(n={len(days)})={corr_daily:+.3f} | P(1h_loss)={p_1h_loss_uncond:.1%}, P(1h_loss|15m_loss)={p_1h_loss_given_15_loss:.1%} ({n_both_loss}/{n_15_loss_both})"
        )
        for row in daily:
            print(f"   day={row['day']}: 15m=${row['pnl_15m']:+6.2f}, 1h=${row['pnl_1h']:+6.2f}, comb=${row['total']:+6.2f}")
        return {
            "tag": tag,
            "hourly_corr_all": corr_all,
            "hourly_corr_both_active": corr_both,
            "n_both_active_hours": len(both_active),
            "daily_corr": corr_daily,
            "p_1h_loss_uncond": p_1h_loss_uncond,
            "p_1h_loss_given_15m_loss": p_1h_loss_given_15_loss,
            "both_loss_hours": n_both_loss,
            "15m_loss_when_both_hours": n_15_loss_both,
            "daily": daily,
        }

    corr_results = [
        compute_correlation(tr_apex15_1tr, trades_1h_store[("HAR_MR_1H_LIVE", 0.01, 1500)], "APEX15M_1TR vs HAR_MR_1H_LIVE"),
        compute_correlation(tr_apex15_1tr, trades_1h_store[("HAR_MR_1H_NO_SETTLE_SKIP", 0.01, 1500)], "APEX15M_1TR vs HAR_MR_1H_NO_SETTLE_SKIP"),
        compute_correlation(tr_apex15_1tr, trades_1h_store[("APEX_ALPHA_1H", 0.01, 1500)], "APEX15M_1TR vs APEX_ALPHA_1H"),
        compute_correlation(tr_apex15_1tr, trades_1h_store[("CREV_1H_495", 0.01, 1500)], "APEX15M_1TR vs CREV_1H_495"),
        compute_correlation(tr_apex15_2tr, trades_1h_store[("HAR_MR_1H_LIVE", 0.01, 1500)], "APEX15M_2TR vs HAR_MR_1H_LIVE"),
        compute_correlation(tr_crev15_495, trades_1h_store[("HAR_MR_1H_NO_SETTLE_SKIP", 0.01, 1500)], "CREV15M_495 vs HAR_MR_1H_NO_SETTLE_SKIP"),
        compute_correlation(tr_crev15_495, trades_1h_store[("CREV_1H_495", 0.01, 1500)], "CREV15M_495 vs CREV_1H_495"),
    ]

    # ---- Shared Collateral Portfolio Replay ($100, $200, $500) ----
    print("\n=== SHARED-COLLATERAL PORTFOLIO SYNERGY (L1500) ===")
    port_results: list[dict[str, Any]] = []
    configs_to_test = [
        ("SOLO_15M_APEX_1TR", [("BTC_15M_1TR", build_apex_15m, w15m, 0.05)]),
        ("SOLO_15M_APEX_2TR", [("BTC_15M_2TR", build_apex_15m_2tr, w15m, 0.05)]),
        ("SOLO_1H_HAR_LIVE", [("BTC_1H_HAR", build_har_live, w1h, 0.01)]),
        ("SOLO_1H_HAR_NO_SSKIP", [("BTC_1H_HAR_NSS", build_har_no_settle_skip, w1h, 0.01)]),
        ("SOLO_1H_APEX", [("BTC_1H_APEX", build_apex_1h, w1h, 0.01)]),
        ("SOLO_1H_CREV_495", [("BTC_1H_CREV495", build_crev_1h_495, w1h, 0.01)]),
        ("PORT_15M_1TR + HAR_LIVE", [("BTC_15M_1TR", build_apex_15m, w15m, 0.05), ("BTC_1H_HAR", build_har_live, w1h, 0.01)]),
        ("PORT_15M_1TR + HAR_NSS", [("BTC_15M_1TR", build_apex_15m, w15m, 0.05), ("BTC_1H_HAR_NSS", build_har_no_settle_skip, w1h, 0.01)]),
        ("PORT_15M_1TR + APEX_1H", [("BTC_15M_1TR", build_apex_15m, w15m, 0.05), ("BTC_1H_APEX", build_apex_1h, w1h, 0.01)]),
        ("PORT_15M_1TR + CREV1H_495", [("BTC_15M_1TR", build_apex_15m, w15m, 0.05), ("BTC_1H_CREV495", build_crev_1h_495, w1h, 0.01)]),
        ("PORT_15M_1TR + HAR_NSS + CREV1H", [("BTC_15M_1TR", build_apex_15m, w15m, 0.05), ("BTC_1H_HAR_NSS", build_har_no_settle_skip, w1h, 0.01), ("BTC_1H_CREV495", build_crev_1h_495, w1h, 0.01)]),
    ]
    for bankroll in (100.0, 200.0, 500.0):
        for pname, slv in configs_to_test:
            res = replay_cash_locked_portfolio(
                slv, btc_bars, btc_ts, btc_px, intel_ts, intel_snaps,
                initial_bankroll=bankroll, latency_ms=1500,
            )
            tr_list = res.pop("trades")
            # Per-sleeve breakdown inside portfolio
            by_s = {}
            for sn, _, _, _ in slv:
                sub_t = [t for t in tr_list if t.strategy == sn]
                by_s[sn] = {
                    "n": len(sub_t),
                    "wr": (sum(1 for t in sub_t if t.won) / len(sub_t) * 100.0) if sub_t else 0.0,
                    "cost": sum(t.cost for t in sub_t),
                    "pnl": sum(t.pnl for t in sub_t),
                }
            res["name"] = pname
            res["bankroll"] = bankroll
            res["by_sleeve"] = by_s
            port_results.append(res)
            print(
                f"Eq=${bankroll:3.0f} | {pname:<26} | N={res['n_trades']:3d} WR={res['wr_pct']:5.1f}% "
                f"End=${res['end_equity']:6.2f} PnL=${res['net_pnl']:+6.2f} Ret={res['ret_pct']:+6.1f}% "
                f"ROI={res['roi_pct']:+5.1f}% $/d=${res['usd_day']:+6.2f} DD={res['max_dd_pct']:5.1f}% (${res['max_dd_usdc']:5.2f}) "
                f"Lock={res['avg_locked_pct']:4.1f}%/pk{res['peak_locked_pct']:4.1f}% skips={res['cash_skips']} | sleeves={by_s}"
            )

    print("\nDone.")


if __name__ == "__main__":
    main()
