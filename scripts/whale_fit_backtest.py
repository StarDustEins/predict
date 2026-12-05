#!/usr/bin/env python3
"""Real-data replay, whale-fit audit & IS/OOS parameter sweep for poly-mm.

Executes the literal production ``WindowStateMachine``, ``StrategyParams``,
``RollingSubsampledVolEstimator``, ``SpotTwapTracker``, ``SpotShockMonitor``,
and ``polymarket_taker_fee`` over ~18.25 hours of live Polymarket + Binance 1s
data (219 BTC 5m windows & 73 BTC 15m windows, 2026-12-04 23:15 - 2026-12-05
17:30 UTC, with 35-minute warm-up from 22:40 UTC).

Outputs:
  - /tmp/fp_backtest/results.json (complete structured metrics for all 3 experiments)
  - Concise stdout summary tables
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from poly_mm.config import StrategyParams, load_params
from poly_mm.pricing import (
    RollingSubsampledVolEstimator,
    SpotShockMonitor,
    SpotTwapTracker,
    polymarket_taker_fee,
    round_down_tick,
    twap_binary_delta_cents_per_bp,
    twap_binary_fair_prob_up,
)
from poly_mm.state_machine import (
    Action,
    BookTop,
    CancelOrder,
    OrderIntent,
    Outcome,
    PlaceMakerBid,
    PlaceTakerBuy,
    RequestMerge,
    WindowStateMachine,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
NS_PER_SEC = 1_000_000_000
NS_PER_MS = 1_000_000

# Chronological dataset bounds (18.25h clean settled + 35m Binance 1s warm-up)
WARMUP_START_EPOCH = 1_796_424_000  # 2026-12-04 22:40:00 UTC
START_EPOCH = 1_796_426_100  # 2026-12-04 23:15:00 UTC
OOS_SPLIT_EPOCH = 1_796_469_300  # 2026-12-05 11:15:00 UTC (exact 12.00h IS / 6.25h OOS)
END_EPOCH = 1_796_491_800  # 2026-12-05 17:30:00 UTC

# Exact 2h mirror session (2026-12-05 15:15 - 17:15 UTC)
MIRROR_START_EPOCH = 1_796_483_700  # 2026-12-05 15:15:00 UTC
MIRROR_END_EPOCH = 1_796_490_900  # 2026-12-05 17:15:00 UTC

SMOKING_GUN_SLUGS: tuple[str, ...] = (
    "btc-updown-15m-1796489100",  # 16:45 15m
    "btc-updown-15m-1796488200",  # 16:30 15m
    "btc-updown-5m-1796485800",  # 15:50 5m
    "btc-updown-5m-1796487300",  # 16:15 5m
    "btc-updown-5m-1796489400",  # 16:50 5m
)

WHALE_CAP_SHARES = 2000.0
MERGE_DELAY_SEC = 15
POLYGON_BLOCK_LAG_SEC = 2


def fmt_utc(ts_sec: int) -> str:
    return datetime.fromtimestamp(ts_sec, tz=UTC).strftime("%Y-%m-%d %H:%M:%S")


def fmt_hm(ts_sec: int) -> str:
    return datetime.fromtimestamp(ts_sec, tz=UTC).strftime("%H:%M")


# ----------------------------------------------------------------------
# Transparent Binance 1s Kline -> SpotShockMonitor Adapter
# ----------------------------------------------------------------------


class Binance1sShockMonitor(SpotShockMonitor):
    """Production SpotShockMonitor fed with exact real Binance 1s kline trade_count.

    In live WebSocket execution, ``SpotShockMonitor.update()`` increments
    ``_cur_sec_count`` once per incoming tick and computes
    ``activity_burst_ratio = recent_3s_rate / trailing_60s_avg_rate``.
    When replaying 1-second Binance klines (which carry the exact integer
    ``trade_count`` per second), we inherit 100% of ``SpotShockMonitor``'s
    unmodified horizon buffers, return math, open-cross counter, dual-EMA
    chop detector, and ``activity_burst_ratio`` formula, while setting
    ``_cur_sec_count`` to the exact real Binance 1s ``trade_count`` for each
    second. Because ``activity_burst_ratio`` is a dimensionless ratio
    (recent 3s / trailing 60s), this preserves exact real trade-burst dynamics
    with zero synthetic quantization noise.
    """

    def __init__(self, cross_deadband_bps: float = 5.0) -> None:
        super().__init__(cross_deadband_bps=cross_deadband_bps)
        self._pending_trade_count: int | None = None

    def set_next_trade_count(self, trade_count: int) -> None:
        self._pending_trade_count = max(1, int(trade_count))

    def update(self, mid: float, ts_ms: int, *, count_open_crosses: bool = True) -> None:
        super().update(mid, ts_ms, count_open_crosses=count_open_crosses)
        if self._pending_trade_count is not None:
            self._cur_sec_count = self._pending_trade_count
            self._pending_trade_count = None


# ----------------------------------------------------------------------
# Data Models
# ----------------------------------------------------------------------


@dataclass(slots=True)
class SpotBar:
    ts: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    trade_count: int
    taker_buy_base: float


@dataclass(slots=True)
class WhaleFill:
    wallet: str
    ts_block: int
    t_match: int
    outcome: Outcome
    price: float
    size: float
    usdc_size: float
    tx_hash: str


@dataclass(slots=True)
class AnnotatedFill:
    t_match: int
    tau: float
    outcome: Outcome
    price: float
    size: float
    usdc: float
    is_taker: bool
    intent: str
    p_fair: float
    delta_bp: float
    prev_dom: Outcome | None
    dom_vwap_before: float
    winner: Outcome
    is_underdog_build: bool
    is_mid_pair_lock: bool
    is_late_5m_build: bool
    is_delta_q5_build: bool


@dataclass(slots=True)
class WindowMarketData:
    slug: str
    condition_id: str
    timeframe: str  # "5m" or "15m"
    duration_sec: int
    start_sec: int
    end_sec: int
    winner: Outcome
    price_to_beat: float | None
    final_price: float | None
    k_twap_oracle: float
    # Strictly causal 1-second L1 books indexed by offset = t - start_sec (0..duration_sec)
    books_up: list[BookTop]
    books_dn: list[BookTop]
    p_fair_up_oracle: list[float]
    delta_bp_oracle: list[float]
    # All 3 whales' prints at each second offset: prints_by_offset[off][outcome] -> [(px, sz), ...]
    prints_by_offset: dict[int, dict[Outcome, list[tuple[float, float]]]]
    # Exact mo-money fills & ground-truth settlement metrics for this window
    mo_fills: list[AnnotatedFill]
    mo_up_shares: float
    mo_dn_shares: float
    mo_up_cost: float
    mo_dn_cost: float
    mo_pnl: float
    mo_dom_side: Outcome | None
    mo_total_usdc: float
    # Window-level leak flags for mo-money
    mo_leak_flags: dict[str, bool]
    mo_leak_pnl: dict[str, float]


@dataclass(slots=True)
class WindowRunResult:
    slug: str
    start_sec: int
    end_sec: int
    winner: Outcome
    orders_submitted: int
    sell_orders_submitted: int
    maker_fills: int
    taker_fills: int
    adverse_inflight_fills: int
    up_bought_shares: float
    dn_bought_shares: float
    total_cost: float
    total_fees: float
    merged_shares: float
    payout: float
    net_pnl: float
    flips: int
    tp_cycles: int
    open_crosses: int
    dom_side: Outcome | None
    first_fill_t_rel: float | None
    up_vwap: float
    dn_vwap: float
    fills: list[AnnotatedFill]
    cancels_by_reason: dict[str, int] = field(default_factory=dict)
    blocked_by_reason: dict[str, int] = field(default_factory=dict)
    # Behavioral fit counters against mo-money's core winning fills in this window
    core_mo_fills: int = 0
    core_mo_same_side_quote: int = 0
    core_mo_within_2c: int = 0
    core_mo_same_side_or_inv: int = 0


# ----------------------------------------------------------------------
# Dataset Loading & Strictly Causal Book Precomputation
# ----------------------------------------------------------------------


def load_spot_bars(path: Path) -> dict[int, SpotBar]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    bars: dict[int, SpotBar] = {}
    for row in raw:
        ts = int(row[0])
        bars[ts] = SpotBar(
            ts=ts,
            open=float(row[1]),
            high=float(row[2]),
            low=float(row[3]),
            close=float(row[4]),
            volume=float(row[5]),
            trade_count=int(row[6]),
            taker_buy_base=float(row[7]),
        )
    return bars


def _parse_winner(meta: dict[str, Any]) -> Outcome | None:
    op = meta.get("outcomePrices")
    outcomes = meta.get("outcomes")
    if isinstance(op, str):
        op = json.loads(op)
    if isinstance(outcomes, str):
        outcomes = json.loads(outcomes)
    if not op or len(op) != 2 or not outcomes or len(outcomes) != 2:
        return None
    p0, p1 = float(op[0]), float(op[1])
    if p0 > 0.99 and p1 < 0.01:
        return "Up" if str(outcomes[0]).lower() == "up" else "Down"
    if p1 > 0.99 and p0 < 0.01:
        return "Up" if str(outcomes[1]).lower() == "up" else "Down"
    return None


def _build_window_datasets(
    spot_bars: dict[int, SpotBar],
    gamma_path: Path,
    activity_dir: Path,
) -> tuple[list[WindowMarketData], list[WindowMarketData], dict[str, Any]]:
    gamma = json.loads(gamma_path.read_text(encoding="utf-8"))

    # Load all 3 whales' TRADE events
    fills_by_slug: dict[str, list[WhaleFill]] = defaultdict(list)
    wallet_event_counts: dict[str, int] = {}
    for wallet in ("mo-money", "almach", "bosona"):
        acts = json.loads((activity_dir / f"activity_{wallet}.json").read_text(encoding="utf-8"))
        wallet_event_counts[wallet] = len(acts)
        for a in acts:
            if a.get("type") != "TRADE":
                continue
            slug = str(a.get("slug", ""))
            if not (slug.startswith("btc-updown-5m-") or slug.startswith("btc-updown-15m-")):
                continue
            t0 = int(slug.split("-")[-1])
            if not (START_EPOCH <= t0 < END_EPOCH):
                continue
            dur = 300 if slug.startswith("btc-updown-5m-") else 900
            ts_blk = int(a["timestamp"])
            t_match = max(t0, min(t0 + dur, ts_blk - POLYGON_BLOCK_LAG_SEC))
            out_raw = str(a.get("outcome", "")).strip().lower()
            outcome: Outcome = "Up" if out_raw == "up" else "Down"
            fills_by_slug[slug].append(
                WhaleFill(
                    wallet=wallet,
                    ts_block=ts_blk,
                    t_match=t_match,
                    outcome=outcome,
                    price=float(a["price"]),
                    size=float(a["size"]),
                    usdc_size=float(a["usdc_size"]),
                    tx_hash=str(a.get("transaction_hash", "")),
                )
            )

    # Precompute causal oracle SpotTwapTracker + RollingSubsampledVolEstimator across full tape
    oracle_twap = SpotTwapTracker(window_sec=60.0)
    oracle_vol = RollingSubsampledVolEstimator(
        default_sigma_1m_bps=22.0,
        lookback_sec=900.0,
        sample_sec=15.0,
        iv_scale=0.80,
        min_sigma_1m_bps=10.0,
        max_sigma_1m_bps=55.0,
    )
    sigma_by_sec: dict[int, float] = {}
    twap60_by_sec: dict[int, float] = {}

    for t in range(WARMUP_START_EPOCH, END_EPOCH + 60):
        bar = spot_bars[t]
        ts_open_ms = t * 1000 + 500
        ts_close_ms = t * 1000 + 999
        oracle_twap.update(bar.open, ts_open_ms)
        oracle_vol.update(bar.open, ts_open_ms)
        oracle_twap.update(bar.close, ts_close_ms)
        oracle_vol.update(bar.close, ts_close_ms)
        sigma_by_sec[t] = oracle_vol.sigma_1s
        tw = oracle_twap.twap(end_ms=ts_close_ms, window_sec=60.0)
        twap60_by_sec[t] = tw if tw is not None else bar.close

    # Helper to compute causal locked TWAP stats for any [final_start, now]
    # Prefix sum of bar.close for O(1) locked TWAP lookup (exact 1s resolution)
    prefix_close: dict[int, float] = {}
    acc = 0.0
    for t in range(WARMUP_START_EPOCH, END_EPOCH + 60):
        acc += spot_bars[t].close
        prefix_close[t] = acc

    def build_tf(tf: str, dur: int) -> list[WindowMarketData]:
        delta_thresh = 1.35 if tf == "5m" else 0.78
        windows: list[WindowMarketData] = []
        for start_sec in range(START_EPOCH, END_EPOCH, dur):
            end_sec = start_sec + dur
            slug = f"btc-updown-{tf}-{start_sec}"
            meta = gamma.get(slug)
            if meta is None:
                continue
            winner = _parse_winner(meta)
            if winner is None:
                continue

            ev_meta = meta.get("eventMetadata") or {}
            ptb = float(ev_meta["priceToBeat"]) if ev_meta.get("priceToBeat") else None
            fpx = float(ev_meta["finalPrice"]) if ev_meta.get("finalPrice") else None
            k_twap = twap60_by_sec[start_sec - 1]

            raw_fills = fills_by_slug.get(slug, [])
            prints_by_offset: dict[int, dict[Outcome, list[tuple[float, float]]]] = {}
            for fl in raw_fills:
                off = fl.t_match - start_sec
                if off not in prints_by_offset:
                    prints_by_offset[off] = {"Up": [], "Down": []}
                prints_by_offset[off][fl.outcome].append((fl.price, fl.size))

            # Strictly causal L1 book reconstruction (0..dur)
            books_up: list[BookTop] = []
            books_dn: list[BookTop] = []
            p_fair_up_list: list[float] = []
            delta_bp_list: list[float] = []

            basis = 0.0
            final_twap_start = end_sec - 60

            for off in range(dur + 1):
                t = start_sec + off
                bar = spot_bars[t]
                tau = float(dur - off)
                sig1s = sigma_by_sec[t]

                locked_sum: float | None = None
                locked_sec = 0.0
                if 0.0 < tau < 60.0 and t > final_twap_start:
                    locked_sec = float(t - final_twap_start)
                    locked_sum = prefix_close[t] - prefix_close[final_twap_start]

                p_up = twap_binary_fair_prob_up(
                    bar.close,
                    k_twap,
                    tau,
                    sig1s,
                    twap_window_sec=60.0,
                    locked_twap_sum=locked_sum,
                    locked_twap_sec=locked_sec,
                )
                d_bp = twap_binary_delta_cents_per_bp(
                    bar.close,
                    k_twap,
                    tau,
                    sig1s,
                    twap_window_sec=60.0,
                    locked_twap_sum=locked_sum,
                    locked_twap_sec=locked_sec,
                )
                p_fair_up_list.append(p_up)
                delta_bp_list.append(d_bp)

                sec_prints = prints_by_offset.get(off)
                if sec_prints is not None:
                    up_ps = sec_prints["Up"]
                    dn_ps = sec_prints["Down"]
                    # Anchor CLOB implied Up mid directly from real on-chain print(s)
                    # Prefer non-dust prints when both dust and normal exist at same second
                    normal_obs: list[tuple[float, float]] = []
                    all_obs: list[tuple[float, float]] = []
                    for px, sz in up_ps:
                        all_obs.append((px, sz))
                        if px >= 0.06:
                            normal_obs.append((px, sz))
                    for px, sz in dn_ps:
                        all_obs.append((1.0 - px, sz))
                        if px >= 0.06:
                            normal_obs.append((1.0 - px, sz))
                    use_obs = normal_obs if normal_obs else all_obs
                    tot_sz = sum(sz for _, sz in use_obs)
                    obs_up = (
                        sum(p * sz for p, sz in use_obs) / tot_sz if tot_sz > 0.0 else p_up
                    )
                    p_clob_up = max(0.01, min(0.99, obs_up))
                    basis = max(-0.25, min(0.25, p_clob_up - p_up))

                    # Tight 1c touch anchored directly to observed whale print side
                    up_sz = sum(sz for _, sz in up_ps)
                    dn_sz = sum(sz for _, sz in dn_ps)
                    if up_sz >= dn_sz and up_sz > 0.0:
                        vwap_up = sum(px * sz for px, sz in up_ps) / up_sz
                        up_bid = max(0.01, min(0.98, round_down_tick(vwap_up, 0.01)))
                        up_ask = min(0.99, round(up_bid + 0.01, 2))
                        dn_ask = max(0.02, min(0.99, round(1.00 - up_bid, 2)))
                        dn_bid = max(0.01, round(dn_ask - 0.01, 2))
                    else:
                        vwap_dn = sum(px * sz for px, sz in dn_ps) / dn_sz
                        dn_bid = max(0.01, min(0.98, round_down_tick(vwap_dn, 0.01)))
                        dn_ask = min(0.99, round(dn_bid + 0.01, 2))
                        up_ask = max(0.02, min(0.99, round(1.00 - dn_bid, 2)))
                        up_bid = max(0.01, round(up_ask - 0.01, 2))
                else:
                    # Smooth causal propagation anchored to last observed print, reverting
                    # toward market-implied TWAP-BS(0.80sigma) with ~20s decay constant
                    basis *= 0.95
                    p_clob_up = max(0.01, min(0.99, p_up + basis))
                    spread = 0.01 if (p_clob_up <= 0.15 or p_clob_up >= 0.85) else 0.02
                    up_bid = max(0.01, min(0.98, round_down_tick(p_clob_up - spread / 2.0, 0.01)))
                    up_ask = min(0.99, round(up_bid + spread, 2))
                    dn_mid = 1.0 - p_clob_up
                    dn_bid = max(0.01, min(0.98, round_down_tick(dn_mid - spread / 2.0, 0.01)))
                    dn_ask = min(0.99, round(dn_bid + spread, 2))

                books_up.append(BookTop(bid=up_bid, ask=up_ask, bid_size=500.0, ask_size=500.0))
                books_dn.append(BookTop(bid=dn_bid, ask=dn_ask, bid_size=500.0, ask_size=500.0))

            # Chronologically reconstruct mo-money's fills & leak attribution
            mo_raw = sorted(
                (f for f in raw_fills if f.wallet == "mo-money"),
                key=lambda x: (x.ts_block, x.tx_hash),
            )
            mo_up_sh = 0.0
            mo_dn_sh = 0.0
            mo_up_cost = 0.0
            mo_dn_cost = 0.0
            mo_annotated: list[AnnotatedFill] = []
            leak_flags = {
                "underdog": False,
                "mid_pair_lock": False,
                "late_5m": False,
                "delta_q5": False,
            }
            leak_pnl = {k: 0.0 for k in leak_flags}

            for mf in mo_raw:
                off = max(0, min(dur, mf.t_match - start_sec))
                tau = float(dur - off)
                p_fair_up = p_fair_up_list[off]
                p_fair = p_fair_up if mf.outcome == "Up" else (1.0 - p_fair_up)
                d_bp = delta_bp_list[off]

                net_before = mo_up_sh - mo_dn_sh
                prev_dom: Outcome | None = None
                dom_vwap_before = 0.0
                if net_before > 1.0:
                    prev_dom = "Up"
                    dom_vwap_before = mo_up_cost / mo_up_sh if mo_up_sh > 0 else 0.0
                elif net_before < -1.0:
                    prev_dom = "Down"
                    dom_vwap_before = mo_dn_cost / mo_dn_sh if mo_dn_sh > 0 else 0.0

                is_dir_build = prev_dom is None or mf.outcome == prev_dom
                is_opp_reduce = prev_dom is not None and mf.outcome != prev_dom

                is_underdog = is_dir_build and mf.price < 0.50
                is_mid_pair = (
                    is_opp_reduce
                    and 0.10 <= mf.price < 0.50
                    and (dom_vwap_before + mf.price) < 1.00
                )
                is_late_5m = tf == "5m" and is_dir_build and tau < 60.0
                is_delta_q5 = is_dir_build and d_bp > delta_thresh

                standalone_pnl = mf.size * ((1.0 if mf.outcome == winner else 0.0) - mf.price)
                if is_underdog:
                    leak_flags["underdog"] = True
                    leak_pnl["underdog"] += standalone_pnl
                if is_mid_pair:
                    leak_flags["mid_pair_lock"] = True
                    leak_pnl["mid_pair_lock"] += standalone_pnl
                if is_late_5m:
                    leak_flags["late_5m"] = True
                    leak_pnl["late_5m"] += standalone_pnl
                if is_delta_q5:
                    leak_flags["delta_q5"] = True
                    leak_pnl["delta_q5"] += standalone_pnl

                mo_annotated.append(
                    AnnotatedFill(
                        t_match=mf.t_match,
                        tau=tau,
                        outcome=mf.outcome,
                        price=mf.price,
                        size=mf.size,
                        usdc=mf.usdc_size,
                        is_taker=False,
                        intent="MO_BUILD" if is_dir_build else "MO_OPP",
                        p_fair=p_fair,
                        delta_bp=d_bp,
                        prev_dom=prev_dom,
                        dom_vwap_before=dom_vwap_before,
                        winner=winner,
                        is_underdog_build=is_underdog,
                        is_mid_pair_lock=is_mid_pair,
                        is_late_5m_build=is_late_5m,
                        is_delta_q5_build=is_delta_q5,
                    )
                )

                if mf.outcome == "Up":
                    mo_up_sh += mf.size
                    mo_up_cost += mf.price * mf.size
                else:
                    mo_dn_sh += mf.size
                    mo_dn_cost += mf.price * mf.size

            mo_payout = mo_up_sh if winner == "Up" else mo_dn_sh
            mo_cost = mo_up_cost + mo_dn_cost
            mo_pnl = mo_payout - mo_cost
            mo_net = mo_up_sh - mo_dn_sh
            mo_dom: Outcome | None = None
            if mo_net > 1.0:
                mo_dom = "Up"
            elif mo_net < -1.0:
                mo_dom = "Down"
            elif mo_up_cost > mo_dn_cost + 1.0:
                mo_dom = "Up"
            elif mo_dn_cost > mo_up_cost + 1.0:
                mo_dom = "Down"

            windows.append(
                WindowMarketData(
                    slug=slug,
                    condition_id=str(meta.get("conditionId", slug)),
                    timeframe=tf,
                    duration_sec=dur,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    winner=winner,
                    price_to_beat=ptb,
                    final_price=fpx,
                    k_twap_oracle=k_twap,
                    books_up=books_up,
                    books_dn=books_dn,
                    p_fair_up_oracle=p_fair_up_list,
                    delta_bp_oracle=delta_bp_list,
                    prints_by_offset=prints_by_offset,
                    mo_fills=mo_annotated,
                    mo_up_shares=mo_up_sh,
                    mo_dn_shares=mo_dn_sh,
                    mo_up_cost=mo_up_cost,
                    mo_dn_cost=mo_dn_cost,
                    mo_pnl=mo_pnl,
                    mo_dom_side=mo_dom,
                    mo_total_usdc=mo_cost,
                    mo_leak_flags=leak_flags,
                    mo_leak_pnl=leak_pnl,
                )
            )
        return windows

    wins_5m = build_tf("5m", 300)
    wins_15m = build_tf("15m", 900)

    audit = {
        "binance_1s_bars": len(spot_bars),
        "binance_start_utc": fmt_utc(min(spot_bars)),
        "binance_end_utc": fmt_utc(max(spot_bars)),
        "warmup_minutes": (START_EPOCH - WARMUP_START_EPOCH) // 60,
        "window_start_utc": fmt_utc(START_EPOCH),
        "oos_split_utc": fmt_utc(OOS_SPLIT_EPOCH),
        "window_end_utc": fmt_utc(END_EPOCH),
        "total_hours": round((END_EPOCH - START_EPOCH) / 3600.0, 2),
        "is_hours": round((OOS_SPLIT_EPOCH - START_EPOCH) / 3600.0, 2),
        "oos_hours": round((END_EPOCH - OOS_SPLIT_EPOCH) / 3600.0, 2),
        "wallet_raw_events": wallet_event_counts,
        "windows_5m": len(wins_5m),
        "windows_5m_is": sum(1 for w in wins_5m if w.start_sec < OOS_SPLIT_EPOCH),
        "windows_5m_oos": sum(1 for w in wins_5m if w.start_sec >= OOS_SPLIT_EPOCH),
        "windows_5m_mirror": sum(
            1 for w in wins_5m if MIRROR_START_EPOCH <= w.start_sec < MIRROR_END_EPOCH
        ),
        "windows_15m": len(wins_15m),
        "windows_15m_is": sum(1 for w in wins_15m if w.start_sec < OOS_SPLIT_EPOCH),
        "windows_15m_oos": sum(1 for w in wins_15m if w.start_sec >= OOS_SPLIT_EPOCH),
        "windows_15m_mirror": sum(
            1 for w in wins_15m if MIRROR_START_EPOCH <= w.start_sec < MIRROR_END_EPOCH
        ),
        "mo_5m_fills": sum(len(w.mo_fills) for w in wins_5m),
        "mo_15m_fills": sum(len(w.mo_fills) for w in wins_15m),
        "all3_5m_prints": sum(
            len(p["Up"]) + len(p["Down"])
            for w in wins_5m
            for p in w.prints_by_offset.values()
        ),
        "all3_15m_prints": sum(
            len(p["Up"]) + len(p["Down"])
            for w in wins_15m
            for p in w.prints_by_offset.values()
        ),
    }
    return wins_5m, wins_15m, audit


# ----------------------------------------------------------------------
# Production WindowStateMachine Replay Engine
# ----------------------------------------------------------------------


def _deterministic_sweep_time_ms(adverse_1s_bps: float) -> int:
    """Deterministic HFT sweep-time mapping by 1s adverse spot shock severity.

    Larger sudden spot moves get picked off faster on Polymarket CLOB:
      - >= 15.0 bp/s ->  80 ms (beats 120ms & 500ms cancel RTT)
      - 10.0..15.0   -> 150 ms (beaten by 120ms, beats 500ms)
      -  6.0..10.0   -> 280 ms (beaten by 120ms, beats 500ms)
      -  3.5..6.0    -> 450 ms (beaten by 120ms, beats 500ms)
      -  < 3.5 bp/s  -> 999 ms (calm)
    """
    if adverse_1s_bps >= 15.0:
        return 80
    if adverse_1s_bps >= 10.0:
        return 150
    if adverse_1s_bps >= 6.0:
        return 280
    if adverse_1s_bps >= 3.5:
        return 450
    return 999


def _replay_single_window(
    w: WindowMarketData,
    spot_bars: dict[int, SpotBar],
    params: StrategyParams,
    twap_tracker: SpotTwapTracker,
    vol_estimator: RollingSubsampledVolEstimator,
    shock_monitor: Binance1sShockMonitor,
    *,
    cancel_latency_ms: int,
    track_behavioral_fit: bool,
    delta_thresh: float,
    harsh_bid_drop: bool,
) -> WindowRunResult:
    """Execute one window through the literal production WindowStateMachine."""
    start_ns = w.start_sec * NS_PER_SEC
    end_ns = w.end_sec * NS_PER_SEC

    sm = WindowStateMachine(
        condition_id=w.condition_id,
        window_start_ns=start_ns,
        window_end_ns=end_ns,
        params=params,
        vol_estimator=vol_estimator,
        shock_monitor=shock_monitor,
        twap_tracker=twap_tracker,
    )
    anchor = (
        twap_tracker.twap(end_ms=w.start_sec * 1000, window_sec=params.twap_window_sec)
        if params.twap_window_sec > 0.0
        else spot_bars[w.start_sec - 1].close
    )
    open_ref = anchor if anchor is not None and anchor > 0.0 else spot_bars[w.start_sec].open
    sm.set_spot_open(open_ref)

    mo_core_by_off: dict[int, list[AnnotatedFill]] = defaultdict(list)
    if track_behavioral_fit:
        for mf in w.mo_fills:
            if (
                0.50 <= mf.price <= 0.92
                and mf.tau >= 60.0
                and mf.outcome == w.winner
                and mf.intent == "MO_BUILD"
            ):
                mo_core_by_off[mf.t_match - w.start_sec].append(mf)

    pending_merges: list[tuple[int, float]] = []
    active_ready_sec = 0
    order_seq = 0
    orders_submitted = 0
    sell_orders_submitted = 0
    adverse_inflight_fills = 0
    up_bought = 0.0
    dn_bought = 0.0
    up_bought_cost = 0.0
    dn_bought_cost = 0.0
    total_cost = 0.0
    first_fill_t_rel: float | None = None
    fills_log: list[AnnotatedFill] = []

    core_mo_fills = 0
    core_mo_same_side_quote = 0
    core_mo_within_2c = 0
    core_mo_same_side_or_inv = 0

    def record_fill(
        outcome: Outcome,
        qty: float,
        px: float,
        is_taker: bool,
        fee: float,
        ts_ns: int,
        cid: str | None,
        intent: OrderIntent,
        off: int,
    ) -> None:
        nonlocal up_bought, dn_bought, up_bought_cost, dn_bought_cost, total_cost
        nonlocal first_fill_t_rel
        if qty <= 0.0:
            return

        prev_dom = sm.dominant_side
        dom_vwap_before = sm.dominant_vwap
        p_fair_up = w.p_fair_up_oracle[off]
        p_fair = p_fair_up if outcome == "Up" else (1.0 - p_fair_up)
        d_bp = w.delta_bp_oracle[off]
        tau = float(w.duration_sec - off)

        is_dir_build = intent == OrderIntent.BUILD
        is_opp_reduce = prev_dom is not None and outcome != prev_dom
        is_underdog = is_dir_build and px < 0.50
        is_mid_pair = (
            is_opp_reduce
            and 0.10 <= px < 0.50
            and (dom_vwap_before + px) < 1.00
        )
        is_late_5m = w.timeframe == "5m" and is_dir_build and tau < 60.0
        is_delta_q5 = is_dir_build and d_bp > delta_thresh

        sm.on_fill(
            outcome=outcome,
            qty=qty,
            price=px,
            is_taker=is_taker,
            ts_ns=ts_ns,
            fee=fee,
            client_order_id=cid,
            intent=intent,
        )

        cost = qty * px
        total_cost += cost
        if outcome == "Up":
            up_bought += qty
            up_bought_cost += cost
        else:
            dn_bought += qty
            dn_bought_cost += cost
        if first_fill_t_rel is None:
            first_fill_t_rel = float(off)

        fills_log.append(
            AnnotatedFill(
                t_match=w.start_sec + off,
                tau=tau,
                outcome=outcome,
                price=px,
                size=qty,
                usdc=cost,
                is_taker=is_taker,
                intent=intent.value,
                p_fair=p_fair,
                delta_bp=d_bp,
                prev_dom=prev_dom,
                dom_vwap_before=dom_vwap_before,
                winner=w.winner,
                is_underdog_build=is_underdog,
                is_mid_pair_lock=is_mid_pair,
                is_late_5m_build=is_late_5m,
                is_delta_q5_build=is_delta_q5,
            )
        )

    def execute_actions(
        actions: list[Action],
        ts_ns: int,
        cur_sec: int,
        off: int,
        b_up: BookTop,
        b_dn: BookTop,
    ) -> bool:
        """Execute production actions; returns True if non-cooldown cancel needs requote."""
        nonlocal order_seq, orders_submitted, sell_orders_submitted, active_ready_sec
        need_requote_eval = False
        for act in actions:
            if isinstance(act, CancelOrder):
                sm.on_order_canceled(act.client_order_id)
                if act.reason in ("requote", "stale_order", "intent_change", "hedge_resize"):
                    need_requote_eval = True
            elif isinstance(act, PlaceMakerBid):
                orders_submitted += 1
                order_seq += 1
                cid = f"M-{w.start_sec}-{order_seq}"
                sm.on_order_acked(
                    client_order_id=cid,
                    outcome=act.outcome,
                    price=act.price,
                    size=act.size,
                    intent=act.intent,
                    ts_ns=ts_ns,
                )
                active_ready_sec = cur_sec + 1
            elif isinstance(act, PlaceTakerBuy):
                orders_submitted += 1
                order_seq += 1
                cid = f"T-{w.start_sec}-{order_seq}"
                sm.on_taker_submitted(cid, ts_ns)
                opp_b = b_up if act.outcome == "Up" else b_dn
                if opp_b.ask > 0.0 and opp_b.ask <= act.max_price + 1e-9:
                    fill_px = opp_b.ask
                    fee = polymarket_taker_fee(act.shares, fill_px, params.taker_fee_theta)
                    record_fill(
                        outcome=act.outcome,
                        qty=act.shares,
                        px=fill_px,
                        is_taker=True,
                        fee=fee,
                        ts_ns=ts_ns,
                        cid=cid,
                        intent=act.intent,
                        off=off,
                    )
                else:
                    sm.on_order_canceled(cid)
            elif isinstance(act, RequestMerge):
                pending_merges.append((cur_sec + MERGE_DELAY_SEC, act.matched_shares))
            else:
                sell_orders_submitted += 1
                raise AssertionError(f"Unexpected non-Buy-Only action: {act!r}")
        return need_requote_eval

    for off in range(w.duration_sec + 1):
        t = w.start_sec + off
        bar = spot_bars[t]
        b_up = w.books_up[off]
        b_dn = w.books_dn[off]

        if pending_merges:
            still_pending: list[tuple[int, float]] = []
            for ready_s, m_sh in pending_merges:
                if t >= ready_s:
                    sm.on_merge_confirmed(m_sh)
                else:
                    still_pending.append((ready_s, m_sh))
            pending_merges = still_pending

        ts_500_ns = (t * 1000 + 500) * NS_PER_MS
        shock_monitor.set_next_trade_count(max(1, bar.trade_count // 2))
        open_actions = sm.on_spot_tick(bar.open, ts_500_ns)
        for act in open_actions:
            if isinstance(act, CancelOrder):
                sm.on_order_canceled(act.client_order_id)

        ts_999_ns = (t * 1000 + 999) * NS_PER_MS
        resting_before_close = sm.active_order
        shock_monitor.set_next_trade_count(bar.trade_count)
        spot_actions = sm.on_spot_tick(bar.close, ts_999_ns)

        canceled_by_com = False
        for act in spot_actions:
            if isinstance(act, CancelOrder):
                canceled_by_com = True
                if (
                    resting_before_close is not None
                    and t >= active_ready_sec
                    and resting_before_close.client_order_id == act.client_order_id
                    and cancel_latency_ms > 0
                ):
                    ret_1s_bps = (
                        ((bar.close - bar.open) / bar.open) * 10_000.0 if bar.open > 0.0 else 0.0
                    )
                    adv_1s = (
                        -ret_1s_bps if resting_before_close.outcome == "Up" else ret_1s_bps
                    )
                    sweep_ms = _deterministic_sweep_time_ms(adv_1s)
                    ord_book = b_up if resting_before_close.outcome == "Up" else b_dn
                    sec_prints = w.prints_by_offset.get(off, {}).get(
                        resting_before_close.outcome, []
                    )
                    print_hit = any(
                        px <= resting_before_close.price + 1e-9 for px, _ in sec_prints
                    )
                    book_drop = ord_book.ask <= resting_before_close.price + 1e-9 or (
                        harsh_bid_drop and ord_book.bid < resting_before_close.price - 1e-9
                    )
                    if cancel_latency_ms >= sweep_ms and (print_hit or book_drop):
                        adverse_inflight_fills += 1
                        record_fill(
                            outcome=resting_before_close.outcome,
                            qty=resting_before_close.size,
                            px=resting_before_close.price,
                            is_taker=False,
                            fee=0.0,
                            ts_ns=ts_999_ns,
                            cid=resting_before_close.client_order_id,
                            intent=resting_before_close.intent,
                            off=off,
                        )
                sm.on_order_canceled(act.client_order_id)

        ts_book_ns = ts_999_ns + 200_000
        active = sm.active_order
        pre_fill_order = active
        if (
            not canceled_by_com
            and active is not None
            and t >= active_ready_sec
            and off < w.duration_sec
        ):
            ord_book = b_up if active.outcome == "Up" else b_dn
            sec_prints = w.prints_by_offset.get(off, {}).get(active.outcome, [])

            avail_print_sh = sum(sz for px, sz in sec_prints if px <= active.price + 1e-9)
            filled_qty = 0.0
            if avail_print_sh > 0.0:
                filled_qty += min(active.size, avail_print_sh)

            rem_after_a = active.size - filled_qty
            crossed = ord_book.ask <= active.price + 1e-9 or (
                harsh_bid_drop and ord_book.bid < active.price - 1e-9
            )
            if rem_after_a > 1e-6 and crossed:
                filled_qty += rem_after_a

            if filled_qty > 0.0:
                record_fill(
                    outcome=active.outcome,
                    qty=filled_qty,
                    px=active.price,
                    is_taker=False,
                    fee=0.0,
                    ts_ns=ts_book_ns,
                    cid=active.client_order_id,
                    intent=active.intent,
                    off=off,
                )

        book_actions = sm.on_book_update(ts_book_ns, b_up, b_dn)
        need_requote = execute_actions(book_actions, ts_book_ns, t, off, b_up, b_dn)
        if need_requote and off < w.duration_sec:
            ts_re_ns = ts_book_ns + 120 * NS_PER_MS
            re_actions = sm.on_book_update(ts_re_ns, b_up, b_dn)
            execute_actions(re_actions, ts_re_ns, t, off, b_up, b_dn)

        if track_behavioral_fit and off in mo_core_by_off:
            post_ord = sm.active_order
            cur_dom = sm.dominant_side
            # Check either resting bid entering second t (which may have just filled on
            # mo-money's exact print!) OR active bid posted/maintained at second t.
            cand_orders = [
                o
                for o in (pre_fill_order, post_ord)
                if o is not None and o.intent == OrderIntent.BUILD
            ]
            for mf in mo_core_by_off[off]:
                core_mo_fills += 1
                same_orders = [o for o in cand_orders if o.outcome == mf.outcome]
                quoted_same = bool(same_orders)
                if quoted_same:
                    core_mo_same_side_quote += 1
                    if any(abs(o.price - mf.price) <= 0.02 + 1e-9 for o in same_orders):
                        core_mo_within_2c += 1
                if quoted_same or cur_dom == mf.outcome:
                    core_mo_same_side_or_inv += 1

    assert sell_orders_submitted == 0, "Buy-Only invariant violated!"
    assert abs((sm.up_shares + sm.merged_shares) - up_bought) < 1e-4
    assert abs((sm.dn_shares + sm.merged_shares) - dn_bought) < 1e-4

    payout = (sm.up_shares if w.winner == "Up" else sm.dn_shares) + sm.merged_shares
    net_pnl = payout - total_cost - sm.total_fees

    net_bought = up_bought - dn_bought
    dom_side: Outcome | None = None
    if net_bought > params.dust_shares:
        dom_side = "Up"
    elif net_bought < -params.dust_shares:
        dom_side = "Down"
    elif up_bought_cost > dn_bought_cost + 1e-6:
        dom_side = "Up"
    elif dn_bought_cost > up_bought_cost + 1e-6:
        dom_side = "Down"

    return WindowRunResult(
        slug=w.slug,
        start_sec=w.start_sec,
        end_sec=w.end_sec,
        winner=w.winner,
        orders_submitted=orders_submitted,
        sell_orders_submitted=sell_orders_submitted,
        maker_fills=sm.maker_fills,
        taker_fills=sm.taker_fills,
        adverse_inflight_fills=adverse_inflight_fills,
        up_bought_shares=up_bought,
        dn_bought_shares=dn_bought,
        total_cost=total_cost,
        total_fees=sm.total_fees,
        merged_shares=sm.merged_shares,
        payout=payout,
        net_pnl=net_pnl,
        flips=sm.flips,
        tp_cycles=sm.tp_cycles,
        open_crosses=sm.shock_monitor.open_crosses,
        dom_side=dom_side,
        first_fill_t_rel=first_fill_t_rel,
        up_vwap=(up_bought_cost / up_bought) if up_bought > 0 else 0.0,
        dn_vwap=(dn_bought_cost / dn_bought) if dn_bought > 0 else 0.0,
        fills=fills_log,
        cancels_by_reason=dict(sm.cancels_by_reason),
        blocked_by_reason=dict(sm.blocked_by_reason),
        core_mo_fills=core_mo_fills,
        core_mo_same_side_quote=core_mo_same_side_quote,
        core_mo_within_2c=core_mo_within_2c,
        core_mo_same_side_or_inv=core_mo_same_side_or_inv,
    )


def run_replay(
    windows: list[WindowMarketData],
    spot_bars: dict[int, SpotBar],
    params: StrategyParams,
    *,
    cancel_latency_ms: int = 120,
    track_behavioral_fit: bool = True,
    harsh_bid_drop: bool = False,
) -> list[WindowRunResult]:
    """Execute the ACTUAL production WindowStateMachine continuously across all windows."""
    if not windows:
        return []

    tf = windows[0].timeframe
    delta_thresh = 1.35 if tf == "5m" else 0.78

    twap_tracker = SpotTwapTracker(window_sec=max(1.0, params.twap_window_sec))
    vol_estimator = RollingSubsampledVolEstimator(
        default_sigma_1m_bps=params.default_sigma_1m_bps,
        lookback_sec=params.vol_lookback_sec,
        sample_sec=params.vol_sample_sec,
        iv_scale=params.vol_iv_scale,
        min_sigma_1m_bps=params.min_sigma_1m_bps,
        max_sigma_1m_bps=params.max_sigma_1m_bps,
    )
    shock_monitor = Binance1sShockMonitor(cross_deadband_bps=params.cross_deadband_bps)

    first_start = windows[0].start_sec
    warmup_from = max(WARMUP_START_EPOCH, first_start - 2100)
    for t in range(warmup_from, first_start):
        bar = spot_bars[t]
        ts_open_ms = t * 1000 + 500
        ts_close_ms = t * 1000 + 999
        twap_tracker.update(bar.open, ts_open_ms)
        vol_estimator.update(bar.open, ts_open_ms)
        shock_monitor.set_next_trade_count(max(1, bar.trade_count // 2))
        shock_monitor.update(bar.open, ts_open_ms, count_open_crosses=False)

        twap_tracker.update(bar.close, ts_close_ms)
        vol_estimator.update(bar.close, ts_close_ms)
        shock_monitor.set_next_trade_count(bar.trade_count)
        shock_monitor.update(bar.close, ts_close_ms, count_open_crosses=False)

    results: list[WindowRunResult] = []
    last_fed_sec = first_start - 1

    for w in windows:
        if w.start_sec > last_fed_sec + 1:
            for t in range(last_fed_sec + 1, w.start_sec):
                bar = spot_bars[t]
                ts_open_ms = t * 1000 + 500
                ts_close_ms = t * 1000 + 999
                twap_tracker.update(bar.open, ts_open_ms)
                vol_estimator.update(bar.open, ts_open_ms)
                shock_monitor.set_next_trade_count(max(1, bar.trade_count // 2))
                shock_monitor.update(bar.open, ts_open_ms, count_open_crosses=False)

                twap_tracker.update(bar.close, ts_close_ms)
                vol_estimator.update(bar.close, ts_close_ms)
                shock_monitor.set_next_trade_count(bar.trade_count)
                shock_monitor.update(bar.close, ts_close_ms, count_open_crosses=False)

        res = _replay_single_window(
            w,
            spot_bars,
            params,
            twap_tracker,
            vol_estimator,
            shock_monitor,
            cancel_latency_ms=cancel_latency_ms,
            track_behavioral_fit=track_behavioral_fit,
            delta_thresh=delta_thresh,
            harsh_bid_drop=harsh_bid_drop,
        )
        results.append(res)
        last_fed_sec = w.end_sec

    return results


# ----------------------------------------------------------------------
# Strategy Config Presets (v2, v3, v4, and Ablations)
# ----------------------------------------------------------------------


def build_presets(
    v4_params: StrategyParams,
) -> dict[str, StrategyParams]:
    is_5m = v4_params.interval_mins == 5

    v2 = v4_params.model_copy(
        update={
            "max_fair_overpay": 0.03,
            "tp_max_opp_price": 0.20,
            "soft_sl_clip_multiple": 100.0,
            "soft_sl_opp_price": 0.60 if is_5m else 0.64,
            "soft_sl_loss_cents": 0.20 if is_5m else 0.26,
            "soft_sl_fair_prob": 0.0,
            "soft_sl_cooldown_sec": 0.0,
            "entry_cutoff_sec": 35.0 if is_5m else 90.0,
            "entry_cutoff_pct": 0.90 if is_5m else 0.90,
            "max_delta_cents_per_bp": 0.0,
            "spot_shock_3000ms_bps": 0.0,
            "activity_burst_ratio_cap": 0.0,
            "early_ramp_sec": 0.0,
            "pullback_throttle_30s_bps": 0.0,
            "tp_min_tau_sec": 0.0,
        }
    )

    v3 = v4_params.model_copy(
        update={
            "max_fair_overpay": 0.03,
            "tp_max_opp_price": 0.06,
            "soft_sl_clip_multiple": 1.0,
            "soft_sl_opp_price": 0.65 if is_5m else 0.70,
            "soft_sl_fair_prob": 0.62 if is_5m else 0.66,
            "entry_cutoff_sec": 35.0 if is_5m else 90.0,
            "entry_cutoff_pct": 0.90 if is_5m else 0.90,
            "max_delta_cents_per_bp": 0.0,
            "spot_shock_3000ms_bps": 0.0,
            "activity_burst_ratio_cap": 0.0,
            "early_ramp_sec": 0.0,
            "pullback_throttle_30s_bps": 0.0,
            "tp_min_tau_sec": 0.0,
        }
    )

    presets: dict[str, StrategyParams] = {
        "v2": v2,
        "v3": v3,
        "v4": v4_params,
        "v4_no_discount": v4_params.model_copy(update={"max_fair_overpay": 0.03}),
        "v4_no_cutoff60": v4_params.model_copy(
            update={
                "entry_cutoff_sec": 35.0 if is_5m else 60.0,
                "entry_cutoff_pct": 0.90 if is_5m else 0.94,
            }
        ),
        "v4_no_delta_cap": v4_params.model_copy(update={"max_delta_cents_per_bp": 0.0}),
        "v4_no_drift3s_burst": v4_params.model_copy(
            update={"spot_shock_3000ms_bps": 0.0, "activity_burst_ratio_cap": 0.0}
        ),
        "v4_no_early_ramp_pullback": v4_params.model_copy(
            update={"early_ramp_sec": 0.0, "pullback_throttle_30s_bps": 0.0}
        ),
        "v4_no_tp_min_tau": v4_params.model_copy(update={"tp_min_tau_sec": 0.0}),
    }
    return presets


# ----------------------------------------------------------------------
# Metrics Aggregation & Behavioral Fit Analysis
# ----------------------------------------------------------------------


def summarize_run(
    results: list[WindowRunResult],
    windows: list[WindowMarketData],
    params: StrategyParams,
) -> dict[str, Any]:
    n = len(results)
    if n == 0:
        return {}

    pnls = [r.net_pnl for r in results]
    total_pnl = sum(pnls)
    total_cost = sum(r.total_cost for r in results)
    total_fees = sum(r.total_fees for r in results)
    roi_pct = (total_pnl / total_cost * 100.0) if total_cost > 0 else 0.0

    # Equity curve max drawdown
    eq = 0.0
    peak = 0.0
    max_dd = 0.0
    for p in pnls:
        eq += p
        if eq > peak:
            peak = eq
        dd = peak - eq
        if dd > max_dd:
            max_dd = dd

    # Per-window Sharpe (mean / std * sqrt(N) -> annualized-free t-stat / Sharpe-per-window)
    mean_p = total_pnl / n
    std_p = statistics.pstdev(pnls) if n > 1 else 0.0
    sharpe_win = (mean_p / std_p) if std_p > 1e-9 else 0.0
    # Annualized Sharpe assuming 288 5m windows/day or 96 15m windows/day
    wins_per_day = 1440.0 / params.interval_mins
    sharpe_daily = sharpe_win * math.sqrt(wins_per_day)

    traded = [r for r in results if (r.maker_fills + r.taker_fills) > 0]
    wins = sum(1 for r in traded if r.net_pnl > 1e-6)
    losses = sum(1 for r in traded if r.net_pnl < -1e-6)
    wr_traded = (wins / len(traded) * 100.0) if traded else 0.0

    maker_fills = sum(r.maker_fills for r in results)
    taker_fills = sum(r.taker_fills for r in results)
    tot_fills = maker_fills + taker_fills
    maker_pct = (maker_fills / tot_fills * 100.0) if tot_fills > 0 else 0.0
    inflight_adv = sum(r.adverse_inflight_fills for r in results)
    merged = sum(r.merged_shares for r in results)
    flips = sum(r.flips for r in results)
    tp_cycles = sum(r.tp_cycles for r in results)
    sells = sum(r.sell_orders_submitted for r in results)
    assert sells == 0

    # Fair-value edge distribution: median(P_twap_bs - P_fill)
    all_edges = [f.p_fair - f.price for r in results for f in r.fills]
    build_edges = [f.p_fair - f.price for r in results for f in r.fills if f.intent == "BUILD"]
    med_edge_all = statistics.median(all_edges) if all_edges else 0.0
    med_edge_build = statistics.median(build_edges) if build_edges else 0.0
    first_ts = [r.first_fill_t_rel for r in traded if r.first_fill_t_rel is not None]
    med_first_t = statistics.median(first_ts) if first_ts else 0.0

    # Aggregate cancels & blocks
    cancels: dict[str, int] = defaultdict(int)
    blocks: dict[str, int] = defaultdict(int)
    for r in results:
        for k, v in r.cancels_by_reason.items():
            cancels[k] += v
        for k, v in r.blocked_by_reason.items():
            blocks[k] += v

    # Behavioral fit vs mo-money
    win_by_slug = {w.slug: w for w in windows}
    mo_traded_w = [w for w in windows if w.mo_total_usdc > 0.0]
    part_rate = (
        sum(1 for r in traded if win_by_slug[r.slug].mo_total_usdc > 0.0) / len(mo_traded_w) * 100.0
        if mo_traded_w
        else 0.0
    )

    both_dir = 0
    agree_dir = 0
    both_mo_win = 0
    agree_mo_win = 0
    for r in results:
        w = win_by_slug[r.slug]
        if r.dom_side is not None and w.mo_dom_side is not None:
            both_dir += 1
            if r.dom_side == w.mo_dom_side:
                agree_dir += 1
            if w.mo_pnl > 0.0:
                both_mo_win += 1
                if r.dom_side == w.mo_dom_side:
                    agree_mo_win += 1

    dir_agree_pct = (agree_dir / both_dir * 100.0) if both_dir > 0 else 0.0
    dir_agree_mowin_pct = (agree_mo_win / both_mo_win * 100.0) if both_mo_win > 0 else 0.0

    tot_core_mo = sum(r.core_mo_fills for r in results)
    tot_core_same_q = sum(r.core_mo_same_side_quote for r in results)
    tot_core_2c = sum(r.core_mo_within_2c for r in results)
    tot_core_same_or_inv = sum(r.core_mo_same_side_or_inv for r in results)

    return {
        "n_windows": n,
        "traded_windows": len(traded),
        "participation_pct": round(part_rate, 2),
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round(wr_traded, 2),
        "total_pnl": round(total_pnl, 2),
        "avg_pnl": round(mean_p, 3),
        "total_cost": round(total_cost, 2),
        "roi_pct": round(roi_pct, 3),
        "max_dd": round(max_dd, 2),
        "pnl_to_dd": round(total_pnl / max_dd, 3) if max_dd > 1e-6 else 0.0,
        "sharpe_win": round(sharpe_win, 4),
        "sharpe_daily": round(sharpe_daily, 3),
        "maker_fills": maker_fills,
        "taker_fills": taker_fills,
        "maker_pct": round(maker_pct, 2),
        "adverse_inflight_fills": inflight_adv,
        "total_fees": round(total_fees, 2),
        "merged_shares": round(merged, 1),
        "flips": flips,
        "tp_cycles": tp_cycles,
        "sell_orders_submitted": sells,
        "med_edge_all_cents": round(med_edge_all * 100.0, 2),
        "med_edge_build_cents": round(med_edge_build * 100.0, 2),
        "med_first_t_rel": round(med_first_t, 1),
        "dir_agree_pct": round(dir_agree_pct, 2),
        "dir_agree_mowin_pct": round(dir_agree_mowin_pct, 2),
        "core_mo_fills": tot_core_mo,
        "core_quote_same_side_pct": (
            round(tot_core_same_q / tot_core_mo * 100.0, 2) if tot_core_mo > 0 else 0.0
        ),
        "core_quote_within_2c_pct": (
            round(tot_core_2c / tot_core_mo * 100.0, 2) if tot_core_mo > 0 else 0.0
        ),
        "core_same_side_or_inv_pct": (
            round(tot_core_same_or_inv / tot_core_mo * 100.0, 2) if tot_core_mo > 0 else 0.0
        ),
        "cancels_by_reason": dict(cancels),
        "blocked_by_reason": dict(blocks),
    }


def summarize_mo_money(
    windows: list[WindowMarketData],
    bot_max_net_shares: float,
    bot_ref_cost: float,
    interval_mins: int,
) -> dict[str, Any]:
    n = len(windows)
    scale = bot_max_net_shares / WHALE_CAP_SHARES
    pnls = [w.mo_pnl for w in windows]
    total_pnl = sum(pnls)
    total_cost = sum(w.mo_total_usdc for w in windows)
    roi_pct = (total_pnl / total_cost * 100.0) if total_cost > 0 else 0.0

    eq = 0.0
    peak = 0.0
    max_dd = 0.0
    for p in pnls:
        eq += p
        if eq > peak:
            peak = eq
        dd = peak - eq
        if dd > max_dd:
            max_dd = dd

    mean_p = total_pnl / n if n > 0 else 0.0
    std_p = statistics.pstdev(pnls) if n > 1 else 0.0
    sharpe_win = (mean_p / std_p) if std_p > 1e-9 else 0.0
    sharpe_daily = sharpe_win * math.sqrt(1440.0 / interval_mins)

    traded = [w for w in windows if w.mo_total_usdc > 0.0]
    wins = sum(1 for w in traded if w.mo_pnl > 1e-6)
    losses = sum(1 for w in traded if w.mo_pnl < -1e-6)
    all_edges = [f.p_fair - f.price for w in windows for f in w.mo_fills]
    core_edges = [
        f.p_fair - f.price
        for w in windows
        for f in w.mo_fills
        if 0.50 <= f.price <= 0.92 and f.intent == "MO_BUILD"
    ]
    first_ts = [
        float(w.mo_fills[0].t_match - w.start_sec) for w in traded if w.mo_fills
    ]

    return {
        "n_windows": n,
        "traded_windows": len(traded),
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round(wins / len(traded) * 100.0, 2) if traded else 0.0,
        "raw_total_pnl": round(total_pnl, 2),
        "raw_total_cost": round(total_cost, 2),
        "raw_max_dd": round(max_dd, 2),
        "roi_pct": round(roi_pct, 3),
        "cap_scale": scale,
        "cap_norm_pnl": round(total_pnl * scale, 2),
        "cap_norm_cost": round(total_cost * scale, 2),
        "cap_norm_max_dd": round(max_dd * scale, 2),
        "cost_norm_pnl_vs_v4": round((roi_pct / 100.0) * bot_ref_cost, 2),
        "sharpe_win": round(sharpe_win, 4),
        "sharpe_daily": round(sharpe_daily, 3),
        "total_fills": sum(len(w.mo_fills) for w in windows),
        "med_edge_all_cents": round(statistics.median(all_edges) * 100.0, 2) if all_edges else 0.0,
        "med_edge_core_cents": (
            round(statistics.median(core_edges) * 100.0, 2) if core_edges else 0.0
        ),
        "med_first_t_rel": round(statistics.median(first_ts), 1) if first_ts else 0.0,
    }


def compute_leak_rejection_matrix(
    windows: list[WindowMarketData],
    runs_by_ver: dict[str, list[WindowRunResult]],
    bot_cap_shares: float,
) -> dict[str, Any]:
    """Compute exact 4-regime whale-leak exposure, rejection %, and window PnL saved."""
    scale = bot_cap_shares / WHALE_CAP_SHARES
    regimes = [
        ("underdog", "is_underdog_build", "<0.50 Constant-Vol Underdog Buys"),
        ("mid_pair_lock", "is_mid_pair_lock", "0.10-0.50 Mid-Price Pair Locks"),
        ("late_5m", "is_late_5m_build", "tau < 60s 5m Late Builds"),
        ("delta_q5", "is_delta_q5_build", "Delta Q5 (>1.35 5m / >0.78 15m)"),
    ]
    out: dict[str, Any] = {}
    res_map = {ver: {r.slug: r for r in res} for ver, res in runs_by_ver.items()}

    for key, attr, label in regimes:
        mo_fills = [f for w in windows for f in w.mo_fills if getattr(f, attr)]
        mo_usdc = sum(f.usdc for f in mo_fills)
        mo_tot_usdc = sum(w.mo_total_usdc for w in windows)
        mo_usdc_share = (mo_usdc / mo_tot_usdc * 100.0) if mo_tot_usdc > 0 else 0.0
        mo_standalone_pnl = sum(
            f.size * ((1.0 if f.outcome == f.winner else 0.0) - f.price) for f in mo_fills
        )
        leak_windows = [w for w in windows if w.mo_leak_flags[key]]
        mo_win_pnl_raw = sum(w.mo_pnl for w in leak_windows)
        mo_win_pnl_norm = mo_win_pnl_raw * scale

        ver_stats: dict[str, Any] = {}
        for ver, res in runs_by_ver.items():
            bot_leak_fills = [f for r in res for f in r.fills if getattr(f, attr)]
            bot_leak_usdc = sum(f.usdc for f in bot_leak_fills)
            bot_tot_usdc = sum(r.total_cost for r in res)
            bot_leak_share = (bot_leak_usdc / bot_tot_usdc * 100.0) if bot_tot_usdc > 0 else 0.0
            bot_leak_fill_pnl = sum(
                f.size * ((1.0 if f.outcome == f.winner else 0.0) - f.price)
                for f in bot_leak_fills
            )
            rej_pct = (
                max(0.0, (1.0 - bot_leak_share / mo_usdc_share) * 100.0)
                if mo_usdc_share > 1e-9
                else 100.0
            )
            bot_on_leak_wins_pnl = sum(res_map[ver][w.slug].net_pnl for w in leak_windows)
            ver_stats[ver] = {
                "bot_leak_fills": len(bot_leak_fills),
                "bot_leak_usdc": round(bot_leak_usdc, 2),
                "bot_leak_usdc_share_pct": round(bot_leak_share, 3),
                "rejection_rate_pct": round(rej_pct, 2),
                "bot_leak_standalone_pnl": round(bot_leak_fill_pnl, 2),
                "bot_pnl_on_leak_windows": round(bot_on_leak_wins_pnl, 2),
                "pnl_saved_vs_mo_norm": round(bot_on_leak_wins_pnl - mo_win_pnl_norm, 2),
            }

        out[key] = {
            "label": label,
            "leak_windows": len(leak_windows),
            "mo_leak_fills": len(mo_fills),
            "mo_leak_usdc": round(mo_usdc, 2),
            "mo_leak_usdc_share_pct": round(mo_usdc_share, 3),
            "mo_leak_standalone_pnl_raw": round(mo_standalone_pnl, 2),
            "mo_leak_standalone_pnl_norm": round(mo_standalone_pnl * scale, 2),
            "mo_pnl_on_leak_windows_raw": round(mo_win_pnl_raw, 2),
            "mo_pnl_on_leak_windows_norm": round(mo_win_pnl_norm, 2),
            "versions": ver_stats,
        }
    return out


# ----------------------------------------------------------------------
# Experiment 3: Disciplined IS (12h) / OOS (6.25h) Parameter Sweep
# ----------------------------------------------------------------------


# Global worker state for fast multiprocessing across IS sweep candidates
_G_SPOT_BARS: dict[int, SpotBar] = {}
_G_WINDOWS_IS: list[WindowMarketData] = []


def _init_worker(spot_bars: dict[int, SpotBar], windows_is: list[WindowMarketData]) -> None:
    global _G_SPOT_BARS, _G_WINDOWS_IS
    _G_SPOT_BARS = spot_bars
    _G_WINDOWS_IS = windows_is


def _eval_candidate_is(payload: tuple[str, dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    name, base_dict, overrides = payload
    params = StrategyParams.model_validate({**base_dict, **overrides})
    res = run_replay(
        _G_WINDOWS_IS,
        _G_SPOT_BARS,
        params,
        cancel_latency_ms=120,
        track_behavioral_fit=True,
    )
    summary = summarize_run(res, _G_WINDOWS_IS, params)
    # Composite IS objective: balances Sharpe, ROI, drawdown discipline, and whale-core fit
    # Requires >= 45% participation so trivial ultra-tight over-filters cannot win
    part = summary["participation_pct"]
    part_penalty = 0.0 if part >= 45.0 else (45.0 - part) * 0.15
    score = (
        summary["sharpe_daily"] * 1.0
        + summary["roi_pct"] * 0.25
        + min(3.0, summary["pnl_to_dd"]) * 0.40
        + (summary["core_same_side_or_inv_pct"] / 100.0) * 0.50
        - part_penalty
    )
    return {
        "name": name,
        "overrides": overrides,
        "is_score": round(score, 4),
        "is_summary": summary,
    }


def run_is_oos_sweep(
    tf: str,
    windows_all: list[WindowMarketData],
    spot_bars: dict[int, SpotBar],
    v4_params: StrategyParams,
) -> dict[str, Any]:
    windows_is = [w for w in windows_all if w.start_sec < OOS_SPLIT_EPOCH]
    windows_oos = [w for w in windows_all if w.start_sec >= OOS_SPLIT_EPOCH]
    base_dict = v4_params.model_dump()
    is_5m = tf == "5m"

    # 1. Marginal 1D sweeps across every required parameter axis
    overpay_vals = [-0.02, -0.01, 0.00, 0.01, 0.02]
    delta_vals = [0.0, 1.10, 1.35, 1.65] if is_5m else [0.0, 0.65, 0.78, 1.00]
    ramp_vals = [0.0, 45.0, 60.0, 90.0] if is_5m else [0.0, 90.0, 120.0, 180.0]
    drift3s_vals = [0.0, 2.5, 3.0, 4.5] if is_5m else [0.0, 4.0, 5.0, 7.0]
    tp_vals = [0.04, 0.06, 0.08]
    sl_pairs = (
        [
            ("tight", 0.62, 0.20),
            ("v4_def", 0.65, 0.24),
            ("wide", 0.68, 0.28),
            ("very_wide", 0.72, 0.32),
        ]
        if is_5m
        else [
            ("tight", 0.66, 0.28),
            ("v4_def", 0.70, 0.32),
            ("wide", 0.74, 0.36),
            ("very_wide", 0.78, 0.40),
        ]
    )

    marginal_jobs: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for v in overpay_vals:
        marginal_jobs.append((f"1d_overpay={v:+.2f}", base_dict, {"max_fair_overpay": v}))
    for v in delta_vals:
        marginal_jobs.append((f"1d_delta={v:.2f}", base_dict, {"max_delta_cents_per_bp": v}))
    for v in ramp_vals:
        marginal_jobs.append((f"1d_ramp={int(v)}", base_dict, {"early_ramp_sec": v}))
    for v in drift3s_vals:
        marginal_jobs.append((f"1d_drift3s={v:.1f}", base_dict, {"spot_shock_3000ms_bps": v}))
    for v in tp_vals:
        marginal_jobs.append((f"1d_tp={v:.2f}", base_dict, {"tp_max_opp_price": v}))
    for lbl, opp_p, loss_c in sl_pairs:
        marginal_jobs.append(
            (
                f"1d_sl={lbl}({opp_p:.2f}/{loss_c:.2f})",
                base_dict,
                {"soft_sl_opp_price": opp_p, "soft_sl_loss_cents": loss_c},
            )
        )

    n_workers = min(8, os.cpu_count() or 4)
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(spot_bars, windows_is),
    ) as pool:
        marginal_results = list(pool.map(_eval_candidate_is, marginal_jobs))

        # Select top-2 values per axis on IS for a clean, disciplined joint cross-grid (<= 96 runs)
        def top_k(prefix: str, k: int) -> list[dict[str, Any]]:
            sub = [r for r in marginal_results if r["name"].startswith(prefix)]
            sub.sort(key=lambda x: x["is_score"], reverse=True)
            return [x["overrides"] for x in sub[:k]]

        top_overpay = top_k("1d_overpay=", 3)
        top_delta = top_k("1d_delta=", 2)
        top_ramp = top_k("1d_ramp=", 2)
        top_drift = top_k("1d_drift3s=", 2)
        top_sl = top_k("1d_sl=", 2)
        top_tp = top_k("1d_tp=", 2)

        # Build deduplicated joint grid (3 * 2 * 2 * 2 * 2 * 2 = 96 candidates)
        joint_jobs: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        seen_keys: set[str] = set()
        idx = 0
        for o1 in top_overpay:
            for o2 in top_delta:
                for o3 in top_ramp:
                    for o4 in top_drift:
                        for o5 in top_sl:
                            for o6 in top_tp:
                                merged = {**o1, **o2, **o3, **o4, **o5, **o6}
                                key = json.dumps(merged, sort_keys=True)
                                if key in seen_keys:
                                    continue
                                seen_keys.add(key)
                                idx += 1
                                joint_jobs.append((f"grid_{idx:03d}", base_dict, merged))

        # Ensure exact v4 default is also inside joint evaluation pool with canonical 7-key dict
        v4_canonical = {
            "max_fair_overpay": v4_params.max_fair_overpay,
            "max_delta_cents_per_bp": v4_params.max_delta_cents_per_bp,
            "early_ramp_sec": v4_params.early_ramp_sec,
            "spot_shock_3000ms_bps": v4_params.spot_shock_3000ms_bps,
            "soft_sl_opp_price": v4_params.soft_sl_opp_price,
            "soft_sl_loss_cents": v4_params.soft_sl_loss_cents,
            "tp_max_opp_price": v4_params.tp_max_opp_price,
        }
        v4_key = json.dumps(v4_canonical, sort_keys=True)
        if v4_key not in seen_keys:
            joint_jobs.append(("grid_v4_default", base_dict, v4_canonical))

        joint_results = list(pool.map(_eval_candidate_is, joint_jobs))

    # Neighbor-stability robustness score on IS: average of candidate IS score and its
    # 1-coordinate Hamming neighbors in the joint grid (rejects single-point spikes!)
    def hamming_dist(a: dict[str, Any], b: dict[str, Any]) -> int:
        keys = set(a) | set(b)
        return sum(1 for k in keys if a.get(k) != b.get(k))

    for cand in joint_results:
        ov = cand["overrides"]
        neighbors = [
            other["is_score"]
            for other in joint_results
            if hamming_dist(ov, other["overrides"]) <= 1
        ]
        cand["is_robust_score"] = round(
            0.5 * cand["is_score"] + 0.5 * (sum(neighbors) / len(neighbors)),
            4,
        )
        cand["n_neighbors"] = len(neighbors)

    joint_results.sort(key=lambda x: x["is_robust_score"], reverse=True)

    # Strictly evaluate default v4 AND top-3 IS-robust candidates on OOS + Full 18.25h
    top_cands = joint_results[:3]
    oos_evals: list[dict[str, Any]] = []

    def eval_full_split(label: str, overrides: dict[str, Any]) -> dict[str, Any]:
        p = StrategyParams.model_validate({**base_dict, **overrides})
        full_res = run_replay(windows_all, spot_bars, p, cancel_latency_ms=120)
        is_res = [r for r in full_res if r.start_sec < OOS_SPLIT_EPOCH]
        oos_res = [r for r in full_res if r.start_sec >= OOS_SPLIT_EPOCH]
        mir_res = [
            r for r in full_res if MIRROR_START_EPOCH <= r.start_sec < MIRROR_END_EPOCH
        ]
        return {
            "label": label,
            "overrides": overrides,
            "is": summarize_run(is_res, windows_is, p),
            "oos": summarize_run(oos_res, windows_oos, p),
            "mirror": summarize_run(
                mir_res,
                [w for w in windows_all if MIRROR_START_EPOCH <= w.start_sec < MIRROR_END_EPOCH],
                p,
            ),
            "full": summarize_run(full_res, windows_all, p),
        }

    v4_eval = eval_full_split("v4_default", {})
    for rank, cand in enumerate(top_cands, start=1):
        ev = eval_full_split(f"is_top{rank}_{cand['name']}", cand["overrides"])
        ev["is_score"] = cand["is_score"]
        ev["is_robust_score"] = cand["is_robust_score"]
        oos_evals.append(ev)

    mo_is = summarize_mo_money(
        windows_is, v4_params.max_net_shares, v4_eval["is"]["total_cost"], v4_params.interval_mins
    )
    mo_oos = summarize_mo_money(
        windows_oos,
        v4_params.max_net_shares,
        v4_eval["oos"]["total_cost"],
        v4_params.interval_mins,
    )

    return {
        "marginal_1d_is": marginal_results,
        "joint_grid_count": len(joint_results),
        "v4_default": v4_eval,
        "top_is_candidates": oos_evals,
        "mo_money_is": mo_is,
        "mo_money_oos": mo_oos,
    }


# ----------------------------------------------------------------------
# Smoking-Gun Window Side-by-Side Extractor
# ----------------------------------------------------------------------


def extract_smoking_guns(
    windows_5m: list[WindowMarketData],
    windows_15m: list[WindowMarketData],
    runs_5m: dict[str, list[WindowRunResult]],
    runs_15m: dict[str, list[WindowRunResult]],
) -> list[dict[str, Any]]:
    w_map = {w.slug: w for w in (windows_5m + windows_15m)}
    r_map: dict[str, dict[str, WindowRunResult]] = {}
    for ver in ("v2", "v3", "v4"):
        r_map[ver] = {r.slug: r for r in (runs_5m[ver] + runs_15m[ver])}

    rows: list[dict[str, Any]] = []
    for slug in SMOKING_GUN_SLUGS:
        w = w_map[slug]
        cap = 100.0 if w.timeframe == "5m" else 500.0
        scale = cap / WHALE_CAP_SHARES
        mo_edges = [f.p_fair - f.price for f in w.mo_fills]
        entry: dict[str, Any] = {
            "slug": slug,
            "timeframe": w.timeframe,
            "start_utc": fmt_hm(w.start_sec),
            "winner": w.winner,
            "mo_money": {
                "first_t": (w.mo_fills[0].t_match - w.start_sec) if w.mo_fills else None,
                "up_sh": round(w.mo_up_shares, 1),
                "dn_sh": round(w.mo_dn_shares, 1),
                "up_vwap": round(w.mo_up_cost / w.mo_up_shares, 3) if w.mo_up_shares > 0 else 0.0,
                "dn_vwap": round(w.mo_dn_cost / w.mo_dn_shares, 3) if w.mo_dn_shares > 0 else 0.0,
                "avg_edge_c": round(sum(mo_edges) / len(mo_edges) * 100.0, 2) if mo_edges else 0.0,
                "raw_pnl": round(w.mo_pnl, 2),
                "cap_norm_pnl": round(w.mo_pnl * scale, 2),
            },
        }
        for ver in ("v2", "v3", "v4"):
            r = r_map[ver][slug]
            edges = [f.p_fair - f.price for f in r.fills]
            entry[ver] = {
                "first_t": r.first_fill_t_rel,
                "up_sh": round(r.up_bought_shares, 1),
                "dn_sh": round(r.dn_bought_shares, 1),
                "up_vwap": round(r.up_vwap, 3),
                "dn_vwap": round(r.dn_vwap, 3),
                "avg_edge_c": round(sum(edges) / len(edges) * 100.0, 2) if edges else 0.0,
                "maker_fills": r.maker_fills,
                "taker_fills": r.taker_fills,
                "flips": r.flips,
                "tp_cycles": r.tp_cycles,
                "fees": round(r.total_fees, 2),
                "pnl": round(r.net_pnl, 2),
            }
        rows.append(entry)
    return rows


# ----------------------------------------------------------------------
# Main Orchestrator
# ----------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Real-data replay & whale-fit backtest for poly-mm"
    )
    parser.add_argument(
        "--spot-file",
        type=Path,
        default=Path("/tmp/fp_backtest/binance_BTCUSDT_1s_full.json"),
    )
    parser.add_argument(
        "--gamma-file",
        type=Path,
        default=Path("/tmp/fp_w1/gamma_markets.json"),
    )
    parser.add_argument(
        "--activity-dir",
        type=Path,
        default=Path("/tmp/fp_w1"),
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("/tmp/fp_backtest/results.json"),
    )
    args = parser.parse_args()

    t0_wall = time.perf_counter()
    print("[1/5] Loading 18.25h Binance 1s klines + Gamma resolutions + 3-whale fills...")
    spot_bars = load_spot_bars(args.spot_file)
    wins_5m, wins_15m, audit = _build_window_datasets(spot_bars, args.gamma_file, args.activity_dir)
    print(
        f"      Loaded {audit['binance_1s_bars']} Binance 1s bars | "
        f"5m={audit['windows_5m']}w ({audit['windows_5m_is']} IS/{audit['windows_5m_oos']} OOS) | "
        f"15m={audit['windows_15m']}w "
        f"({audit['windows_15m_is']} IS/{audit['windows_15m_oos']} OOS)"
    )

    v4_5m = load_params(REPO_ROOT / "config/btc_5m_paper.json")
    v4_15m = load_params(REPO_ROOT / "config/btc_15m.json")

    exp1: dict[str, Any] = {}
    exp2: dict[str, Any] = {}
    exp3: dict[str, Any] = {}
    core_runs: dict[str, dict[str, list[WindowRunResult]]] = {"5m": {}, "15m": {}}

    print("[2/5] Running Experiment 1 (v2/v3/v4, feature ablations & 0/120/500ms latency tests)...")
    for tf, windows, v4_p in (("5m", wins_5m, v4_5m), ("15m", wins_15m, v4_15m)):
        presets = build_presets(v4_p)
        mir_wins = [w for w in windows if MIRROR_START_EPOCH <= w.start_sec < MIRROR_END_EPOCH]
        tf_runs: dict[str, Any] = {}
        tf_latency: dict[str, Any] = {}

        for name, p in presets.items():
            res_full = run_replay(windows, spot_bars, p, cancel_latency_ms=120)
            res_mir = [
                r for r in res_full if MIRROR_START_EPOCH <= r.start_sec < MIRROR_END_EPOCH
            ]
            tf_runs[name] = {
                "full": summarize_run(res_full, windows, p),
                "mirror": summarize_run(res_mir, mir_wins, p),
            }
            if name in ("v2", "v3", "v4"):
                core_runs[tf][name] = res_full

        # Cancel-latency sensitivity across 0ms, 120ms, 500ms for v2, v3, v4
        for lat_ms in (0, 120, 500):
            tf_latency[str(lat_ms)] = {}
            for ver in ("v2", "v3", "v4"):
                p = presets[ver]
                res_lat = run_replay(windows, spot_bars, p, cancel_latency_ms=lat_ms)
                tf_latency[str(lat_ms)][ver] = summarize_run(res_lat, windows, p)

        # Harsh 1c bid-wiggle stress test (Condition b includes bid < our_price even when ask > bid)
        tf_harsh: dict[str, Any] = {}
        for ver in ("v2", "v3", "v4"):
            p = presets[ver]
            res_h = run_replay(
                windows, spot_bars, p, cancel_latency_ms=120, harsh_bid_drop=True
            )
            tf_harsh[ver] = summarize_run(res_h, windows, p)

        mo_full = summarize_mo_money(
            windows, v4_p.max_net_shares, tf_runs["v4"]["full"]["total_cost"], v4_p.interval_mins
        )
        mo_mir = summarize_mo_money(
            mir_wins,
            v4_p.max_net_shares,
            tf_runs["v4"]["mirror"]["total_cost"],
            v4_p.interval_mins,
        )

        exp1[tf] = {
            "presets": tf_runs,
            "latency_sensitivity": tf_latency,
            "harsh_bid_drop_stress": tf_harsh,
            "mo_money_full": mo_full,
            "mo_money_mirror": mo_mir,
        }

        print(f"\n  --- Experiment 1 Headline ({tf.upper()}, 120ms cancel RTT, Full 18.25h) ---")
        for k in ("v2", "v3", "v4"):
            s = tf_runs[k]["full"]
            print(
                f"    {k:4s}: PnL=${s['total_pnl']:+8.2f} | ROI={s['roi_pct']:+6.2f}% | "
                f"DD=${s['max_dd']:6.2f} | ShD={s['sharpe_daily']:+5.2f} | "
                f"WR={s['win_rate_pct']:5.1f}% ({s['traded_windows']}w) | "
                f"Mak={s['maker_pct']:5.1f}% | Flips={s['flips']:3d} | Fees=${s['total_fees']:5.2f}"
            )
        print(
            f"    mo  : Raw=${mo_full['raw_total_pnl']:+8.2f} | "
            f"CapNorm=${mo_full['cap_norm_pnl']:+7.2f} | "
            f"ROI={mo_full['roi_pct']:+6.2f}% | ShD={mo_full['sharpe_daily']:+5.2f}"
        )

    print("\n[3/5] Running Experiment 2 (Behavioral Fit, Whale-Leak Matrix & 5 Smoking Guns)...")
    for tf, windows, v4_p in (("5m", wins_5m, v4_5m), ("15m", wins_15m, v4_15m)):
        exp2[tf] = {
            "leak_rejection_matrix": compute_leak_rejection_matrix(
                windows, core_runs[tf], v4_p.max_net_shares
            )
        }
    smoking_guns = extract_smoking_guns(wins_5m, wins_15m, core_runs["5m"], core_runs["15m"])
    exp2["smoking_guns"] = smoking_guns

    print("[4/5] Running Experiment 3 (Strict 12h IS / 6.25h OOS Parameter Sweep)...")
    for tf, windows, v4_p in (("5m", wins_5m, v4_5m), ("15m", wins_15m, v4_15m)):
        t_sw = time.perf_counter()
        exp3[tf] = run_is_oos_sweep(tf, windows, spot_bars, v4_p)
        top1 = exp3[tf]["top_is_candidates"][0]
        v4_ev = exp3[tf]["v4_default"]
        print(
            f"  [{tf.upper()} sweep {exp3[tf]['joint_grid_count']} joint + 1D in "
            f"{time.perf_counter() - t_sw:.1f}s]"
        )
        print(
            f"    v4_def  IS=${v4_ev['is']['total_pnl']:+7.2f} ({v4_ev['is']['roi_pct']:+5.2f}%) "
            f"| OOS=${v4_ev['oos']['total_pnl']:+7.2f} ({v4_ev['oos']['roi_pct']:+5.2f}%)"
        )
        print(
            f"    IS_Top1 IS=${top1['is']['total_pnl']:+7.2f} ({top1['is']['roi_pct']:+5.2f}%) "
            f"| OOS=${top1['oos']['total_pnl']:+7.2f} ({top1['oos']['roi_pct']:+5.2f}%) "
            f"| ov={top1['overrides']}"
        )

    print("[5/5] Saving verified results JSON...")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_utc": datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "dataset_audit": audit,
        "experiment_1": exp1,
        "experiment_2": exp2,
        "experiment_3": exp3,
    }
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Done in {time.perf_counter() - t0_wall:.1f}s -> {args.out_json}")


if __name__ == "__main__":
    main()
