#!/usr/bin/env python3
"""BTC 5m Lower-Cost Intra-Window Timing Lab ([0.50, 0.88]) Across 460+ Real Polymarket Windows.

100% Zero-Binance, strictly causal Polymarket L1 CLOB quantitative lab investigating whether
lower-cost (0.50-0.86) intra-window entry timing strategies achieve better Win/Loss R:R than
the high-cost baseline (`A3_pure_taker_tp04` at [0.88, 0.96]) while surviving multi-session
OOS (5 chronological sessions across Nov 29-30 & expanded Dec 7) and (0,0)s -> (5,5)s CLOB
latency sweeps under both `strict` and `bid_clear` fill models.

Experiments:
  1. Complete 2D (t_rel x price_band) Net Edge & R:R surface (0s..270s x 0.50..0.96),
     for both Taker (after exact 0.05*p*(1-p) dynamic fee) and Maker (set-and-forget).
  2. Head-to-head screening & champion audit of L0 Baseline + 6 low-cost archetypes:
       - L0: Current live baseline A3_pure_taker_tp04 ([0.88, 0.96], t>=120s, TP<=0.04)
       - L1: Early Clean Breakout (t in [15, 120]s, [0.65, 0.85], Maker & Taker)
       - L2: Confirmation-then-Pullback Dip-Buy (Maker dip, Taker dip, Taker rebound)
       - L3: Cross-Horizon (BTC 15m & 60m CLOB) Aligned Low-Cost 5m ([0.55, 0.85])
       - L4: Lower-Cost Entry + Aggressive Profit-Lock / Early Exit (TP 0.04..0.18 vs Hold)
       - L5: Two-Stage Cost-Averaging (add_lower pullback & early+confirm split entry)
       - L6: Opening-Second ([0, 30]s) Momentum Jump / Prev-Window Reversal & Continuation
  3. Robustness gates: 5-session OOS, (0,0)/(1,1)/(2,3)/(5,5)s strict & bid_clear latency sweeps,
     27-neighbor local plateau %, 5,000-draw bootstrap 95% CI & P(ROI > 0), and portfolio blend.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import random
import sqlite3
import statistics
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from typing import Literal

Outcome = Literal["Up", "Down"]
FillMode = Literal["strict", "bid_clear"]
CancelMode = Literal["sticky", "set_and_forget", "defensive"]
EntryMode = Literal["maker", "taker"]
TPMode = Literal["maker", "taker"]
StrategyKind = Literal[
    "standard",
    "pullback_maker",
    "pullback_taker_dip",
    "pullback_taker_rebound",
    "two_stage_pullback_maker",
    "two_stage_pullback_taker",
    "two_stage_confirm",
    "open_jump",
    "prev_reversal",
    "prev_continuation",
]

NOV_DB_PATHS: tuple[tuple[str, Path], ...] = (
    (
        "look-20261128T111220Z",
        Path(
            "/Users/elysioneins/orca/workspaces/predict/predict/data/live_series/"
            "look-20261128T111220Z.sqlite3"
        ),
    ),
    (
        "macmini-20261129T1218Z-tape",
        Path(
            "/Users/elysioneins/orca/workspaces/predict/predict/data/live_series/"
            "macmini-20261129T1218Z-tape.sqlite3"
        ),
    ),
    (
        "macmini-v41-inc-20261129T1424Z",
        Path(
            "/Users/elysioneins/orca/workspaces/predict/predict/data/live_series/"
            "macmini-v41-inc-20261129T1424Z.sqlite3"
        ),
    ),
    (
        "macmini-tonight-20261129T1710Z",
        Path(
            "/Users/elysioneins/orca/workspaces/predict/predict/data/live_series/"
            "macmini-tonight-20261129T1710Z.sqlite3"
        ),
    ),
    (
        "macmini-overnight-20261130T0037Z",
        Path(
            "/Users/elysioneins/orca/workspaces/predict/predict/data/live_series/"
            "macmini-overnight-20261130T0037Z.sqlite3"
        ),
    ),
    (
        "reactive_paper_slim-20261130T0225Z",
        Path(
            "/Users/elysioneins/orca/workspaces/predict/predict/data/research/"
            "macmini-20261130-non-almach/reactive_paper_slim.sqlite3"
        ),
    ),
    (
        "fresh_audit-20261130T1040Z",
        Path(
            "/Users/elysioneins/orca/workspaces/predict/predict/data/research/"
            "macmini-20261130-v316/fresh_audit.sqlite3"
        ),
    ),
)

DEC7_DB_PATH = Path(
    "/Users/elysioneins/.gemini/antigravity-cli/brain/"
    "7ff9596d-40d0-4f7a-b2a0-6f9e5de7e87a/scratch/gcp_live_latest.db"
)

SESSIONS: tuple[str, ...] = (
    "S1_Nov29_AM",
    "S2_Nov29_PM",
    "S3_Nov30",
    "S4_Dec7_AM",
    "S5_Dec7_PM",
)

LATENCY_SWEEP: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (1.0, 1.0),
    (2.0, 3.0),
    (5.0, 5.0),
)

T_SURFACE_BINS: tuple[tuple[float, float], ...] = (
    (0.0, 30.0),
    (30.0, 60.0),
    (60.0, 90.0),
    (90.0, 120.0),
    (120.0, 180.0),
    (180.0, 240.0),
    (240.0, 270.0),
)

P_SURFACE_BINS: tuple[tuple[float, float], ...] = (
    (0.50, 0.58),
    (0.58, 0.66),
    (0.66, 0.74),
    (0.74, 0.82),
    (0.82, 0.88),
    (0.88, 0.96),
)

MAKER_REBATE_RATE = 0.0025  # 0.25% sensitivity only; conservative baseline uses 0.0
TAKER_FEE_THETA = 0.05  # Polymarket 5m dynamic taker fee: shares * 0.05 * p * (1 - p)


@dataclass(frozen=True, slots=True)
class Tick:
    """Single 1s Polymarket L1 snapshot + strictly causal book-native features."""

    t_rel: float
    tau: float
    up_bid: float
    up_ask: float
    dn_bid: float
    dn_ask: float
    vol_15s: float
    range_15s: float
    abs_move_15s: float
    lead_flips: int
    up_peak_bid: float
    dn_peak_bid: float
    # Simultaneous causal HTF Polymarket CLOB L1 snapshots (t_htf <= abs_t):
    p15_up_mid: float | None
    p15_spread: float | None
    p15_vol_30s: float | None
    p60_up_mid: float | None
    p60_spread: float | None


@dataclass(frozen=True, slots=True)
class MarketWindow:
    """One deduplicated resolved Polymarket BTC 5m window (100% Zero-Binance)."""

    window_id: str
    start_epoch: int
    session: str
    source_db: str
    winner: Outcome
    sub_idx_in_15m: int
    has_15m: bool
    has_60m: bool
    prev_winner: Outcome | None  # Strictly causal: settled window at start_epoch - 300
    prev_flips: int | None
    ticks: tuple[Tick, ...]


@dataclass(frozen=True, slots=True)
class LowCostParams:
    """Unified <=12-parameter spec covering L0 baseline and L1-L6 low-cost archetypes."""

    name: str = "base"
    archetype: str = "L0"
    kind: StrategyKind = "standard"
    entry_mode: EntryMode = "taker"

    # Timing window [entry_start_sec, entry_end_sec] & expiry cutoff
    entry_start_sec: float = 120.0
    entry_end_sec: float = 240.0
    entry_cutoff_sec: float = 60.0

    # Price band & passive shading
    entry_min_price: float = 0.88
    entry_max_price: float = 0.96
    bid_offset_ticks: int = 0
    cancel_mode: CancelMode = "sticky"
    lazy_requote_ticks: int = 4
    min_order_rest_sec: float = 8.0

    # Book-native quality filters
    max_spread: float = 0.03
    min_lead_hold_sec: float = 0.0
    max_lead_flips: int = 1  # -1 = disabled
    max_book_vol_15s: float = 0.0
    max_abs_move_15s: float = 0.0

    # L2 Pullback / Dip-Buy params
    confirm_peak: float = 0.84
    dip_cents: float = 0.06
    rebound_cents: float = 0.02

    # L3 Cross-Horizon (15m / 60m) Polymarket CLOB alignment
    require_15m_align: bool = False
    min_15m_fav_mid: float = 0.70
    max_15m_spread: float = 0.04
    only_15m_sub_idx: int = -1
    require_60m_align: bool = False
    min_60m_fav_mid: float = 0.65

    # L4 / Shared Profit-Lock (TP_LOCK)
    tp_mode: TPMode = "maker"
    tp_max_opp_price: float = 0.04  # 0.0 disables TP_LOCK
    tp_min_margin: float = 0.03
    tp_min_tau_sec: float = 25.0

    # L5 Two-Stage Cost-Averaging / Confirmation Split
    stage1_frac: float = 0.5
    stage2_drop_cents: float = 0.06
    stage2_start_sec: float = 120.0
    stage2_min_px: float = 0.62
    stage2_max_px: float = 0.96

    # L6 Opening-Second Momentum / Prev-Window params
    open_jump_delta: float = 0.05
    require_open_agree: bool = False
    prev_flips_max: int = -1  # -1 = disabled; 0 = only after 0-flip clean prior window

    # Fixed venue invariants (not tuned)
    window_max_shares: float = 10.0
    taker_slip_cap: float = 0.04
    taker_fee_theta: float = TAKER_FEE_THETA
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


@dataclass(slots=True)
class WindowOutcome:
    window_id: str
    session: str
    traded: bool
    winner: Outcome
    up_shares: float
    dn_shares: float
    merged_shares: float
    primary_entry_cost: float
    primary_entry_shares: float
    total_cost: float
    maker_notional: float
    total_fees: float
    payout: float
    net_pnl: float
    net_pnl_with_rebate: float
    maker_fills: int
    taker_fills: int
    build_maker_fills: int
    build_adverse_inflight: int
    tp_locks: int
    stage2_fills: int
    cancels: int
    po_rejects: int
    taker_rejects: int


@dataclass(frozen=True, slots=True)
class Metrics:
    label: str
    submit_lat: float
    cancel_lat: float
    fill_mode: FillMode
    n_windows: int
    n_traded: int
    wins: int
    losses: int
    wr_pct: float
    avg_entry_px: float
    avg_win_pnl: float
    avg_loss_pnl: float
    realized_rr: float  # avg_win_pnl / avg_loss_pnl (e.g. 0.058 => 1:17.2)
    implied_rr: float  # (1 - avg_entry_px) / avg_entry_px
    total_cost: float
    total_fees: float
    total_pnl: float
    roi_pct: float
    roi_rebate_pct: float
    max_dd: float
    sharpe: float
    maker_pct: float
    adverse_inflight_pct: float
    tp_locks: int
    stage2_fills: int


def _round_down_tick(px: float, tick: float = 0.01) -> float:
    return round(math.floor(px / tick + 1e-9) * tick, 4)


def _round_up_tick(px: float, tick: float = 0.01) -> float:
    return round(math.ceil(px / tick - 1e-9) * tick, 4)


def _taker_fee(shares: float, px: float, theta: float = TAKER_FEE_THETA) -> float:
    return shares * theta * px * (1.0 - px)


def _book_for_side(tk: Tick, side: Outcome) -> tuple[float, float]:
    return (tk.up_bid, tk.up_ask) if side == "Up" else (tk.dn_bid, tk.dn_ask)


def _opp_side(side: Outcome) -> Outcome:
    return "Down" if side == "Up" else "Up"


def _post_only_bid(bid: float, ask: float, offset_ticks: int, tick: float) -> float | None:
    if bid <= 0.0 or ask <= tick:
        return None
    raw = _round_down_tick(bid, tick) - offset_ticks * tick
    cap = _round_down_tick(ask - tick, tick)
    px = round(min(raw, cap), 4)
    return px if px >= tick else None


def fmt_rr(rr: float) -> str:
    """Format Win/Loss R:R cleanly as '1:17.2' (for <1) or '1.25:1' (for >=1)."""
    if rr <= 1e-9:
        return "N/A"
    if rr < 1.0:
        return f"1:{1.0 / rr:.1f}"
    return f"{rr:.2f}:1"


def classify_session(start_epoch: int) -> str:
    """Assign each window to 1 of 5 chronological independent sessions."""
    dt = datetime.fromtimestamp(start_epoch, UTC)
    if dt.month == 11 and dt.day == 29 and dt.hour < 16:
        return "S1_Nov29_AM"
    if dt.month == 11 and dt.day == 29 and dt.hour >= 16:
        return "S2_Nov29_PM"
    if dt.month == 11 and dt.day == 30:
        return "S3_Nov30"
    if dt.month == 12 and dt.day == 6:
        return "S4_Dec7_AM"  # Dec 6 17:10-23:55 UTC = Dec 7 01:10-07:55 BJ
    return "S5_Dec7_PM"  # Dec 7 00:00-06:25 UTC = Dec 7 08:00-14:25 BJ


def _build_htf_index(
    raw_htf: dict[int, list[tuple[float, float, float, float, float]]],
    vol_window_sec: float = 30.0,
) -> dict[int, tuple[list[float], list[float], list[float], list[float]]]:
    """Precompute strictly causal HTF mid, spread, and trailing volatility."""
    idx: dict[int, tuple[list[float], list[float], list[float], list[float]]] = {}
    for ep, rows in raw_htf.items():
        ts_list: list[float] = []
        mid_list: list[float] = []
        spr_list: list[float] = []
        vol_list: list[float] = []
        diffs: deque[tuple[float, float]] = deque()
        prev_mid: float | None = None
        for t_rel, ub, ua, db, da in rows:
            abs_t = ep + t_rel
            up_mid = 0.5 * (ub + ua)
            spr = (
                max(0.0, ua - ub)
                if (0.0 < ub < 1.0 and 0.0 < ua < 1.0)
                else max(0.0, da - db)
            )
            if prev_mid is not None:
                diffs.append((abs_t, up_mid - prev_mid))
            prev_mid = up_mid
            while diffs and abs_t - diffs[0][0] > vol_window_sec:
                diffs.popleft()
            vol = statistics.pstdev([d[1] for d in diffs]) if len(diffs) >= 3 else 0.0
            ts_list.append(abs_t)
            mid_list.append(up_mid)
            spr_list.append(spr)
            vol_list.append(vol)
        idx[ep] = (ts_list, mid_list, spr_list, vol_list)
    return idx


def _lookup_htf(
    idx: dict[int, tuple[list[float], list[float], list[float], list[float]]],
    abs_t: float,
    period_sec: int,
    max_stale_sec: float = 15.0,
) -> tuple[float | None, float | None, float | None]:
    """Strictly causal lookup of simultaneous HTF Polymarket CLOB snapshot (t_htf <= abs_t)."""
    ep = (int(abs_t) // period_sec) * period_sec
    rec = idx.get(ep)
    if rec is None:
        return None, None, None
    ts_list, mid_list, spr_list, vol_list = rec
    pos = bisect.bisect_right(ts_list, abs_t) - 1
    if pos < 0 or abs_t - ts_list[pos] > max_stale_sec:
        return None, None, None
    return mid_list[pos], spr_list[pos], vol_list[pos]


def _precompute_ticks(
    start_epoch: int,
    raw_ticks: list[tuple[float, float, float, float, float]],
    idx_15m: dict[int, tuple[list[float], list[float], list[float], list[float]]],
    idx_60m: dict[int, tuple[list[float], list[float], list[float], list[float]]],
    lead_deadband: float = 0.04,
) -> tuple[Tick, ...]:
    """Attach strictly causal trailing book-native and HTF features to every tick."""
    out: list[Tick] = []
    mids_15: deque[tuple[float, float]] = deque()
    diffs_15: deque[tuple[float, float]] = deque()
    prev_mid: float | None = None
    last_lead: Outcome | None = None
    lead_flips = 0
    up_peak_bid = 0.0
    dn_peak_bid = 0.0

    for t_rel, ub, ua, db, da in raw_ticks:
        up_mid = 0.5 * (ub + ua)
        dn_mid = 0.5 * (db + da)
        if prev_mid is not None:
            diffs_15.append((t_rel, up_mid - prev_mid))
        prev_mid = up_mid
        mids_15.append((t_rel, up_mid))

        while mids_15 and t_rel - mids_15[0][0] > 15.0:
            mids_15.popleft()
        while diffs_15 and t_rel - diffs_15[0][0] > 15.0:
            diffs_15.popleft()

        vol_15 = statistics.pstdev([d[1] for d in diffs_15]) if len(diffs_15) >= 3 else 0.0
        m_vals = [m[1] for m in mids_15]
        range_15 = max(m_vals) - min(m_vals) if m_vals else 0.0
        abs_move_15 = abs(up_mid - mids_15[0][1]) if mids_15 else 0.0

        if ub > up_peak_bid and ub < 1.0:
            up_peak_bid = ub
        if db > dn_peak_bid and db < 1.0:
            dn_peak_bid = db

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

        abs_t = start_epoch + t_rel
        p15_mid, p15_spr, p15_vol = _lookup_htf(idx_15m, abs_t, 900, max_stale_sec=12.0)
        p60_mid, p60_spr, _ = _lookup_htf(idx_60m, abs_t, 3600, max_stale_sec=30.0)
        out.append(
            Tick(
                t_rel=t_rel,
                tau=max(0.0, 300.0 - t_rel),
                up_bid=ub,
                up_ask=ua,
                dn_bid=db,
                dn_ask=da,
                vol_15s=vol_15,
                range_15s=range_15,
                abs_move_15s=abs_move_15,
                lead_flips=lead_flips,
                up_peak_bid=up_peak_bid,
                dn_peak_bid=dn_peak_bid,
                p15_up_mid=p15_mid,
                p15_spread=p15_spr,
                p15_vol_30s=p15_vol,
                p60_up_mid=p60_mid,
                p60_spread=p60_spr,
            )
        )
    return tuple(out)


def load_all_datasets() -> tuple[list[MarketWindow], dict[str, dict[str, int]]]:
    """Load and deduplicate ALL BTC 5m, 15m, and 60m Polymarket 1s CLOB archives."""
    raw_5m: dict[int, tuple[str, Outcome, str, list[tuple[float, float, float, float, float]]]] = {}
    raw_15m: dict[int, list[tuple[float, float, float, float, float]]] = {}
    raw_60m: dict[int, list[tuple[float, float, float, float, float]]] = {}
    inventory: dict[str, dict[str, int]] = {}

    for label, db_path in NOV_DB_PATHS:
        if not db_path.exists():
            inventory[label] = {"btc5_resolved": 0, "btc15_tape": 0, "btc60_tape": 0}
            continue
        con = sqlite3.connect(str(db_path))
        cur = con.cursor()
        counts = {"btc5_resolved": 0, "btc15_tape": 0, "btc60_tape": 0}
        for horizon in (5, 15):
            wins: dict[str, tuple[int, int, Outcome | None]] = {}
            for slug, s_ep, e_ep, up_won in cur.execute(
                "SELECT slug, start_epoch, end_epoch, up_won FROM windows "
                "WHERE symbol='BTC' AND horizon_min=?",
                (horizon,),
            ):
                winner: Outcome | None = (
                    None if up_won is None else ("Up" if int(up_won) == 1 else "Down")
                )
                wins[slug] = (int(s_ep), int(e_ep), winner)

            tmap: dict[str, list[tuple[float, float, float, float, float]]] = defaultdict(list)
            for slug, ts, yb, ya, nb, na in cur.execute(
                "SELECT slug, ts, yes_bid, yes_ask, no_bid, no_ask FROM decision_tape "
                "WHERE symbol='BTC' AND horizon_min=? ORDER BY ts",
                (horizon,),
            ):
                meta = wins.get(slug)
                if meta is None:
                    continue
                s_ep, e_ep, winner = meta
                if horizon == 5 and winner is None:
                    continue
                dur = float(e_ep - s_ep)
                t_rel = float(ts) - float(s_ep)
                if t_rel < 0.0 or t_rel > dur + 1.0:
                    continue
                if yb is None and ya is None and nb is None and na is None:
                    continue
                tmap[slug].append(
                    (
                        t_rel,
                        0.0 if yb is None else float(yb),
                        1.0 if ya is None else float(ya),
                        0.0 if nb is None else float(nb),
                        1.0 if na is None else float(na),
                    )
                )

            for slug, (s_ep, _, winner) in wins.items():
                tks = tmap.get(slug, [])
                if len(tks) < 20:
                    continue
                if horizon == 5:
                    if winner is None:
                        continue
                    counts["btc5_resolved"] += 1
                    prev = raw_5m.get(s_ep)
                    if prev is None or len(tks) > len(prev[3]):
                        raw_5m[s_ep] = (slug, winner, label, tks)
                else:
                    counts["btc15_tape"] += 1
                    prev15 = raw_15m.get(s_ep)
                    if prev15 is None or len(tks) > len(prev15):
                        raw_15m[s_ep] = tks
        con.close()
        inventory[label] = counts

    # Load upgraded Dec 7 gcp_live_latest.db (5m, 15m, and 60m)
    dec_counts = {"btc5_resolved": 0, "btc15_tape": 0, "btc60_tape": 0}
    if DEC7_DB_PATH.exists():
        con = sqlite3.connect(str(DEC7_DB_PATH))
        cur = con.cursor()
        wr5: dict[str, Outcome] = {}
        for cid, winner in cur.execute(
            "SELECT condition_id, winner FROM window_results "
            "WHERE symbol='BTC' AND interval_mins=5 AND winner IN ('Up', 'Down')"
        ):
            wr5[str(cid)] = "Up" if winner == "Up" else "Down"

        for horizon in (5, 15, 60):
            # Group by (window_start_sec, strategy_id) to prevent multi-strategy duplicate ticks
            tmap_dec: dict[
                tuple[int, str], list[tuple[float, float, float, float, float]]
            ] = defaultdict(list)
            cid_map: dict[tuple[int, str], str] = {}
            for ws, sid, cid, t_rel, ub, ua, db, da in cur.execute(
                "SELECT window_start_sec, strategy_id, condition_id, t_rel, "
                "up_bid, up_ask, dn_bid, dn_ask "
                "FROM market_tape WHERE symbol='BTC' AND interval_mins=? "
                "ORDER BY window_start_sec, strategy_id, t_rel",
                (horizon,),
            ):
                if ub is None and ua is None and db is None and da is None:
                    continue
                key = (int(ws), str(sid))
                cid_map[key] = str(cid)
                tmap_dec[key].append(
                    (
                        float(t_rel),
                        0.0 if ub is None else float(ub),
                        1.0 if ua is None else float(ua),
                        0.0 if db is None else float(db),
                        1.0 if da is None else float(da),
                    )
                )

            # Deduplicate per window_start_sec keeping the richest single-strategy tick stream
            best_by_ws: dict[int, tuple[str, list[tuple[float, float, float, float, float]]]] = {}
            for (ws_i, _sid), tks in tmap_dec.items():
                if len(tks) < 20:
                    continue
                cid = cid_map[(ws_i, _sid)]
                if horizon == 5 and cid not in wr5:
                    continue
                prev_b = best_by_ws.get(ws_i)
                if prev_b is None or len(tks) > len(prev_b[1]):
                    best_by_ws[ws_i] = (cid, tks)

            for ws_i, (cid, tks) in best_by_ws.items():
                if horizon == 5:
                    winner = wr5[cid]
                    dec_counts["btc5_resolved"] += 1
                    prev5 = raw_5m.get(ws_i)
                    if prev5 is None or len(tks) > len(prev5[3]):
                        raw_5m[ws_i] = (f"dec7-5m-{ws_i}", winner, "gcp_live_latest.db", tks)
                elif horizon == 15:
                    dec_counts["btc15_tape"] += 1
                    prev15 = raw_15m.get(ws_i)
                    if prev15 is None or len(tks) > len(prev15):
                        raw_15m[ws_i] = tks
                else:
                    dec_counts["btc60_tape"] += 1
                    prev60 = raw_60m.get(ws_i)
                    if prev60 is None or len(tks) > len(prev60):
                        raw_60m[ws_i] = tks
        con.close()
    inventory["gcp_live_latest.db"] = dec_counts

    idx_15m = _build_htf_index(raw_15m, vol_window_sec=30.0)
    idx_60m = _build_htf_index(raw_60m, vol_window_sec=60.0)

    # First build ticks per epoch so prev_winner & prev_flips are strictly causal from s_ep - 300
    pre_meta: dict[int, tuple[Outcome, int]] = {}
    windows: list[MarketWindow] = []
    for s_ep in sorted(raw_5m):
        slug, winner, src_db, raw_tks = raw_5m[s_ep]
        ep15 = (s_ep // 900) * 900
        ep60 = (s_ep // 3600) * 3600
        sub_idx = (s_ep - ep15) // 300
        ticks = _precompute_ticks(s_ep, raw_tks, idx_15m, idx_60m)
        prev_info = pre_meta.get(s_ep - 300)
        prev_win = prev_info[0] if prev_info is not None else None
        prev_flips = prev_info[1] if prev_info is not None else None
        pre_meta[s_ep] = (winner, ticks[-1].lead_flips if ticks else 0)
        windows.append(
            MarketWindow(
                window_id=slug,
                start_epoch=s_ep,
                session=classify_session(s_ep),
                source_db=src_db,
                winner=winner,
                sub_idx_in_15m=int(sub_idx),
                has_15m=(ep15 in idx_15m),
                has_60m=(ep60 in idx_60m),
                prev_winner=prev_win,
                prev_flips=prev_flips,
                ticks=ticks,
            )
        )
    return windows, inventory


def compute_2d_edge_surface(
    windows: list[MarketWindow],
    max_spread: float = 0.04,
    lat_sec: float = 2.0,
) -> list[dict[str, object]]:
    """Experiment 1: Complete 2D (t_rel x price_band) Net Edge & R:R surface.

    Measures first-touch per window per cell for:
      - Taker (0s instant & 2s causal capped-FAK) after exact 0.05*p*(1-p) dynamic fee
      - Maker (set-and-forget post-only bid at 2s submit latency, strict fill)
    """
    rows: list[dict[str, object]] = []
    for t_lo, t_hi in T_SURFACE_BINS:
        for p_lo, p_hi in P_SURFACE_BINS:
            hi_inc = p_hi >= 0.959

            tk0_pxs: list[float] = []
            tk0_fees: list[float] = []
            tk0_wins = 0

            tk2_pxs: list[float] = []
            tk2_fees: list[float] = []
            tk2_wins = 0

            mk_posted = 0
            mk_pxs: list[float] = []
            mk_wins = 0

            for w in windows:
                # 1. Taker first touch in cell
                t_touch_idx: int | None = None
                t_touch_side: Outcome = "Up"
                t_touch_ask = 0.0
                for idx, tk in enumerate(w.ticks):
                    if tk.t_rel < t_lo - 1e-9:
                        continue
                    if tk.t_rel >= t_hi - 1e-9:
                        break
                    side: Outcome = "Up" if tk.up_bid >= tk.dn_bid else "Down"
                    bid, ask = _book_for_side(tk, side)
                    if bid <= 0.0 or ask >= 1.0 or ask - bid > max_spread + 1e-9:
                        continue
                    in_band = (
                        (p_lo - 1e-9 <= ask <= p_hi + 1e-9)
                        if hi_inc
                        else (p_lo - 1e-9 <= ask < p_hi - 1e-9)
                    )
                    if in_band:
                        t_touch_idx = idx
                        t_touch_side = side
                        t_touch_ask = ask
                        break

                if t_touch_idx is not None:
                    fee0 = _taker_fee(1.0, t_touch_ask)
                    tk0_pxs.append(t_touch_ask)
                    tk0_fees.append(fee0)
                    if t_touch_side == w.winner:
                        tk0_wins += 1

                    # Causal 2s delayed FAK execution (slip_cap = 0.04)
                    exec_t = w.ticks[t_touch_idx].t_rel + lat_sec
                    max_px = min(0.99, _round_up_tick(t_touch_ask + 0.04))
                    for tk2 in w.ticks[t_touch_idx:]:
                        if tk2.t_rel >= exec_t - 1e-9:
                            _, ask2 = _book_for_side(tk2, t_touch_side)
                            if 0.0 < ask2 <= max_px + 1e-9 and ask2 < 1.0:
                                tk2_pxs.append(ask2)
                                tk2_fees.append(_taker_fee(1.0, ask2))
                                if t_touch_side == w.winner:
                                    tk2_wins += 1
                            break

                # 2. Maker first touch in cell (post-only bid, set-and-forget, strict fill @ 2s)
                m_touch_idx: int | None = None
                m_side: Outcome = "Up"
                m_limit = 0.0
                for idx, tk in enumerate(w.ticks):
                    if tk.t_rel < t_lo - 1e-9:
                        continue
                    if tk.t_rel >= t_hi - 1e-9:
                        break
                    side = "Up" if tk.up_bid >= tk.dn_bid else "Down"
                    bid, ask = _book_for_side(tk, side)
                    if bid <= 0.0 or ask >= 1.0 or ask - bid > max_spread + 1e-9:
                        continue
                    in_band = (
                        (p_lo - 1e-9 <= bid <= p_hi + 1e-9)
                        if hi_inc
                        else (p_lo - 1e-9 <= bid < p_hi - 1e-9)
                    )
                    if in_band:
                        peg = _post_only_bid(bid, ask, 0, 0.01)
                        if peg is not None:
                            m_touch_idx = idx
                            m_side = side
                            m_limit = peg
                            break

                if m_touch_idx is not None:
                    mk_posted += 1
                    live_t = w.ticks[m_touch_idx].t_rel + lat_sec
                    accepted = False
                    for tk_m in w.ticks[m_touch_idx:]:
                        if tk_m.t_rel < live_t - 1e-9:
                            continue
                        _, m_ask = _book_for_side(tk_m, m_side)
                        if not accepted:
                            if m_ask <= m_limit + 1e-9:
                                break  # Post-Only cross-reject on arrival
                            accepted = True
                            continue
                        if 0.0 < m_ask <= m_limit + 1e-9:
                            mk_pxs.append(m_limit)
                            if m_side == w.winner:
                                mk_wins += 1
                            break

            def _summ(pxs: list[float], fees: list[float], wins: int) -> dict[str, float]:
                n = len(pxs)
                if n == 0:
                    return {
                        "n": 0,
                        "wr": 0.0,
                        "avg_px": 0.0,
                        "avg_fee_c": 0.0,
                        "net_edge_c": 0.0,
                        "roi_pct": 0.0,
                        "rr": 0.0,
                        "z": 0.0,
                    }
                avg_px = sum(pxs) / n
                avg_fee = sum(fees) / n if fees else 0.0
                wr = wins / n
                edge = wr - avg_px - avg_fee
                cost = sum(pxs)
                pnl = wins - cost - sum(fees)
                roi = (pnl / cost * 100.0) if cost > 1e-9 else 0.0
                denom = avg_px + avg_fee
                rr = (1.0 - denom) / denom if denom > 0 else 0.0
                se = math.sqrt(max(1e-6, wr * (1.0 - wr)) / n)
                z = edge / se if se > 1e-9 else 0.0
                return {
                    "n": n,
                    "wr": wr * 100.0,
                    "avg_px": avg_px,
                    "avg_fee_c": avg_fee * 100.0,
                    "net_edge_c": edge * 100.0,
                    "roi_pct": roi,
                    "rr": rr,
                    "z": z,
                }

            rows.append(
                {
                    "t_bin": f"[{int(t_lo)},{int(t_hi)})",
                    "p_bin": f"[{p_lo:.2f},{p_hi:.2f}{']' if hi_inc else ')'}",
                    "taker_0s": _summ(tk0_pxs, tk0_fees, tk0_wins),
                    "taker_2s": _summ(tk2_pxs, tk2_fees, tk2_wins),
                    "maker_2s": {**_summ(mk_pxs, [], mk_wins), "posted": mk_posted},
                }
            )
    return rows


def compute_prev_window_stats(windows: list[MarketWindow]) -> dict[str, object]:
    """First-principles diagnostic on serial autocorrelation between consecutive 5m windows."""
    pairs = [w for w in windows if w.prev_winner is not None]
    n = len(pairs)
    same = sum(1 for w in pairs if w.winner == w.prev_winner)
    rev = n - same
    clean_prev = [w for w in pairs if w.prev_flips == 0]
    chop_prev = [w for w in pairs if (w.prev_flips or 0) >= 1]
    return {
        "n_pairs": n,
        "continuation_pct": (same / n * 100.0) if n else 0.0,
        "reversal_pct": (rev / n * 100.0) if n else 0.0,
        "clean_prev_n": len(clean_prev),
        "clean_prev_cont_pct": (
            sum(1 for w in clean_prev if w.winner == w.prev_winner) / len(clean_prev) * 100.0
            if clean_prev
            else 0.0
        ),
        "chop_prev_n": len(chop_prev),
        "chop_prev_cont_pct": (
            sum(1 for w in chop_prev if w.winner == w.prev_winner) / len(chop_prev) * 100.0
            if chop_prev
            else 0.0
        ),
    }


def simulate_window(
    window: MarketWindow,
    params: LowCostParams,
    submit_lat: float = 0.0,
    cancel_lat: float = 0.0,
    fill_mode: FillMode = "strict",
) -> WindowOutcome:
    """Strictly causal 1s replay supporting L0 + all 6 low-cost archetypes (L1-L6)."""
    up_sh = 0.0
    dn_sh = 0.0
    up_cost = 0.0
    dn_cost = 0.0
    primary_entry_cost = 0.0
    primary_entry_shares = 0.0
    maker_notional = 0.0
    total_fees = 0.0

    active: _ActiveOrder | None = None
    pending_taker: _PendingTaker | None = None

    maker_fills = 0
    taker_fills = 0
    build_maker_fills = 0
    build_adverse_inflight = 0
    tp_locks = 0
    stage2_fills = 0
    cancels = 0
    po_rejects = 0
    taker_rejects = 0

    stage1_done = False
    stage2_done = False
    stage1_side: Outcome | None = None
    stage1_px: float | None = None
    merged_exited = False
    set_and_forget_posted = False

    # Favorite hold timer
    hold_side: Outcome | None = None
    hold_since_t: float | None = None

    # L2 Pullback causal state
    confirm_side: Outcome | None = None
    confirm_peak_val = 0.0
    trough_after_confirm = 1.0
    dip_seen = False

    # L6 Opening reference mid (strictly first valid tick <= 5s)
    open_up_mid: float | None = None

    is_two_stage = params.kind in (
        "two_stage_pullback_maker",
        "two_stage_pullback_taker",
        "two_stage_confirm",
    )
    clip1_sz = round(
        params.window_max_shares * (params.stage1_frac if is_two_stage else 1.0), 6
    )
    clip2_sz = round(params.window_max_shares - clip1_sz, 6)
    effective_end_t = min(params.entry_end_sec, 300.0 - params.entry_cutoff_sec)

    def _dom_state() -> tuple[Outcome | None, float, float]:
        net_up = up_sh - dn_sh
        if net_up > 1e-6:
            return "Up", net_up, (up_cost / up_sh) if up_sh > 1e-9 else 0.0
        if net_up < -1e-6:
            return "Down", -net_up, (dn_cost / dn_sh) if dn_sh > 1e-9 else 0.0
        return None, 0.0, 0.0

    def _request_cancel(now_t: float) -> None:
        nonlocal cancels
        if active is not None and active.cancel_req_t is None:
            active.cancel_req_t = now_t
            active.cancel_eff_t = max(now_t + cancel_lat, active.live_t + cancel_lat)
            cancels += 1

    def _submit_maker(now_t: float, side: Outcome, px: float, size: float, intent: str) -> None:
        nonlocal active
        active = _ActiveOrder(
            side=side,
            limit_px=px,
            size=size,
            intent=intent,
            submit_t=now_t,
            live_t=now_t + submit_lat,
        )

    def _record_fill(
        side: Outcome,
        px: float,
        sz: float,
        intent: str,
        is_taker: bool,
        adverse: bool = False,
    ) -> None:
        nonlocal up_sh, dn_sh, up_cost, dn_cost, primary_entry_cost, primary_entry_shares
        nonlocal maker_notional, total_fees, maker_fills, taker_fills, build_maker_fills
        nonlocal build_adverse_inflight, tp_locks, stage2_fills
        nonlocal stage1_done, stage2_done, stage1_side, stage1_px, merged_exited

        if side == "Up":
            up_sh += sz
            up_cost += sz * px
        else:
            dn_sh += sz
            dn_cost += sz * px

        if is_taker:
            total_fees += _taker_fee(sz, px, params.taker_fee_theta)
            taker_fills += 1
        else:
            maker_notional += sz * px
            maker_fills += 1

        if intent == "BUILD1":
            primary_entry_cost += sz * px
            primary_entry_shares += sz
            stage1_done = True
            stage1_side = side
            stage1_px = px
            if not is_taker:
                build_maker_fills += 1
                if adverse:
                    build_adverse_inflight += 1
        elif intent == "BUILD2":
            primary_entry_cost += sz * px
            primary_entry_shares += sz
            stage2_done = True
            stage2_fills += 1
            if not is_taker:
                build_maker_fills += 1
                if adverse:
                    build_adverse_inflight += 1
        elif intent == "TP_LOCK":
            tp_locks += 1
            merged_exited = True

    def _submit_taker(
        now_t: float,
        side: Outcome,
        ask: float,
        sz: float,
        intent: str,
        max_px_override: float = 0.0,
    ) -> None:
        nonlocal pending_taker
        max_px = (
            max_px_override
            if max_px_override > 0.0
            else min(0.99, _round_up_tick(ask + params.taker_slip_cap, params.tick_size))
        )
        if submit_lat <= 1e-9:
            _record_fill(side, ask, sz, intent, is_taker=True)
        else:
            pending_taker = _PendingTaker(
                side=side,
                shares=sz,
                max_px=max_px,
                intent=intent,
                submit_t=now_t,
                exec_t=now_t + submit_lat,
            )

    def _book_ok_for_entry(tk: Tick, side: Outcome, bid: float, ask: float) -> bool:
        if bid <= 0.0 or ask >= 1.0:
            return False
        if ask - bid > params.max_spread + 1e-9:
            return False
        if params.max_lead_flips >= 0 and tk.lead_flips > params.max_lead_flips:
            return False
        if params.max_book_vol_15s > 0.0 and tk.vol_15s > params.max_book_vol_15s + 1e-9:
            return False
        if params.max_abs_move_15s > 0.0 and tk.abs_move_15s > params.max_abs_move_15s + 1e-9:
            return False
        if params.only_15m_sub_idx >= 0 and window.sub_idx_in_15m != params.only_15m_sub_idx:
            return False
        if params.require_15m_align:
            if tk.p15_up_mid is None or tk.p15_spread is None:
                return False
            if tk.p15_spread > params.max_15m_spread + 1e-9:
                return False
            fav_15m = tk.p15_up_mid if side == "Up" else (1.0 - tk.p15_up_mid)
            if fav_15m < params.min_15m_fav_mid - 1e-9:
                return False
        if params.require_60m_align:
            if tk.p60_up_mid is None:
                return False
            fav_60m = tk.p60_up_mid if side == "Up" else (1.0 - tk.p60_up_mid)
            if fav_60m < params.min_60m_fav_mid - 1e-9:
                return False
        return True

    for tk in window.ticks:
        now_t = tk.t_rel

        if open_up_mid is None and now_t <= 5.0 and 0.0 < tk.up_bid < tk.up_ask < 1.0:
            open_up_mid = 0.5 * (tk.up_bid + tk.up_ask)

        # --- STEP A1: Causal Resting Maker Lifecycle ---
        if active is not None:
            o_bid, o_ask = _book_for_side(tk, active.side)
            if not active.accepted and now_t >= active.live_t - 1e-9:
                if o_ask <= active.limit_px + 1e-9:
                    po_rejects += 1
                    active = None
                else:
                    active.accepted = True

            if active is not None and active.accepted:
                if active.cancel_eff_t is not None and now_t >= active.cancel_eff_t - 1e-9:
                    active = None
                else:
                    if fill_mode == "strict":
                        filled = 0.0 < o_ask <= active.limit_px + 1e-9
                    else:
                        filled = (0.0 < o_ask <= active.limit_px + 1e-9) or (
                            0.0 < o_bid < active.limit_px - 1e-9
                        )
                    if filled:
                        _record_fill(
                            active.side,
                            active.limit_px,
                            active.size,
                            active.intent,
                            is_taker=False,
                            adverse=(active.cancel_req_t is not None),
                        )
                        active = None

        # --- STEP A2: Causal Pending Taker FAK Execution ---
        if pending_taker is not None and now_t >= pending_taker.exec_t - 1e-9:
            _, t_ask = _book_for_side(tk, pending_taker.side)
            if 0.0 < t_ask <= pending_taker.max_px + 1e-9 and t_ask < 1.0:
                _record_fill(
                    pending_taker.side, t_ask, pending_taker.shares, pending_taker.intent, True
                )
            else:
                taker_rejects += 1
            pending_taker = None

        # --- STEP B: Update Book-Native Favorite Hold Timer & L2 Confirmation State ---
        fav_side: Outcome = "Up" if tk.up_bid >= tk.dn_bid else "Down"
        fav_bid, fav_ask = _book_for_side(tk, fav_side)
        fav_ref = fav_ask if params.entry_mode == "taker" else fav_bid
        if fav_ref >= params.entry_min_price - 1e-9:
            if hold_side == fav_side:
                if hold_since_t is None:
                    hold_since_t = now_t
            else:
                hold_side = fav_side
                hold_since_t = now_t
        else:
            hold_side = None
            hold_since_t = None

        if params.kind in ("pullback_maker", "pullback_taker_dip", "pullback_taker_rebound"):
            if (
                confirm_side is None
                and now_t >= params.entry_start_sec - 1e-9
                and now_t <= effective_end_t + 1e-9
                and fav_bid >= params.confirm_peak - 1e-9
                and (params.max_lead_flips < 0 or tk.lead_flips <= params.max_lead_flips)
                and (fav_ask - fav_bid <= params.max_spread + 1e-9)
            ):
                confirm_side = fav_side
                confirm_peak_val = fav_bid
                trough_after_confirm = fav_ask
            elif confirm_side is not None:
                c_bid, c_ask = _book_for_side(tk, confirm_side)
                if c_bid > confirm_peak_val and not dip_seen:
                    confirm_peak_val = c_bid
                if 0.0 < c_ask < trough_after_confirm:
                    trough_after_confirm = c_ask
                if c_ask <= confirm_peak_val - params.dip_cents + 1e-9:
                    dip_seen = True

        # --- STEP C: Position Management (TP_LOCK + L5 Stage-2 Scaling) ---
        dom, net_qty, dom_vwap = _dom_state()
        if dom is not None and net_qty > 1e-6:
            opp = _opp_side(dom)
            opp_bid, opp_ask = _book_for_side(tk, opp)
            opp_peg = _post_only_bid(opp_bid, opp_ask, 0, params.tick_size)

            # Clause C1: TP_LOCK (Maker or Taker Buy-Opposite + Instant Merge)
            if (
                params.tp_max_opp_price > 0.0
                and tk.tau >= params.tp_min_tau_sec - 1e-9
                and not merged_exited
            ):
                if params.tp_mode == "taker":
                    if 0.0 < opp_ask <= params.tp_max_opp_price + 1e-9 and opp_ask < 1.0:
                        opp_fee_1 = _taker_fee(1.0, opp_ask, params.taker_fee_theta)
                        if 1.0 - (dom_vwap + opp_ask + opp_fee_1) >= params.tp_min_margin - 1e-9:
                            if active is not None:
                                _request_cancel(now_t)
                            if pending_taker is None:
                                cap_tp = min(
                                    0.99,
                                    min(
                                        params.tp_max_opp_price + 0.02,
                                        1.0 - dom_vwap - params.tp_min_margin,
                                    ),
                                )
                                _submit_taker(now_t, opp, opp_ask, net_qty, "TP_LOCK", cap_tp)
                            continue
                else:
                    if (
                        opp_peg is not None
                        and opp_peg <= params.tp_max_opp_price + 1e-9
                        and (1.0 - (dom_vwap + opp_peg)) >= params.tp_min_margin - 1e-9
                    ):
                        if active is not None and active.intent != "TP_LOCK":
                            _request_cancel(now_t)
                        elif active is None and pending_taker is None:
                            _submit_maker(now_t, opp, opp_peg, net_qty, "TP_LOCK")
                        continue

            if active is not None and active.intent == "TP_LOCK":
                if active.cancel_req_t is None and now_t - active.submit_t >= 4.0:
                    _request_cancel(now_t)

            # Clause C2: L5 Two-Stage Second Clip on SAME Side
            if (
                is_two_stage
                and stage1_done
                and not stage2_done
                and not merged_exited
                and stage1_side is not None
                and stage1_px is not None
                and tk.tau >= params.entry_cutoff_sec - 1e-9
                and active is None
                and pending_taker is None
            ):
                s_bid, s_ask = _book_for_side(tk, stage1_side)
                if params.kind == "two_stage_pullback_maker":
                    target_px = _round_down_tick(stage1_px - params.stage2_drop_cents, 0.01)
                    if (
                        target_px >= params.stage2_min_px - 1e-9
                        and s_ask > target_px + 1e-9
                        and (params.max_lead_flips < 0 or tk.lead_flips <= params.max_lead_flips)
                    ):
                        _submit_maker(now_t, stage1_side, target_px, clip2_sz, "BUILD2")
                elif params.kind == "two_stage_pullback_taker":
                    target_px = round(stage1_px - params.stage2_drop_cents, 4)
                    if (
                        0.0 < s_ask <= target_px + 1e-9
                        and s_ask >= params.stage2_min_px - 1e-9
                        and s_ask - s_bid <= params.max_spread + 1e-9
                        and (params.max_lead_flips < 0 or tk.lead_flips <= params.max_lead_flips)
                    ):
                        _submit_taker(now_t, stage1_side, s_ask, clip2_sz, "BUILD2")
                elif params.kind == "two_stage_confirm":
                    if (
                        now_t >= params.stage2_start_sec - 1e-9
                        and params.stage2_min_px - 1e-9 <= s_ask <= params.stage2_max_px + 1e-9
                        and s_ask - s_bid <= params.max_spread + 1e-9
                        and (params.max_lead_flips < 0 or tk.lead_flips <= params.max_lead_flips)
                    ):
                        _submit_taker(now_t, stage1_side, s_ask, clip2_sz, "BUILD2")
            continue

        # --- STEP D: Flat State — Initial Entry (Stage 1 / Single-Clip) ---
        if merged_exited or stage1_done:
            if active is not None:
                _request_cancel(now_t)
            continue

        if now_t < params.entry_start_sec - 1e-9:
            continue

        if now_t > effective_end_t + 1e-9 or tk.tau < params.entry_cutoff_sec - 1e-9:
            if active is not None and params.cancel_mode != "set_and_forget":
                _request_cancel(now_t)
            continue

        # Manage resting Maker BUILD1 order
        if active is not None and active.intent == "BUILD1":
            if params.cancel_mode == "set_and_forget":
                continue
            if (
                active.cancel_req_t is None
                and now_t - active.submit_t >= params.min_order_rest_sec - 1e-9
            ):
                cur_bid, cur_ask = _book_for_side(tk, active.side)
                cur_peg = _post_only_bid(
                    cur_bid, cur_ask, params.bid_offset_ticks, params.tick_size
                )
                if params.cancel_mode == "sticky":
                    if (
                        cur_peg is not None
                        and cur_peg - active.limit_px
                        >= params.lazy_requote_ticks * params.tick_size - 1e-9
                        and cur_peg <= params.entry_max_price + 1e-9
                    ):
                        _request_cancel(now_t)
                elif params.cancel_mode == "defensive":
                    if cur_bid < params.entry_min_price - 0.04 or (
                        cur_peg is not None
                        and abs(cur_peg - active.limit_px)
                        >= params.lazy_requote_ticks * params.tick_size - 1e-9
                    ):
                        _request_cancel(now_t)
            continue

        if active is not None or pending_taker is not None:
            continue
        if params.cancel_mode == "set_and_forget" and set_and_forget_posted:
            continue

        # --- Dispatch by StrategyKind ---
        if params.kind in (
            "standard",
            "two_stage_pullback_maker",
            "two_stage_pullback_taker",
            "two_stage_confirm",
        ):
            if not _book_ok_for_entry(tk, fav_side, fav_bid, fav_ask):
                continue
            held_sec = (
                (now_t - hold_since_t)
                if (hold_side == fav_side and hold_since_t is not None)
                else 0.0
            )
            if held_sec < params.min_lead_hold_sec - 1e-9:
                continue
            if params.entry_mode == "taker":
                if not (params.entry_min_price - 1e-9 <= fav_ask <= params.entry_max_price + 1e-9):
                    continue
                _submit_taker(now_t, fav_side, fav_ask, clip1_sz, "BUILD1")
            else:
                if not (params.entry_min_price - 1e-9 <= fav_bid <= params.entry_max_price + 1e-9):
                    continue
                peg = _post_only_bid(fav_bid, fav_ask, params.bid_offset_ticks, params.tick_size)
                if peg is None:
                    continue
                min_shaded = max(
                    0.05, params.entry_min_price - params.bid_offset_ticks * params.tick_size
                )
                if peg < min_shaded - 1e-9 or peg > params.entry_max_price + 1e-9:
                    continue
                _submit_maker(now_t, fav_side, peg, clip1_sz, "BUILD1")
                if params.cancel_mode == "set_and_forget":
                    set_and_forget_posted = True

        elif params.kind == "pullback_maker":
            if confirm_side is None:
                continue
            c_bid, c_ask = _book_for_side(tk, confirm_side)
            if not _book_ok_for_entry(tk, confirm_side, c_bid, c_ask):
                continue
            dip_px = _round_down_tick(confirm_peak_val - params.dip_cents, params.tick_size)
            dip_px = round(min(params.entry_max_price, max(params.entry_min_price, dip_px)), 4)
            if dip_px < c_ask - 1e-9:
                _submit_maker(now_t, confirm_side, dip_px, clip1_sz, "BUILD1")
                if params.cancel_mode == "set_and_forget":
                    set_and_forget_posted = True

        elif params.kind == "pullback_taker_dip":
            if confirm_side is None:
                continue
            c_bid, c_ask = _book_for_side(tk, confirm_side)
            if not _book_ok_for_entry(tk, confirm_side, c_bid, c_ask):
                continue
            if (
                c_ask <= confirm_peak_val - params.dip_cents + 1e-9
                and params.entry_min_price - 1e-9 <= c_ask <= params.entry_max_price + 1e-9
            ):
                _submit_taker(now_t, confirm_side, c_ask, clip1_sz, "BUILD1")

        elif params.kind == "pullback_taker_rebound":
            if confirm_side is None or not dip_seen:
                continue
            c_bid, c_ask = _book_for_side(tk, confirm_side)
            if not _book_ok_for_entry(tk, confirm_side, c_bid, c_ask):
                continue
            if (
                c_ask >= trough_after_confirm + params.rebound_cents - 1e-9
                and params.entry_min_price - 1e-9 <= c_ask <= params.entry_max_price + 1e-9
            ):
                _submit_taker(now_t, confirm_side, c_ask, clip1_sz, "BUILD1")

        elif params.kind == "open_jump":
            if open_up_mid is None:
                continue
            cur_up_mid = 0.5 * (tk.up_bid + tk.up_ask)
            jump = cur_up_mid - open_up_mid
            if abs(jump) < params.open_jump_delta - 1e-9:
                continue
            j_side: Outcome = "Up" if jump > 0.0 else "Down"
            j_bid, j_ask = _book_for_side(tk, j_side)
            if not _book_ok_for_entry(tk, j_side, j_bid, j_ask):
                continue
            if params.entry_mode == "taker":
                if params.entry_min_price - 1e-9 <= j_ask <= params.entry_max_price + 1e-9:
                    _submit_taker(now_t, j_side, j_ask, clip1_sz, "BUILD1")
            else:
                if params.entry_min_price - 1e-9 <= j_bid <= params.entry_max_price + 1e-9:
                    peg = _post_only_bid(j_bid, j_ask, params.bid_offset_ticks, params.tick_size)
                    if peg is not None:
                        _submit_maker(now_t, j_side, peg, clip1_sz, "BUILD1")
                        set_and_forget_posted = True

        elif params.kind in ("prev_reversal", "prev_continuation"):
            if window.prev_winner is None:
                continue
            if (
                params.prev_flips_max >= 0
                and (window.prev_flips is None or window.prev_flips > params.prev_flips_max)
            ):
                continue
            t_side: Outcome = (
                _opp_side(window.prev_winner)
                if params.kind == "prev_reversal"
                else window.prev_winner
            )
            t_bid, t_ask = _book_for_side(tk, t_side)
            if not _book_ok_for_entry(tk, t_side, t_bid, t_ask):
                continue
            if params.require_open_agree and t_side != fav_side:
                continue
            if params.entry_mode == "taker":
                if params.entry_min_price - 1e-9 <= t_ask <= params.entry_max_price + 1e-9:
                    _submit_taker(now_t, t_side, t_ask, clip1_sz, "BUILD1")
            else:
                if params.entry_min_price - 1e-9 <= t_bid <= params.entry_max_price + 1e-9:
                    peg = _post_only_bid(t_bid, t_ask, params.bid_offset_ticks, params.tick_size)
                    if peg is not None:
                        _submit_maker(now_t, t_side, peg, clip1_sz, "BUILD1")
                        set_and_forget_posted = True

    # --- Settlement (100% Buy-Only + Merge) ---
    matched = min(up_sh, dn_sh)
    rem_up = up_sh - matched
    rem_dn = dn_sh - matched
    payout = matched * 1.0 + (rem_up if window.winner == "Up" else rem_dn)
    total_cost = up_cost + dn_cost
    net_pnl = payout - total_cost - total_fees
    net_pnl_reb = net_pnl + maker_notional * MAKER_REBATE_RATE

    return WindowOutcome(
        window_id=window.window_id,
        session=window.session,
        traded=(total_cost > 1e-9),
        winner=window.winner,
        up_shares=up_sh,
        dn_shares=dn_sh,
        merged_shares=matched,
        primary_entry_cost=primary_entry_cost,
        primary_entry_shares=primary_entry_shares,
        total_cost=total_cost,
        maker_notional=maker_notional,
        total_fees=total_fees,
        payout=payout,
        net_pnl=net_pnl,
        net_pnl_with_rebate=net_pnl_reb,
        maker_fills=maker_fills,
        taker_fills=taker_fills,
        build_maker_fills=build_maker_fills,
        build_adverse_inflight=build_adverse_inflight,
        tp_locks=tp_locks,
        stage2_fills=stage2_fills,
        cancels=cancels,
        po_rejects=po_rejects,
        taker_rejects=taker_rejects,
    )


def aggregate_outcomes(
    outcomes: list[WindowOutcome],
    label: str,
    submit_lat: float,
    cancel_lat: float,
    fill_mode: FillMode,
) -> Metrics:
    """Aggregate outcomes with exact Avg Entry Px, Realized R:R, DD, Sharpe, and Adv%."""
    traded = [o for o in outcomes if o.traded]
    n_win = len(outcomes)
    n_trd = len(traded)
    win_pnls = [o.net_pnl for o in traded if o.net_pnl > 1e-9]
    loss_pnls = [-o.net_pnl for o in traded if o.net_pnl < -1e-9]
    wins = len(win_pnls)
    losses = len(loss_pnls)

    prim_cost = sum(o.primary_entry_cost for o in traded)
    prim_sh = sum(o.primary_entry_shares for o in traded)
    avg_entry_px = (prim_cost / prim_sh) if prim_sh > 1e-9 else 0.0
    avg_win = (sum(win_pnls) / wins) if wins else 0.0
    avg_loss = (sum(loss_pnls) / losses) if losses else 0.0
    realized_rr = (avg_win / avg_loss) if avg_loss > 1e-9 else 0.0
    implied_rr = ((1.0 - avg_entry_px) / avg_entry_px) if avg_entry_px > 1e-9 else 0.0

    total_cost = sum(o.total_cost for o in traded)
    total_fees = sum(o.total_fees for o in traded)
    total_pnl = sum(o.net_pnl for o in traded)
    pnl_reb = sum(o.net_pnl_with_rebate for o in traded)

    eq = 0.0
    peak = 0.0
    max_dd = 0.0
    for o in traded:
        eq += o.net_pnl
        if eq > peak:
            peak = eq
        dd = peak - eq
        if dd > max_dd:
            max_dd = dd

    if n_trd >= 2:
        pnls = [o.net_pnl for o in traded]
        sd = statistics.stdev(pnls)
        sharpe = (statistics.mean(pnls) / sd) * math.sqrt(n_trd) if sd > 1e-9 else 0.0
    else:
        sharpe = 0.0

    mk = sum(o.maker_fills for o in outcomes)
    tk = sum(o.taker_fills for o in outcomes)
    b_mk = sum(o.build_maker_fills for o in outcomes)
    b_adv = sum(o.build_adverse_inflight for o in outcomes)

    return Metrics(
        label=label,
        submit_lat=submit_lat,
        cancel_lat=cancel_lat,
        fill_mode=fill_mode,
        n_windows=n_win,
        n_traded=n_trd,
        wins=wins,
        losses=losses,
        wr_pct=(wins / n_trd * 100.0) if n_trd else 0.0,
        avg_entry_px=avg_entry_px,
        avg_win_pnl=avg_win,
        avg_loss_pnl=avg_loss,
        realized_rr=realized_rr,
        implied_rr=implied_rr,
        total_cost=total_cost,
        total_fees=total_fees,
        total_pnl=total_pnl,
        roi_pct=(total_pnl / total_cost * 100.0) if total_cost > 1e-9 else 0.0,
        roi_rebate_pct=(pnl_reb / total_cost * 100.0) if total_cost > 1e-9 else 0.0,
        max_dd=max_dd,
        sharpe=sharpe,
        maker_pct=(mk / (mk + tk) * 100.0) if (mk + tk) else 0.0,
        adverse_inflight_pct=(b_adv / b_mk * 100.0) if b_mk else 0.0,
        tp_locks=sum(o.tp_locks for o in outcomes),
        stage2_fills=sum(o.stage2_fills for o in outcomes),
    )


def evaluate(
    windows: list[MarketWindow],
    params: LowCostParams,
    submit_lat: float = 0.0,
    cancel_lat: float = 0.0,
    fill_mode: FillMode = "strict",
) -> tuple[Metrics, dict[str, Metrics], list[WindowOutcome]]:
    """Run causal replay and return overall metrics, 5-session breakdown, and raw outcomes."""
    outcomes = [
        simulate_window(
            w, params, submit_lat=submit_lat, cancel_lat=cancel_lat, fill_mode=fill_mode
        )
        for w in windows
    ]
    overall = aggregate_outcomes(outcomes, "ALL", submit_lat, cancel_lat, fill_mode)
    by_sess: dict[str, list[WindowOutcome]] = defaultdict(list)
    for o in outcomes:
        by_sess[o.session].append(o)
    sess_metrics = {
        s: aggregate_outcomes(by_sess[s], s, submit_lat, cancel_lat, fill_mode)
        for s in SESSIONS
        if by_sess[s]
    }
    return overall, sess_metrics, outcomes


def bootstrap_roi_ci(
    outcomes: list[WindowOutcome],
    n_boot: int = 5000,
    seed: int = 20261207,
) -> tuple[float, float, float]:
    """5,000-draw non-parametric bootstrap 95% CI on ROI% and P(ROI > 0)."""
    traded = [o for o in outcomes if o.traded]
    n = len(traded)
    if n < 5:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    pairs = [(o.net_pnl, o.total_cost) for o in traded]
    rois: list[float] = []
    pos = 0
    for _ in range(n_boot):
        s_pnl = 0.0
        s_cost = 0.0
        for _ in range(n):
            pnl, cost = pairs[rng.randrange(n)]
            s_pnl += pnl
            s_cost += cost
        r = (s_pnl / s_cost * 100.0) if s_cost > 1e-9 else 0.0
        rois.append(r)
        if r > 0.0:
            pos += 1
    rois.sort()
    return rois[int(0.025 * n_boot)], rois[int(0.975 * n_boot)], pos / n_boot * 100.0


def verify_zero_lookahead(windows: list[MarketWindow]) -> bool:
    """Self-test proving corrupting future ticks t > 130s cannot affect t <= 120s decisions."""
    sample = [w for w in windows if len(w.ticks) >= 200 and w.prev_winner is not None][:8]
    test_cfgs = (
        LowCostParams(
            name="causal_L1",
            kind="standard",
            entry_mode="taker",
            entry_start_sec=30.0,
            entry_end_sec=120.0,
            entry_cutoff_sec=180.0,
            entry_min_price=0.68,
            entry_max_price=0.85,
            tp_max_opp_price=0.0,
        ),
        LowCostParams(
            name="causal_L2",
            kind="pullback_taker_rebound",
            entry_mode="taker",
            entry_start_sec=30.0,
            entry_end_sec=120.0,
            entry_cutoff_sec=180.0,
            confirm_peak=0.80,
            dip_cents=0.05,
            rebound_cents=0.02,
            entry_min_price=0.65,
            entry_max_price=0.84,
            tp_max_opp_price=0.0,
        ),
        LowCostParams(
            name="causal_L6",
            kind="prev_reversal",
            entry_mode="taker",
            entry_start_sec=1.0,
            entry_end_sec=30.0,
            entry_cutoff_sec=180.0,
            entry_min_price=0.45,
            entry_max_price=0.62,
            tp_max_opp_price=0.0,
        ),
    )
    for cfg in test_cfgs:
        for w in sample:
            o1 = simulate_window(w, cfg, submit_lat=2.0, cancel_lat=3.0, fill_mode="strict")
            mut_ticks = tuple(
                replace(tk, up_bid=0.01, up_ask=0.02, dn_bid=0.98, dn_ask=0.99)
                if tk.t_rel > 130.0
                else tk
                for tk in w.ticks
            )
            o2 = simulate_window(
                replace(w, ticks=mut_ticks), cfg, submit_lat=2.0, cancel_lat=3.0, fill_mode="strict"
            )
            if (
                abs(o1.total_cost - o2.total_cost) > 1e-9
                or abs(o1.up_shares - o2.up_shares) > 1e-9
                or abs(o1.dn_shares - o2.dn_shares) > 1e-9
            ):
                return False
    return True


def build_archetype_grids() -> dict[str, tuple[str, list[LowCostParams]]]:
    """Construct clean orthogonal <=12-param search grids for L0 + L1..L6."""
    grids: dict[str, tuple[str, list[LowCostParams]]] = {}

    # L0: Live baseline & ablations
    grids["L0"] = (
        "L0: Live Baseline (A3_pure_taker_tp04 [0.88,0.96])",
        [
            LowCostParams(
                name="L0_A3_pure_taker_tp04",
                archetype="L0",
                kind="standard",
                entry_mode="taker",
                entry_start_sec=120.0,
                entry_end_sec=240.0,
                entry_cutoff_sec=60.0,
                entry_min_price=0.88,
                entry_max_price=0.96,
                max_spread=0.03,
                min_lead_hold_sec=0.0,
                max_lead_flips=1,
                tp_mode="maker",
                tp_max_opp_price=0.04,
                tp_min_margin=0.03,
                tp_min_tau_sec=25.0,
            ),
            LowCostParams(
                name="L0_A3_pure_taker_hold",
                archetype="L0",
                kind="standard",
                entry_mode="taker",
                entry_start_sec=120.0,
                entry_end_sec=240.0,
                entry_cutoff_sec=60.0,
                entry_min_price=0.88,
                entry_max_price=0.96,
                max_spread=0.03,
                min_lead_hold_sec=0.0,
                max_lead_flips=1,
                tp_max_opp_price=0.0,
            ),
        ],
    )

    # L1: Early Clean Breakout (t_rel in [15, 120]s, [0.65, 0.85])
    l1: list[LowCostParams] = []
    for mode, e_start, p_band, hold_s, max_spr, max_vol, tp_px in product(
        ("taker", "maker"),
        (15.0, 30.0, 60.0),
        ((0.65, 0.82), (0.70, 0.85), (0.75, 0.85)),
        (5.0, 15.0),
        (0.01, 0.02),
        (0.0, 0.015),
        (0.0, 0.04, 0.08),
    ):
        p_min, p_max = p_band
        l1.append(
            LowCostParams(
                name=f"L1_{mode}_t{int(e_start)}_p{int(p_min*100)}_{int(p_max*100)}_h{int(hold_s)}_s{int(max_spr*100)}_v{int(max_vol*1000)}_tp{int(tp_px*100)}",
                archetype="L1",
                kind="standard",
                entry_mode=mode,
                entry_start_sec=e_start,
                entry_end_sec=120.0,
                entry_cutoff_sec=60.0,
                entry_min_price=p_min,
                entry_max_price=p_max,
                cancel_mode="sticky",
                max_spread=max_spr,
                min_lead_hold_sec=hold_s,
                max_lead_flips=0,
                max_book_vol_15s=max_vol,
                max_abs_move_15s=0.08 if max_vol > 0 else 0.0,
                tp_mode="maker",
                tp_max_opp_price=tp_px,
            )
        )
    grids["L1"] = ("L1: Early Clean Breakout (t in [15,120]s, [0.65,0.85])", l1)

    # L2: Confirmation-then-Pullback Dip-Buy (Maker dip, Taker dip, Taker rebound)
    l2: list[LowCostParams] = []
    for kind, e_start, c_peak, dip_c, max_flips, tp_px in product(
        ("pullback_maker", "pullback_taker_dip", "pullback_taker_rebound"),
        (30.0, 60.0, 90.0),
        (0.78, 0.82, 0.86, 0.88),
        (0.04, 0.06, 0.08, 0.10),
        (0, 1),
        (0.0, 0.04, 0.08),
    ):
        l2.append(
            LowCostParams(
                name=f"L2_{kind}_t{int(e_start)}_pk{int(c_peak*100)}_d{int(dip_c*100)}_f{max_flips}_tp{int(tp_px*100)}",
                archetype="L2",
                kind=kind,
                entry_mode="maker" if kind == "pullback_maker" else "taker",
                entry_start_sec=e_start,
                entry_end_sec=240.0,
                entry_cutoff_sec=60.0,
                entry_min_price=0.66,
                entry_max_price=0.84,
                cancel_mode="set_and_forget",
                max_spread=0.03,
                max_lead_flips=max_flips,
                confirm_peak=c_peak,
                dip_cents=dip_c,
                rebound_cents=0.02,
                tp_mode="maker",
                tp_max_opp_price=tp_px,
            )
        )
    grids["L2"] = ("L2: Confirmation-then-Pullback Dip-Buy ([0.66,0.84])", l2)

    # L3: Cross-Horizon (BTC 15m CLOB) Aligned Low-Cost 5m ([0.55, 0.85])
    l3: list[LowCostParams] = []
    for mode, e_start, p_band, m15_min, max_flips, tp_px in product(
        ("taker", "maker"),
        (15.0, 30.0, 60.0),
        ((0.55, 0.78), (0.62, 0.82), (0.70, 0.85), (0.75, 0.86)),
        (0.65, 0.70, 0.75, 0.80),
        (0, 1),
        (0.0, 0.04, 0.08),
    ):
        p_min, p_max = p_band
        l3.append(
            LowCostParams(
                name=f"L3_{mode}_t{int(e_start)}_p{int(p_min*100)}_{int(p_max*100)}_15m{int(m15_min*100)}_f{max_flips}_tp{int(tp_px*100)}",
                archetype="L3",
                kind="standard",
                entry_mode=mode,
                entry_start_sec=e_start,
                entry_end_sec=240.0,
                entry_cutoff_sec=60.0,
                entry_min_price=p_min,
                entry_max_price=p_max,
                cancel_mode="sticky",
                max_spread=0.03,
                min_lead_hold_sec=5.0,
                max_lead_flips=max_flips,
                require_15m_align=True,
                min_15m_fav_mid=m15_min,
                max_15m_spread=0.04,
                tp_mode="maker",
                tp_max_opp_price=tp_px,
            )
        )
    grids["L3"] = ("L3: Cross-Horizon (BTC 15m CLOB) Aligned Low-Cost 5m ([0.55,0.86])", l3)

    # L4: Lower-Cost Entry ([0.62, 0.84]) + Aggressive Profit-Lock / Early Exit (TP 0.04..0.18)
    l4: list[LowCostParams] = []
    for mode, e_start, p_band, use_15m, tp_mode, tp_px in product(
        ("taker", "maker"),
        (30.0, 60.0, 90.0, 120.0),
        ((0.62, 0.82), (0.70, 0.82), (0.75, 0.85)),
        (False, True),
        ("maker", "taker"),
        (0.0, 0.04, 0.08, 0.12, 0.18),
    ):
        if tp_px == 0.0 and tp_mode == "taker":
            continue
        p_min, p_max = p_band
        l4.append(
            LowCostParams(
                name=f"L4_{mode}_t{int(e_start)}_p{int(p_min*100)}_{int(p_max*100)}_15m{int(use_15m)}_{tp_mode}_tp{int(tp_px*100)}",
                archetype="L4",
                kind="standard",
                entry_mode=mode,
                entry_start_sec=e_start,
                entry_end_sec=240.0,
                entry_cutoff_sec=60.0,
                entry_min_price=p_min,
                entry_max_price=p_max,
                cancel_mode="sticky",
                max_spread=0.03,
                min_lead_hold_sec=10.0,
                max_lead_flips=1,
                require_15m_align=use_15m,
                min_15m_fav_mid=0.70,
                tp_mode=tp_mode,
                tp_max_opp_price=tp_px,
                tp_min_margin=0.03,
                tp_min_tau_sec=25.0,
            )
        )
    grids["L4"] = ("L4: Lower-Cost + Aggressive Profit-Lock (TP 0.04..0.18 vs Hold)", l4)

    # L5: Two-Stage Cost-Averaging (add_lower pullback & early+confirm split entry)
    l5: list[LowCostParams] = []
    # L5A: Pullback cost-average (50% in [0.72, 0.84] + 50% on -4c/-6c/-8c pullback)
    for kind, e_mode, e_start, p_band, drop_c, max_flips, tp_px in product(
        ("two_stage_pullback_maker", "two_stage_pullback_taker"),
        ("taker", "maker"),
        (30.0, 60.0, 90.0),
        ((0.72, 0.84), (0.76, 0.86)),
        (0.04, 0.06, 0.08),
        (0, 1),
        (0.0, 0.04),
    ):
        p_min, p_max = p_band
        l5.append(
            LowCostParams(
                name=f"L5A_{kind[10:]}_{e_mode}_t{int(e_start)}_p{int(p_min*100)}_{int(p_max*100)}_d{int(drop_c*100)}_f{max_flips}_tp{int(tp_px*100)}",
                archetype="L5",
                kind=kind,
                entry_mode=e_mode,
                entry_start_sec=e_start,
                entry_end_sec=240.0,
                entry_cutoff_sec=60.0,
                entry_min_price=p_min,
                entry_max_price=p_max,
                cancel_mode="sticky",
                max_spread=0.03,
                min_lead_hold_sec=10.0,
                max_lead_flips=max_flips,
                stage1_frac=0.5,
                stage2_drop_cents=drop_c,
                stage2_min_px=0.58,
                tp_mode="maker",
                tp_max_opp_price=tp_px,
            )
        )
    # L5B: Early + Confirmation Split Entry (50% early + 50% confirm [0.88..0.96] t>=120s)
    for e_mode, e_start, p_band, use_15m, max_flips, tp_px in product(
        ("taker", "maker"),
        (30.0, 60.0, 90.0),
        ((0.72, 0.84), (0.76, 0.86), (0.80, 0.88)),
        (False, True),
        (0, 1),
        (0.0, 0.04),
    ):
        p_min, p_max = p_band
        l5.append(
            LowCostParams(
                name=(
                    f"L5B_confirm_{e_mode}_t{int(e_start)}_"
                    f"p{int(p_min*100)}_{int(p_max*100)}_15m{int(use_15m)}_"
                    f"f{max_flips}_tp{int(tp_px*100)}"
                ),
                archetype="L5",
                kind="two_stage_confirm",
                entry_mode=e_mode,
                entry_start_sec=e_start,
                entry_end_sec=180.0,
                entry_cutoff_sec=60.0,
                entry_min_price=p_min,
                entry_max_price=p_max,
                cancel_mode="sticky",
                max_spread=0.03,
                min_lead_hold_sec=5.0,
                max_lead_flips=max_flips,
                require_15m_align=use_15m,
                min_15m_fav_mid=0.70,
                stage1_frac=0.5,
                stage2_start_sec=120.0,
                stage2_min_px=0.88,
                stage2_max_px=0.96,
                tp_mode="maker",
                tp_max_opp_price=tp_px,
            )
        )
    grids["L5"] = ("L5: Two-Stage Cost-Averaging & Confirmation Split Entry", l5)

    # L6: Opening-Second ([0, 30]s) Momentum Jump / Prev-Window Reversal & Continuation
    l6: list[LowCostParams] = []
    for mode, j_delta, p_band, tp_px in product(
        ("taker", "maker"),
        (0.03, 0.05, 0.08),
        ((0.52, 0.65), (0.55, 0.70)),
        (0.0, 0.04, 0.10),
    ):
        p_min, p_max = p_band
        l6.append(
            LowCostParams(
                name=f"L6A_openjump_{mode}_j{int(j_delta*100)}_p{int(p_min*100)}_{int(p_max*100)}_tp{int(tp_px*100)}",
                archetype="L6",
                kind="open_jump",
                entry_mode=mode,
                entry_start_sec=2.0,
                entry_end_sec=30.0,
                entry_cutoff_sec=60.0,
                entry_min_price=p_min,
                entry_max_price=p_max,
                cancel_mode="set_and_forget",
                max_spread=0.03,
                max_lead_flips=-1,
                open_jump_delta=j_delta,
                tp_mode="maker",
                tp_max_opp_price=tp_px,
            )
        )
    for kind, mode, p_band, req_agree, tp_px in product(
        ("prev_reversal", "prev_continuation"),
        ("taker", "maker"),
        ((0.44, 0.56), (0.48, 0.62), (0.50, 0.65)),
        (False, True),
        (0.0, 0.04, 0.10),
    ):
        p_min, p_max = p_band
        l6.append(
            LowCostParams(
                name=f"L6B_{kind}_{mode}_p{int(p_min*100)}_{int(p_max*100)}_ag{int(req_agree)}_tp{int(tp_px*100)}",
                archetype="L6",
                kind=kind,
                entry_mode=mode,
                entry_start_sec=1.0,
                entry_end_sec=30.0,
                entry_cutoff_sec=60.0,
                entry_min_price=p_min,
                entry_max_price=p_max,
                cancel_mode="set_and_forget",
                max_spread=0.03,
                max_lead_flips=-1,
                require_open_agree=req_agree,
                tp_mode="maker",
                tp_max_opp_price=tp_px,
            )
        )
    grids["L6"] = ("L6: Opening-Second ([0,30]s) Momentum / Prev-Window Reversal", l6)

    return grids


def build_27_neighbors(cfg: LowCostParams) -> list[LowCostParams]:
    """Generate exact 3x3x3 = 27 local parameter neighbors around a champion config."""
    # Axis 1: entry_start_sec
    if cfg.archetype == "L6":
        a1 = (
            max(1.0, cfg.entry_start_sec),
            cfg.entry_start_sec + 2.0,
            cfg.entry_start_sec + 5.0,
        )
        # Use entry_end_sec instead if open_jump / prev_*
        end_opts = (
            max(15.0, cfg.entry_end_sec - 10.0),
            cfg.entry_end_sec,
            min(60.0, cfg.entry_end_sec + 10.0),
        )
        p_opts = (
            max(0.40, round(cfg.entry_min_price - 0.02, 2)),
            cfg.entry_min_price,
            min(cfg.entry_max_price - 0.02, round(cfg.entry_min_price + 0.02, 2)),
        )
        tp_opts = (0.0, 0.04, 0.08) if cfg.tp_max_opp_price <= 0.04 else (
            max(0.0, round(cfg.tp_max_opp_price - 0.04, 2)),
            cfg.tp_max_opp_price,
            round(cfg.tp_max_opp_price + 0.04, 2),
        )
        return [
            replace(cfg, entry_end_sec=e, entry_min_price=p, tp_max_opp_price=tp)
            for e, p, tp in product(end_opts, p_opts, tp_opts)
        ]

    t_step = 15.0 if cfg.entry_start_sec <= 60.0 else 30.0
    t_opts = (
        max(0.0, cfg.entry_start_sec - t_step),
        cfg.entry_start_sec,
        min(cfg.entry_end_sec - 15.0, cfg.entry_start_sec + t_step),
    )
    p_step = 0.02
    p_opts = (
        max(0.50, round(cfg.entry_min_price - p_step, 2)),
        cfg.entry_min_price,
        min(cfg.entry_max_price - 0.02, round(cfg.entry_min_price + p_step, 2)),
    )

    if cfg.archetype == "L2":
        d_opts = (
            max(0.02, round(cfg.dip_cents - 0.02, 2)),
            cfg.dip_cents,
            round(cfg.dip_cents + 0.02, 2),
        )
        return [
            replace(
                cfg,
                entry_start_sec=t,
                confirm_peak=round(cfg.confirm_peak + dp, 2),
                dip_cents=d,
            )
            for t, dp, d in product(t_opts, (-0.02, 0.0, 0.02), d_opts)
        ]

    if cfg.archetype == "L3":
        m15_opts = (
            max(0.55, round(cfg.min_15m_fav_mid - 0.05, 2)),
            cfg.min_15m_fav_mid,
            min(0.85, round(cfg.min_15m_fav_mid + 0.05, 2)),
        )
        return [
            replace(cfg, entry_start_sec=t, entry_min_price=p, min_15m_fav_mid=m15)
            for t, p, m15 in product(t_opts, p_opts, m15_opts)
        ]

    if cfg.archetype == "L5" and cfg.kind in (
        "two_stage_pullback_maker",
        "two_stage_pullback_taker",
    ):
        d_opts = (
            max(0.02, round(cfg.stage2_drop_cents - 0.02, 2)),
            cfg.stage2_drop_cents,
            round(cfg.stage2_drop_cents + 0.02, 2),
        )
        return [
            replace(cfg, entry_start_sec=t, entry_min_price=p, stage2_drop_cents=d)
            for t, p, d in product(t_opts, p_opts, d_opts)
        ]

    # Default 3rd axis: TP_LOCK price (or min_lead_hold_sec)
    if cfg.tp_max_opp_price > 0.0:
        tp_step = 0.02 if cfg.tp_max_opp_price <= 0.06 else 0.04
        tp_opts = (
            max(0.0, round(cfg.tp_max_opp_price - tp_step, 2)),
            cfg.tp_max_opp_price,
            round(cfg.tp_max_opp_price + tp_step, 2),
        )
    else:
        tp_opts = (0.0, 0.04, 0.08)
    _ = a1 if "a1" in locals() else None
    return [
        replace(cfg, entry_start_sec=t, entry_min_price=p, tp_max_opp_price=tp)
        for t, p, tp in product(t_opts, p_opts, tp_opts)
    ]


def eval_27_plateau(
    windows: list[MarketWindow], cfg: LowCostParams, min_traded: int = 20
) -> dict[str, float]:
    """Evaluate 27-neighbor local plateau survival at (2,3)s strict (and 0s/2-3s/5s)."""
    neighbors = build_27_neighbors(cfg)
    pos_23 = 0
    pos_all = 0
    sess4_23 = 0
    rois_23: list[float] = []
    for nb in neighbors:
        m23, s23, _ = evaluate(windows, nb, 2.0, 3.0, "strict")
        if m23.n_traded < min_traded:
            continue
        rois_23.append(m23.roi_pct)
        if m23.roi_pct > 0.0:
            pos_23 += 1
            m0, _, _ = evaluate(windows, nb, 0.0, 0.0, "strict")
            m55, _, _ = evaluate(windows, nb, 5.0, 5.0, "strict")
            if m0.roi_pct > 0.0 and m55.roi_pct > 0.0:
                pos_all += 1
        n_pos_s = sum(
            1 for s in SESSIONS if s in s23 and s23[s].n_traded >= 3 and s23[s].roi_pct > 0.0
        )
        if n_pos_s >= 4 and m23.roi_pct > 0.0:
            sess4_23 += 1
    return {
        "n_neighbors": len(neighbors),
        "pos_23_pct": pos_23 / len(neighbors) * 100.0,
        "pos_all_lat_pct": pos_all / len(neighbors) * 100.0,
        "sess4_23_pct": sess4_23 / len(neighbors) * 100.0,
        "median_roi_23": statistics.median(rois_23) if rois_23 else 0.0,
    }


def screen_archetype(
    windows: list[MarketWindow],
    arch_id: str,
    title: str,
    configs: list[LowCostParams],
    min_traded: int = 30,
) -> dict[str, object]:
    """Screen all configs in an archetype at (0,0)s, (2,3)s, and (5,5)s strict."""
    n_grid = len(configs)
    pass_all_lat = 0
    pass_4of5 = 0
    pass_5of5 = 0
    scored: list[tuple[float, LowCostParams, dict[str, object]]] = []

    for cfg in configs:
        m0, s0, _ = evaluate(windows, cfg, 0.0, 0.0, "strict")
        m23, s23, _ = evaluate(windows, cfg, 2.0, 3.0, "strict")
        m55, s55, _ = evaluate(windows, cfg, 5.0, 5.0, "strict")

        if m23.n_traded < min_traded:
            continue

        pos_s0 = sum(1 for s in SESSIONS if s in s0 and s0[s].n_traded >= 3 and s0[s].roi_pct > 0.0)
        pos_s23 = sum(
            1 for s in SESSIONS if s in s23 and s23[s].n_traded >= 3 and s23[s].roi_pct > 0.0
        )
        pos_s55 = sum(
            1 for s in SESSIONS if s in s55 and s55[s].n_traded >= 3 and s55[s].roi_pct > 0.0
        )
        min_s23_roi = min(
            (s23[s].roi_pct for s in SESSIONS if s in s23 and s23[s].n_traded > 0),
            default=-999.0,
        )
        min_s55_roi = min(
            (s55[s].roi_pct for s in SESSIONS if s in s55 and s55[s].n_traded > 0),
            default=-999.0,
        )

        if m0.roi_pct > 0.0 and m23.roi_pct > 0.0 and m55.roi_pct > 0.0:
            pass_all_lat += 1
        if pos_s23 >= 4 and pos_s55 >= 4 and m23.roi_pct > 0.0 and m55.roi_pct > 0.0:
            pass_4of5 += 1
        if pos_s0 == 5 and pos_s23 == 5 and pos_s55 == 5:
            pass_5of5 += 1

        # Composite score: reward multi-session OOS consistency + latency-resilient ROI + Sharpe
        score = (
            100.0 * min(pos_s0, pos_s23, pos_s55)
            + 2.5 * min(m0.roi_pct, m23.roi_pct, m55.roi_pct)
            + 1.0 * min(min_s23_roi, min_s55_roi)
            + 1.5 * m23.sharpe
        )
        scored.append(
            (
                score,
                cfg,
                {
                    "m0": m0,
                    "m23": m23,
                    "m55": m55,
                    "s0": s0,
                    "s23": s23,
                    "s55": s55,
                    "pos_s0": pos_s0,
                    "pos_s23": pos_s23,
                    "pos_s55": pos_s55,
                },
            )
        )

    scored.sort(key=lambda x: x[0], reverse=True)
    return {
        "arch_id": arch_id,
        "title": title,
        "n_grid": n_grid,
        "n_eligible": len(scored),
        "pass_all_lat": pass_all_lat,
        "pass_4of5": pass_4of5,
        "pass_5of5": pass_5of5,
        "top5": scored[:5],
    }


def eval_portfolio_blend(
    windows: list[MarketWindow],
    cfg_a: LowCostParams,
    cfg_b: LowCostParams,
    weight_a: float = 0.5,
    submit_lat: float = 2.0,
    cancel_lat: float = 3.0,
    fill_mode: FillMode = "strict",
) -> dict[str, object]:
    """Evaluate a linear capital blend (weight_a * A + (1-weight_a) * B) per window."""
    weight_b = 1.0 - weight_a
    _, _, out_a = evaluate(windows, cfg_a, submit_lat, cancel_lat, fill_mode)
    _, _, out_b = evaluate(windows, cfg_b, submit_lat, cancel_lat, fill_mode)
    blended: list[WindowOutcome] = []
    for oa, ob in zip(out_a, out_b, strict=True):
        tc = weight_a * oa.total_cost + weight_b * ob.total_cost
        pnl = weight_a * oa.net_pnl + weight_b * ob.net_pnl
        blended.append(
            WindowOutcome(
                window_id=oa.window_id,
                session=oa.session,
                traded=(tc > 1e-9),
                winner=oa.winner,
                up_shares=weight_a * oa.up_shares + weight_b * ob.up_shares,
                dn_shares=weight_a * oa.dn_shares + weight_b * ob.dn_shares,
                merged_shares=weight_a * oa.merged_shares + weight_b * ob.merged_shares,
                primary_entry_cost=weight_a * oa.primary_entry_cost
                + weight_b * ob.primary_entry_cost,
                primary_entry_shares=weight_a * oa.primary_entry_shares
                + weight_b * ob.primary_entry_shares,
                total_cost=tc,
                maker_notional=weight_a * oa.maker_notional + weight_b * ob.maker_notional,
                total_fees=weight_a * oa.total_fees + weight_b * ob.total_fees,
                payout=weight_a * oa.payout + weight_b * ob.payout,
                net_pnl=pnl,
                net_pnl_with_rebate=weight_a * oa.net_pnl_with_rebate
                + weight_b * ob.net_pnl_with_rebate,
                maker_fills=oa.maker_fills + ob.maker_fills,
                taker_fills=oa.taker_fills + ob.taker_fills,
                build_maker_fills=oa.build_maker_fills + ob.build_maker_fills,
                build_adverse_inflight=oa.build_adverse_inflight + ob.build_adverse_inflight,
                tp_locks=oa.tp_locks + ob.tp_locks,
                stage2_fills=oa.stage2_fills + ob.stage2_fills,
                cancels=oa.cancels + ob.cancels,
                po_rejects=oa.po_rejects + ob.po_rejects,
                taker_rejects=oa.taker_rejects + ob.taker_rejects,
            )
        )
    overall = aggregate_outcomes(blended, "BLEND", submit_lat, cancel_lat, fill_mode)
    by_sess: dict[str, list[WindowOutcome]] = defaultdict(list)
    for o in blended:
        by_sess[o.session].append(o)
    sess_m = {
        s: aggregate_outcomes(by_sess[s], s, submit_lat, cancel_lat, fill_mode)
        for s in SESSIONS
        if by_sess[s]
    }
    ci_lo, ci_hi, p_pos = bootstrap_roi_ci(blended)
    return {
        "overall": asdict(overall),
        "sessions": {s: asdict(m) for s, m in sess_m.items()},
        "bootstrap": {"ci_lo": ci_lo, "ci_hi": ci_hi, "p_pos": p_pos},
    }


def _fmt_sess_str(sess_dict: dict[str, Metrics]) -> str:
    parts = []
    for s in SESSIONS:
        m = sess_dict.get(s)
        if m is None or m.n_traded == 0:
            parts.append(f"{s[3:]}:N/A")
        else:
            parts.append(f"{s[3:]}:{m.roi_pct:+5.2f}%({m.n_traded})")
    return " | ".join(parts)


def audit_champion(
    windows: list[MarketWindow],
    cfg: LowCostParams,
) -> dict[str, object]:
    """Full 4-latency x 2-fill-mode + 5-session + 27-neighbor + 5000-bootstrap audit."""
    lat_table: dict[str, list[dict[str, object]]] = {}
    for fm in ("strict", "bid_clear"):
        rows: list[dict[str, object]] = []
        for s_lat, c_lat in LATENCY_SWEEP:
            ov, by_s, _ = evaluate(windows, cfg, s_lat, c_lat, fm)
            rows.append(
                {
                    "lat": f"({int(s_lat)},{int(c_lat)})s",
                    "overall": asdict(ov),
                    "sessions": {k: asdict(v) for k, v in by_s.items()},
                }
            )
        lat_table[fm] = rows

    _, _, outs_23 = evaluate(windows, cfg, 2.0, 3.0, "strict")
    ci23_lo, ci23_hi, p23_pos = bootstrap_roi_ci(outs_23)
    _, _, outs_55 = evaluate(windows, cfg, 5.0, 5.0, "strict")
    ci55_lo, ci55_hi, p55_pos = bootstrap_roi_ci(outs_55)
    plat = eval_27_plateau(windows, cfg)

    return {
        "params": asdict(cfg),
        "latency": lat_table,
        "bootstrap_23s": {"ci_lo": ci23_lo, "ci_hi": ci23_hi, "p_pos": p23_pos},
        "bootstrap_55s": {"ci_lo": ci55_lo, "ci_hi": ci55_hi, "p_pos": p55_pos},
        "plateau_27": plat,
    }


def run_l3_60m_substudy(windows: list[MarketWindow]) -> list[dict[str, object]]:
    """Evaluate BTC 60m CLOB alignment on the Dec 7 subset where 60m tape exists."""
    w60 = [w for w in windows if w.has_60m]
    out: list[dict[str, object]] = []
    for p_band, use_15m, m60 in product(
        ((0.55, 0.80), (0.65, 0.85), (0.75, 0.86)),
        (False, True),
        (0.60, 0.70),
    ):
        p_min, p_max = p_band
        cfg = LowCostParams(
            name=f"L3_60m_p{int(p_min*100)}_{int(p_max*100)}_15m{int(use_15m)}_60m{int(m60*100)}",
            archetype="L3",
            kind="standard",
            entry_mode="taker",
            entry_start_sec=30.0,
            entry_end_sec=240.0,
            entry_cutoff_sec=60.0,
            entry_min_price=p_min,
            entry_max_price=p_max,
            max_spread=0.03,
            min_lead_hold_sec=5.0,
            max_lead_flips=1,
            require_15m_align=use_15m,
            min_15m_fav_mid=0.70,
            require_60m_align=True,
            min_60m_fav_mid=m60,
            tp_max_opp_price=0.04,
        )
        m23, s23, _ = evaluate(w60, cfg, 2.0, 3.0, "strict")
        out.append(
            {
                "name": cfg.name,
                "n_60m_windows": len(w60),
                "n_traded": m23.n_traded,
                "avg_px": round(m23.avg_entry_px, 4),
                "wr_pct": round(m23.wr_pct, 1),
                "roi_pct": round(m23.roi_pct, 2),
                "sharpe": round(m23.sharpe, 2),
                "rr": fmt_rr(m23.realized_rr),
                "dec7_am": round(s23["S4_Dec7_AM"].roi_pct, 2) if "S4_Dec7_AM" in s23 else None,
                "dec7_pm": round(s23["S5_Dec7_PM"].roi_pct, 2) if "S5_Dec7_PM" in s23 else None,
            }
        )
    return out


def build_curated_champions() -> dict[str, LowCostParams]:
    """Curated champion preset per archetype (L0..L6 + pure-taker L5B & exploratory L6)."""
    return {
        "L0": LowCostParams(
            name="L0_A3_pure_taker_tp04",
            archetype="L0",
            kind="standard",
            entry_mode="taker",
            entry_start_sec=120.0,
            entry_end_sec=240.0,
            entry_cutoff_sec=60.0,
            entry_min_price=0.88,
            entry_max_price=0.96,
            max_spread=0.03,
            min_lead_hold_sec=0.0,
            max_lead_flips=1,
            tp_mode="maker",
            tp_max_opp_price=0.04,
        ),
        "L1": LowCostParams(
            name="L1_taker_t15_p75_85_h5_s2_v0_tp4",
            archetype="L1",
            kind="standard",
            entry_mode="taker",
            entry_start_sec=15.0,
            entry_end_sec=120.0,
            entry_cutoff_sec=60.0,
            entry_min_price=0.75,
            entry_max_price=0.85,
            max_spread=0.02,
            min_lead_hold_sec=5.0,
            max_lead_flips=0,
            tp_mode="maker",
            tp_max_opp_price=0.04,
        ),
        "L2": LowCostParams(
            name="L2_pullback_maker_t60_pk82_d4_f0_tp0",
            archetype="L2",
            kind="pullback_maker",
            entry_mode="maker",
            entry_start_sec=60.0,
            entry_end_sec=240.0,
            entry_cutoff_sec=60.0,
            entry_min_price=0.66,
            entry_max_price=0.84,
            cancel_mode="set_and_forget",
            max_spread=0.03,
            max_lead_flips=0,
            confirm_peak=0.82,
            dip_cents=0.04,
            tp_max_opp_price=0.0,
        ),
        "L2_taker": LowCostParams(
            name="L2_pullback_taker_dip_t60_pk82_d4_f0_tp4",
            archetype="L2",
            kind="pullback_taker_dip",
            entry_mode="taker",
            entry_start_sec=60.0,
            entry_end_sec=240.0,
            entry_cutoff_sec=60.0,
            entry_min_price=0.66,
            entry_max_price=0.84,
            max_spread=0.03,
            max_lead_flips=0,
            confirm_peak=0.82,
            dip_cents=0.04,
            tp_max_opp_price=0.04,
        ),
        "L3": LowCostParams(
            name="L3_taker_t15_p70_85_15m65_f1_tp0",
            archetype="L3",
            kind="standard",
            entry_mode="taker",
            entry_start_sec=15.0,
            entry_end_sec=240.0,
            entry_cutoff_sec=60.0,
            entry_min_price=0.70,
            entry_max_price=0.85,
            max_spread=0.03,
            min_lead_hold_sec=5.0,
            max_lead_flips=1,
            require_15m_align=True,
            min_15m_fav_mid=0.65,
            max_15m_spread=0.04,
            tp_max_opp_price=0.0,
        ),
        "L4": LowCostParams(
            name="L4_taker_t60_p62_82_15m0_maker_tp0",
            archetype="L4",
            kind="standard",
            entry_mode="taker",
            entry_start_sec=60.0,
            entry_end_sec=240.0,
            entry_cutoff_sec=60.0,
            entry_min_price=0.62,
            entry_max_price=0.82,
            max_spread=0.03,
            min_lead_hold_sec=10.0,
            max_lead_flips=1,
            tp_max_opp_price=0.0,
        ),
        "L5_taker": LowCostParams(
            name="L5B_confirm_taker_t30_p76_86_f0_tp4",
            archetype="L5",
            kind="two_stage_confirm",
            entry_mode="taker",
            entry_start_sec=30.0,
            entry_end_sec=180.0,
            entry_cutoff_sec=60.0,
            entry_min_price=0.76,
            entry_max_price=0.86,
            max_spread=0.03,
            min_lead_hold_sec=5.0,
            max_lead_flips=0,
            stage1_frac=0.5,
            stage2_start_sec=120.0,
            stage2_min_px=0.88,
            stage2_max_px=0.96,
            tp_mode="maker",
            tp_max_opp_price=0.04,
        ),
        "L5_maker": LowCostParams(
            name="L5B_confirm_maker_t90_p80_88_f0_tp0",
            archetype="L5",
            kind="two_stage_confirm",
            entry_mode="maker",
            entry_start_sec=90.0,
            entry_end_sec=180.0,
            entry_cutoff_sec=60.0,
            entry_min_price=0.80,
            entry_max_price=0.88,
            cancel_mode="sticky",
            max_spread=0.03,
            min_lead_hold_sec=10.0,
            max_lead_flips=0,
            stage1_frac=0.5,
            stage2_start_sec=120.0,
            stage2_min_px=0.88,
            stage2_max_px=0.96,
            tp_max_opp_price=0.0,
        ),
        "L6": LowCostParams(
            name="L6B_prev_reversal_taker_p50_65_ag1_tp4",
            archetype="L6",
            kind="prev_reversal",
            entry_mode="taker",
            entry_start_sec=1.0,
            entry_end_sec=30.0,
            entry_cutoff_sec=60.0,
            entry_min_price=0.50,
            entry_max_price=0.65,
            max_spread=0.03,
            max_lead_flips=-1,
            require_open_agree=True,
            tp_max_opp_price=0.04,
        ),
        "L6_prev0": LowCostParams(
            name="L6B_prev0_reversal_taker_p50_65_ag1_tp4",
            archetype="L6",
            kind="prev_reversal",
            entry_mode="taker",
            entry_start_sec=1.0,
            entry_end_sec=30.0,
            entry_cutoff_sec=60.0,
            entry_min_price=0.50,
            entry_max_price=0.65,
            max_spread=0.03,
            max_lead_flips=-1,
            require_open_agree=True,
            prev_flips_max=0,
            tp_max_opp_price=0.04,
        ),
    }


def run_l4_tp_ablation(windows: list[MarketWindow]) -> list[dict[str, object]]:
    """Controlled L4 ablation: Hold vs Maker/Taker TP_LOCK at 0.04, 0.08, 0.12, 0.18."""
    rows: list[dict[str, object]] = []
    bases = (
        ("Mid [0.62,0.82] t>=60s", 60.0, 240.0, 0.62, 0.82, 1),
        ("Early [0.75,0.85] t15-90s", 15.0, 90.0, 0.75, 0.85, 0),
    )
    tp_specs: tuple[tuple[TPMode, float], ...] = (
        ("maker", 0.0),
        ("maker", 0.04),
        ("maker", 0.08),
        ("maker", 0.12),
        ("maker", 0.18),
        ("taker", 0.04),
        ("taker", 0.08),
        ("taker", 0.12),
        ("taker", 0.18),
    )
    for base_label, t0, t1, p0, p1, f_max in bases:
        for tp_m, tp_px in tp_specs:
            cfg = LowCostParams(
                name=f"{tp_m}_tp{int(tp_px*100)}",
                archetype="L4",
                kind="standard",
                entry_mode="taker",
                entry_start_sec=t0,
                entry_end_sec=t1,
                entry_min_price=p0,
                entry_max_price=p1,
                min_lead_hold_sec=5.0,
                max_spread=0.03,
                max_lead_flips=f_max,
                tp_mode=tp_m,
                tp_max_opp_price=tp_px,
            )
            m23, s23, _ = evaluate(windows, cfg, 2.0, 3.0, "strict")
            n_pos = sum(1 for s in SESSIONS if s in s23 and s23[s].roi_pct > 0.0)
            rows.append(
                {
                    "base": base_label,
                    "tp_cfg": "hold" if tp_px == 0.0 else cfg.name,
                    "n_traded": m23.n_traded,
                    "wr_pct": round(m23.wr_pct, 1),
                    "avg_px": round(m23.avg_entry_px, 3),
                    "rr": fmt_rr(m23.realized_rr),
                    "roi_pct": round(m23.roi_pct, 2),
                    "max_dd": round(m23.max_dd, 2),
                    "sharpe": round(m23.sharpe, 2),
                    "tp_locks": m23.tp_locks,
                    "sess_pos": n_pos,
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="BTC 5m Lower-Cost Intra-Window Timing Lab ([0.50, 0.88])"
    )
    parser.add_argument(
        "--mode",
        choices=("champions", "all"),
        default="champions",
        help="Run fast surface + curated champions + ablations (~15s), or full 2,846-config sweep",
    )
    parser.add_argument(
        "--min-traded",
        type=int,
        default=30,
        help="Minimum traded windows at (2,3)s for archetype screening",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional JSON output path for full structured results",
    )
    args = parser.parse_args()

    windows, inventory = load_all_datasets()
    print("=== DATASET INVENTORY (100% ZERO-BINANCE POLYMARKET 1s CLOB) ===")
    for db_name, cnts in inventory.items():
        print(
            f"  {db_name:36s}: BTC 5m={cnts['btc5_resolved']:3d} | "
            f"BTC 15m={cnts['btc15_tape']:3d} | BTC 60m={cnts['btc60_tape']:2d}"
        )
    print(f"\nTOTAL UNIQUE DEDUPLICATED RESOLVED BTC 5m WINDOWS: {len(windows)}")
    for s in SESSIONS:
        sw = [w for w in windows if w.session == s]
        up = sum(1 for w in sw if w.winner == "Up")
        w15 = sum(1 for w in sw if w.has_15m)
        w60 = sum(1 for w in sw if w.has_60m)
        t0 = datetime.fromtimestamp(sw[0].start_epoch, UTC).strftime("%Y-%m-%d %H:%M UTC")
        t1 = datetime.fromtimestamp(sw[-1].start_epoch, UTC).strftime("%Y-%m-%d %H:%M UTC")
        med_t = statistics.median(w.ticks[-1].t_rel for w in sw)
        print(
            f"  {s:12s}: n={len(sw):3d}w | Up={up:2d}/{len(sw)} ({100*up/len(sw):4.1f}%) | "
            f"15m={w15:3d}/{len(sw)} 60m={w60:3d}/{len(sw)} | "
            f"med_max_t={med_t:5.1f}s | [{t0} .. {t1}]"
        )

    causal_ok = verify_zero_lookahead(windows)
    print(f"\nSTRICT ZERO-LOOKAHEAD SELF-TEST: {'PASS' if causal_ok else 'FAIL'}")
    if not causal_ok:
        raise RuntimeError("Zero-lookahead self-test FAILED!")

    # --- Experiment 1: 2D (t_rel x price) Surface ---
    print("\n=== EXPERIMENT 1: 2D (t_rel x price_band) NET EDGE & R:R SURFACE (n=460) ===")
    surface = compute_2d_edge_surface(windows, max_spread=0.04, lat_sec=2.0)
    print(
        f"{'t_rel':10s} {'price':12s} | "
        f"{'Tk0 N':>5s} {'WR%':>5s} {'Px':>5s} {'R:R':>6s} {'Edge0':>7s} | "
        f"{'Tk2 N':>5s} {'Edge2':>7s} {'z2':>5s} | "
        f"{'Mk2 N':>5s} {'WR%':>5s} {'Px':>5s} {'MkEdge':>7s}"
    )
    pos_tk_cells: list[dict[str, object]] = []
    pos_mk_cells: list[dict[str, object]] = []
    for row in surface:
        t0 = row["taker_0s"]
        t2 = row["taker_2s"]
        mk = row["maker_2s"]
        assert isinstance(t0, dict) and isinstance(t2, dict) and isinstance(mk, dict)
        flag_t = "*" if t2["n"] >= 15 and t2["net_edge_c"] > 0.0 else " "
        flag_m = "+" if mk["n"] >= 15 and mk["net_edge_c"] > 0.0 else " "
        print(
            f"{str(row['t_bin']):10s} {str(row['p_bin']):12s} | "
            f"{int(t0['n']):5d} {t0['wr']:5.1f} {t0['avg_px']:5.3f} {fmt_rr(t0['rr']):>6s} "
            f"{t0['net_edge_c']:+6.2f}c | "
            f"{int(t2['n']):5d} {t2['net_edge_c']:+6.2f}c{flag_t} {t2['z']:+5.2f} | "
            f"{int(mk['n']):5d} {mk['wr']:5.1f} {mk['avg_px']:5.3f} "
            f"{mk['net_edge_c']:+6.2f}c{flag_m}"
        )
        if t2["n"] >= 15 and t2["net_edge_c"] > 0.0:
            pos_tk_cells.append(row)
        if mk["n"] >= 15 and mk["net_edge_c"] > 0.0:
            pos_mk_cells.append(row)

    print(
        f"\nPositive Net Edge Cells (N>=15 @ 2s): "
        f"Taker={len(pos_tk_cells)}/{len(surface)} | Maker={len(pos_mk_cells)}/{len(surface)}"
    )

    prev_stats = compute_prev_window_stats(windows)
    print(
        f"\nPrev-Window Serial Correlation (n={prev_stats['n_pairs']} pairs): "
        f"Cont={prev_stats['continuation_pct']:.1f}% | Rev={prev_stats['reversal_pct']:.1f}% | "
        f"0-flip ({prev_stats['clean_prev_n']}): Cont={prev_stats['clean_prev_cont_pct']:.1f}% | "
        f">=1-flip ({prev_stats['chop_prev_n']}): Cont={prev_stats['chop_prev_cont_pct']:.1f}%"
    )

    # --- Experiment 2: Optional Full Grid Sweep + Controlled Ablations ---
    sweep_summary: dict[str, object] = {}
    champions: dict[str, LowCostParams] = build_curated_champions()

    if args.mode == "all":
        print("\n=== EXPERIMENT 2: FULL SCREENING L0 + 6 LOW-COST ARCHETYPES (L1..L6) ===")
        grids = build_archetype_grids()
        for arch_id in ("L0", "L1", "L2", "L3", "L4", "L5", "L6"):
            title, cfgs = grids[arch_id]
            res = screen_archetype(windows, arch_id, title, cfgs, min_traded=args.min_traded)
            n_g = int(res["n_grid"])
            p_all = int(res["pass_all_lat"])
            p45 = int(res["pass_4of5"])
            p55 = int(res["pass_5of5"])
            print(
                f"\n[{title}]\n"
                f"  Grid={n_g} | Eligible(n>={args.min_traded})={res['n_eligible']} | "
                f"ROI>0 @0,2-3,5s={p_all}/{n_g} ({100*p_all/n_g:4.1f}%) | "
                f">=4/5 sess @2-3&5s={p45}/{n_g} ({100*p45/n_g:4.1f}%) | "
                f"5/5 sess @0,2-3&5s={p55}/{n_g} ({100*p55/n_g:4.1f}%)"
            )
            top5 = res["top5"]
            assert isinstance(top5, list)
            for rank, (_, cfg, d) in enumerate(top5[:3], start=1):
                m0: Metrics = d["m0"]
                m23: Metrics = d["m23"]
                m55: Metrics = d["m55"]
                print(
                    f"  #{rank} {cfg.name} "
                    f"(px={m23.avg_entry_px:.3f}, R:R={fmt_rr(m23.realized_rr)})\n"
                    f"     (0,0)s: n={m0.n_traded:3d} WR={m0.wr_pct:5.1f}% "
                    f"ROI={m0.roi_pct:+6.2f}% Sh={m0.sharpe:+5.2f} DD=${m0.max_dd:5.2f} "
                    f"[{d['pos_s0']}/5] | {_fmt_sess_str(d['s0'])}\n"
                    f"     (2,3)s: n={m23.n_traded:3d} WR={m23.wr_pct:5.1f}% "
                    f"ROI={m23.roi_pct:+6.2f}% Sh={m23.sharpe:+5.2f} DD=${m23.max_dd:5.2f} "
                    f"Adv={m23.adverse_inflight_pct:4.1f}% "
                    f"[{d['pos_s23']}/5] | {_fmt_sess_str(d['s23'])}\n"
                    f"     (5,5)s: n={m55.n_traded:3d} WR={m55.wr_pct:5.1f}% "
                    f"ROI={m55.roi_pct:+6.2f}% Sh={m55.sharpe:+5.2f} DD=${m55.max_dd:5.2f} "
                    f"[{d['pos_s55']}/5] | {_fmt_sess_str(d['s55'])}"
                )
            sweep_summary[arch_id] = {
                "title": title,
                "n_grid": n_g,
                "n_eligible": res["n_eligible"],
                "pass_all_lat": p_all,
                "pass_4of5": p45,
                "pass_5of5": p55,
                "top3_names": [t[1].name for t in top5[:3]],
            }

    # --- L4 Controlled TP_LOCK Ablation ---
    l4_ablation = run_l4_tp_ablation(windows)
    print("\n=== L4 CONTROLLED TP_LOCK ABLATION (Hold vs 0.04..0.18 @(2,3)s strict) ===")
    for r in l4_ablation:
        print(
            f"  {str(r['base']):26s} | {str(r['tp_cfg']):10s} | n={int(r['n_traded']):3d} "
            f"WR={r['wr_pct']:5.1f}% R:R={str(r['rr']):>6s} ROI={r['roi_pct']:+6.2f}% "
            f"DD=${r['max_dd']:6.2f} Sh={r['sharpe']:+5.2f} TP={int(r['tp_locks']):3d} "
            f"[{r['sess_pos']}/5]"
        )

    # --- L3 BTC 60m Sub-Study (Dec 7 subset where 60m CLOB tape exists) ---
    l3_60m = run_l3_60m_substudy(windows)
    print("\n=== L3 SUB-STUDY: BTC 60m CLOB ALIGNMENT ON DEC 7 (n=115 windows w/ 60m tape) ===")
    for r in l3_60m:
        print(
            f"  {str(r['name']):36s}: n={int(r['n_traded']):3d} px={r['avg_px']:.3f} "
            f"WR={r['wr_pct']:5.1f}% ROI={r['roi_pct']:+6.2f}% Sh={r['sharpe']:+5.2f} "
            f"R:R={str(r['rr']):>6s} | Dec7_AM={r['dec7_am']}% Dec7_PM={r['dec7_pm']}%"
        )

    # --- Experiment 3: Full Champion Robustness Audit ---
    print("\n=== EXPERIMENT 3: CHAMPION AUDIT (4 LAT x 2 FILL + 27-PLAT + BOOTSTRAP) ===")
    champion_audits: dict[str, object] = {}
    for arch_id, cfg in champions.items():
        aud = audit_champion(windows, cfg)
        champion_audits[arch_id] = aud
        b23 = aud["bootstrap_23s"]
        b55 = aud["bootstrap_55s"]
        pl = aud["plateau_27"]
        assert isinstance(b23, dict) and isinstance(b55, dict) and isinstance(pl, dict)
        print(
            f"\n--- [{arch_id} CHAMPION: {cfg.name}] ---\n"
            f"  27-Neighbor Plateau: ROI>0 @(2,3)s = {pl['pos_23_pct']:5.1f}% | "
            f"ROI>0 @0,2-3,5s = {pl['pos_all_lat_pct']:5.1f}% | "
            f">=4/5 sess = {pl['sess4_23_pct']:5.1f}% | med_ROI={pl['median_roi_23']:+5.2f}%\n"
            f"  Bootstrap 5000 @(2,3)s: 95% CI=[{b23['ci_lo']:+5.2f}%, {b23['ci_hi']:+5.2f}%] "
            f"P(>0)={b23['p_pos']:5.1f}% | "
            f"@(5,5)s: CI=[{b55['ci_lo']:+5.2f}%, {b55['ci_hi']:+5.2f}%] P(>0)={b55['p_pos']:5.1f}%"
        )
        lat_map = aud["latency"]
        assert isinstance(lat_map, dict)
        for fm in ("strict", "bid_clear"):
            print(f"  [{fm}]")
            for row in lat_map[fm]:
                ov = row["overall"]
                ss = row["sessions"]
                n_pos_s = sum(
                    1
                    for s in SESSIONS
                    if s in ss and ss[s]["n_traded"] > 0 and ss[s]["roi_pct"] > 0.0
                )
                s_str = " | ".join(
                    f"{s[3:]}:{ss[s]['roi_pct']:+5.2f}%({ss[s]['n_traded']})"
                    for s in SESSIONS
                    if s in ss
                )
                print(
                    f"    {row['lat']:7s}: px={ov['avg_entry_px']:.3f} "
                    f"R:R={fmt_rr(ov['realized_rr']):>6s} "
                    f"n={ov['n_traded']:3d} WR={ov['wr_pct']:5.1f}% "
                    f"ROI={ov['roi_pct']:+6.2f}% (reb {ov['roi_rebate_pct']:+6.2f}%) "
                    f"DD=${ov['max_dd']:5.2f} Sh={ov['sharpe']:+5.2f} "
                    f"Adv={ov['adverse_inflight_pct']:4.1f}% "
                    f"TP={ov['tp_locks']:3d} [{n_pos_s}/5] | {s_str}"
                )

    # --- Portfolio Blend Test: L0 (50%) + Low-Cost Companions (50%) ---
    blends: dict[str, object] = {}
    print("\n=== PORTFOLIO BLEND: 50% L0 + 50% COMPANION (4 LATENCIES, strict) ===")
    for comp_id in ("L1", "L2", "L3", "L5_taker", "L5_maker"):
        comp_cfg = champions[comp_id]
        blend_rows: list[dict[str, object]] = []
        for s_lat, c_lat in LATENCY_SWEEP:
            b_res = eval_portfolio_blend(
                windows, champions["L0"], comp_cfg, 0.5, s_lat, c_lat, "strict"
            )
            blend_rows.append({"lat": f"({int(s_lat)},{int(c_lat)})s", **b_res})
            if (s_lat, c_lat) in ((0.0, 0.0), (2.0, 3.0), (5.0, 5.0)):
                ov = b_res["overall"]
                bt = b_res["bootstrap"]
                ss = b_res["sessions"]
                assert isinstance(ov, dict) and isinstance(bt, dict) and isinstance(ss, dict)
                n_pos_s = sum(1 for s in SESSIONS if s in ss and ss[s]["roi_pct"] > 0.0)
                print(
                    f"  L0+{comp_id:8s} ({int(s_lat)},{int(c_lat)})s: px={ov['avg_entry_px']:.3f} "
                    f"R:R={fmt_rr(ov['realized_rr']):>5s} n={ov['n_traded']:3d} "
                    f"WR={ov['wr_pct']:5.1f}% ROI={ov['roi_pct']:+6.2f}% "
                    f"DD=${ov['max_dd']:5.2f} Sh={ov['sharpe']:+5.2f} [{n_pos_s}/5] "
                    f"CI=[{bt['ci_lo']:+5.2f}%, {bt['ci_hi']:+5.2f}%] P(>0)={bt['p_pos']:5.1f}%"
                )
        blends[f"L0+{comp_id}"] = blend_rows

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "inventory": inventory,
            "n_windows": len(windows),
            "surface_2d": surface,
            "prev_window_stats": prev_stats,
            "sweep_summary": sweep_summary,
            "l4_ablation": l4_ablation,
            "l3_60m_substudy": l3_60m,
            "champion_audits": champion_audits,
            "blends": blends,
        }
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved full JSON audit to {args.json_out}")


if __name__ == "__main__":
    main()
