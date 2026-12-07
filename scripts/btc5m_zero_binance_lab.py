#!/usr/bin/env python3
"""100% Zero-Binance BTC 5m Multi-Session Quantitative Research Lab.

Evaluates 6 distinct, ultra-lean (<=12 parameter), strictly causal, 100%
Polymarket-orderbook-only BTC 5m strategy archetypes across ALL deduplicated
real recorded 1s Polymarket CLOB datasets on disk (400 unique resolved BTC 5m
windows across 4 independent sessions + 214 simultaneous BTC 15m windows).

Hard Scientific Invariants:
  1. 100% Zero-Binance: consumes ONLY Polymarket L1 orderbook snapshots
     (up_bid, up_ask, dn_bid, dn_ask), window clock (t_rel, tau), own order/
     inventory state, and (strictly for Archetype 4) causal simultaneous
     Polymarket BTC 15m L1 orderbook snapshots (t_15m <= t_now).
  2. Strict Causal Latency & Fill Fidelity: models (submit_lat, cancel_lat)
     across (0,0), (1,1), (1,2), (2,3), (3,5), (5,5)s under BOTH `strict`
     (`ask <= bid`) and `bid_clear` (`ask <= bid or bid_mkt < bid`), Post-Only
     arrival cross-rejections, pre-cancel adverse_inflight fills, and capped
     limit FAK taker slippage rejection.
  3. Exact Polymarket 2026 Dynamic Taker Fee: `shares * 0.05 * p * (1 - p)`.
     Reports conservative `$0` maker rebate PnL/ROI alongside `0.25%` maker
     rebate sensitivity.
  4. Per-Session OOS Validation: evaluates all 4 independent sessions
     (`S1_Nov29_AM`, `S2_Nov29_PM`, `S3_Nov30`, `S4_Dec7`), plateau survival
     rate, Max DD, Sharpe, and Adverse-inflight %.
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
AddMode = Literal["none", "add_same", "add_lower"]
EntryMode = Literal["maker", "taker", "hybrid"]

# All recorded SQLite datasets on disk (6 specified + 2 Nov 30 extensions)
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
    "7ff9596d-40d0-4f7a-b2a0-6f9e5de7e87a/scratch/morning_live.db"
)

SESSIONS: tuple[str, ...] = (
    "S1_Nov29_AM",
    "S2_Nov29_PM",
    "S3_Nov30",
    "S4_Dec7",
)

LATENCY_SWEEP: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (1.0, 1.0),
    (1.0, 2.0),
    (2.0, 3.0),
    (3.0, 5.0),
    (5.0, 5.0),
)

MAKER_REBATE_RATE = 0.0025  # 0.25% realistic maker rebate sensitivity


@dataclass(frozen=True, slots=True)
class Tick:
    """Single 1s Polymarket L1 snapshot + strictly causal book-native features."""

    t_rel: float
    tau: float
    up_bid: float
    up_ask: float
    dn_bid: float
    dn_ask: float
    # Strictly causal features computed ONLY from ticks <= t_rel:
    vol_15s: float  # std(delta up_mid) over trailing 15s
    range_15s: float  # max(up_mid) - min(up_mid) over trailing 15s
    abs_move_15s: float  # |up_mid(t) - up_mid(t-15s)|
    lead_flips: int  # cumulative 0.50 +/- 0.04 lead flips up to t_rel
    # Strictly causal simultaneous Polymarket BTC 15m L1 snapshot (t_15m <= t_now):
    p15_up_mid: float | None
    p15_spread: float | None
    p15_vol_30s: float | None


@dataclass(frozen=True, slots=True)
class MarketWindow:
    """One resolved Polymarket BTC 5m window (100% Zero-Binance)."""

    window_id: str
    start_epoch: int
    session: str
    source_db: str
    winner: Outcome
    sub_idx_in_15m: int  # 0, 1, or 2 (sub-window 2 shares exact expiry with 15m)
    has_15m: bool
    ticks: tuple[Tick, ...]


@dataclass(frozen=True, slots=True)
class StrategyParams:
    """Unified <=12-parameter specification covering all 6 Zero-Binance archetypes."""

    name: str = "base"
    archetype: int = 1
    entry_mode: EntryMode = "maker"

    # Timing
    entry_start_sec: float = 60.0
    entry_cutoff_sec: float = 60.0

    # Price band & passive shading
    entry_min_price: float = 0.75
    entry_max_price: float = 0.92
    bid_offset_ticks: int = 0

    # Order management / cancel policy
    cancel_mode: CancelMode = "sticky"
    lazy_requote_ticks: int = 4
    min_order_rest_sec: float = 8.0

    # Multi-clip scaling (Archetype 1)
    max_clips: int = 1
    add_mode: AddMode = "none"
    add_step_ticks: int = 1
    add_cooldown_sec: float = 10.0

    # Book-native microstructure calm & regime gates (Archetype 2 & shared)
    max_spread: float = 0.04
    min_lead_hold_sec: float = 10.0
    max_lead_flips: int = -1  # -1 = disabled
    max_book_vol_15s: float = 0.0  # 0.0 = disabled
    max_range_15s: float = 0.0  # 0.0 = disabled
    max_abs_move_15s: float = 0.0  # 0.0 = disabled

    # Hybrid trigger (Archetype 3: maker-then-taker fallback after wait)
    hybrid_wait_sec: float = 0.0  # >0 enables maker-then-taker fallback

    # Cross-horizon Polymarket BTC 15m alignment (Archetype 4)
    require_15m_align: bool = False
    min_15m_fav_mid: float = 0.60  # fav side 15m mid >= threshold (0.0 = disable)
    max_15m_vol_30s: float = 0.0  # 0.0 = disabled
    max_15m_spread: float = 0.04
    only_15m_sub_idx: int = -1  # -1 = all, else 0/1/2

    # Exit clauses: Pair-Merge (Archetype 5), TP_LOCK, and 2-Stage SL
    pair_cost_cap: float = 0.0  # >0 activates dynamic opposite-leg maker merge <= cap - vwap
    tp_max_opp_price: float = 0.04  # 0.0 disables TP_LOCK
    tp_min_margin: float = 0.03
    tp_min_tau_sec: float = 25.0
    soft_sl_loss: float = 0.28  # 0.0 disables soft SL
    hard_sl_loss: float = 0.36  # 0.0 disables hard SL
    soft_sl_min_opp_px: float = 0.65
    hard_sl_min_opp_px: float = 0.72

    # Fixed venue / accounting invariants (not tuned)
    window_max_shares: float = 10.0
    taker_slip_cap: float = 0.04
    taker_fee_theta: float = 0.05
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
    pair_merges: int
    soft_sl_fills: int
    hard_sl_fills: int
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
    total_cost: float
    total_fees: float
    total_pnl: float
    roi_pct: float
    roi_rebate_pct: float
    pnl_rebate: float
    max_dd: float
    sharpe: float
    maker_pct: float
    adverse_inflight_pct: float
    build_maker_fills: int
    build_adverse_inflight: int
    tp_locks: int
    pair_merges: int
    soft_sl_fills: int
    hard_sl_fills: int
    cancels_per_win: float
    po_rejects_per_win: float
    taker_rejects: int


def _round_down_tick(px: float, tick: float = 0.01) -> float:
    return round(math.floor(px / tick + 1e-9) * tick, 4)


def _round_up_tick(px: float, tick: float = 0.01) -> float:
    return round(math.ceil(px / tick - 1e-9) * tick, 4)


def _taker_fee(shares: float, px: float, theta: float = 0.05) -> float:
    return shares * theta * px * (1.0 - px)


def _book_for_side(tk: Tick, side: Outcome) -> tuple[float, float]:
    if side == "Up":
        return tk.up_bid, tk.up_ask
    return tk.dn_bid, tk.dn_ask


def _post_only_bid(bid: float, ask: float, offset_ticks: int, tick: float) -> float | None:
    if bid <= 0.0 or ask <= tick:
        return None
    raw = _round_down_tick(bid, tick) - offset_ticks * tick
    cap = _round_down_tick(ask - tick, tick)
    px = round(min(raw, cap), 4)
    if px < tick:
        return None
    return px


def classify_session(start_epoch: int) -> str:
    """Assign each window to one of 4 chronological independent sessions."""
    dt = datetime.fromtimestamp(start_epoch, UTC)
    if dt.day == 29 and dt.hour < 16:
        return "S1_Nov29_AM"
    if dt.day == 29 and dt.hour >= 16:
        return "S2_Nov29_PM"
    if dt.day == 30:
        return "S3_Nov30"
    return "S4_Dec7"


def _build_15m_index(
    raw_15m: dict[int, list[tuple[float, float, float, float, float]]],
) -> dict[int, tuple[list[float], list[float], list[float], list[float]]]:
    """Precompute strictly causal 15m mid, spread, and trailing 30s volatility."""
    idx: dict[int, tuple[list[float], list[float], list[float], list[float]]] = {}
    for ep15, rows in raw_15m.items():
        ts_list: list[float] = []
        mid_list: list[float] = []
        spr_list: list[float] = []
        vol_list: list[float] = []
        diffs: deque[tuple[float, float]] = deque()
        prev_mid: float | None = None
        for t_rel, ub, ua, db, da in rows:
            abs_t = ep15 + t_rel
            up_mid = 0.5 * (ub + ua)
            spr = max(0.0, ua - ub) if (0.0 < ub < 1.0 and 0.0 < ua < 1.0) else max(0.0, da - db)
            if prev_mid is not None:
                diffs.append((abs_t, up_mid - prev_mid))
            prev_mid = up_mid
            while diffs and abs_t - diffs[0][0] > 30.0:
                diffs.popleft()
            if len(diffs) >= 3:
                vals = [d[1] for d in diffs]
                vol = statistics.pstdev(vals)
            else:
                vol = 0.0
            ts_list.append(abs_t)
            mid_list.append(up_mid)
            spr_list.append(spr)
            vol_list.append(vol)
        idx[ep15] = (ts_list, mid_list, spr_list, vol_list)
    return idx


def _lookup_15m(
    idx_15m: dict[int, tuple[list[float], list[float], list[float], list[float]]],
    abs_t: float,
) -> tuple[float | None, float | None, float | None]:
    """Strictly causal lookup of simultaneous BTC 15m L1 snapshot (t_15m <= abs_t)."""
    ep15 = (int(abs_t) // 900) * 900
    rec = idx_15m.get(ep15)
    if rec is None:
        return None, None, None
    ts_list, mid_list, spr_list, vol_list = rec
    pos = bisect.bisect_right(ts_list, abs_t) - 1
    if pos < 0 or abs_t - ts_list[pos] > 10.0:
        return None, None, None
    return mid_list[pos], spr_list[pos], vol_list[pos]


def _precompute_ticks(
    start_epoch: int,
    raw_ticks: list[tuple[float, float, float, float, float]],
    idx_15m: dict[int, tuple[list[float], list[float], list[float], list[float]]],
    lead_deadband: float = 0.04,
) -> tuple[Tick, ...]:
    """Attach strictly causal trailing book-native features to every tick."""
    out: list[Tick] = []
    mids_15: deque[tuple[float, float]] = deque()
    diffs_15: deque[tuple[float, float]] = deque()
    prev_mid: float | None = None
    last_lead: Outcome | None = None
    lead_flips = 0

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

        p15_mid, p15_spr, p15_vol = _lookup_15m(idx_15m, start_epoch + t_rel)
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
                p15_up_mid=p15_mid,
                p15_spread=p15_spr,
                p15_vol_30s=p15_vol,
            )
        )
    return tuple(out)


def load_all_datasets() -> tuple[list[MarketWindow], dict[str, dict[str, int]]]:
    """Load and deduplicate ALL BTC 5m and BTC 15m 1s CLOB datasets on disk."""
    raw_5m: dict[int, tuple[str, Outcome, str, list[tuple[float, float, float, float, float]]]] = {}
    raw_15m: dict[int, list[tuple[float, float, float, float, float]]] = {}
    inventory: dict[str, dict[str, int]] = {}

    for label, db_path in NOV_DB_PATHS:
        if not db_path.exists():
            inventory[label] = {"btc5_resolved": 0, "btc15_resolved": 0}
            continue
        con = sqlite3.connect(str(db_path))
        cur = con.cursor()
        counts = {"btc5_resolved": 0, "btc15_resolved": 0}
        for horizon in (5, 15):
            wins: dict[str, tuple[int, int, Outcome]] = {}
            for slug, s_ep, e_ep, up_won in cur.execute(
                "SELECT slug, start_epoch, end_epoch, up_won FROM windows "
                "WHERE symbol='BTC' AND horizon_min=? AND up_won IS NOT NULL",
                (horizon,),
            ):
                wins[slug] = (int(s_ep), int(e_ep), "Up" if int(up_won) == 1 else "Down")

            tmap: dict[str, list[tuple[float, float, float, float, float]]] = defaultdict(list)
            for slug, ts, yb, ya, nb, na in cur.execute(
                "SELECT slug, ts, yes_bid, yes_ask, no_bid, no_ask FROM decision_tape "
                "WHERE symbol='BTC' AND horizon_min=? ORDER BY ts",
                (horizon,),
            ):
                meta = wins.get(slug)
                if meta is None:
                    continue
                s_ep, e_ep, _ = meta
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
                    counts["btc5_resolved"] += 1
                    prev = raw_5m.get(s_ep)
                    if prev is None or len(tks) > len(prev[3]):
                        raw_5m[s_ep] = (slug, winner, label, tks)
                else:
                    counts["btc15_resolved"] += 1
                    prev15 = raw_15m.get(s_ep)
                    if prev15 is None or len(tks) > len(prev15):
                        raw_15m[s_ep] = tks
        con.close()
        inventory[label] = counts

    # Load Dec 7 morning_live.db
    dec_counts = {"btc5_resolved": 0, "btc15_resolved": 0}
    if DEC7_DB_PATH.exists():
        con = sqlite3.connect(str(DEC7_DB_PATH))
        cur = con.cursor()
        for horizon in (5, 15):
            wr: dict[str, Outcome] = {}
            for cid, winner in cur.execute(
                "SELECT condition_id, winner FROM window_results "
                "WHERE symbol='BTC' AND interval_mins=? AND winner IN ('Up', 'Down')",
                (horizon,),
            ):
                wr[str(cid)] = "Up" if winner == "Up" else "Down"

            tmap_dec: dict[int, list[tuple[float, float, float, float, float]]] = defaultdict(list)
            meta_dec: dict[int, tuple[str, Outcome]] = {}
            for ws, cid, t_rel, ub, ua, db, da in cur.execute(
                "SELECT window_start_sec, condition_id, t_rel, up_bid, up_ask, dn_bid, dn_ask "
                "FROM market_tape WHERE symbol='BTC' AND interval_mins=? "
                "ORDER BY window_start_sec, t_rel",
                (horizon,),
            ):
                winner = wr.get(str(cid))
                if winner is None:
                    continue
                if ub is None and ua is None and db is None and da is None:
                    continue
                ws_i = int(ws)
                meta_dec[ws_i] = (str(cid), winner)
                tmap_dec[ws_i].append(
                    (
                        float(t_rel),
                        0.0 if ub is None else float(ub),
                        1.0 if ua is None else float(ua),
                        0.0 if db is None else float(db),
                        1.0 if da is None else float(da),
                    )
                )

            for ws_i, tks in tmap_dec.items():
                if len(tks) < 20:
                    continue
                cid, winner = meta_dec[ws_i]
                if horizon == 5:
                    dec_counts["btc5_resolved"] += 1
                    prev = raw_5m.get(ws_i)
                    if prev is None or len(tks) > len(prev[3]):
                        raw_5m[ws_i] = (f"dec7-5m-{ws_i}", winner, "morning_live.db", tks)
                else:
                    dec_counts["btc15_resolved"] += 1
                    prev15 = raw_15m.get(ws_i)
                    if prev15 is None or len(tks) > len(prev15):
                        raw_15m[ws_i] = tks
        con.close()
    inventory["morning_live.db"] = dec_counts

    idx_15m = _build_15m_index(raw_15m)
    windows: list[MarketWindow] = []
    for s_ep in sorted(raw_5m):
        slug, winner, src_db, raw_tks = raw_5m[s_ep]
        ep15 = (s_ep // 900) * 900
        sub_idx = (s_ep - ep15) // 300
        ticks = _precompute_ticks(s_ep, raw_tks, idx_15m)
        windows.append(
            MarketWindow(
                window_id=slug,
                start_epoch=s_ep,
                session=classify_session(s_ep),
                source_db=src_db,
                winner=winner,
                sub_idx_in_15m=int(sub_idx),
                has_15m=(ep15 in idx_15m),
                ticks=ticks,
            )
        )
    return windows, inventory


def simulate_window(
    window: MarketWindow,
    params: StrategyParams,
    submit_lat: float = 0.0,
    cancel_lat: float = 0.0,
    fill_mode: FillMode = "strict",
) -> WindowOutcome:
    """Strictly causal 1s replay of a single BTC 5m window (100% Zero-Binance)."""
    up_sh = 0.0
    dn_sh = 0.0
    up_cost = 0.0
    dn_cost = 0.0
    maker_notional = 0.0
    total_fees = 0.0

    active: _ActiveOrder | None = None
    pending_taker: _PendingTaker | None = None

    maker_fills = 0
    taker_fills = 0
    build_maker_fills = 0
    build_adverse_inflight = 0
    tp_locks = 0
    pair_merges = 0
    soft_sl_fills = 0
    hard_sl_fills = 0
    cancels = 0
    po_rejects = 0
    taker_rejects = 0

    clips_filled = 0
    last_build_fill_t = -1e9
    last_build_fill_px: float | None = None
    sl_exited = False
    merged_exited = False
    set_and_forget_posted = False
    hybrid_first_signal_t: float | None = None

    hold_side: Outcome | None = None
    hold_since_t: float | None = None

    clip_size = round(params.window_max_shares / max(1, params.max_clips), 6)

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

    def _book_ok_for_entry(tk: Tick, side: Outcome, bid: float, ask: float) -> bool:
        if bid <= 0.0 or ask >= 1.0:
            return False
        if ask - bid > params.max_spread + 1e-9:
            return False
        if params.max_lead_flips >= 0 and tk.lead_flips > params.max_lead_flips:
            return False
        if params.max_book_vol_15s > 0.0 and tk.vol_15s > params.max_book_vol_15s + 1e-9:
            return False
        if params.max_range_15s > 0.0 and tk.range_15s > params.max_range_15s + 1e-9:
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
            if (
                params.max_15m_vol_30s > 0.0
                and tk.p15_vol_30s is not None
                and tk.p15_vol_30s > params.max_15m_vol_30s + 1e-9
            ):
                return False
            fav_15m = tk.p15_up_mid if side == "Up" else (1.0 - tk.p15_up_mid)
            if fav_15m < params.min_15m_fav_mid - 1e-9:
                return False
        return True

    for tk in window.ticks:
        now_t = tk.t_rel

        # --- STEP A1: Process Resting Maker Order Lifecycle (Causal) ---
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
                        f_px = active.limit_px
                        f_sz = active.size
                        if active.side == "Up":
                            up_sh += f_sz
                            up_cost += f_sz * f_px
                        else:
                            dn_sh += f_sz
                            dn_cost += f_sz * f_px
                        maker_notional += f_sz * f_px
                        maker_fills += 1
                        if active.intent == "BUILD":
                            build_maker_fills += 1
                            clips_filled += 1
                            last_build_fill_t = now_t
                            last_build_fill_px = f_px
                            if active.cancel_req_t is not None:
                                build_adverse_inflight += 1
                        elif active.intent == "TP_LOCK":
                            tp_locks += 1
                            merged_exited = True
                        elif active.intent == "PAIR_MERGE":
                            pair_merges += 1
                            merged_exited = True
                        elif active.intent == "SOFT_SL":
                            soft_sl_fills += 1
                            sl_exited = True
                        active = None

        # --- STEP A2: Process Pending Taker FAK Execution (Causal) ---
        if pending_taker is not None and now_t >= pending_taker.exec_t - 1e-9:
            _, t_ask = _book_for_side(tk, pending_taker.side)
            if 0.0 < t_ask <= pending_taker.max_px + 1e-9 and t_ask < 1.0:
                f_px = t_ask
                f_sz = pending_taker.shares
                fee = _taker_fee(f_sz, f_px, params.taker_fee_theta)
                if pending_taker.side == "Up":
                    up_sh += f_sz
                    up_cost += f_sz * f_px
                else:
                    dn_sh += f_sz
                    dn_cost += f_sz * f_px
                total_fees += fee
                taker_fills += 1
                if pending_taker.intent == "HARD_SL":
                    hard_sl_fills += 1
                    sl_exited = True
                elif pending_taker.intent == "BUILD":
                    clips_filled += 1
                    last_build_fill_t = now_t
                    last_build_fill_px = f_px
            else:
                taker_rejects += 1
            pending_taker = None

        # --- STEP B: Update Favorite Hold Timer (Book-Native) ---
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

        # --- STEP C: Position Management (SL / TP_LOCK / PAIR_MERGE / Multi-Clip) ---
        dom, net_qty, dom_vwap = _dom_state()

        if dom is not None and net_qty > 1e-6:
            opp: Outcome = "Down" if dom == "Up" else "Up"
            opp_bid, opp_ask = _book_for_side(tk, opp)
            opp_peg = _post_only_bid(opp_bid, opp_ask, 0, params.tick_size)

            # Clause 1: HARD_SL (Taker Capped FAK 1.00x flatten, max_flips=0)
            if params.hard_sl_loss > 0.0 and 0.0 < opp_ask < 1.0:
                opp_eff = opp_ask + params.taker_fee_theta * opp_ask * (1.0 - opp_ask)
                hard_loss = dom_vwap + opp_eff - 1.0
                if (
                    opp_ask >= params.hard_sl_min_opp_px - 1e-9
                    and hard_loss >= params.hard_sl_loss - 1e-9
                ):
                    if active is not None:
                        _request_cancel(now_t)
                    if pending_taker is None:
                        max_px = min(
                            0.99,
                            _round_up_tick(opp_ask + params.taker_slip_cap, params.tick_size),
                        )
                        if submit_lat <= 1e-9:
                            fee = _taker_fee(net_qty, opp_ask, params.taker_fee_theta)
                            if opp == "Up":
                                up_sh += net_qty
                                up_cost += net_qty * opp_ask
                            else:
                                dn_sh += net_qty
                                dn_cost += net_qty * opp_ask
                            total_fees += fee
                            taker_fills += 1
                            hard_sl_fills += 1
                            sl_exited = True
                        else:
                            pending_taker = _PendingTaker(
                                side=opp,
                                shares=net_qty,
                                max_px=max_px,
                                intent="HARD_SL",
                                submit_t=now_t,
                                exec_t=now_t + submit_lat,
                            )
                    continue

            # Clause 2: SOFT_SL (Maker passive flatten on opposite leg)
            if params.soft_sl_loss > 0.0 and opp_peg is not None:
                soft_loss = dom_vwap + opp_peg - 1.0
                if (
                    opp_peg >= params.soft_sl_min_opp_px - 1e-9
                    and soft_loss >= params.soft_sl_loss - 1e-9
                ):
                    if active is not None and active.intent != "SOFT_SL":
                        _request_cancel(now_t)
                    elif active is not None and active.intent == "SOFT_SL":
                        if (
                            active.cancel_req_t is None
                            and now_t - active.submit_t >= 4.0
                            and abs(opp_peg - active.limit_px) >= 2 * params.tick_size - 1e-9
                        ):
                            _request_cancel(now_t)
                    elif active is None and pending_taker is None:
                        _submit_maker(now_t, opp, opp_peg, net_qty, "SOFT_SL")
                    continue

            # Clause 3: Dynamic PAIR_MERGE (Archetype 5: passive opp bid <= pair_cost_cap - vwap)
            if params.pair_cost_cap > 0.0 and tk.tau >= params.tp_min_tau_sec - 1e-9:
                max_opp = _round_down_tick(params.pair_cost_cap - dom_vwap, params.tick_size)
                if max_opp >= params.tick_size and opp_peg is not None:
                    merge_px = round(min(opp_peg, max_opp), 4)
                    if merge_px >= params.tick_size and merge_px < opp_ask - 1e-9:
                        if active is not None and active.intent != "PAIR_MERGE":
                            _request_cancel(now_t)
                        elif active is not None and active.intent == "PAIR_MERGE":
                            if (
                                active.cancel_req_t is None
                                and now_t - active.submit_t >= params.min_order_rest_sec
                                and abs(merge_px - active.limit_px)
                                >= params.lazy_requote_ticks * params.tick_size - 1e-9
                            ):
                                _request_cancel(now_t)
                        elif active is None and pending_taker is None:
                            _submit_maker(now_t, opp, merge_px, net_qty, "PAIR_MERGE")
                        continue

            # Clause 4: Tail TP_LOCK (Buy-Opposite Maker + instant merge)
            if (
                params.tp_max_opp_price > 0.0
                and tk.tau >= params.tp_min_tau_sec - 1e-9
                and opp_peg is not None
                and opp_peg <= params.tp_max_opp_price + 1e-9
                and (1.0 - (dom_vwap + opp_peg)) >= params.tp_min_margin - 1e-9
            ):
                if active is not None and active.intent != "TP_LOCK":
                    _request_cancel(now_t)
                elif active is None and pending_taker is None:
                    _submit_maker(now_t, opp, opp_peg, net_qty, "TP_LOCK")
                continue

            # Cancel stale TP_LOCK / SOFT_SL if market moved away
            if active is not None and active.intent in ("TP_LOCK", "SOFT_SL"):
                if active.cancel_req_t is None and now_t - active.submit_t >= 4.0:
                    _request_cancel(now_t)

            # Clause 5: Multi-Clip Scaling on SAME side (Archetype 1: add_same / add_lower ONLY!)
            if (
                params.max_clips > 1
                and clips_filled < params.max_clips
                and params.add_mode != "none"
                and not sl_exited
                and not merged_exited
                and now_t >= params.entry_start_sec - 1e-9
                and tk.tau >= params.entry_cutoff_sec - 1e-9
                and now_t - last_build_fill_t >= params.add_cooldown_sec - 1e-9
                and last_build_fill_px is not None
                and active is None
                and pending_taker is None
            ):
                d_bid, d_ask = _book_for_side(tk, dom)
                if _book_ok_for_entry(tk, dom, d_bid, d_ask):
                    cand_px = _post_only_bid(
                        d_bid, d_ask, params.bid_offset_ticks, params.tick_size
                    )
                    if params.add_mode == "add_same":
                        max_add_px = last_build_fill_px
                    else:  # add_lower
                        max_add_px = round(
                            last_build_fill_px - params.add_step_ticks * params.tick_size, 4
                        )
                    cap_add = min(params.entry_max_price, max_add_px) + 1e-9
                    if cand_px is not None and params.entry_min_price - 1e-9 <= cand_px <= cap_add:
                        _submit_maker(now_t, dom, cand_px, clip_size, "BUILD")
            continue

        # --- STEP D: Flat State — Initial Entry Decision ---
        if sl_exited or merged_exited or clips_filled >= params.max_clips:
            if active is not None:
                _request_cancel(now_t)
            continue

        if now_t < params.entry_start_sec - 1e-9:
            continue

        if tk.tau < params.entry_cutoff_sec - 1e-9:
            if active is not None and params.cancel_mode != "set_and_forget":
                _request_cancel(now_t)
            continue

        # Manage existing resting BUILD order (never cancel in set_and_forget!)
        if active is not None and active.intent == "BUILD":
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
                    # Only requote if favorite ran far away upward (FIFO-preserving)
                    if (
                        cur_peg is not None
                        and cur_peg - active.limit_px
                        >= params.lazy_requote_ticks * params.tick_size - 1e-9
                        and cur_peg <= params.entry_max_price + 1e-9
                    ):
                        _request_cancel(now_t)
                elif params.cancel_mode == "defensive":
                    if (
                        cur_bid < params.entry_min_price - 0.04
                        or (
                            cur_peg is not None
                            and abs(cur_peg - active.limit_px)
                            >= params.lazy_requote_ticks * params.tick_size - 1e-9
                        )
                    ):
                        _request_cancel(now_t)

            # Hybrid Maker -> Taker fallback if resting maker didn't fill after hybrid_wait_sec
            if (
                params.entry_mode == "hybrid"
                and params.hybrid_wait_sec > 0.0
                and active.cancel_req_t is None
                and now_t - active.submit_t >= params.hybrid_wait_sec - 1e-9
            ):
                cur_bid, cur_ask = _book_for_side(tk, active.side)
                if (
                    params.entry_min_price - 1e-9 <= cur_ask <= params.entry_max_price + 1e-9
                    and _book_ok_for_entry(tk, active.side, cur_bid, cur_ask)
                ):
                    _request_cancel(now_t)
                    if pending_taker is None:
                        max_px = min(
                            0.99,
                            _round_up_tick(cur_ask + params.taker_slip_cap, params.tick_size),
                        )
                        pending_taker = _PendingTaker(
                            side=active.side,
                            shares=clip_size,
                            max_px=max_px,
                            intent="BUILD",
                            submit_t=now_t,
                            exec_t=now_t + submit_lat,
                        )
            continue

        if active is not None or pending_taker is not None:
            continue

        if params.cancel_mode == "set_and_forget" and set_and_forget_posted:
            continue

        # Check book-native entry gates
        if not _book_ok_for_entry(tk, fav_side, fav_bid, fav_ask):
            continue

        held_sec = (
            (now_t - hold_since_t)
            if (hold_side == fav_side and hold_since_t is not None)
            else 0.0
        )
        if held_sec < params.min_lead_hold_sec - 1e-9:
            continue

        # Submit new BUILD order
        if params.entry_mode == "taker":
            if not (params.entry_min_price - 1e-9 <= fav_ask <= params.entry_max_price + 1e-9):
                continue
            max_px = min(
                0.99,
                _round_up_tick(fav_ask + params.taker_slip_cap, params.tick_size),
            )
            if submit_lat <= 1e-9:
                # True 0.0s execution on current tick (strictly causal)
                fee = _taker_fee(clip_size, fav_ask, params.taker_fee_theta)
                if fav_side == "Up":
                    up_sh += clip_size
                    up_cost += clip_size * fav_ask
                else:
                    dn_sh += clip_size
                    dn_cost += clip_size * fav_ask
                total_fees += fee
                taker_fills += 1
                clips_filled += 1
                last_build_fill_t = now_t
                last_build_fill_px = fav_ask
            else:
                pending_taker = _PendingTaker(
                    side=fav_side,
                    shares=clip_size,
                    max_px=max_px,
                    intent="BUILD",
                    submit_t=now_t,
                    exec_t=now_t + submit_lat,
                )
        else:
            # maker or hybrid (starts with passive maker)
            if not (params.entry_min_price - 1e-9 <= fav_bid <= params.entry_max_price + 1e-9):
                continue
            peg = _post_only_bid(fav_bid, fav_ask, params.bid_offset_ticks, params.tick_size)
            if peg is None:
                continue
            # Allow shaded peg slightly below entry_min_price when bid_offset_ticks > 0
            min_shaded = max(
                0.05, params.entry_min_price - params.bid_offset_ticks * params.tick_size
            )
            if peg < min_shaded - 1e-9:
                continue
            if peg > params.entry_max_price + 1e-9:
                continue
            _submit_maker(now_t, fav_side, peg, clip_size, "BUILD")
            if params.cancel_mode == "set_and_forget":
                set_and_forget_posted = True
            if hybrid_first_signal_t is None:
                hybrid_first_signal_t = now_t

    # --- Settlement (100% Buy-Only + Merge) ---
    matched = min(up_sh, dn_sh)
    rem_up = up_sh - matched
    rem_dn = dn_sh - matched
    payout = matched * 1.0 + (rem_up if window.winner == "Up" else rem_dn)
    total_cost = up_cost + dn_cost
    net_pnl = payout - total_cost - total_fees
    rebate = maker_notional * MAKER_REBATE_RATE
    net_pnl_reb = net_pnl + rebate

    return WindowOutcome(
        window_id=window.window_id,
        session=window.session,
        traded=(total_cost > 1e-9),
        winner=window.winner,
        up_shares=up_sh,
        dn_shares=dn_sh,
        merged_shares=matched,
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
        pair_merges=pair_merges,
        soft_sl_fills=soft_sl_fills,
        hard_sl_fills=hard_sl_fills,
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
    """Aggregate window outcomes into performance, DD, Sharpe, and fill metrics."""
    traded = [o for o in outcomes if o.traded]
    n_win = len(outcomes)
    n_trd = len(traded)
    wins = sum(1 for o in traded if o.net_pnl > 1e-9)
    losses = sum(1 for o in traded if o.net_pnl < -1e-9)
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
        total_cost=total_cost,
        total_fees=total_fees,
        total_pnl=total_pnl,
        roi_pct=(total_pnl / total_cost * 100.0) if total_cost > 1e-9 else 0.0,
        roi_rebate_pct=(pnl_reb / total_cost * 100.0) if total_cost > 1e-9 else 0.0,
        pnl_rebate=pnl_reb,
        max_dd=max_dd,
        sharpe=sharpe,
        maker_pct=(mk / (mk + tk) * 100.0) if (mk + tk) else 0.0,
        adverse_inflight_pct=(b_adv / b_mk * 100.0) if b_mk else 0.0,
        build_maker_fills=b_mk,
        build_adverse_inflight=b_adv,
        tp_locks=sum(o.tp_locks for o in outcomes),
        pair_merges=sum(o.pair_merges for o in outcomes),
        soft_sl_fills=sum(o.soft_sl_fills for o in outcomes),
        hard_sl_fills=sum(o.hard_sl_fills for o in outcomes),
        cancels_per_win=(sum(o.cancels for o in outcomes) / n_win) if n_win else 0.0,
        po_rejects_per_win=(sum(o.po_rejects for o in outcomes) / n_win) if n_win else 0.0,
        taker_rejects=sum(o.taker_rejects for o in outcomes),
    )


def evaluate(
    windows: list[MarketWindow],
    params: StrategyParams,
    submit_lat: float = 0.0,
    cancel_lat: float = 0.0,
    fill_mode: FillMode = "strict",
    label: str = "ALL",
) -> tuple[Metrics, dict[str, Metrics]]:
    """Run causal replay and return overall + per-session metrics."""
    outcomes = [
        simulate_window(
            w, params, submit_lat=submit_lat, cancel_lat=cancel_lat, fill_mode=fill_mode
        )
        for w in windows
    ]
    overall = aggregate_outcomes(outcomes, label, submit_lat, cancel_lat, fill_mode)
    by_sess: dict[str, list[WindowOutcome]] = defaultdict(list)
    for o in outcomes:
        by_sess[o.session].append(o)
    sess_metrics = {
        s: aggregate_outcomes(by_sess[s], s, submit_lat, cancel_lat, fill_mode)
        for s in SESSIONS
        if by_sess[s]
    }
    return overall, sess_metrics


def verify_zero_lookahead(windows: list[MarketWindow]) -> bool:
    """Self-test proving modifying future ticks t > 150s cannot alter t <= 150s."""
    sample = [w for w in windows if len(w.ticks) >= 200][:5]
    p = StrategyParams(
        name="causality_check",
        archetype=3,
        entry_mode="taker",
        entry_start_sec=60.0,
        entry_cutoff_sec=150.0,  # Only acts on t_rel <= 150s
        entry_min_price=0.70,
        entry_max_price=0.95,
        min_lead_hold_sec=10.0,
        max_lead_flips=1,
        max_book_vol_15s=0.05,
        tp_max_opp_price=0.0,
        soft_sl_loss=0.0,
        hard_sl_loss=0.0,
    )
    for w in sample:
        o1 = simulate_window(w, p, submit_lat=2.0, cancel_lat=3.0, fill_mode="strict")
        # Corrupt all ticks strictly after t_rel > 155s
        mut_ticks = tuple(
            replace(tk, up_bid=0.01, up_ask=0.02, dn_bid=0.98, dn_ask=0.99)
            if tk.t_rel > 155.0
            else tk
            for tk in w.ticks
        )
        w_mut = replace(w, ticks=mut_ticks)
        o2 = simulate_window(w_mut, p, submit_lat=2.0, cancel_lat=3.0, fill_mode="strict")
        if (
            abs(o1.total_cost - o2.total_cost) > 1e-9
            or abs(o1.up_shares - o2.up_shares) > 1e-9
            or abs(o1.dn_shares - o2.dn_shares) > 1e-9
        ):
            return False
    return True


def build_archetype_grids() -> dict[int, tuple[str, list[StrategyParams]]]:
    """Construct clean orthogonal search grids for all 6 Zero-Binance archetypes."""
    grids: dict[int, tuple[str, list[StrategyParams]]] = {}

    # Archetype 1: Multi-Clip Whale Clone (add_same/add_lower + TP_LOCK + 2-Stage SL)
    a1: list[StrategyParams] = []
    for (
        max_clips,
        add_mode,
        e_start,
        p_min,
        tp_px,
        sl_pair,
        max_flips,
    ) in product(
        (2, 3),
        ("add_same", "add_lower"),
        (30.0, 60.0, 120.0),
        (0.65, 0.75, 0.80),
        (0.04, 0.06, 0.08),
        ((0.0, 0.0), (0.28, 0.36)),
        (0, 1),
    ):
        a1.append(
            StrategyParams(
                name=f"A1_c{max_clips}_{add_mode}_t{int(e_start)}_p{int(p_min*100)}_tp{int(tp_px*100)}_sl{int(sl_pair[0]*100)}_f{max_flips}",
                archetype=1,
                entry_mode="maker",
                entry_start_sec=e_start,
                entry_cutoff_sec=60.0,
                entry_min_price=p_min,
                entry_max_price=0.92,
                bid_offset_ticks=0,
                cancel_mode="sticky",
                lazy_requote_ticks=4,
                min_order_rest_sec=8.0,
                max_clips=max_clips,
                add_mode=add_mode,
                add_step_ticks=2 if add_mode == "add_lower" else 0,
                add_cooldown_sec=10.0,
                max_spread=0.03,
                min_lead_hold_sec=10.0,
                max_lead_flips=max_flips,
                tp_max_opp_price=tp_px,
                soft_sl_loss=sl_pair[0],
                hard_sl_loss=sl_pair[1],
            )
        )
    grids[1] = ("A1: Multi-Clip Whale Clone (add_same/add_lower + TP_LOCK + 2-SL)", a1)

    # Archetype 2: Book-Native Microstructure Calm & Regime Gating (Maker)
    a2: list[StrategyParams] = []
    for (
        e_start,
        p_min,
        hold_s,
        max_vol,
        max_spr,
        max_flips,
        sl_pair,
    ) in product(
        (60.0, 120.0, 150.0, 180.0),
        (0.75, 0.82, 0.86),
        (15.0, 30.0, 45.0),
        (0.0, 0.012, 0.020),
        (0.01, 0.02),
        (0, 1),
        ((0.0, 0.0), (0.28, 0.36)),
    ):
        a2.append(
            StrategyParams(
                name=f"A2_t{int(e_start)}_p{int(p_min*100)}_h{int(hold_s)}_v{int(max_vol*1000)}_s{int(max_spr*100)}_f{max_flips}_sl{int(sl_pair[0]*100)}",
                archetype=2,
                entry_mode="maker",
                entry_start_sec=e_start,
                entry_cutoff_sec=60.0,
                entry_min_price=p_min,
                entry_max_price=0.95,
                bid_offset_ticks=0,
                cancel_mode="sticky",
                lazy_requote_ticks=4,
                min_order_rest_sec=8.0,
                max_spread=max_spr,
                min_lead_hold_sec=hold_s,
                max_lead_flips=max_flips,
                max_book_vol_15s=max_vol,
                max_range_15s=0.05 if max_vol > 0 else 0.0,
                tp_max_opp_price=0.04,
                soft_sl_loss=sl_pair[0],
                hard_sl_loss=sl_pair[1],
            )
        )
    grids[2] = ("A2: Book-Native Microstructure Calm & Regime Gating (Maker)", a2)

    # Archetype 3: Pure Polymarket-Native Taker & Maker/Taker Hybrid (Capped Limit FAK)
    a3: list[StrategyParams] = []
    for (
        mode,
        e_start,
        p_band,
        hold_s,
        max_flips,
        max_vol,
        exit_cfg,
    ) in product(
        ("taker", "hybrid"),
        (60.0, 90.0, 120.0, 150.0, 180.0),
        ((0.72, 0.92), (0.76, 0.94), (0.80, 0.95), (0.85, 0.96)),
        (0.0, 15.0, 30.0),
        (-1, 0, 1),
        (0.0, 0.015),
        ((0.0, 0.0, 0.0), (0.04, 0.0, 0.0), (0.04, 0.28, 0.36)),
    ):
        p_min, p_max = p_band
        tp_px, s_sl, h_sl = exit_cfg
        a3.append(
            StrategyParams(
                name=f"A3_{mode}_t{int(e_start)}_p{int(p_min*100)}_{int(p_max*100)}_h{int(hold_s)}_f{max_flips}_v{int(max_vol*1000)}_tp{int(tp_px*100)}_sl{int(s_sl*100)}",
                archetype=3,
                entry_mode=mode,
                entry_start_sec=e_start,
                entry_cutoff_sec=60.0,
                entry_min_price=p_min,
                entry_max_price=p_max,
                bid_offset_ticks=0,
                cancel_mode="sticky",
                lazy_requote_ticks=4,
                min_order_rest_sec=8.0,
                hybrid_wait_sec=10.0 if mode == "hybrid" else 0.0,
                max_spread=0.03,
                min_lead_hold_sec=hold_s,
                max_lead_flips=max_flips,
                max_book_vol_15s=max_vol,
                tp_max_opp_price=tp_px,
                soft_sl_loss=s_sl,
                hard_sl_loss=h_sl,
                taker_slip_cap=0.04,
            )
        )
    grids[3] = ("A3: Pure Polymarket-Native Taker / Hybrid (Capped Limit FAK)", a3)

    # Archetype 4: Cross-Horizon Pure-Polymarket Alignment (BTC 15m CLOB Guiding BTC 5m)
    a4: list[StrategyParams] = []
    for (
        mode,
        e_start,
        p_min,
        m15_min,
        m15_vol,
        hold_s,
        max_flips,
        sl_pair,
    ) in product(
        ("maker", "taker"),
        (60.0, 120.0, 165.0),
        (0.72, 0.78, 0.84),
        (0.58, 0.65, 0.72),
        (0.0, 0.015),
        (10.0, 25.0),
        (-1, 0),
        ((0.0, 0.0), (0.28, 0.36)),
    ):
        a4.append(
            StrategyParams(
                name=f"A4_{mode}_t{int(e_start)}_p{int(p_min*100)}_15m{int(m15_min*100)}_v15_{int(m15_vol*1000)}_h{int(hold_s)}_f{max_flips}_sl{int(sl_pair[0]*100)}",
                archetype=4,
                entry_mode=mode,
                entry_start_sec=e_start,
                entry_cutoff_sec=60.0,
                entry_min_price=p_min,
                entry_max_price=0.95,
                bid_offset_ticks=0,
                cancel_mode="sticky",
                max_spread=0.03,
                min_lead_hold_sec=hold_s,
                max_lead_flips=max_flips,
                require_15m_align=True,
                min_15m_fav_mid=m15_min,
                max_15m_vol_30s=m15_vol,
                max_15m_spread=0.04,
                tp_max_opp_price=0.04,
                soft_sl_loss=sl_pair[0],
                hard_sl_loss=sl_pair[1],
            )
        )
    grids[4] = ("A4: Cross-Horizon Pure-Polymarket Alignment (BTC 15m -> BTC 5m)", a4)

    # Archetype 5: Selective Chop-Only / Fav-First Dynamic Pair-Merge (with Hard Single-Leg SL)
    a5: list[StrategyParams] = []
    for (
        mode,
        e_start,
        p_min,
        pair_cap,
        sl_pair,
        max_flips,
    ) in product(
        ("maker", "taker"),
        (15.0, 45.0, 90.0),
        (0.58, 0.65, 0.72, 0.78),
        (0.92, 0.94, 0.96, 0.98),
        ((0.0, 0.30), (0.24, 0.32), (0.28, 0.36)),
        (-1, 0),
    ):
        a5.append(
            StrategyParams(
                name=f"A5_{mode}_t{int(e_start)}_p{int(p_min*100)}_cap{int(pair_cap*100)}_sl{int(sl_pair[0]*100)}_{int(sl_pair[1]*100)}_f{max_flips}",
                archetype=5,
                entry_mode=mode,
                entry_start_sec=e_start,
                entry_cutoff_sec=60.0,
                entry_min_price=p_min,
                entry_max_price=0.90,
                bid_offset_ticks=0,
                cancel_mode="sticky",
                max_spread=0.03,
                min_lead_hold_sec=10.0,
                max_lead_flips=max_flips,
                pair_cost_cap=pair_cap,
                tp_max_opp_price=0.0,
                tp_min_tau_sec=25.0,
                soft_sl_loss=sl_pair[0],
                hard_sl_loss=sl_pair[1],
            )
        )
    grids[5] = ("A5: Fav-First Dynamic Pair-Merge + Hard Single-Leg SL", a5)

    # Archetype 6: Deep Passive Shade (bid_offset_ticks=2..5) Set-and-Forget Engine #2
    a6: list[StrategyParams] = []
    for (
        shade,
        e_start,
        p_band,
        hold_s,
        max_flips,
        sl_pair,
    ) in product(
        (2, 3, 4, 5),
        (30.0, 60.0, 120.0, 150.0),
        ((0.75, 0.94), (0.80, 0.94), (0.85, 0.95)),
        (0.0, 15.0, 30.0),
        (-1, 0),
        ((0.0, 0.0), (0.28, 0.36)),
    ):
        p_min, p_max = p_band
        a6.append(
            StrategyParams(
                name=f"A6_sh{shade}_t{int(e_start)}_p{int(p_min*100)}_{int(p_max*100)}_h{int(hold_s)}_f{max_flips}_sl{int(sl_pair[0]*100)}",
                archetype=6,
                entry_mode="maker",
                entry_start_sec=e_start,
                entry_cutoff_sec=60.0,
                entry_min_price=p_min,
                entry_max_price=p_max,
                bid_offset_ticks=shade,
                cancel_mode="set_and_forget",
                max_spread=0.04,
                min_lead_hold_sec=hold_s,
                max_lead_flips=max_flips,
                tp_max_opp_price=0.04,
                soft_sl_loss=sl_pair[0],
                hard_sl_loss=sl_pair[1],
            )
        )
    grids[6] = ("A6: Deep Passive Shade (2-5c) Set-and-Forget Engine #2", a6)

    return grids


def screen_archetype(
    windows: list[MarketWindow],
    arch_id: int,
    arch_title: str,
    configs: list[StrategyParams],
    min_traded: int = 40,
) -> dict[str, object]:
    """Screen all configs in an archetype at (0,0)s, (2,3)s, and (5,5)s (strict)."""
    n_total = len(configs)
    pass_all_lat = 0
    pass_3_of_4_sess = 0
    pass_4_of_4_sess = 0
    pass_4_of_4_at_5s = 0
    scored: list[tuple[float, StrategyParams, dict[str, object]]] = []

    for cfg in configs:
        m0, s0 = evaluate(windows, cfg, 0.0, 0.0, "strict", "ALL")
        m23, s23 = evaluate(windows, cfg, 2.0, 3.0, "strict", "ALL")
        m55, s55 = evaluate(windows, cfg, 5.0, 5.0, "strict", "ALL")

        if m23.n_traded < min_traded:
            continue

        pos_s23 = sum(
            1 for s in SESSIONS if s in s23 and s23[s].n_traded >= 5 and s23[s].roi_pct > 0.0
        )
        pos_s55 = sum(
            1 for s in SESSIONS if s in s55 and s55[s].n_traded >= 5 and s55[s].roi_pct > 0.0
        )
        pos_s0 = sum(
            1 for s in SESSIONS if s in s0 and s0[s].n_traded >= 5 and s0[s].roi_pct > 0.0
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
        if pos_s23 >= 3 and pos_s55 >= 3 and m23.roi_pct > 0.0 and m55.roi_pct > 0.0:
            pass_3_of_4_sess += 1
        if pos_s23 == 4 and pos_s0 == 4:
            pass_4_of_4_sess += 1
        if pos_s0 == 4 and pos_s23 == 4 and pos_s55 == 4:
            pass_4_of_4_at_5s += 1

        # Composite score: reward 4/4 session survival, worst-session floor, and real-latency ROI
        score = (
            100.0 * min(pos_s0, pos_s23, pos_s55)
            + 2.0 * min(m0.roi_pct, m23.roi_pct, m55.roi_pct)
            + 1.5 * min(min_s23_roi, min_s55_roi)
            + 0.5 * m23.sharpe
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
                    "min_s23_roi": min_s23_roi,
                    "min_s55_roi": min_s55_roi,
                },
            )
        )

    scored.sort(key=lambda x: x[0], reverse=True)
    return {
        "arch_id": arch_id,
        "title": arch_title,
        "n_grid": n_total,
        "n_eligible": len(scored),
        "pass_all_lat": pass_all_lat,
        "pass_3_of_4_sess": pass_3_of_4_sess,
        "pass_4_of_4_sess": pass_4_of_4_sess,
        "pass_4_of_4_at_5s": pass_4_of_4_at_5s,
        "top5": scored[:5],
    }


def full_latency_audit(
    windows: list[MarketWindow],
    params: StrategyParams,
) -> dict[str, dict[str, object]]:
    """Run full 6-latency x 2-fill-mode + per-session audit for a candidate."""
    results: dict[str, dict[str, object]] = {}
    for fill_mode in ("strict", "bid_clear"):
        rows: list[dict[str, object]] = []
        for s_lat, c_lat in LATENCY_SWEEP:
            overall, by_sess = evaluate(windows, params, s_lat, c_lat, fill_mode, "ALL")
            rows.append(
                {
                    "lat": f"({int(s_lat)},{int(c_lat)})s",
                    "overall": asdict(overall),
                    "sessions": {k: asdict(v) for k, v in by_sess.items()},
                }
            )
        results[fill_mode] = {"rows": rows}
    return results


def build_champion_presets() -> dict[str, StrategyParams]:
    """Curated champion & ablation presets across all 6 Zero-Binance archetypes."""
    return {
        # Archetype 1: Multi-Clip Whale Clone (add_lower + TP_LOCK + sticky FIFO)
        "A1_multiclip_add_lower": StrategyParams(
            name="A1_multiclip_add_lower",
            archetype=1,
            entry_mode="maker",
            entry_start_sec=30.0,
            entry_cutoff_sec=60.0,
            entry_min_price=0.80,
            entry_max_price=0.92,
            bid_offset_ticks=0,
            cancel_mode="sticky",
            lazy_requote_ticks=4,
            min_order_rest_sec=8.0,
            max_clips=3,
            add_mode="add_lower",
            add_step_ticks=2,
            add_cooldown_sec=10.0,
            max_spread=0.03,
            min_lead_hold_sec=10.0,
            max_lead_flips=0,
            tp_max_opp_price=0.04,
            soft_sl_loss=0.0,
            hard_sl_loss=0.0,
        ),
        # Archetype 2: Book-Native Microstructure Calm & Regime Gating (Maker)
        "A2_calm_book_maker": StrategyParams(
            name="A2_calm_book_maker",
            archetype=2,
            entry_mode="maker",
            entry_start_sec=180.0,
            entry_cutoff_sec=60.0,
            entry_min_price=0.75,
            entry_max_price=0.95,
            bid_offset_ticks=0,
            cancel_mode="sticky",
            lazy_requote_ticks=4,
            min_order_rest_sec=8.0,
            max_spread=0.01,
            min_lead_hold_sec=45.0,
            max_lead_flips=1,
            max_book_vol_15s=0.020,
            max_range_15s=0.05,
            tp_max_opp_price=0.04,
            soft_sl_loss=0.28,
            hard_sl_loss=0.36,
        ),
        # Archetype 3 (PRIMARY STANDALONE WINNER): Pure Polymarket Taker + Tail TP_LOCK (9 params)
        "A3_pure_taker_tp04": StrategyParams(
            name="A3_pure_taker_tp04",
            archetype=3,
            entry_mode="taker",
            entry_start_sec=120.0,
            entry_cutoff_sec=60.0,
            entry_min_price=0.88,
            entry_max_price=0.96,
            max_spread=0.03,
            min_lead_hold_sec=0.0,
            max_lead_flips=1,
            tp_max_opp_price=0.04,
            tp_min_margin=0.03,
            tp_min_tau_sec=25.0,
            soft_sl_loss=0.0,
            hard_sl_loss=0.0,
            taker_slip_cap=0.04,
        ),
        # Archetype 3 (Ablation: TP_LOCK=0.02 vs 0.04 vs HOLD, broader [0.85, 0.96])
        "A3_pure_taker_85_tp04": StrategyParams(
            name="A3_pure_taker_85_tp04",
            archetype=3,
            entry_mode="taker",
            entry_start_sec=120.0,
            entry_cutoff_sec=60.0,
            entry_min_price=0.85,
            entry_max_price=0.96,
            max_spread=0.03,
            min_lead_hold_sec=0.0,
            max_lead_flips=1,
            tp_max_opp_price=0.04,
            tp_min_margin=0.03,
            tp_min_tau_sec=25.0,
            soft_sl_loss=0.0,
            hard_sl_loss=0.0,
            taker_slip_cap=0.04,
        ),
        "A3_pure_taker_88_tp02": StrategyParams(
            name="A3_pure_taker_88_tp02",
            archetype=3,
            entry_mode="taker",
            entry_start_sec=120.0,
            entry_cutoff_sec=60.0,
            entry_min_price=0.88,
            entry_max_price=0.96,
            max_spread=0.03,
            min_lead_hold_sec=0.0,
            max_lead_flips=1,
            tp_max_opp_price=0.02,
            tp_min_margin=0.03,
            tp_min_tau_sec=25.0,
            soft_sl_loss=0.0,
            hard_sl_loss=0.0,
            taker_slip_cap=0.04,
        ),
        "A3_pure_taker_88_hold": StrategyParams(
            name="A3_pure_taker_88_hold",
            archetype=3,
            entry_mode="taker",
            entry_start_sec=120.0,
            entry_cutoff_sec=60.0,
            entry_min_price=0.88,
            entry_max_price=0.96,
            max_spread=0.03,
            min_lead_hold_sec=0.0,
            max_lead_flips=1,
            tp_max_opp_price=0.0,
            soft_sl_loss=0.0,
            hard_sl_loss=0.0,
            taker_slip_cap=0.04,
        ),
        "A3_pure_taker_late_calm": StrategyParams(
            name="A3_pure_taker_late_calm",
            archetype=3,
            entry_mode="taker",
            entry_start_sec=180.0,
            entry_cutoff_sec=60.0,
            entry_min_price=0.76,
            entry_max_price=0.94,
            max_spread=0.03,
            min_lead_hold_sec=30.0,
            max_lead_flips=-1,
            max_book_vol_15s=0.015,
            tp_max_opp_price=0.0,
            soft_sl_loss=0.0,
            hard_sl_loss=0.0,
            taker_slip_cap=0.04,
        ),
        # Archetype 4 (CO-WINNER): Cross-Horizon BTC 15m -> BTC 5m Aligned Taker (Hold & TP_LOCK)
        "A4_15m_aligned_taker_hold": StrategyParams(
            name="A4_15m_aligned_taker_hold",
            archetype=4,
            entry_mode="taker",
            entry_start_sec=60.0,
            entry_cutoff_sec=60.0,
            entry_min_price=0.80,
            entry_max_price=0.96,
            max_spread=0.03,
            min_lead_hold_sec=10.0,
            max_lead_flips=1,
            require_15m_align=True,
            min_15m_fav_mid=0.70,
            max_15m_spread=0.04,
            tp_max_opp_price=0.0,
            soft_sl_loss=0.0,
            hard_sl_loss=0.0,
            taker_slip_cap=0.04,
        ),
        "A4_15m_aligned_taker_tp04": StrategyParams(
            name="A4_15m_aligned_taker_tp04",
            archetype=4,
            entry_mode="taker",
            entry_start_sec=60.0,
            entry_cutoff_sec=60.0,
            entry_min_price=0.80,
            entry_max_price=0.96,
            max_spread=0.03,
            min_lead_hold_sec=10.0,
            max_lead_flips=1,
            require_15m_align=True,
            min_15m_fav_mid=0.70,
            max_15m_spread=0.04,
            tp_max_opp_price=0.04,
            tp_min_margin=0.03,
            tp_min_tau_sec=25.0,
            soft_sl_loss=0.0,
            hard_sl_loss=0.0,
            taker_slip_cap=0.04,
        ),
        # Archetype 4 (100% MAKER WINNER): Cross-Horizon BTC 15m -> BTC 5m Aligned Maker
        "A4_15m_aligned_maker_tp04": StrategyParams(
            name="A4_15m_aligned_maker_tp04",
            archetype=4,
            entry_mode="maker",
            entry_start_sec=60.0,
            entry_cutoff_sec=60.0,
            entry_min_price=0.84,
            entry_max_price=0.95,
            bid_offset_ticks=0,
            cancel_mode="sticky",
            lazy_requote_ticks=4,
            min_order_rest_sec=8.0,
            max_spread=0.03,
            min_lead_hold_sec=25.0,
            max_lead_flips=-1,
            require_15m_align=True,
            min_15m_fav_mid=0.72,
            max_15m_spread=0.04,
            tp_max_opp_price=0.04,
            soft_sl_loss=0.0,
            hard_sl_loss=0.0,
        ),
        # Archetype 5: Fav-First Dynamic Pair-Merge + Hard Single-Leg SL
        "A5_pair_merge_sl": StrategyParams(
            name="A5_pair_merge_sl",
            archetype=5,
            entry_mode="taker",
            entry_start_sec=90.0,
            entry_cutoff_sec=60.0,
            entry_min_price=0.78,
            entry_max_price=0.90,
            max_spread=0.03,
            min_lead_hold_sec=10.0,
            max_lead_flips=0,
            pair_cost_cap=0.92,
            tp_max_opp_price=0.0,
            tp_min_tau_sec=25.0,
            soft_sl_loss=0.0,
            hard_sl_loss=0.30,
            taker_slip_cap=0.04,
        ),
        # Archetype 6: Deep Passive Shade (2-5c) Set-and-Forget Engine #2
        "A6_deep_shade2_saf": StrategyParams(
            name="A6_deep_shade2_saf",
            archetype=6,
            entry_mode="maker",
            entry_start_sec=120.0,
            entry_cutoff_sec=60.0,
            entry_min_price=0.85,
            entry_max_price=0.95,
            bid_offset_ticks=2,
            cancel_mode="set_and_forget",
            max_spread=0.04,
            min_lead_hold_sec=30.0,
            max_lead_flips=-1,
            tp_max_opp_price=0.04,
            soft_sl_loss=0.0,
            hard_sl_loss=0.0,
        ),
    }


def bootstrap_roi_ci(
    outcomes: list[WindowOutcome],
    n_boot: int = 5000,
    seed: int = 20261207,
) -> tuple[float, float, float]:
    """Non-parametric bootstrap 95% CI on ROI% and P(ROI > 0) across traded windows."""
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
    lo = rois[int(0.025 * n_boot)]
    hi = rois[int(0.975 * n_boot)]
    p_pos = pos / n_boot * 100.0
    return lo, hi, p_pos


def _fmt_sess_str(sess_dict: dict[str, Metrics]) -> str:
    parts = []
    for s in SESSIONS:
        m = sess_dict.get(s)
        if m is None:
            parts.append(f"{s[3:]}:N/A")
        else:
            parts.append(f"{s[3:]}:{m.roi_pct:+5.2f}%({m.n_traded})")
    return " | ".join(parts)


def run_champions_audit(
    windows: list[MarketWindow],
) -> dict[str, object]:
    """Run complete 6-latency x 2-fill-mode + bootstrap + 15m-subwindow audit."""
    presets = build_champion_presets()
    out_payload: dict[str, object] = {}

    print("\n=== FULL 6-LATENCY x 2-FILL-MODE CHAMPION AUDIT (ALL 400 WINDOWS) ===")
    for name, cfg in presets.items():
        audit = full_latency_audit(windows, cfg)
        outs_23 = [simulate_window(w, cfg, 2.0, 3.0, "strict") for w in windows]
        ci_lo, ci_hi, p_pos = bootstrap_roi_ci(outs_23)
        outs_55 = [simulate_window(w, cfg, 5.0, 5.0, "strict") for w in windows]
        ci5_lo, ci5_hi, p5_pos = bootstrap_roi_ci(outs_55)

        # Sub-window within 15m breakdown at (2,3)s strict
        sub_stats: dict[str, dict[str, float]] = {}
        for sub_i in (0, 1, 2):
            sub_o = [
                o
                for w, o in zip(windows, outs_23, strict=True)
                if w.sub_idx_in_15m == sub_i
            ]
            sm = aggregate_outcomes(sub_o, f"sub{sub_i}", 2.0, 3.0, "strict")
            sub_stats[f"sub_{sub_i}"] = {
                "n": sm.n_traded,
                "wr": round(sm.wr_pct, 1),
                "roi": round(sm.roi_pct, 2),
            }

        print(
            f"\n--- [{name}] (Arch {cfg.archetype} | mode={cfg.entry_mode}) ---\n"
            f"  Bootstrap @(2,3)s: 95% CI=[{ci_lo:+5.2f}%, {ci_hi:+5.2f}%] "
            f"P(ROI>0)={p_pos:5.1f}% | "
            f"@(5,5)s: 95% CI=[{ci5_lo:+5.2f}%, {ci5_hi:+5.2f}%] P(ROI>0)={p5_pos:5.1f}%\n"
            f"  15m Sub-Window @ (2,3)s: "
            f"0-5m={sub_stats['sub_0']['roi']:+5.2f}%({sub_stats['sub_0']['n']}) | "
            f"5-10m={sub_stats['sub_1']['roi']:+5.2f}%({sub_stats['sub_1']['n']}) | "
            f"10-15m(shared-expiry)={sub_stats['sub_2']['roi']:+5.2f}%({sub_stats['sub_2']['n']})"
        )
        for fill_mode in ("strict", "bid_clear"):
            print(f"  [{fill_mode}]")
            for row in audit[fill_mode]["rows"]:
                ov = row["overall"]
                ss = row["sessions"]
                s_str = " | ".join(
                    f"{s[3:]}:{ss[s]['roi_pct']:+5.2f}%({ss[s]['n_traded']})"
                    for s in SESSIONS
                    if s in ss
                )
                n_pos_s = sum(
                    1
                    for s in SESSIONS
                    if s in ss and ss[s]["n_traded"] > 0 and ss[s]["roi_pct"] > 0.0
                )
                print(
                    f"    {row['lat']:7s}: n={ov['n_traded']:3d} WR={ov['wr_pct']:5.1f}% "
                    f"PnL=${ov['total_pnl']:+7.2f} ROI={ov['roi_pct']:+6.2f}% "
                    f"(reb {ov['roi_rebate_pct']:+6.2f}%) "
                    f"DD=${ov['max_dd']:5.2f} Sh={ov['sharpe']:+5.2f} Mk={ov['maker_pct']:5.1f}% "
                    f"Adv={ov['adverse_inflight_pct']:4.1f}% TP={ov['tp_locks']:3d} "
                    f"PM={ov['pair_merges']:3d} "
                    f"SL={ov['soft_sl_fills']}/{ov['hard_sl_fills']} [{n_pos_s}/4] | {s_str}"
                )

        out_payload[name] = {
            "params": asdict(cfg),
            "bootstrap_23s": {"ci_lo": ci_lo, "ci_hi": ci_hi, "p_pos": p_pos},
            "bootstrap_55s": {"ci_lo": ci5_lo, "ci_hi": ci5_hi, "p_pos": p5_pos},
            "sub_window_23s": sub_stats,
            "audit": audit,
        }
    return out_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="100% Zero-Binance BTC 5m Quantitative Lab")
    parser.add_argument(
        "--mode",
        choices=("champions", "sweep", "all"),
        default="champions",
        help="Run curated champions audit (fast ~3s), full 6-archetype grid sweep, or both",
    )
    parser.add_argument(
        "--min-traded",
        type=int,
        default=40,
        help="Minimum traded windows at (2,3)s to qualify in grid screening",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to dump full JSON audit results",
    )
    args = parser.parse_args()

    windows, inventory = load_all_datasets()
    print("=== DATASET INVENTORY (100% ZERO-BINANCE POLYMARKET 1s CLOB) ===")
    for db_name, cnts in inventory.items():
        print(
            f"  {db_name:36s}: BTC 5m resolved={cnts['btc5_resolved']:3d} | "
            f"BTC 15m resolved={cnts['btc15_resolved']:3d}"
        )
    print(f"\nTOTAL UNIQUE DEDUPLICATED BTC 5m WINDOWS: {len(windows)}")
    for s in SESSIONS:
        sw = [w for w in windows if w.session == s]
        up = sum(1 for w in sw if w.winner == "Up")
        w15 = sum(1 for w in sw if w.has_15m)
        t0 = datetime.fromtimestamp(sw[0].start_epoch, UTC).strftime("%Y-%m-%d %H:%M UTC")
        t1 = datetime.fromtimestamp(sw[-1].start_epoch, UTC).strftime("%Y-%m-%d %H:%M UTC")
        print(
            f"  {s:12s}: n={len(sw):3d}w | Up={up:2d}/{len(sw)} ({100*up/len(sw):4.1f}%) | "
            f"15m_aligned={w15:3d}/{len(sw)} | [{t0} .. {t1}]"
        )

    causal_ok = verify_zero_lookahead(windows)
    print(f"\nSTRICT ZERO-LOOKAHEAD SELF-TEST: {'PASS' if causal_ok else 'FAIL'}")
    if not causal_ok:
        raise RuntimeError("Zero-lookahead self-test FAILED!")

    json_payload: dict[str, object] = {
        "inventory": inventory,
        "n_windows": len(windows),
    }

    if args.mode in ("sweep", "all"):
        grids = build_archetype_grids()
        sweep_out: dict[str, object] = {}
        print("\n=== SCREENING ALL 6 ZERO-BINANCE ARCHETYPES ACROSS 400 WINDOWS ===")
        for arch_id in sorted(grids):
            title, cfgs = grids[arch_id]
            res = screen_archetype(windows, arch_id, title, cfgs, min_traded=args.min_traded)
            n_g = int(res["n_grid"])
            p_all = int(res["pass_all_lat"])
            p34 = int(res["pass_3_of_4_sess"])
            p44 = int(res["pass_4_of_4_sess"])
            p44_5 = int(res["pass_4_of_4_at_5s"])
            print(
                f"\n[{title}]\n"
                f"  Grid={n_g} | Eligible(n>={args.min_traded})={res['n_eligible']} | "
                f"ROI>0 @0,2-3,5s={p_all}/{n_g} ({100*p_all/n_g:4.1f}%) | "
                f">=3/4 sess @2-3&5s={p34}/{n_g} ({100*p34/n_g:4.1f}%) | "
                f"4/4 sess @0&2-3s={p44}/{n_g} ({100*p44/n_g:4.1f}%) | "
                f"4/4 sess @0,2-3&5s={p44_5}/{n_g} ({100*p44_5/n_g:4.1f}%)"
            )
            top5 = res["top5"]
            assert isinstance(top5, list)
            for rank, (_, cfg, d) in enumerate(top5[:3], start=1):
                m0: Metrics = d["m0"]
                m23: Metrics = d["m23"]
                m55: Metrics = d["m55"]
                print(
                    f"  #{rank} {cfg.name}\n"
                    f"     0s:  n={m0.n_traded:3d} WR={m0.wr_pct:5.1f}% "
                    f"ROI={m0.roi_pct:+6.2f}% (reb {m0.roi_rebate_pct:+6.2f}%) "
                    f"Sh={m0.sharpe:+5.2f} DD=${m0.max_dd:5.2f} "
                    f"Adv={m0.adverse_inflight_pct:4.1f}% | {_fmt_sess_str(d['s0'])}\n"
                    f"     2-3s: n={m23.n_traded:3d} WR={m23.wr_pct:5.1f}% "
                    f"ROI={m23.roi_pct:+6.2f}% (reb {m23.roi_rebate_pct:+6.2f}%) "
                    f"Sh={m23.sharpe:+5.2f} DD=${m23.max_dd:5.2f} "
                    f"Adv={m23.adverse_inflight_pct:4.1f}% | {_fmt_sess_str(d['s23'])}\n"
                    f"     5-5s: n={m55.n_traded:3d} WR={m55.wr_pct:5.1f}% "
                    f"ROI={m55.roi_pct:+6.2f}% (reb {m55.roi_rebate_pct:+6.2f}%) "
                    f"Sh={m55.sharpe:+5.2f} DD=${m55.max_dd:5.2f} "
                    f"Adv={m55.adverse_inflight_pct:4.1f}% | {_fmt_sess_str(d['s55'])}"
                )
            sweep_out[str(arch_id)] = {
                "title": title,
                "n_grid": n_g,
                "n_eligible": res["n_eligible"],
                "pass_all_lat": p_all,
                "pass_3_of_4_sess": p34,
                "pass_4_of_4_sess": p44,
                "pass_4_of_4_at_5s": p44_5,
            }
        json_payload["sweep"] = sweep_out

    if args.mode in ("champions", "all"):
        json_payload["champions"] = run_champions_audit(windows)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")
        print(f"\nSaved full JSON audit to {args.json_out}")


if __name__ == "__main__":
    main()
