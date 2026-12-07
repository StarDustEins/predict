#!/usr/bin/env python3
"""100% Zero-Binance BTC 15m Book-Native Deep Alpha & Entry/Timing Optimization Lab.

Consumes ONLY Polymarket L1 orderbook snapshots (up_bid, up_ask, dn_bid, dn_ask),
window clock (t_rel, tau), own order/inventory state, and (strictly for H6 diagnostics)
completed prior-window book outcomes. Zero Binance spot, zero external feeds.

Hard Scientific Invariants:
  1. Deduplicates ALL 8 recorded real 1s Polymarket L1 SQLite datasets (7 Nov 28-30
     archives + Dec 6-7 gcp_live.db) by start_epoch, retaining the richest tick stream
     (>= 30 ticks, t_start <= 180s). Cross-asset OOS validation on ETH 15m & SOL 15m.
  2. Strict causal latency simulation across (0,0), (1,2), (2,3), (3,5), (5,5)s under
     BOTH `strict` (`ask <= limit_px`) and `bid_clear` (`ask <= limit_px or bid < limit_px`),
     Post-Only cross rejections, pre-accept cancel queues (`adverse_inflight` tracking),
     and capped-FAK taker slippage rejection.
  3. Exact Polymarket dynamic taker fee: `shares * 0.05 * p * (1 - p)`.
     Conservative `$0` maker rebate baseline + 0.25% maker rebate sensitivity.
  4. Anti-overfitting gauntlet: zero-lookahead self-test, <= 12 orthogonal parameters,
     4/4 chronological session survival across all latencies and fill modes, contiguous
     neighborhood plateau survival (>= 20%), 5,000-draw bootstrap 95% CI & P(ROI > 0),
     and cross-asset ETH 15m & SOL 15m OOS verification.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import random
import sqlite3
import statistics
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from typing import Literal

Outcome = Literal["Up", "Down"]
FillMode = Literal["strict", "bid_clear"]
EntryMode = Literal["maker", "taker", "hybrid_tiered", "hybrid_fallback"]
SizingMode = Literal["flat", "equal_risk", "kelly_cap"]

NOV_DB_PATHS: tuple[tuple[str, Path], ...] = (
    (
        "fresh_audit",
        Path(
            "/Users/elysioneins/orca/workspaces/predict/predict/data/research/"
            "macmini-20261130-v316/fresh_audit.sqlite3"
        ),
    ),
    (
        "reactive_paper_slim",
        Path(
            "/Users/elysioneins/orca/workspaces/predict/predict/data/research/"
            "macmini-20261130-non-almach/reactive_paper_slim.sqlite3"
        ),
    ),
    (
        "macmini-tonight",
        Path(
            "/Users/elysioneins/orca/workspaces/predict/predict/data/live_series/"
            "macmini-tonight-20261129T1710Z.sqlite3"
        ),
    ),
    (
        "macmini-overnight",
        Path(
            "/Users/elysioneins/orca/workspaces/predict/predict/data/live_series/"
            "macmini-overnight-20261130T0037Z.sqlite3"
        ),
    ),
    (
        "macmini-1218Z-tape",
        Path(
            "/Users/elysioneins/orca/workspaces/predict/predict/data/live_series/"
            "macmini-20261129T1218Z-tape.sqlite3"
        ),
    ),
    (
        "look-1128",
        Path(
            "/Users/elysioneins/orca/workspaces/predict/predict/data/live_series/"
            "look-20261128T111220Z.sqlite3"
        ),
    ),
    (
        "pareto-1128",
        Path(
            "/Users/elysioneins/orca/workspaces/predict/predict/data/live_series/"
            "pareto-20261128T094354Z.sqlite3"
        ),
    ),
)

GCP_DB_PATH = Path(
    "/Users/elysioneins/.gemini/antigravity-cli/brain/"
    "684707ea-c305-4eae-be5f-46432f759e02/scratch/gcp_live.db"
)

SESSIONS: tuple[str, ...] = (
    "S1_Nov28_29AM",
    "S2_Nov29_PM",
    "S3_Nov30",
    "S4_Dec7_Live",
)

LATENCY_SWEEP: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (1.0, 2.0),
    (2.0, 3.0),
    (3.0, 5.0),
    (5.0, 5.0),
)

MAKER_REBATE_RATE = 0.0025  # 0.25% sensitivity only; primary ROI uses $0 rebate


@dataclass(frozen=True, slots=True)
class Tick:
    """Single 1s Polymarket L1 orderbook snapshot with strictly causal book features."""

    t_rel: float
    tau: float
    up_bid: float
    up_ask: float
    dn_bid: float
    dn_ask: float
    up_mid: float
    fav_side: Outcome
    fav_bid: float
    fav_ask: float
    fav_spread: float
    desync: float
    lead_flips: int
    book_ret_60s: float
    drawdown_from_peak: float
    vol_30s: float
    lead_hold_55_sec: float


@dataclass(frozen=True, slots=True)
class MarketWindow:
    """One deduplicated resolved Polymarket 15m Up/Down window."""

    window_id: str
    symbol: str
    start_epoch: int
    session: str
    source_db: str
    winner: Outcome
    ticks: tuple[Tick, ...]


@dataclass(frozen=True, slots=True)
class StrategyParams:
    """Compact <=12-parameter Polymarket-Orderbook-Only BTC 15m configuration."""

    name: str = "base"
    entry_mode: EntryMode = "maker"
    # Window timing
    entry_start_sec: float = 360.0
    entry_cutoff_sec: float = 120.0
    # Odds band
    entry_min_price: float = 0.70
    entry_max_price: float = 0.92
    # H1 Hybrid controls
    hybrid_split_price: float = 0.88
    hybrid_wait_sec: float = 0.0
    # H2 Time-dependent dynamic threshold
    p_min_tau_slope: float = 0.0
    early_start_sec: float = -1.0
    early_min_price: float = 0.87
    # Maker order management
    bid_offset_ticks: int = 1
    lazy_requote_ticks: int = 4
    min_order_rest_sec: float = 10.0
    sticky: bool = True
    # H3 Book-native microstructure & timing filters
    max_spread: float = 0.04
    min_lead_hold_sec: float = 15.0
    max_lead_flips: int = -1
    max_vol_30s: float = 0.0
    min_dd_peak: float = 0.0
    max_dd_peak: float = 0.0
    min_ret_60s: float = -9.0
    max_ret_60s: float = 9.0
    reject_desync: bool = False
    # H4 Exit & risk engineering
    tp_max_opp_price: float = 0.04
    tp_min_margin: float = 0.05
    tp_min_tau_sec: float = 90.0
    soft_sl_loss: float = 0.28
    hard_sl_loss: float = 0.36
    soft_sl_min_opp_px: float = 0.65
    hard_sl_min_opp_px: float = 0.72
    sl_min_tau_sec: float = 0.0
    max_clips: int = 1
    add_step_ticks: int = 3
    add_cooldown_sec: float = 15.0
    # H5 Odds-aware sizing
    sizing_mode: SizingMode = "flat"
    base_shares: float = 10.0
    # H6 Multi-window causal conditioning (diagnostic)
    prev_max_flips: int = -1
    prev_same_side_only: int = 0
    # Fixed venue invariants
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
    """Single-window causal execution & PnL ledger."""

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
    soft_sl_fills: int
    hard_sl_fills: int
    cancels: int
    po_rejects: int
    taker_rejects: int


@dataclass(frozen=True, slots=True)
class Metrics:
    """Aggregated multi-window performance, risk, and microstructure metrics."""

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
    edge_cents_per_sh: float
    max_dd: float
    sharpe: float
    maker_pct: float
    adverse_inflight_pct: float
    tp_locks: int
    soft_sl_fills: int
    hard_sl_fills: int
    cancels_per_win: float
    po_rejects_per_win: float
    taker_rejects: int


def classify_session(start_epoch: int) -> str:
    """Split BTC 15m chronologically into 4 calendar-aligned sessions."""
    dt = datetime.fromtimestamp(start_epoch, UTC)
    if dt.month == 11:
        if dt.day == 28 or (dt.day == 29 and dt.hour < 12):
            return "S1_Nov28_29AM"
        if dt.day == 29 and dt.hour >= 12:
            return "S2_Nov29_PM"
        return "S3_Nov30"
    return "S4_Dec7_Live"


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


def _post_only_bid(bid: float, ask: float, offset_ticks: int, tick: float = 0.01) -> float | None:
    if bid <= 0.0 or ask <= tick:
        return None
    raw = _round_down_tick(bid, tick) - offset_ticks * tick
    cap = _round_down_tick(ask - tick, tick)
    px = round(min(raw, cap), 4)
    return px if px >= tick else None


def _compute_mid(ub: float, ua: float, db: float, da: float) -> float:
    u_ok = 0.0 < ub < ua < 1.0
    d_ok = 0.0 < db < da < 1.0
    if u_ok and d_ok:
        return 0.25 * (ub + ua + 2.0 - db - da)
    if u_ok:
        return 0.5 * (ub + ua)
    if d_ok:
        return 1.0 - 0.5 * (db + da)
    return 0.5 * (ub + ua)


def _precompute_ticks(
    raw_ticks: list[tuple[float, float, float, float, float]],
    lead_deadband: float = 0.04,
) -> tuple[Tick, ...]:
    """Attach strictly causal trailing book-native features (t <= now_t only)."""
    out: list[Tick] = []
    mids_60: deque[tuple[float, float]] = deque()
    diffs_30: deque[tuple[float, float]] = deque()
    prev_mid: float | None = None
    last_lead: Outcome | None = None
    lead_flips = 0
    peak_up_bid = 0.0
    peak_dn_bid = 0.0
    hold55_side: Outcome | None = None
    hold55_since = 0.0

    for t_rel, ub, ua, db, da in raw_ticks:
        up_mid = _compute_mid(ub, ua, db, da)
        if prev_mid is not None:
            diffs_30.append((t_rel, up_mid - prev_mid))
        prev_mid = up_mid
        mids_60.append((t_rel, up_mid))

        while mids_60 and t_rel - mids_60[0][0] > 60.0:
            mids_60.popleft()
        while diffs_30 and t_rel - diffs_30[0][0] > 30.0:
            diffs_30.popleft()

        if up_mid >= 0.50 + lead_deadband:
            cur_lead: Outcome | None = "Up"
        elif up_mid <= 0.50 - lead_deadband:
            cur_lead = "Down"
        else:
            cur_lead = None
        if cur_lead is not None:
            if last_lead is not None and cur_lead != last_lead:
                lead_flips += 1
            last_lead = cur_lead

        peak_up_bid = max(peak_up_bid, ub)
        peak_dn_bid = max(peak_dn_bid, db)

        fav_side: Outcome = "Up" if ub >= db else "Down"
        fav_bid = ub if fav_side == "Up" else db
        fav_ask = ua if fav_side == "Up" else da
        fav_spread = max(0.0, fav_ask - fav_bid)
        desync = abs(ub + da - 1.0) if (ub > 0.0 and da > 0.0) else 0.0

        if fav_bid >= 0.55:
            if hold55_side != fav_side:
                hold55_side = fav_side
                hold55_since = t_rel
            lead_hold_55 = t_rel - hold55_since
        else:
            hold55_side = None
            lead_hold_55 = 0.0

        if len(mids_60) >= 2 and t_rel - mids_60[0][0] >= 30.0:
            d60 = up_mid - mids_60[0][1]
            ret60 = d60 if fav_side == "Up" else -d60
        else:
            ret60 = 0.0

        peak_fav = peak_up_bid if fav_side == "Up" else peak_dn_bid
        dd_peak = max(0.0, peak_fav - fav_bid)
        vol30 = statistics.pstdev([d[1] for d in diffs_30]) if len(diffs_30) >= 4 else 0.0

        out.append(
            Tick(
                t_rel=t_rel,
                tau=max(0.0, 900.0 - t_rel),
                up_bid=ub,
                up_ask=ua,
                dn_bid=db,
                dn_ask=da,
                up_mid=up_mid,
                fav_side=fav_side,
                fav_bid=fav_bid,
                fav_ask=fav_ask,
                fav_spread=fav_spread,
                desync=desync,
                lead_flips=lead_flips,
                book_ret_60s=ret60,
                drawdown_from_peak=dd_peak,
                vol_30s=vol30,
                lead_hold_55_sec=lead_hold_55,
            )
        )
    return tuple(out)


def load_asset_windows(
    symbol: str,
    include_gcp: bool = False,
) -> tuple[list[MarketWindow], dict[str, int]]:
    """Load and deduplicate all resolved 15m L1 windows for a symbol."""
    raw_by_ep: dict[
        int, tuple[str, Outcome, str, list[tuple[float, float, float, float, float]]]
    ] = {}
    counts_by_db: dict[str, int] = {}

    for label, db_path in NOV_DB_PATHS:
        if not db_path.exists():
            counts_by_db[label] = 0
            continue
        con = sqlite3.connect(str(db_path))
        cur = con.cursor()
        wins: dict[str, tuple[int, Outcome]] = {}
        for slug, s_ep, up_won in cur.execute(
            "SELECT slug, start_epoch, up_won FROM windows "
            "WHERE symbol=? AND horizon_min=15 AND up_won IS NOT NULL",
            (symbol,),
        ):
            wins[slug] = (int(s_ep), "Up" if int(up_won) == 1 else "Down")

        tmap: dict[str, list[tuple[float, float, float, float, float]]] = defaultdict(list)
        for slug, ts, yb, ya, nb, na in cur.execute(
            "SELECT slug, ts, yes_bid, yes_ask, no_bid, no_ask FROM decision_tape "
            "WHERE symbol=? AND horizon_min=15 ORDER BY ts",
            (symbol,),
        ):
            meta = wins.get(slug)
            if meta is None:
                continue
            s_ep, _ = meta
            t_rel = float(ts) - float(s_ep)
            if t_rel < 0.0 or t_rel > 901.0:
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
        con.close()

        n_ok = 0
        for slug, (s_ep, winner) in wins.items():
            tks = tmap.get(slug, [])
            if len(tks) < 30:
                continue
            n_ok += 1
            prev = raw_by_ep.get(s_ep)
            if prev is None or len(tks) > len(prev[3]):
                raw_by_ep[s_ep] = (slug, winner, label, tks)
        counts_by_db[label] = n_ok

    if include_gcp and symbol == "BTC" and GCP_DB_PATH.exists():
        con = sqlite3.connect(str(GCP_DB_PATH))
        cur = con.cursor()
        wr: dict[str, Outcome] = {}
        for cid, w in cur.execute(
            "SELECT condition_id, winner FROM window_results "
            "WHERE symbol='BTC' AND interval_mins=15 AND winner IN ('Up', 'Down')"
        ):
            wr[str(cid)] = "Up" if w == "Up" else "Down"

        tmap_g: dict[int, list[tuple[float, float, float, float, float]]] = defaultdict(list)
        cid_by_ws: dict[int, str] = {}
        for ws, cid, t_rel, ub, ua, db, da in cur.execute(
            "SELECT window_start_sec, condition_id, t_rel, up_bid, up_ask, dn_bid, dn_ask "
            "FROM market_tape WHERE symbol='BTC' AND interval_mins=15 "
            "ORDER BY window_start_sec, ts_ms"
        ):
            if ub is None and ua is None and db is None and da is None:
                continue
            t_v = float(t_rel)
            if t_v < 0.0 or t_v > 901.0:
                continue
            ws_i = int(ws)
            cid_by_ws[ws_i] = str(cid)
            tmap_g[ws_i].append(
                (
                    t_v,
                    0.0 if ub is None else float(ub),
                    1.0 if ua is None else float(ua),
                    0.0 if db is None else float(db),
                    1.0 if da is None else float(da),
                )
            )
        con.close()

        n_gcp = 0
        for ws_i, tks in tmap_g.items():
            if len(tks) < 30:
                continue
            cid = cid_by_ws[ws_i]
            winner = wr.get(cid)
            if winner is None:
                last_t, last_ub, _, last_db, _ = tks[-1]
                if last_t >= 800.0 and last_ub >= 0.95 and last_db <= 0.05:
                    winner = "Up"
                elif last_t >= 800.0 and last_db >= 0.95 and last_ub <= 0.05:
                    winner = "Down"
            if winner is None:
                continue
            n_gcp += 1
            prev = raw_by_ep.get(ws_i)
            if prev is None or len(tks) > len(prev[3]):
                raw_by_ep[ws_i] = (f"gcp-15m-{ws_i}", winner, "gcp_live.db", tks)
        counts_by_db["gcp_live.db"] = n_gcp

    out: list[MarketWindow] = []
    for s_ep in sorted(raw_by_ep):
        wid, winner, src, raw_tks = raw_by_ep[s_ep]
        # Exclude partial tail-only captures that missed the opening 3 minutes
        if raw_tks[0][0] > 180.0:
            continue
        out.append(
            MarketWindow(
                window_id=wid,
                symbol=symbol,
                start_epoch=s_ep,
                session=classify_session(s_ep),
                source_db=src,
                winner=winner,
                ticks=_precompute_ticks(raw_tks),
            )
        )
    return out, counts_by_db


def _size_for_px(p: StrategyParams, ref_px: float) -> float:
    clip_base = p.base_shares / max(1, p.max_clips)
    if p.sizing_mode == "flat":
        return clip_base
    if p.sizing_mode == "equal_risk":
        return round((clip_base * 0.80) / max(0.50, ref_px), 4)
    edge_proxy = max(0.01, 0.025 + 0.04 * max(0.0, ref_px - 0.72))
    kelly_f = edge_proxy / max(0.04, 1.0 - ref_px)
    scale = min(2.0, max(0.5, kelly_f / 0.18))
    return round(clip_base * scale, 4)


def simulate_window(
    window: MarketWindow,
    p: StrategyParams,
    submit_lat: float = 0.0,
    cancel_lat: float = 0.0,
    fill_mode: FillMode = "strict",
    prev_winner: Outcome | None = None,
    prev_flips: int | None = None,
) -> WindowOutcome:
    """Strictly causal 1s replay of one 15m window matching pure_mm.py mechanics."""
    up_sh = up_cost = dn_sh = dn_cost = maker_notional = total_fees = 0.0
    maker_fills = taker_fills = build_mk = build_adv = 0
    tp_locks = soft_sl = hard_sl = cancels = po_rej = tk_rej = 0
    sl_exited = tp_done = False
    clips_filled = 0
    last_build_fill_t = -1e9
    last_build_fill_px: float | None = None
    fallback_triggered = False

    active: _ActiveOrder | None = None
    pending_taker: _PendingTaker | None = None

    hold_side: Outcome | None = None
    hold_since_t: float | None = None

    if p.prev_max_flips >= 0 and prev_flips is not None and prev_flips > p.prev_max_flips:
        return WindowOutcome(
            window.window_id,
            window.session,
            False,
            window.winner,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        )

    def _dom() -> tuple[Outcome | None, float, float]:
        net = up_sh - dn_sh
        if net > 1e-6:
            return "Up", net, up_cost / up_sh
        if net < -1e-6:
            return "Down", -net, dn_cost / dn_sh
        return None, 0.0, 0.0

    def _req_cancel(now_t: float) -> None:
        nonlocal cancels
        if active is not None and active.cancel_req_t is None:
            active.cancel_req_t = now_t
            active.cancel_eff_t = max(now_t, active.live_t) + cancel_lat
            cancels += 1

    def _sub_maker(now_t: float, side: Outcome, px: float, sz: float, intent: str) -> None:
        nonlocal active
        active = _ActiveOrder(side, px, sz, intent, now_t, now_t + submit_lat)

    def _sub_taker(
        now_t: float, side: Outcome, sz: float, ask_now: float, intent: str
    ) -> None:
        nonlocal up_sh, up_cost, dn_sh, dn_cost, total_fees, taker_fills
        nonlocal hard_sl, sl_exited, clips_filled, last_build_fill_t
        nonlocal last_build_fill_px, pending_taker
        max_px = min(0.99, _round_up_tick(ask_now + p.taker_slip_cap, p.tick_size))
        if submit_lat <= 1e-9:
            fee = _taker_fee(sz, ask_now, p.taker_fee_theta)
            if side == "Up":
                up_sh += sz
                up_cost += sz * ask_now
            else:
                dn_sh += sz
                dn_cost += sz * ask_now
            total_fees += fee
            taker_fills += 1
            if intent == "HARD_SL":
                hard_sl += 1
                sl_exited = True
            elif intent == "BUILD":
                clips_filled += 1
                last_build_fill_t = now_t
                last_build_fill_px = ask_now
        else:
            pending_taker = _PendingTaker(side, sz, max_px, intent, now_t, now_t + submit_lat)

    def _reconcile(
        side: Outcome, target_px: float, sz: float, intent: str, now_t: float
    ) -> None:
        if active is None:
            _sub_maker(now_t, side, target_px, sz, intent)
            return
        if active.cancel_req_t is not None:
            return
        if active.side != side or active.intent != intent:
            _req_cancel(now_t)
            return
        if intent in ("TP_LOCK", "SOFT_SL") and abs(sz - active.size) >= 0.5:
            _req_cancel(now_t)
            return
        drift = (target_px - active.limit_px) / p.tick_size
        if abs(drift) <= p.lazy_requote_ticks + 1e-9:
            return
        if drift > 0.0:
            anchor = active.live_t if active.accepted else active.submit_t
            if now_t - anchor < p.min_order_rest_sec - 1e-9:
                return
            _req_cancel(now_t)
        else:
            if p.sticky and intent == "BUILD":
                return
            _req_cancel(now_t)

    def _dyn_pmin(tk: Tick) -> float | None:
        if (
            p.early_start_sec >= 0.0
            and p.early_start_sec - 1e-9 <= tk.t_rel < p.entry_start_sec - 1e-9
        ):
            return p.early_min_price
        if tk.t_rel < p.entry_start_sec - 1e-9:
            return None
        base = p.entry_min_price + p.p_min_tau_slope * ((tk.tau - 450.0) / 450.0)
        return min(0.96, max(0.52, base))

    for tk in window.ticks:
        now_t = tk.t_rel

        # Step A1: Resting Maker Lifecycle
        if active is not None:
            if active.cancel_eff_t is not None and now_t >= active.cancel_eff_t - 1e-9:
                active = None
            else:
                ob, oa = _book_for_side(tk, active.side)
                if not active.accepted and now_t >= active.live_t - 1e-9:
                    if active.limit_px >= oa - 1e-9:
                        po_rej += 1
                        active = None
                    else:
                        active.accepted = True
                if active is not None and active.accepted:
                    if fill_mode == "strict":
                        filled = 0.0 < oa <= active.limit_px + 1e-9
                    else:
                        filled = (0.0 < oa <= active.limit_px + 1e-9) or (
                            0.0 < ob < active.limit_px - 1e-9
                        )
                    if filled:
                        f_px, f_sz = active.limit_px, active.size
                        if active.side == "Up":
                            up_sh += f_sz
                            up_cost += f_sz * f_px
                        else:
                            dn_sh += f_sz
                            dn_cost += f_sz * f_px
                        maker_notional += f_sz * f_px
                        maker_fills += 1
                        if active.intent == "BUILD":
                            build_mk += 1
                            clips_filled += 1
                            last_build_fill_t = now_t
                            last_build_fill_px = f_px
                            if active.cancel_req_t is not None:
                                build_adv += 1
                        elif active.intent == "TP_LOCK":
                            tp_locks += 1
                            tp_done = True
                        elif active.intent == "SOFT_SL":
                            soft_sl += 1
                            sl_exited = True
                        active = None

        # Step A2: Pending Taker Execution
        if pending_taker is not None and now_t >= pending_taker.exec_t - 1e-9:
            _, ta = _book_for_side(tk, pending_taker.side)
            if 0.0 < ta <= pending_taker.max_px + 1e-9 and ta < 1.0:
                f_sz, f_px = pending_taker.shares, ta
                fee = _taker_fee(f_sz, f_px, p.taker_fee_theta)
                if pending_taker.side == "Up":
                    up_sh += f_sz
                    up_cost += f_sz * f_px
                else:
                    dn_sh += f_sz
                    dn_cost += f_sz * f_px
                total_fees += fee
                taker_fills += 1
                if pending_taker.intent == "HARD_SL":
                    hard_sl += 1
                    sl_exited = True
                elif pending_taker.intent == "BUILD":
                    clips_filled += 1
                    last_build_fill_t = now_t
                    last_build_fill_px = f_px
            else:
                tk_rej += 1
            pending_taker = None

        # Step B: Hold timer relative to active threshold
        dyn_min = _dyn_pmin(tk)
        ref_thr = p.entry_min_price if dyn_min is None else dyn_min
        fav_ref = tk.fav_ask if p.entry_mode == "taker" else tk.fav_bid
        if fav_ref >= ref_thr - 1e-9:
            if hold_side == tk.fav_side:
                if hold_since_t is None:
                    hold_since_t = now_t
            else:
                hold_side = tk.fav_side
                hold_since_t = now_t
        else:
            hold_side = None
            hold_since_t = None

        # Step C: Position Management (SL / TP_LOCK / Pullback Add-Lower)
        dom, net_qty, dom_vwap = _dom()
        if dom is not None and net_qty > 1e-6:
            opp: Outcome = "Down" if dom == "Up" else "Up"
            ob, oa = _book_for_side(tk, opp)
            opp_peg = _post_only_bid(ob, oa, 0, p.tick_size)
            sl_ok = tk.tau >= p.sl_min_tau_sec - 1e-9

            # HARD_SL
            if sl_ok and p.hard_sl_loss > 0.0 and 0.0 < oa < 1.0:
                oa_eff = oa + p.taker_fee_theta * oa * (1.0 - oa)
                if (
                    oa >= p.hard_sl_min_opp_px - 1e-9
                    and (dom_vwap + oa_eff - 1.0) >= p.hard_sl_loss - 1e-9
                ):
                    if active is not None:
                        _req_cancel(now_t)
                    if pending_taker is None:
                        _sub_taker(now_t, opp, net_qty, oa, "HARD_SL")
                    continue

            # TP_LOCK
            if (
                p.tp_max_opp_price > 0.0
                and opp_peg is not None
                and tk.tau >= p.tp_min_tau_sec - 1e-9
                and opp_peg <= p.tp_max_opp_price + 1e-9
                and (1.0 - dom_vwap - opp_peg) >= p.tp_min_margin - 1e-9
            ):
                _reconcile(opp, opp_peg, net_qty, "TP_LOCK", now_t)
                continue

            # SOFT_SL
            if (
                sl_ok
                and p.soft_sl_loss > 0.0
                and opp_peg is not None
                and opp_peg >= p.soft_sl_min_opp_px - 1e-9
                and (dom_vwap + opp_peg - 1.0) >= p.soft_sl_loss - 1e-9
            ):
                _reconcile(opp, opp_peg, net_qty, "SOFT_SL", now_t)
                continue

            if active is not None and active.intent in ("TP_LOCK", "SOFT_SL"):
                _req_cancel(now_t)
                continue

            # Multi-clip pullback add_lower only (zero add_higher)
            if (
                p.max_clips > 1
                and clips_filled < p.max_clips
                and not sl_exited
                and not tp_done
                and dyn_min is not None
                and tk.tau > p.entry_cutoff_sec + 1e-9
                and now_t - last_build_fill_t >= p.add_cooldown_sec - 1e-9
                and last_build_fill_px is not None
                and active is None
                and pending_taker is None
            ):
                db, da = _book_for_side(tk, dom)
                if (
                    da - db <= p.max_spread + 1e-9
                    and (p.max_lead_flips < 0 or tk.lead_flips <= p.max_lead_flips)
                    and (p.max_vol_30s <= 0.0 or tk.vol_30s <= p.max_vol_30s + 1e-9)
                ):
                    max_add = round(
                        last_build_fill_px - p.add_step_ticks * p.tick_size, 4
                    )
                    if p.entry_mode == "taker":
                        if (
                            dyn_min - 1e-9 <= da <= min(p.entry_max_price, max_add) + 1e-9
                            and da < 0.99
                        ):
                            _sub_taker(now_t, dom, _size_for_px(p, da), da, "BUILD")
                    else:
                        peg = _post_only_bid(db, da, p.bid_offset_ticks, p.tick_size)
                        if (
                            peg is not None
                            and dyn_min - 1e-9 <= db
                            and peg <= min(p.entry_max_price, max_add) + 1e-9
                        ):
                            _sub_maker(now_t, dom, peg, _size_for_px(p, peg), "BUILD")
            continue

        if active is not None and active.intent in ("TP_LOCK", "SOFT_SL"):
            _req_cancel(now_t)
            continue

        # Step D: Initial BUILD Entry
        if sl_exited or tp_done or clips_filled >= p.max_clips:
            if active is not None:
                _req_cancel(now_t)
            continue

        if dyn_min is None:
            continue

        if tk.tau <= p.entry_cutoff_sec + 1e-9:
            if active is not None:
                _req_cancel(now_t)
            continue

        cand = tk.fav_side
        cb, ca = _book_for_side(tk, cand)
        c_spr = ca - cb

        if p.prev_same_side_only != 0 and prev_winner is not None:
            if p.prev_same_side_only == 1 and cand != prev_winner:
                continue
            if p.prev_same_side_only == -1 and cand == prev_winner:
                continue

        guard_fail = False
        if p.max_lead_flips >= 0 and tk.lead_flips > p.max_lead_flips:
            guard_fail = True
        elif c_spr > p.max_spread + 1e-9 or cb <= 0.0 or ca >= 1.0:
            guard_fail = True
        elif p.reject_desync and tk.desync >= 0.015:
            guard_fail = True
        elif p.max_vol_30s > 0.0 and tk.vol_30s > p.max_vol_30s + 1e-9:
            guard_fail = True
        elif p.min_dd_peak > 0.0 and tk.drawdown_from_peak < p.min_dd_peak - 1e-9:
            guard_fail = True
        elif p.max_dd_peak > 0.0 and tk.drawdown_from_peak > p.max_dd_peak + 1e-9:
            guard_fail = True
        elif tk.book_ret_60s < p.min_ret_60s - 1e-9 or tk.book_ret_60s > p.max_ret_60s + 1e-9:
            guard_fail = True
        elif p.min_lead_hold_sec > 0.0:
            held = (
                (now_t - hold_since_t)
                if (hold_side == cand and hold_since_t is not None)
                else 0.0
            )
            if held < p.min_lead_hold_sec - 1e-9:
                guard_fail = True

        use_taker = False
        if p.entry_mode == "taker":
            use_taker = True
            if ca < dyn_min - 1e-9 or ca > p.entry_max_price + 1e-9 or ca >= 0.99:
                guard_fail = True
        elif p.entry_mode == "hybrid_tiered":
            if (
                ca >= p.hybrid_split_price - 1e-9
                and ca <= p.entry_max_price + 1e-9
                and ca < 0.99
            ):
                use_taker = True
            elif cb < dyn_min - 1e-9 or cb > p.entry_max_price + 1e-9:
                guard_fail = True
        elif p.entry_mode == "hybrid_fallback":
            if fallback_triggered:
                use_taker = True
                if ca < dyn_min - 1e-9 or ca > p.entry_max_price + 1e-9 or ca >= 0.99:
                    guard_fail = True
            elif cb < dyn_min - 1e-9 or cb > p.entry_max_price + 1e-9:
                guard_fail = True
        else:
            if cb < dyn_min - 1e-9 or cb > p.entry_max_price + 1e-9:
                guard_fail = True

        # Safe Hybrid Fallback: cancel maker FIRST, fire taker only after cancel clears
        if (
            p.entry_mode == "hybrid_fallback"
            and not fallback_triggered
            and active is not None
            and active.intent == "BUILD"
            and active.cancel_req_t is None
            and p.hybrid_wait_sec > 0.0
            and now_t - active.submit_t >= p.hybrid_wait_sec - 1e-9
            and not guard_fail
            and ca <= p.entry_max_price + 1e-9
            and ca < 0.99
        ):
            _req_cancel(now_t)
            fallback_triggered = True
            continue

        if guard_fail:
            if active is not None and active.intent == "BUILD":
                ao_b, _ = _book_for_side(tk, active.side)
                if not p.sticky or ao_b < 0.48 - 1e-9:
                    _req_cancel(now_t)
            continue

        if use_taker:
            if active is not None:
                _req_cancel(now_t)
            elif pending_taker is None:
                _sub_taker(now_t, cand, _size_for_px(p, ca), ca, "BUILD")
            continue

        peg = _post_only_bid(cb, ca, p.bid_offset_ticks, p.tick_size)
        if peg is None or peg < 0.50 - 1e-9 or peg > p.entry_max_price + 1e-9:
            continue
        _reconcile(cand, peg, _size_for_px(p, peg), "BUILD", now_t)

    matched = min(up_sh, dn_sh)
    payout = matched + ((up_sh - matched) if window.winner == "Up" else (dn_sh - matched))
    total_cost = up_cost + dn_cost
    net_pnl = payout - total_cost - total_fees
    net_pnl_reb = net_pnl + maker_notional * MAKER_REBATE_RATE
    return WindowOutcome(
        window_id=window.window_id,
        session=window.session,
        traded=total_cost > 1e-9,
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
        build_maker_fills=build_mk,
        build_adverse_inflight=build_adv,
        tp_locks=tp_locks,
        soft_sl_fills=soft_sl,
        hard_sl_fills=hard_sl,
        cancels=cancels,
        po_rejects=po_rej,
        taker_rejects=tk_rej,
    )


def aggregate_outcomes(
    outcomes: list[WindowOutcome],
    label: str,
    submit_lat: float,
    cancel_lat: float,
    fill_mode: FillMode,
) -> Metrics:
    """Aggregate window outcomes into ROI, DD, Sharpe, and microstructure metrics."""
    traded = [o for o in outcomes if o.traded]
    n_win = len(outcomes)
    n_trd = len(traded)
    wins = sum(1 for o in traded if o.net_pnl > 1e-9)
    losses = sum(1 for o in traded if o.net_pnl < -1e-9)
    total_cost = sum(o.total_cost for o in traded)
    total_fees = sum(o.total_fees for o in traded)
    total_pnl = sum(o.net_pnl for o in traded)
    pnl_reb = sum(o.net_pnl_with_rebate for o in traded)
    total_shares = sum(o.up_shares + o.dn_shares for o in traded)

    eq = peak = max_dd = 0.0
    for o in traded:
        eq += o.net_pnl
        peak = max(peak, eq)
        max_dd = max(max_dd, peak - eq)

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
        edge_cents_per_sh=(total_pnl / total_shares * 100.0) if total_shares > 1e-9 else 0.0,
        max_dd=max_dd,
        sharpe=sharpe,
        maker_pct=(mk / (mk + tk) * 100.0) if (mk + tk) else 0.0,
        adverse_inflight_pct=(b_adv / b_mk * 100.0) if b_mk else 0.0,
        tp_locks=sum(o.tp_locks for o in outcomes),
        soft_sl_fills=sum(o.soft_sl_fills for o in outcomes),
        hard_sl_fills=sum(o.hard_sl_fills for o in outcomes),
        cancels_per_win=(sum(o.cancels for o in outcomes) / n_win) if n_win else 0.0,
        po_rejects_per_win=(sum(o.po_rejects for o in outcomes) / n_win) if n_win else 0.0,
        taker_rejects=sum(o.taker_rejects for o in outcomes),
    )


def evaluate(
    windows: list[MarketWindow],
    params: StrategyParams,
    submit_lat: float = 2.0,
    cancel_lat: float = 3.0,
    fill_mode: FillMode = "strict",
    label: str = "ALL",
) -> tuple[Metrics, dict[str, Metrics], list[WindowOutcome]]:
    """Run causal replay over windows and return overall + per-session metrics."""
    outcomes: list[WindowOutcome] = []
    prev_w: Outcome | None = None
    prev_flp: int | None = None
    prev_ep: int | None = None
    for w in windows:
        if prev_ep is not None and (w.start_epoch - prev_ep) <= 1800:
            pw, pf = prev_w, prev_flp
        else:
            pw, pf = None, None
        outcomes.append(
            simulate_window(
                w,
                params,
                submit_lat=submit_lat,
                cancel_lat=cancel_lat,
                fill_mode=fill_mode,
                prev_winner=pw,
                prev_flips=pf,
            )
        )
        prev_w = w.winner
        prev_flp = w.ticks[-1].lead_flips if w.ticks else 0
        prev_ep = w.start_epoch

    overall = aggregate_outcomes(outcomes, label, submit_lat, cancel_lat, fill_mode)
    by_sess: dict[str, list[WindowOutcome]] = defaultdict(list)
    for o in outcomes:
        by_sess[o.session].append(o)
    sess_metrics = {
        s: aggregate_outcomes(by_sess[s], s, submit_lat, cancel_lat, fill_mode)
        for s in SESSIONS
        if by_sess[s]
    }
    return overall, sess_metrics, outcomes


def verify_zero_lookahead(windows: list[MarketWindow]) -> bool:
    """Self-test proving corrupting future ticks t > 550s cannot alter t <= 540s."""
    sample = [w for w in windows if len(w.ticks) >= 300][:8]
    p = StrategyParams(
        name="causality_check",
        entry_mode="taker",
        entry_start_sec=180.0,
        entry_cutoff_sec=360.0,  # Only acts on t_rel <= 540s
        entry_min_price=0.75,
        entry_max_price=0.96,
        min_lead_hold_sec=10.0,
        max_lead_flips=1,
        max_vol_30s=0.02,
        tp_max_opp_price=0.0,
        soft_sl_loss=0.0,
        hard_sl_loss=0.0,
    )
    for w in sample:
        o1 = simulate_window(w, p, submit_lat=2.0, cancel_lat=3.0, fill_mode="strict")
        mut_ticks = tuple(
            replace(
                tk,
                up_bid=0.01,
                up_ask=0.02,
                dn_bid=0.98,
                dn_ask=0.99,
                fav_bid=0.98,
                fav_ask=0.99,
            )
            if tk.t_rel > 550.0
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


def bootstrap_roi_ci(
    outcomes: list[WindowOutcome],
    n_boot: int = 5000,
    seed: int = 20261207,
) -> tuple[float, float, float]:
    """Non-parametric 5,000-draw bootstrap 95% CI on ROI% and P(ROI > 0)."""
    traded = [(o.net_pnl, o.total_cost) for o in outcomes if o.traded]
    n = len(traded)
    if n < 5:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    rois: list[float] = []
    pos = 0
    for _ in range(n_boot):
        s_pnl = s_cost = 0.0
        for _ in range(n):
            pnl, cost = traded[rng.randrange(n)]
            s_pnl += pnl
            s_cost += cost
        r = (s_pnl / s_cost * 100.0) if s_cost > 1e-9 else 0.0
        rois.append(r)
        if r > 0.0:
            pos += 1
    rois.sort()
    return rois[int(0.025 * n_boot)], rois[int(0.975 * n_boot)], pos / n_boot * 100.0


def build_champion_presets() -> dict[str, StrategyParams]:
    """Baseline + audited champion profiles across Maker, Taker, Hybrid, and Two-Tier."""
    live_base = StrategyParams(
        name="BASE_LIVE_Pure15m_off1",
        entry_mode="maker",
        entry_start_sec=360.0,
        entry_cutoff_sec=120.0,
        entry_min_price=0.70,
        entry_max_price=0.92,
        bid_offset_ticks=1,
        lazy_requote_ticks=4,
        min_order_rest_sec=10.0,
        sticky=True,
        max_spread=0.04,
        min_lead_hold_sec=15.0,
        max_lead_flips=-1,
        tp_max_opp_price=0.04,
        tp_min_margin=0.05,
        tp_min_tau_sec=90.0,
        soft_sl_loss=0.28,
        hard_sl_loss=0.36,
    )
    return {
        "BASE_LIVE_Pure15m_off1": live_base,
        # C1: Primary Production Winner (7 orthogonal params, 100% native to pure_mm.py)
        "C1_Taker_FLB_87_96_Hold": replace(
            live_base,
            name="C1_Taker_FLB_87_96_Hold",
            entry_mode="taker",
            entry_start_sec=240.0,
            entry_cutoff_sec=120.0,
            entry_min_price=0.87,
            entry_max_price=0.96,
            bid_offset_ticks=0,
            min_lead_hold_sec=0.0,
            max_lead_flips=1,
            tp_max_opp_price=0.0,
            soft_sl_loss=0.0,
            hard_sl_loss=0.0,
        ),
        # C2: Low-DD TP-Locked Taker (9 params, 100% native to pure_mm.py, MaxDD=$8.95)
        "C2_Taker_FLB_85_96_TP04": replace(
            live_base,
            name="C2_Taker_FLB_85_96_TP04",
            entry_mode="taker",
            entry_start_sec=240.0,
            entry_cutoff_sec=120.0,
            entry_min_price=0.85,
            entry_max_price=0.96,
            bid_offset_ticks=0,
            min_lead_hold_sec=15.0,
            max_lead_flips=1,
            tp_max_opp_price=0.04,
            tp_min_margin=0.05,
            tp_min_tau_sec=90.0,
            soft_sl_loss=0.0,
            hard_sl_loss=0.0,
        ),
        # C3: 100% Pure Sticky Maker Winner (9 params, 100% native to pure_mm.py)
        "C3_Maker_FLB_83_95_Hold": replace(
            live_base,
            name="C3_Maker_FLB_83_95_Hold",
            entry_mode="maker",
            entry_start_sec=180.0,
            entry_cutoff_sec=120.0,
            entry_min_price=0.83,
            entry_max_price=0.95,
            bid_offset_ticks=0,
            min_lead_hold_sec=15.0,
            max_lead_flips=1,
            tp_max_opp_price=0.0,
            soft_sl_loss=0.0,
            hard_sl_loss=0.0,
        ),
        # C4: Ultra-Clean Low-DD Pure Maker (10 params, 100% native to pure_mm.py)
        "C4_Maker_FLB_85_96_TP04": replace(
            live_base,
            name="C4_Maker_FLB_85_96_TP04",
            entry_mode="maker",
            entry_start_sec=240.0,
            entry_cutoff_sec=120.0,
            entry_min_price=0.85,
            entry_max_price=0.96,
            bid_offset_ticks=0,
            min_lead_hold_sec=15.0,
            max_lead_flips=1,
            tp_max_opp_price=0.04,
            tp_min_margin=0.03,
            tp_min_tau_sec=90.0,
            soft_sl_loss=0.0,
            hard_sl_loss=0.0,
        ),
        # C5: H1 Hybrid Tiered (Maker [0.84, 0.88) + Capped-FAK Taker [0.88, 0.95])
        "C5_HybridTiered_84_88_95": replace(
            live_base,
            name="C5_HybridTiered_84_88_95",
            entry_mode="hybrid_tiered",
            entry_start_sec=240.0,
            entry_cutoff_sec=120.0,
            entry_min_price=0.84,
            hybrid_split_price=0.88,
            entry_max_price=0.95,
            bid_offset_ticks=0,
            min_lead_hold_sec=0.0,
            max_lead_flips=1,
            tp_max_opp_price=0.0,
            soft_sl_loss=0.0,
            hard_sl_loss=0.0,
        ),
        # C6: H2 Two-Tier Time-Dependent Dynamic Threshold Taker (highest volume & PnL)
        "C6_TwoTier_Taker_e120p87_m360p80": replace(
            live_base,
            name="C6_TwoTier_Taker_e120p87_m360p80",
            entry_mode="taker",
            early_start_sec=120.0,
            early_min_price=0.87,
            entry_start_sec=360.0,
            entry_cutoff_sec=120.0,
            entry_min_price=0.80,
            entry_max_price=0.96,
            bid_offset_ticks=0,
            min_lead_hold_sec=0.0,
            max_lead_flips=1,
            tp_max_opp_price=0.0,
            soft_sl_loss=0.0,
            hard_sl_loss=0.0,
        ),
        # C7: H4 2-Clip Add-Lower Maker + TP_LOCK (highest Sharpe, ultra-low DD)
        "C7_Maker_2Clip_86_96_TP04": replace(
            live_base,
            name="C7_Maker_2Clip_86_96_TP04",
            entry_mode="maker",
            entry_start_sec=180.0,
            entry_cutoff_sec=120.0,
            entry_min_price=0.86,
            entry_max_price=0.96,
            bid_offset_ticks=0,
            min_lead_hold_sec=15.0,
            max_lead_flips=1,
            tp_max_opp_price=0.04,
            tp_min_margin=0.03,
            tp_min_tau_sec=90.0,
            soft_sl_loss=0.0,
            hard_sl_loss=0.0,
            max_clips=2,
            add_step_ticks=3,
        ),
    }


def _neighbor_worker(nb: StrategyParams) -> bool:
    for sl, cl in ((0.0, 0.0), (2.0, 3.0), (3.0, 5.0), (5.0, 5.0)):
        _, by_s, _ = evaluate(_SWEEP_BTC, nb, sl, cl, "strict")
        n_pos = sum(
            1
            for s in SESSIONS
            if s in by_s and by_s[s].n_traded > 0 and by_s[s].roi_pct > 0.0
        )
        if n_pos < 4:
            return False
    return True


def _neighborhood_plateau_check(
    windows: list[MarketWindow],
    cfg: StrategyParams,
) -> tuple[int, int, float]:
    """Test +/-1-step local contiguous neighborhood around a champion."""
    global _SWEEP_BTC
    _SWEEP_BTC = windows
    starts = sorted(
        {
            max(60.0, cfg.entry_start_sec - 60.0),
            cfg.entry_start_sec,
            cfg.entry_start_sec + 60.0,
        }
    )
    pmins = sorted(
        {
            round(cfg.entry_min_price - 0.02, 2),
            cfg.entry_min_price,
            round(min(0.90, cfg.entry_min_price + 0.02), 2),
        }
    )
    cuts = sorted(
        {
            max(60.0, cfg.entry_cutoff_sec - 60.0),
            cfg.entry_cutoff_sec,
            cfg.entry_cutoff_sec + 60.0,
        }
    )
    neighbors = [
        replace(cfg, entry_start_sec=st, entry_min_price=pm, entry_cutoff_sec=ct)
        for st, pm, ct in product(starts, pmins, cuts)
    ]
    ctx = mp.get_context("fork")
    n_workers = min(8, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        results = list(ex.map(_neighbor_worker, neighbors, chunksize=2))
    n_pass = sum(1 for ok in results if ok)
    return n_pass, len(neighbors), (100.0 * n_pass / len(neighbors))


def print_calibration_surface(windows: list[MarketWindow], label: str) -> None:
    """Print empirical 2D (Odds x Time) and book-native feature calibration tables."""
    odds_bins = [
        (0.55, 0.65),
        (0.65, 0.72),
        (0.72, 0.80),
        (0.80, 0.88),
        (0.88, 0.94),
        (0.94, 0.971),
    ]
    time_bins = [(0, 180), (180, 360), (360, 540), (540, 720), (720, 840), (840, 901)]
    cells: dict[tuple[int, int], list[tuple[int, float, float, float]]] = defaultdict(list)
    odds_ov: dict[int, list[tuple[int, float, float, float]]] = defaultdict(list)

    for w in windows:
        seen_cell: set[tuple[int, int]] = set()
        seen_odds: set[int] = set()
        for tk in w.ticks:
            if tk.fav_spread > 0.04 + 1e-9 or tk.fav_bid < 0.55 or tk.fav_ask >= 0.99:
                continue
            oi = next((i for i, (lo, hi) in enumerate(odds_bins) if lo <= tk.fav_bid < hi), -1)
            ti = next((j for j, (t0, t1) in enumerate(time_bins) if t0 <= tk.t_rel < t1), -1)
            if oi < 0 or ti < 0:
                continue
            won = 1 if tk.fav_side == w.winner else 0
            fee = 0.05 * tk.fav_ask * (1.0 - tk.fav_ask)
            if (oi, ti) not in seen_cell:
                seen_cell.add((oi, ti))
                cells[(oi, ti)].append((won, tk.fav_bid, tk.fav_ask, fee))
            if tk.t_rel >= 180.0 and tk.tau >= 60.0 and oi not in seen_odds:
                seen_odds.add(oi)
                odds_ov[oi].append((won, tk.fav_bid, tk.fav_ask, fee))

    print(f"\n=== 2D CALIBRATION SURFACE: {label} (n={len(windows)}w) ===")
    print(
        f"{'Odds Band':12s} | {'N':>4s} | {'WR%':>6s} | {'AvgBid':>6s} | "
        f"{'AvgAsk':>6s} | {'Fee_c':>5s} | {'MkEdge':>8s} | {'TkEdge':>8s}"
    )
    for i, (lo, hi) in enumerate(odds_bins):
        rows = odds_ov[i]
        if not rows:
            continue
        n = len(rows)
        wr = sum(r[0] for r in rows) / n
        ab = sum(r[1] for r in rows) / n
        aa = sum(r[2] for r in rows) / n
        af = sum(r[3] for r in rows) / n
        print(
            f"[{lo:.2f},{min(hi, 0.97):.2f}) | {n:4d} | {wr * 100:5.1f}% | "
            f"{ab:6.3f} | {aa:6.3f} | {af * 100:4.2f}c | "
            f"{(wr - ab) * 100:+7.2f}c | {(wr - aa - af) * 100:+7.2f}c"
        )

    hdr = f"{'Odds / t_rel':12s} | " + " | ".join(
        f"{t0:3d}-{min(t1, 900):3d}s".center(14) for t0, t1 in time_bins
    )
    print("\n--- Taker Net Edge (WR - fav_ask - fee) ---")
    print(hdr)
    for i, (lo, hi) in enumerate(odds_bins):
        parts = []
        for j in range(len(time_bins)):
            rows = cells[(i, j)]
            if len(rows) < 5:
                parts.append(f"{'--':>14s}")
            else:
                te = sum(r[0] - r[2] - r[3] for r in rows) / len(rows) * 100.0
                parts.append(f"{te:+6.2f}c ({len(rows):3d})".rjust(14))
        print(f"[{lo:.2f},{min(hi, 0.97):.2f}) | " + " | ".join(parts))


# Shared globals for forked sweep workers
_SWEEP_BTC: list[MarketWindow] = []
_SWEEP_ETH: list[MarketWindow] = []
_SWEEP_SOL: list[MarketWindow] = []


SweepRow = tuple[
    StrategyParams, Metrics, int, Metrics, int, Metrics, int, Metrics, int, bool, float, float
]


def _sweep_worker(cfg: StrategyParams) -> SweepRow:
    m0, s0, _ = evaluate(_SWEEP_BTC, cfg, 0.0, 0.0, "strict")
    m23, s23, _ = evaluate(_SWEEP_BTC, cfg, 2.0, 3.0, "strict")
    m35, s35, _ = evaluate(_SWEEP_BTC, cfg, 3.0, 5.0, "strict")
    m55, s55, _ = evaluate(_SWEEP_BTC, cfg, 5.0, 5.0, "strict")
    p0 = sum(1 for s in SESSIONS if s in s0 and s0[s].n_traded > 0 and s0[s].roi_pct > 0.0)
    p23 = sum(1 for s in SESSIONS if s in s23 and s23[s].n_traded > 0 and s23[s].roi_pct > 0.0)
    p35 = sum(1 for s in SESSIONS if s in s35 and s35[s].n_traded > 0 and s35[s].roi_pct > 0.0)
    p55 = sum(1 for s in SESSIONS if s in s55 and s55[s].n_traded > 0 and s55[s].roi_pct > 0.0)
    bc_ok = False
    eth_roi = sol_roi = -999.0
    if p0 == 4 and p23 == 4 and p35 == 4 and p55 == 4:
        _, s23b, _ = evaluate(_SWEEP_BTC, cfg, 2.0, 3.0, "bid_clear")
        _, s55b, _ = evaluate(_SWEEP_BTC, cfg, 5.0, 5.0, "bid_clear")
        bc_ok = (
            sum(1 for s in SESSIONS if s in s23b and s23b[s].roi_pct > 0.0) == 4
            and sum(1 for s in SESSIONS if s in s55b and s55b[s].roi_pct > 0.0) == 4
        )
        me, _, _ = evaluate(_SWEEP_ETH, cfg, 2.0, 3.0, "strict")
        ms, _, _ = evaluate(_SWEEP_SOL, cfg, 2.0, 3.0, "strict")
        eth_roi, sol_roi = me.roi_pct, ms.roi_pct
    return (cfg, m0, p0, m23, p23, m35, p35, m55, p55, bc_ok, eth_roi, sol_roi)


def run_plateau_sweep(
    btc: list[MarketWindow],
    eth: list[MarketWindow],
    sol: list[MarketWindow],
) -> dict[str, dict[str, object]]:
    """Run fast parallel plateau survival sweeps across Maker, Taker, Hybrid, and Two-Tier."""
    global _SWEEP_BTC, _SWEEP_ETH, _SWEEP_SOL
    _SWEEP_BTC, _SWEEP_ETH, _SWEEP_SOL = btc, eth, sol

    base = StrategyParams(
        entry_mode="maker",
        entry_start_sec=240.0,
        entry_cutoff_sec=120.0,
        entry_min_price=0.84,
        entry_max_price=0.96,
        bid_offset_ticks=0,
        lazy_requote_ticks=4,
        min_order_rest_sec=10.0,
        sticky=True,
        max_spread=0.04,
        min_lead_hold_sec=15.0,
        max_lead_flips=1,
        tp_max_opp_price=0.0,
        tp_min_margin=0.03,
        tp_min_tau_sec=90.0,
        soft_sl_loss=0.0,
        hard_sl_loss=0.0,
    )

    families: list[tuple[str, list[StrategyParams], int]] = [
        (
            "F1_StickyMaker_FLB",
            [
                replace(
                    base,
                    name=(
                        f"M_t{int(st)}_p{int(pm * 100)}_{int(px * 100)}"
                        f"_c{int(ct)}_h{int(h)}_tp{int(tp * 100)}_o{o}"
                    ),
                    entry_mode="maker",
                    entry_start_sec=st,
                    entry_min_price=pm,
                    entry_max_price=px,
                    entry_cutoff_sec=ct,
                    min_lead_hold_sec=h,
                    tp_max_opp_price=tp,
                    bid_offset_ticks=o,
                )
                for st, pm, px, ct, h, tp, o in product(
                    (180.0, 240.0, 300.0, 360.0),
                    (0.80, 0.83, 0.85, 0.87),
                    (0.95, 0.96),
                    (120.0, 180.0),
                    (0.0, 15.0),
                    (0.0, 0.04),
                    (0, 1),
                )
            ],
            70,
        ),
        (
            "F2_CappedFAK_Taker_FLB",
            [
                replace(
                    base,
                    name=(
                        f"T_t{int(st)}_p{int(pm * 100)}_{int(px * 100)}"
                        f"_c{int(ct)}_h{int(h)}_tp{int(tp * 100)}"
                    ),
                    entry_mode="taker",
                    entry_start_sec=st,
                    entry_min_price=pm,
                    entry_max_price=px,
                    entry_cutoff_sec=ct,
                    min_lead_hold_sec=h,
                    tp_max_opp_price=tp,
                )
                for st, pm, px, ct, h, tp in product(
                    (180.0, 240.0, 300.0, 360.0),
                    (0.80, 0.83, 0.85, 0.87),
                    (0.95, 0.96),
                    (120.0, 180.0),
                    (0.0, 15.0),
                    (0.0, 0.04),
                )
            ],
            85,
        ),
        (
            "F3_HybridTiered_FLB",
            [
                replace(
                    base,
                    name=(
                        f"HT_t{int(st)}_p{int(pm * 100)}_sp{int(sp * 100)}"
                        f"_{int(px * 100)}_tp{int(tp * 100)}_h{int(h)}"
                    ),
                    entry_mode="hybrid_tiered",
                    entry_start_sec=st,
                    entry_min_price=pm,
                    hybrid_split_price=sp,
                    entry_max_price=px,
                    min_lead_hold_sec=h,
                    tp_max_opp_price=tp,
                )
                for st, pm, sp, px, tp, h in product(
                    (180.0, 240.0, 300.0, 360.0),
                    (0.78, 0.82, 0.84),
                    (0.86, 0.88),
                    (0.95, 0.96),
                    (0.0, 0.04),
                    (0.0, 15.0),
                )
            ],
            85,
        ),
        (
            "F4_TwoTier_DynamicOdds",
            [
                replace(
                    base,
                    name=(
                        f"DT_{m[:2]}_e{int(es)}p{int(ep * 100)}"
                        f"_m{int(ms)}p{int(mp * 100)}_tp{int(tp * 100)}"
                    ),
                    entry_mode=m,
                    early_start_sec=es,
                    early_min_price=ep,
                    entry_start_sec=ms,
                    entry_min_price=mp,
                    entry_max_price=0.96,
                    min_lead_hold_sec=0.0 if m == "taker" else 15.0,
                    tp_max_opp_price=tp,
                )
                for m, es, ep, ms, mp, tp in product(
                    ("maker", "taker"),
                    (120.0, 180.0),
                    (0.85, 0.87),
                    (300.0, 360.0),
                    (0.80, 0.84),
                    (0.0, 0.04),
                )
            ],
            85,
        ),
    ]

    summary: dict[str, dict[str, object]] = {}
    ctx = mp.get_context("fork")
    n_workers = min(8, os.cpu_count() or 4)
    print("\n=== PARALLEL PLATEAU SURVIVAL SWEEP (BTC 15m + ETH/SOL OOS) ===")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        for fname, cfgs, min_n in families:
            rows = list(ex.map(_sweep_worker, cfgs, chunksize=4))
            n_g = len(cfgs)
            elig = [r for r in rows if r[3].n_traded >= min_n]
            p_lat = sum(
                1
                for r in elig
                if r[1].roi_pct > 0 and r[3].roi_pct > 0 and r[5].roi_pct > 0 and r[7].roi_pct > 0
            )
            p_44 = sum(
                1 for r in elig if r[2] == 4 and r[4] == 4 and r[6] == 4 and r[8] == 4
            )
            p_bc = sum(1 for r in elig if r[9])
            p_oos = sum(1 for r in elig if r[9] and r[10] > 0.0 and r[11] > 0.0)
            print(
                f"  {fname:24s} | Grid={n_g:3d} Elig={len(elig):3d} | "
                f"ROI>0@all={p_lat:3d} ({100 * p_lat / n_g:5.1f}%) | "
                f"4/4@0,23,35,55s={p_44:3d} ({100 * p_44 / n_g:5.1f}%) | "
                f"4/4+bc={p_bc:3d} ({100 * p_bc / n_g:5.1f}%) | "
                f"4/4+ETH&SOL>0={p_oos:3d} ({100 * p_oos / n_g:5.1f}%)"
            )
            summary[fname] = {
                "grid": n_g,
                "eligible": len(elig),
                "pass_all_lat": p_lat,
                "pass_44_all_lat": p_44,
                "pass_44_bc": p_bc,
                "pass_44_oos": p_oos,
            }
    return summary


def run_champions_audit(
    btc: list[MarketWindow],
    eth: list[MarketWindow],
    sol: list[MarketWindow],
) -> dict[str, object]:
    """Run complete 5-latency x 2-fill-mode + 5000-draw bootstrap + plateau + OOS audit."""
    presets = build_champion_presets()
    payload: dict[str, object] = {}

    print("\n=== FULL 5-LATENCY x 2-FILL-MODE CHAMPION AUDIT (BTC 15m + ETH/SOL OOS) ===")
    for name, cfg in presets.items():
        audit: dict[str, list[dict[str, object]]] = {}
        for fm in ("strict", "bid_clear"):
            rows = []
            for sl, cl in LATENCY_SWEEP:
                ov, by_s, _ = evaluate(btc, cfg, sl, cl, fm, "ALL")
                rows.append(
                    {
                        "lat": f"({int(sl)},{int(cl)})s",
                        "overall": asdict(ov),
                        "sessions": {k: asdict(v) for k, v in by_s.items()},
                    }
                )
            audit[fm] = rows

        _, _, outs_23 = evaluate(btc, cfg, 2.0, 3.0, "strict")
        _, _, outs_55 = evaluate(btc, cfg, 5.0, 5.0, "strict")
        ci23_lo, ci23_hi, p23 = bootstrap_roi_ci(outs_23, n_boot=5000)
        ci55_lo, ci55_hi, p55 = bootstrap_roi_ci(outs_55, n_boot=5000)

        nb_pass, nb_tot, nb_pct = _neighborhood_plateau_check(btc, cfg)

        eth_23, _, _ = evaluate(eth, cfg, 2.0, 3.0, "strict", "ETH")
        eth_55, _, _ = evaluate(eth, cfg, 5.0, 5.0, "strict", "ETH")
        sol_23, _, _ = evaluate(sol, cfg, 2.0, 3.0, "strict", "SOL")
        sol_55, _, _ = evaluate(sol, cfg, 5.0, 5.0, "strict", "SOL")

        # Sub-session check splitting S1 into Nov28 vs Nov29_AM
        nov28_o = [
            o
            for w, o in zip(btc, outs_23, strict=True)
            if datetime.fromtimestamp(w.start_epoch, UTC).day == 28
        ]
        nov29am_o = [
            o
            for w, o in zip(btc, outs_23, strict=True)
            if datetime.fromtimestamp(w.start_epoch, UTC).day == 29
            and datetime.fromtimestamp(w.start_epoch, UTC).hour < 12
        ]
        m_n28 = aggregate_outcomes(nov28_o, "Nov28", 2.0, 3.0, "strict")
        m_n29a = aggregate_outcomes(nov29am_o, "Nov29AM", 2.0, 3.0, "strict")

        print(
            f"\n--- [{name}] (mode={cfg.entry_mode}, start={cfg.entry_start_sec:.0f}s, "
            f"band=[{cfg.entry_min_price:.2f},{cfg.entry_max_price:.2f}], "
            f"flips<={cfg.max_lead_flips}, TP={cfg.tp_max_opp_price:.2f}, "
            f"SL={cfg.soft_sl_loss:.2f}/{cfg.hard_sl_loss:.2f}) ---\n"
            f"  Bootstrap(5k) @(2,3)s: 95% CI=[{ci23_lo:+5.2f}%, {ci23_hi:+5.2f}%] "
            f"P(ROI>0)={p23:5.1f}% | "
            f"@(5,5)s: [{ci55_lo:+5.2f}%, {ci55_hi:+5.2f}%] P(ROI>0)={p55:5.1f}%\n"
            f"  Local 27-Neighbor Plateau (4/4@0,23,35,55s): "
            f"{nb_pass}/{nb_tot} ({nb_pct:5.1f}%) | "
            f"S1 Split @(2,3)s: Nov28={m_n28.roi_pct:+5.2f}%({m_n28.n_traded}), "
            f"Nov29AM={m_n29a.roi_pct:+5.2f}%({m_n29a.n_traded})\n"
            f"  Cross-Asset OOS @(2,3)s: "
            f"ETH={eth_23.roi_pct:+5.2f}% (n={eth_23.n_traded}, "
            f"WR={eth_23.wr_pct:4.1f}%, Sh={eth_23.sharpe:+4.2f}) | "
            f"SOL={sol_23.roi_pct:+5.2f}% (n={sol_23.n_traded}, "
            f"WR={sol_23.wr_pct:4.1f}%, Sh={sol_23.sharpe:+4.2f})\n"
            f"  Cross-Asset OOS @(5,5)s: "
            f"ETH={eth_55.roi_pct:+5.2f}% (n={eth_55.n_traded}) | "
            f"SOL={sol_55.roi_pct:+5.2f}% (n={sol_55.n_traded})"
        )
        for fm in ("strict", "bid_clear"):
            print(f"  [{fm}]")
            for row in audit[fm]:
                ov = row["overall"]
                ss = row["sessions"]
                s_str = " | ".join(
                    f"{s[:2]}:{ss[s]['roi_pct']:+5.2f}%({ss[s]['n_traded']})"
                    for s in SESSIONS
                    if s in ss
                )
                n_pos = sum(
                    1
                    for s in SESSIONS
                    if s in ss and ss[s]["n_traded"] > 0 and ss[s]["roi_pct"] > 0.0
                )
                print(
                    f"    {row['lat']:7s}: n={ov['n_traded']:3d} WR={ov['wr_pct']:5.1f}% "
                    f"PnL=${ov['total_pnl']:+7.2f} ROI={ov['roi_pct']:+6.2f}% "
                    f"(reb {ov['roi_rebate_pct']:+6.2f}%) "
                    f"DD=${ov['max_dd']:5.2f} Sh={ov['sharpe']:+5.2f} "
                    f"Mk={ov['maker_pct']:5.1f}% Adv={ov['adverse_inflight_pct']:4.1f}% "
                    f"TP={ov['tp_locks']:3d} SL={ov['soft_sl_fills']}/{ov['hard_sl_fills']} "
                    f"[{n_pos}/4] | {s_str}"
                )

        payload[name] = {
            "params": asdict(cfg),
            "bootstrap_23s": {"ci_lo": ci23_lo, "ci_hi": ci23_hi, "p_pos": p23},
            "bootstrap_55s": {"ci_lo": ci55_lo, "ci_hi": ci55_hi, "p_pos": p55},
            "local_plateau": {"passed": nb_pass, "total": nb_tot, "pct": nb_pct},
            "s1_subsplit_23s": {
                "nov28_roi": m_n28.roi_pct,
                "nov28_n": m_n28.n_traded,
                "nov29am_roi": m_n29a.roi_pct,
                "nov29am_n": m_n29a.n_traded,
            },
            "oos_eth_23s": asdict(eth_23),
            "oos_sol_23s": asdict(sol_23),
            "oos_eth_55s": asdict(eth_55),
            "oos_sol_55s": asdict(sol_55),
            "audit": audit,
        }
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="100% Zero-Binance BTC 15m Book-Native Alpha & Timing Lab"
    )
    parser.add_argument(
        "--mode",
        choices=("champions", "calibration", "sweep", "all"),
        default="champions",
        help="Run fast champions audit (~5s), 2D calibration surface, parallel sweep, or all",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save full JSON audit output",
    )
    args = parser.parse_args()

    btc, btc_inv = load_asset_windows("BTC", include_gcp=True)
    eth, _ = load_asset_windows("ETH", include_gcp=False)
    sol, _ = load_asset_windows("SOL", include_gcp=False)

    print("=== DATASET INVENTORY (100% ZERO-BINANCE POLYMARKET 15m L1 CLOB) ===")
    for db_name, cnt in btc_inv.items():
        print(f"  {db_name:24s}: BTC 15m resolved (>=30 ticks) = {cnt:3d}")
    print(
        f"\nDEDUPLICATED 15m WINDOWS (t_start<=180s, >=30 ticks): "
        f"BTC={len(btc)}w | ETH OOS={len(eth)}w | SOL OOS={len(sol)}w"
    )
    for s in SESSIONS:
        sw = [w for w in btc if w.session == s]
        up = sum(1 for w in sw if w.winner == "Up")
        t0 = datetime.fromtimestamp(sw[0].start_epoch, UTC).strftime("%Y-%m-%d %H:%M UTC")
        t1 = datetime.fromtimestamp(sw[-1].start_epoch, UTC).strftime("%Y-%m-%d %H:%M UTC")
        print(
            f"  {s:15s}: n={len(sw):3d}w | Up={up:2d}/{len(sw)} ({100 * up / len(sw):4.1f}%) | "
            f"[{t0} .. {t1}]"
        )

    causal_ok = verify_zero_lookahead(btc)
    print(f"\nSTRICT ZERO-LOOKAHEAD SELF-TEST: {'PASS' if causal_ok else 'FAIL'}")
    if not causal_ok:
        raise RuntimeError("Zero-lookahead self-test FAILED!")

    payload: dict[str, object] = {
        "inventory": btc_inv,
        "counts": {"btc": len(btc), "eth": len(eth), "sol": len(sol)},
    }

    if args.mode in ("calibration", "all"):
        print_calibration_surface(btc, "BTC 15m")
        print_calibration_surface(eth, "ETH 15m OOS")
        print_calibration_surface(sol, "SOL 15m OOS")

    if args.mode in ("sweep", "all"):
        payload["sweep"] = run_plateau_sweep(btc, eth, sol)

    if args.mode in ("champions", "all"):
        payload["champions"] = run_champions_audit(btc, eth, sol)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved full JSON audit to {args.json_out}")


if __name__ == "__main__":
    main()
