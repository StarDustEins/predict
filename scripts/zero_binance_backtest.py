#!/usr/bin/env python3
"""100% Zero-Binance (Polymarket-Orderbook-Only) Causal Backtest & Latency Sweep.

Consumes ONLY Polymarket L1 orderbook snapshots (up_bid, up_ask, dn_bid, dn_ask),
window clock (t_rel, tau), and own inventory/order state. Zero Binance spot, zero
ETH cross-asset, zero MA, zero TWAP.

Models strict causal latency (submit_lat_sec, cancel_lat_sec), post-only book-cross
rejections, pre-accept cancel queues (adverse_inflight fills), exact Polymarket
dynamic taker fees (theta * p * (1 - p)), zero maker rebates (conservative floor),
and both strict (`ask <= limit_px`) and bid-clear (`ask <= limit_px or bid < limit_px`)
fill assumptions.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

from poly_mm.db import connect as pg_connect
from poly_mm.db import resolve_dsn

Outcome = Literal["Up", "Down"]
FillMode = Literal["strict", "bid_clear"]
CancelMode = Literal["sticky", "defensive", "hyper"]

# Live-series datasets are PG schemas now; provide DSNs via POLY_MM_LIVE_SERIES_DSNS
# (comma-separated: nov29, nov30) and POLY_MM_DEC7_DSN. Empty/None -> dataset skipped.
_LIVE_SERIES_DSNS: list[str] = [
    d for d in os.environ.get("POLY_MM_LIVE_SERIES_DSNS", "").split(",") if d.strip()
]
DEFAULT_NOV29_DSN: str | None = _LIVE_SERIES_DSNS[0] if len(_LIVE_SERIES_DSNS) > 0 else None
DEFAULT_NOV30_DSN: str | None = _LIVE_SERIES_DSNS[1] if len(_LIVE_SERIES_DSNS) > 1 else None
DEFAULT_DEC7_DSN: str | None = os.environ.get("POLY_MM_DEC7_DSN") or None

LATENCY_SWEEP: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (1.0, 1.0),
    (1.0, 2.0),
    (2.0, 3.0),
    (3.0, 5.0),
    (5.0, 5.0),
)


@dataclass(frozen=True, slots=True)
class Tick:
    """Single 1-second Polymarket L1 orderbook snapshot (100% Zero-Binance)."""

    t_rel: float
    tau: float
    up_bid: float
    up_ask: float
    dn_bid: float
    dn_ask: float


@dataclass(frozen=True, slots=True)
class MarketWindow:
    """One resolved Polymarket binary Up/Down window."""

    window_id: str
    dataset: str
    horizon_min: int
    duration_sec: float
    winner: Outcome
    ticks: tuple[Tick, ...]


@dataclass(frozen=True, slots=True)
class ZeroBinanceParams:
    """Ultra-lean <=12-parameter Polymarket-Orderbook-Only Buy-Only configuration.

    Core 12 orthogonal parameters:
      1. entry_start_sec     2. entry_cutoff_sec
      3. entry_min_price     4. entry_max_price     5. bid_offset_ticks
      6. lazy_requote_ticks  7. min_order_rest_sec
      8. max_spread          9. min_lead_hold_sec  10. max_lead_flips
     11. tp_max_opp_price   12. soft_sl_loss / hard_sl_loss (max_flips=0 invariant)
    """

    # 1-2. Window timing (avoid noisy early chop & final-minute pin zone)
    entry_start_sec: float = 360.0
    entry_cutoff_sec: float = 120.0

    # 3-5. Favorite price band & passive shading (best_bid - offset, post-only capped)
    entry_min_price: float = 0.70
    entry_max_price: float = 0.92
    bid_offset_ticks: int = 0

    # 6-7. FIFO-preserving lazy requote & rest discipline
    lazy_requote_ticks: int = 4
    min_order_rest_sec: float = 10.0

    # 8-10. Book-native microstructure guards (100% Zero-Binance)
    max_spread: float = 0.04
    min_lead_hold_sec: float = 15.0
    max_lead_flips: int = -1

    # 11. Exit Clause 1: Tail TP_LOCK (Buy-Opposite Maker + Merge; 0.0 disables)
    tp_max_opp_price: float = 0.04

    # 12. Exit Clause 2: Two-Stage Synthetic SL (0.0 disables each stage; max_flips=0)
    soft_sl_loss: float = 0.28
    hard_sl_loss: float = 0.36

    # Structural invariants / ablation controls (fixed across production profiles)
    clip_shares: float = 10.0
    max_clips: int = 1
    add_cooldown_sec: float = 10.0
    max_book_drop_10s: float = 0.0
    tp_min_margin: float = 0.05
    tp_min_tau_sec: float = 90.0
    soft_sl_min_opp_px: float = 0.65
    hard_sl_min_opp_px: float = 0.72
    taker_slip_cap: float = 0.04
    taker_fee_theta: float = 0.05
    tick_size: float = 0.01
    lead_deadband: float = 0.04
    cancel_mode: CancelMode = "sticky"
    taker_entry: bool = False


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
    cancel_reason: str = ""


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
    """Single-window backtest execution & PnL ledger."""

    window_id: str
    traded: bool
    winner: Outcome
    up_shares: float
    dn_shares: float
    merged_shares: float
    total_cost: float
    total_fees: float
    payout: float
    net_pnl: float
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
class BacktestSummary:
    """Aggregated multi-window performance & latency-sensitivity metrics."""

    dataset: str
    horizon_min: int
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
    pnl_per_traded: float
    edge_cents_per_sh: float
    max_dd: float
    sharpe: float
    maker_pct: float
    adverse_inflight_pct: float
    build_maker_fills: int
    build_adverse_inflight: int
    tp_locks: int
    soft_sl_fills: int
    hard_sl_fills: int
    cancels_per_win: float
    po_rejects_per_win: float
    taker_rejects: int


def _round_down_tick(px: float, tick: float = 0.01) -> float:
    return math.floor(px / tick + 1e-9) * tick


def _round_up_tick(px: float, tick: float = 0.01) -> float:
    return math.ceil(px / tick - 1e-9) * tick


def _taker_fee(shares: float, px: float, theta: float) -> float:
    return shares * theta * px * (1.0 - px)


def _book_for_side(tick: Tick, side: Outcome) -> tuple[float, float]:
    if side == "Up":
        return tick.up_bid, tick.up_ask
    return tick.dn_bid, tick.dn_ask


def _post_only_bid_peg(bid: float, ask: float, offset_ticks: int, tick: float) -> float | None:
    if bid <= 0.0 or ask <= tick:
        return None
    raw_px = _round_down_tick(bid, tick) - offset_ticks * tick
    cap_px = _round_down_tick(ask - tick, tick)
    px = round(min(raw_px, cap_px), 4)
    if px < tick:
        return None
    return px


def load_nov_windows(
    horizon_min: int,
    nov29_dsn: str | None = DEFAULT_NOV29_DSN,
    nov30_dsn: str | None = DEFAULT_NOV30_DSN,
    dataset_label: str = "nov29_30",
) -> list[MarketWindow]:
    """Load deduplicated Nov 29-30 1s Polymarket L1 windows (100% Zero-Binance)."""
    by_slug: dict[str, tuple[Outcome, float, list[Tick]]] = {}
    for dsn in (nov29_dsn, nov30_dsn):
        if dsn is None:
            continue
        con = pg_connect(resolve_dsn(dsn))
        cur = con.cursor()
        wins: dict[str, tuple[float, float, Outcome]] = {}
        for slug, start_ep, end_ep, up_won in cur.execute(
            "SELECT slug, start_epoch, end_epoch, up_won FROM windows "
            "WHERE symbol='BTC' AND horizon_min=%s AND up_won IS NOT NULL",
            (horizon_min,),
        ):
            wins[slug] = (float(start_ep), float(end_ep), "Up" if int(up_won) == 1 else "Down")

        ticks_by_slug: dict[str, list[Tick]] = defaultdict(list)
        for slug, ts, yb, ya, nb, na in cur.execute(
            "SELECT slug, ts, yes_bid, yes_ask, no_bid, no_ask FROM decision_tape "
            "WHERE symbol='BTC' AND horizon_min=%s ORDER BY ts",
            (horizon_min,),
        ):
            meta = wins.get(slug)
            if meta is None:
                continue
            start_ep, end_ep, _ = meta
            dur = end_ep - start_ep
            t_rel = float(ts) - start_ep
            if t_rel < 0.0 or t_rel > dur + 1.0:
                continue
            if yb is None and ya is None and nb is None and na is None:
                continue
            ticks_by_slug[slug].append(
                Tick(
                    t_rel=t_rel,
                    tau=max(0.0, dur - t_rel),
                    up_bid=0.0 if yb is None else float(yb),
                    up_ask=1.0 if ya is None else float(ya),
                    dn_bid=0.0 if nb is None else float(nb),
                    dn_ask=1.0 if na is None else float(na),
                )
            )
        con.close()

        for slug, tks in ticks_by_slug.items():
            if len(tks) < 30:
                continue
            start_ep, end_ep, winner = wins[slug]
            if slug not in by_slug or len(tks) > len(by_slug[slug][2]):
                by_slug[slug] = (winner, end_ep - start_ep, tks)

    max_start = 100.0 if horizon_min == 5 else 120.0
    out: list[MarketWindow] = []
    for slug in sorted(by_slug):
        winner, dur, tks = by_slug[slug]
        if tks[0].t_rel <= max_start:
            out.append(
                MarketWindow(
                    window_id=slug,
                    dataset=dataset_label,
                    horizon_min=horizon_min,
                    duration_sec=dur,
                    winner=winner,
                    ticks=tuple(tks),
                )
            )
    return out


def load_dec7_windows(
    horizon_min: int,
    dec7_dsn: str | None = DEFAULT_DEC7_DSN,
) -> list[MarketWindow]:
    """Load Dec 7 morning_live 1s Polymarket L1 windows (100% Zero-Binance)."""
    if dec7_dsn is None:
        return []
    con = pg_connect(resolve_dsn(dec7_dsn))
    cur = con.cursor()
    winners: dict[str, Outcome] = {}
    for cid, w in cur.execute(
        "SELECT DISTINCT condition_id, winner FROM window_results "
        "WHERE symbol='BTC' AND interval_mins=%s AND winner IN ('Up', 'Down')",
        (horizon_min,),
    ):
        winners[cid] = "Up" if w == "Up" else "Down"

    dur = float(horizon_min * 60)
    ticks_by_cid: dict[str, list[Tick]] = defaultdict(list)
    first_ts_by_cid: dict[str, int] = {}
    for cid, ts_ms, t_rel, ub, ua, db, da in cur.execute(
        "SELECT condition_id, ts_ms, t_rel, up_bid, up_ask, dn_bid, dn_ask "
        "FROM market_tape WHERE symbol='BTC' AND interval_mins=%s ORDER BY ts_ms",
        (horizon_min,),
    ):
        if cid not in winners:
            continue
        t_val = float(t_rel)
        if t_val < 0.0 or t_val > dur + 1.0:
            continue
        first_ts_by_cid.setdefault(cid, int(ts_ms))
        ticks_by_cid[cid].append(
            Tick(
                t_rel=t_val,
                tau=max(0.0, dur - t_val),
                up_bid=0.0 if ub is None else float(ub),
                up_ask=1.0 if ua is None else float(ua),
                dn_bid=0.0 if db is None else float(db),
                dn_ask=1.0 if da is None else float(da),
            )
        )
    con.close()

    max_start = 30.0 if horizon_min == 5 else 120.0
    ordered_cids = sorted(ticks_by_cid, key=lambda c: first_ts_by_cid[c])
    out: list[MarketWindow] = []
    for cid in ordered_cids:
        tks = ticks_by_cid[cid]
        if len(tks) >= 30 and tks[0].t_rel <= max_start:
            out.append(
                MarketWindow(
                    window_id=cid,
                    dataset="dec7",
                    horizon_min=horizon_min,
                    duration_sec=dur,
                    winner=winners[cid],
                    ticks=tuple(tks),
                )
            )
    return out


def simulate_window(
    window: MarketWindow,
    params: ZeroBinanceParams,
    submit_lat: float = 0.0,
    cancel_lat: float = 0.0,
    fill_mode: FillMode = "strict",
) -> WindowOutcome:
    """Strictly causal 1-second replay of one window under (submit_lat, cancel_lat)."""
    up_sh = 0.0
    up_cost = 0.0
    dn_sh = 0.0
    dn_cost = 0.0
    total_fees = 0.0

    maker_fills = 0
    taker_fills = 0
    build_maker_fills = 0
    build_adverse_inflight = 0
    tp_locks = 0
    soft_sl_fills = 0
    hard_sl_fills = 0
    cancels = 0
    po_rejects = 0
    taker_rejects = 0

    sl_exited = False
    tp_done = False
    last_build_fill_t = -1e9
    max_net_shares = params.clip_shares * params.max_clips

    active: _ActiveOrder | None = None
    pending_taker: _PendingTaker | None = None

    # Book-native state trackers (100% Zero-Binance)
    last_lead_side: Outcome | None = None
    lead_flips = 0
    hold_side: Outcome | None = None
    hold_since_t: float | None = None
    mid_hist: deque[tuple[float, float]] = deque()

    def _dom_state() -> tuple[Outcome | None, float, float]:
        net = up_sh - dn_sh
        if abs(net) < 1e-6:
            return None, 0.0, 0.0
        if net > 0.0:
            vwap = up_cost / up_sh if up_sh > 1e-9 else 0.0
            return "Up", net, vwap
        vwap = dn_cost / dn_sh if dn_sh > 1e-9 else 0.0
        return "Down", -net, vwap

    def _request_cancel(now_t: float, reason: str) -> None:
        nonlocal cancels
        if active is None or active.cancel_req_t is not None:
            return
        active.cancel_req_t = now_t
        active.cancel_reason = reason
        # Pre-accept cancel cannot fire until venue accepts order at active.live_t
        anchor_t = max(now_t, active.live_t)
        active.cancel_eff_t = anchor_t + cancel_lat
        cancels += 1

    def _submit_maker(side: Outcome, px: float, size: float, intent: str, now_t: float) -> None:
        nonlocal active
        active = _ActiveOrder(
            side=side,
            limit_px=px,
            size=size,
            intent=intent,
            submit_t=now_t,
            live_t=now_t + submit_lat,
        )

    def _reconcile_maker(
        side: Outcome,
        target_px: float,
        size: float,
        intent: str,
        now_t: float,
    ) -> None:
        if active is None:
            _submit_maker(side, target_px, size, intent, now_t)
            return
        if active.cancel_req_t is not None:
            return
        if active.side != side or active.intent != intent:
            _request_cancel(now_t, "intent_change")
            return
        if intent in ("TP_LOCK", "SOFT_SL") and abs(size - active.size) >= 0.5:
            _request_cancel(now_t, "hedge_resize")
            return

        drift_ticks = (target_px - active.limit_px) / params.tick_size
        if abs(drift_ticks) <= params.lazy_requote_ticks + 1e-9:
            return
        if drift_ticks > 0.0:
            rest_anchor = active.live_t if active.accepted else active.submit_t
            if now_t - rest_anchor < params.min_order_rest_sec - 1e-9:
                return
            _request_cancel(now_t, "requote_up")
        else:
            if params.cancel_mode == "sticky" and intent == "BUILD":
                return
            _request_cancel(now_t, "requote_down")

    for tk in window.ticks:
        now_t = tk.t_rel

        # --- STEP A: Exchange execution events at now_t (causal) ---
        if active is not None:
            if active.cancel_eff_t is not None and now_t >= active.cancel_eff_t - 1e-9:
                active = None
            else:
                if not active.accepted and now_t >= active.live_t - 1e-9:
                    _, m_ask = _book_for_side(tk, active.side)
                    if active.limit_px >= m_ask - 1e-9:
                        po_rejects += 1
                        active = None
                    else:
                        active.accepted = True

                if active is not None and active.accepted:
                    m_bid, m_ask = _book_for_side(tk, active.side)
                    if fill_mode == "strict":
                        is_fill = m_ask <= active.limit_px + 1e-9
                    else:
                        is_fill = (
                            m_ask <= active.limit_px + 1e-9
                            or m_bid < active.limit_px - 1e-9
                        )
                    if is_fill:
                        f_side = active.side
                        f_px = active.limit_px
                        f_sz = active.size
                        f_intent = active.intent
                        is_adv = active.cancel_req_t is not None
                        if f_side == "Up":
                            up_sh += f_sz
                            up_cost += f_sz * f_px
                        else:
                            dn_sh += f_sz
                            dn_cost += f_sz * f_px
                        maker_fills += 1
                        if f_intent == "BUILD":
                            build_maker_fills += 1
                            last_build_fill_t = now_t
                            if is_adv:
                                build_adverse_inflight += 1
                        elif f_intent == "TP_LOCK":
                            tp_locks += 1
                            tp_done = True
                        elif f_intent == "SOFT_SL":
                            soft_sl_fills += 1
                            sl_exited = True
                        active = None

        if pending_taker is not None and now_t >= pending_taker.exec_t - 1e-9:
            _, m_ask = _book_for_side(tk, pending_taker.side)
            if 0.0 < m_ask <= pending_taker.max_px + 1e-9:
                f_sz = pending_taker.shares
                f_px = m_ask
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
                    last_build_fill_t = now_t
            else:
                taker_rejects += 1
            pending_taker = None

        # --- STEP B: Update Book-Native Microstructure State (Zero-Binance) ---
        up_mid = 0.5 * (tk.up_bid + tk.up_ask)
        dn_mid = 0.5 * (tk.dn_bid + tk.dn_ask)
        mid_hist.append((now_t, up_mid))
        while mid_hist and now_t - mid_hist[0][0] > 15.0:
            mid_hist.popleft()

        if up_mid >= 0.50 + params.lead_deadband:
            cur_lead: Outcome | None = "Up"
        elif dn_mid >= 0.50 + params.lead_deadband:
            cur_lead = "Down"
        else:
            cur_lead = None
        if cur_lead is not None:
            if last_lead_side is not None and cur_lead != last_lead_side:
                lead_flips += 1
            last_lead_side = cur_lead

        fav_side_now: Outcome = "Up" if tk.up_bid >= tk.dn_bid else "Down"
        fav_bid_now, _ = _book_for_side(tk, fav_side_now)
        if fav_bid_now >= params.entry_min_price - 1e-9:
            if hold_side == fav_side_now:
                if hold_since_t is None:
                    hold_since_t = now_t
            else:
                hold_side = fav_side_now
                hold_since_t = now_t
        else:
            hold_side = None
            hold_since_t = None

        # --- STEP C: 3-Clause Buy-Only Decision Machine ---
        dom, net_qty, dom_vwap = _dom_state()

        if dom is not None and net_qty > 1e-6:
            opp: Outcome = "Down" if dom == "Up" else "Up"
            opp_bid, opp_ask = _book_for_side(tk, opp)
            opp_peg = _post_only_bid_peg(opp_bid, opp_ask, 0, params.tick_size)

            # Clause 2A: HARD_SL (Taker IOC exact 1.00x flatten)
            if params.hard_sl_loss > 0.0 and 0.0 < opp_ask < 1.0:
                opp_ask_eff = opp_ask + params.taker_fee_theta * opp_ask * (1.0 - opp_ask)
                hard_loss = dom_vwap + opp_ask_eff - 1.0
                if (
                    opp_ask >= params.hard_sl_min_opp_px - 1e-9
                    and hard_loss >= params.hard_sl_loss - 1e-9
                ):
                    if active is not None:
                        _request_cancel(now_t, "hard_sl_override")
                    if pending_taker is None:
                        max_px = min(
                            0.99,
                            _round_up_tick(opp_ask + params.taker_slip_cap, params.tick_size),
                        )
                        pending_taker = _PendingTaker(
                            side=opp,
                            shares=net_qty,
                            max_px=max_px,
                            intent="HARD_SL",
                            submit_t=now_t,
                            exec_t=now_t + submit_lat,
                        )
                    continue

            # Clause 1: Tail TP_LOCK (Buy-Opposite Maker + Merge)
            if (
                params.tp_max_opp_price > 0.0
                and opp_peg is not None
                and tk.tau >= params.tp_min_tau_sec - 1e-9
            ):
                locked_margin = 1.0 - (dom_vwap + opp_peg)
                if (
                    opp_peg <= params.tp_max_opp_price + 1e-9
                    and locked_margin >= params.tp_min_margin - 1e-9
                ):
                    _reconcile_maker(opp, opp_peg, net_qty, "TP_LOCK", now_t)
                    continue

            # Clause 2B: SOFT_SL (Maker Bid on Opposite)
            if params.soft_sl_loss > 0.0 and opp_peg is not None:
                soft_loss = dom_vwap + opp_peg - 1.0
                if (
                    opp_peg >= params.soft_sl_min_opp_px - 1e-9
                    and soft_loss >= params.soft_sl_loss - 1e-9
                ):
                    _reconcile_maker(opp, opp_peg, net_qty, "SOFT_SL", now_t)
                    continue

        if active is not None and active.intent in ("TP_LOCK", "SOFT_SL"):
            _request_cancel(now_t, "hedge_cleared")
            continue

        # --- Clause 3: Favorite-Side Passive BUILD ---
        if sl_exited or tp_done:
            if active is not None:
                _request_cancel(now_t, "post_exit_lockout")
            continue

        if now_t < params.entry_start_sec - 1e-9:
            continue

        if tk.tau <= params.entry_cutoff_sec + 1e-9:
            if active is not None:
                _request_cancel(now_t, "entry_cutoff")
            continue

        remaining_cap = max_net_shares - net_qty
        if remaining_cap < 0.5:
            if active is not None:
                _request_cancel(now_t, "max_inventory")
            continue

        cand_side: Outcome = dom if dom is not None else fav_side_now
        c_bid, c_ask = _book_for_side(tk, cand_side)
        c_spread = c_ask - c_bid

        guard_fail: str | None = None
        if params.max_lead_flips >= 0 and lead_flips > params.max_lead_flips:
            guard_fail = "max_lead_flips"
        elif c_spread > params.max_spread + 1e-9:
            guard_fail = "wide_spread"
        elif c_bid < params.entry_min_price - 1e-9 or c_bid > params.entry_max_price + 1e-9:
            guard_fail = "price_out_of_band"
        elif params.min_lead_hold_sec > 0.0:
            held_sec = (
                (now_t - hold_since_t)
                if (hold_side == cand_side and hold_since_t is not None)
                else 0.0
            )
            if held_sec < params.min_lead_hold_sec - 1e-9:
                guard_fail = "lead_hold_short"

        if guard_fail is None and params.max_book_drop_10s > 0.0 and len(mid_hist) >= 2:
            ref_up = mid_hist[0][1]
            for ht, hm in mid_hist:
                if now_t - ht <= 10.5:
                    ref_up = hm
                    break
            cur_c_mid = up_mid if cand_side == "Up" else dn_mid
            ref_c_mid = ref_up if cand_side == "Up" else (1.0 - ref_up)
            if (ref_c_mid - cur_c_mid) >= params.max_book_drop_10s - 1e-9:
                guard_fail = "book_drop_10s"

        if guard_fail is None and dom is not None:
            if now_t - last_build_fill_t < params.add_cooldown_sec - 1e-9:
                guard_fail = "add_cooldown"

        if guard_fail is not None:
            if active is not None and active.intent == "BUILD":
                if params.cancel_mode == "hyper":
                    _request_cancel(now_t, guard_fail)
                elif params.cancel_mode == "defensive":
                    if guard_fail in ("max_lead_flips", "book_drop_10s") or c_bid < 0.48:
                        _request_cancel(now_t, guard_fail)
                else:
                    if c_bid < 0.48:
                        _request_cancel(now_t, "lead_lost")
            continue

        order_size = min(params.clip_shares, remaining_cap)
        if params.taker_entry:
            if pending_taker is None and dom is None:
                pending_taker = _PendingTaker(
                    side=cand_side,
                    shares=order_size,
                    max_px=min(0.99, c_ask + params.taker_slip_cap),
                    intent="BUILD",
                    submit_t=now_t,
                    exec_t=now_t + submit_lat,
                )
            continue

        target_px = _post_only_bid_peg(c_bid, c_ask, params.bid_offset_ticks, params.tick_size)
        if target_px is None or target_px < 0.50 - 1e-9:
            continue

        # Zero add_higher invariant
        if dom is not None and target_px > dom_vwap + 1e-9:
            if active is not None and params.cancel_mode != "sticky":
                _request_cancel(now_t, "no_add_higher")
            continue

        _reconcile_maker(cand_side, target_px, order_size, "BUILD", now_t)

    # --- Settlement ---
    matched = min(up_sh, dn_sh)
    rem_up = up_sh - matched
    rem_dn = dn_sh - matched
    payout = matched + (rem_up if window.winner == "Up" else rem_dn)
    total_cost = up_cost + dn_cost
    net_pnl = payout - total_cost - total_fees
    traded = total_cost > 1e-9

    return WindowOutcome(
        window_id=window.window_id,
        traded=traded,
        winner=window.winner,
        up_shares=up_sh,
        dn_shares=dn_sh,
        merged_shares=matched,
        total_cost=total_cost,
        total_fees=total_fees,
        payout=payout,
        net_pnl=net_pnl,
        maker_fills=maker_fills,
        taker_fills=taker_fills,
        build_maker_fills=build_maker_fills,
        build_adverse_inflight=build_adverse_inflight,
        tp_locks=tp_locks,
        soft_sl_fills=soft_sl_fills,
        hard_sl_fills=hard_sl_fills,
        cancels=cancels,
        po_rejects=po_rejects,
        taker_rejects=taker_rejects,
    )


def evaluate_dataset(
    windows: list[MarketWindow],
    params: ZeroBinanceParams,
    submit_lat: float = 0.0,
    cancel_lat: float = 0.0,
    fill_mode: FillMode = "strict",
) -> BacktestSummary:
    """Run causal replay over a sequence of windows and compute summary metrics."""
    outcomes = [
        simulate_window(
            w, params, submit_lat=submit_lat, cancel_lat=cancel_lat, fill_mode=fill_mode
        )
        for w in windows
    ]
    traded_out = [o for o in outcomes if o.traded]
    n_win = len(outcomes)
    n_trd = len(traded_out)
    wins = sum(1 for o in traded_out if o.net_pnl > 1e-9)
    losses = sum(1 for o in traded_out if o.net_pnl < -1e-9)
    total_cost = sum(o.total_cost for o in traded_out)
    total_fees = sum(o.total_fees for o in traded_out)
    total_pnl = sum(o.net_pnl for o in traded_out)
    total_shares = sum(o.up_shares + o.dn_shares for o in traded_out)

    eq = 0.0
    peak = 0.0
    max_dd = 0.0
    for o in traded_out:
        eq += o.net_pnl
        if eq > peak:
            peak = eq
        dd = peak - eq
        if dd > max_dd:
            max_dd = dd

    if n_trd >= 2:
        pnls = [o.net_pnl for o in traded_out]
        sd = statistics.stdev(pnls)
        sharpe = (statistics.mean(pnls) / sd) * math.sqrt(n_trd) if sd > 1e-9 else 0.0
    else:
        sharpe = 0.0

    mk = sum(o.maker_fills for o in outcomes)
    tk = sum(o.taker_fills for o in outcomes)
    b_mk = sum(o.build_maker_fills for o in outcomes)
    b_adv = sum(o.build_adverse_inflight for o in outcomes)

    ds_name = windows[0].dataset if windows else "empty"
    h_min = windows[0].horizon_min if windows else 0

    return BacktestSummary(
        dataset=ds_name,
        horizon_min=h_min,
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
        pnl_per_traded=(total_pnl / n_trd) if n_trd else 0.0,
        edge_cents_per_sh=(total_pnl / total_shares * 100.0) if total_shares > 1e-9 else 0.0,
        max_dd=max_dd,
        sharpe=sharpe,
        maker_pct=(mk / (mk + tk) * 100.0) if (mk + tk) else 0.0,
        adverse_inflight_pct=(b_adv / b_mk * 100.0) if b_mk else 0.0,
        build_maker_fills=b_mk,
        build_adverse_inflight=b_adv,
        tp_locks=sum(o.tp_locks for o in outcomes),
        soft_sl_fills=sum(o.soft_sl_fills for o in outcomes),
        hard_sl_fills=sum(o.hard_sl_fills for o in outcomes),
        cancels_per_win=(sum(o.cancels for o in outcomes) / n_win) if n_win else 0.0,
        po_rejects_per_win=(sum(o.po_rejects for o in outcomes) / n_win) if n_win else 0.0,
        taker_rejects=sum(o.taker_rejects for o in outcomes),
    )


def build_presets(horizon_min: int) -> dict[str, ZeroBinanceParams]:
    """Final audited Zero-Binance strategy profiles for BTC 5m and BTC 15m."""
    if horizon_min == 5:
        base5 = ZeroBinanceParams(
            entry_start_sec=45.0,
            entry_cutoff_sec=60.0,
            entry_min_price=0.70,
            entry_max_price=0.92,
            bid_offset_ticks=0,
            lazy_requote_ticks=4,
            min_order_rest_sec=8.0,
            max_spread=0.04,
            min_lead_hold_sec=10.0,
            max_lead_flips=1,
            tp_max_opp_price=0.02,
            tp_min_tau_sec=30.0,
            soft_sl_loss=0.0,
            hard_sl_loss=0.0,
            cancel_mode="sticky",
        )
        return {
            "5m_A_hyper_cancel_sl": replace(
                base5,
                entry_start_sec=10.0,
                entry_min_price=0.53,
                entry_max_price=0.85,
                lazy_requote_ticks=1,
                min_order_rest_sec=0.0,
                min_lead_hold_sec=0.0,
                max_lead_flips=-1,
                tp_max_opp_price=0.06,
                soft_sl_loss=0.30,
                hard_sl_loss=0.38,
                cancel_mode="hyper",
            ),
            "5m_B_sticky_70_92_hold": base5,
            "5m_C_sticky_70_92_2sl": replace(base5, soft_sl_loss=0.28, hard_sl_loss=0.36),
            "5m_D_canary_85_96_2sl": replace(
                base5,
                entry_start_sec=30.0,
                entry_min_price=0.85,
                entry_max_price=0.96,
                soft_sl_loss=0.28,
                hard_sl_loss=0.36,
            ),
            "5m_E_taker_control_70_92": replace(base5, taker_entry=True),
        }

    # BTC 15m audited profiles
    champ_15m = ZeroBinanceParams(
        entry_start_sec=360.0,
        entry_cutoff_sec=120.0,
        entry_min_price=0.70,
        entry_max_price=0.92,
        bid_offset_ticks=0,
        lazy_requote_ticks=4,
        min_order_rest_sec=10.0,
        max_spread=0.04,
        min_lead_hold_sec=15.0,
        max_lead_flips=-1,
        tp_max_opp_price=0.04,
        tp_min_tau_sec=90.0,
        soft_sl_loss=0.28,
        hard_sl_loss=0.36,
        cancel_mode="sticky",
    )
    return {
        "15m_A_hyper_cancel_sl": replace(
            champ_15m,
            entry_start_sec=30.0,
            entry_min_price=0.53,
            entry_max_price=0.85,
            lazy_requote_ticks=1,
            min_order_rest_sec=0.0,
            min_lead_hold_sec=0.0,
            tp_max_opp_price=0.06,
            soft_sl_loss=0.30,
            hard_sl_loss=0.38,
            cancel_mode="hyper",
        ),
        "15m_B_pure_maker_tp4_nosl": replace(champ_15m, soft_sl_loss=0.0, hard_sl_loss=0.0),
        "15m_C_champion_3clause_2sl": champ_15m,
        "15m_D_early_300s_flp2_tp2": replace(
            champ_15m,
            entry_start_sec=300.0,
            max_lead_flips=2,
            tp_max_opp_price=0.02,
            soft_sl_loss=0.0,
            hard_sl_loss=0.0,
        ),
        "15m_E_shade1_3clause_2sl": replace(champ_15m, bid_offset_ticks=1),
        "15m_F_taker_control": replace(
            champ_15m,
            soft_sl_loss=0.0,
            hard_sl_loss=0.0,
            taker_entry=True,
        ),
    }


def _fmt_summary(name: str, s: BacktestSummary) -> str:
    return (
        f"{name:28s} | L=({s.submit_lat:.0f},{s.cancel_lat:.0f})s [{s.fill_mode:9s}] | "
        f"{s.n_traded:3d}/{s.n_windows:3d} WR={s.wr_pct:5.1f}% | "
        f"PnL=${s.total_pnl:+7.2f} ROI={s.roi_pct:+6.2f}% "
        f"Edge={s.edge_cents_per_sh:+5.2f}c | DD=${s.max_dd:5.2f} Sh={s.sharpe:+5.2f} | "
        f"Mk={s.maker_pct:5.1f}% Adv={s.adverse_inflight_pct:4.1f}% "
        f"Cxl={s.cancels_per_win:4.1f} PO={s.po_rejects_per_win:4.2f} "
        f"TP={s.tp_locks:2d} SL={s.soft_sl_fills}/{s.hard_sl_fills}"
    )


def _run_horizon(
    horizon_min: int,
    fill_modes: tuple[FillMode, ...],
    all_rows: list[dict[str, object]],
) -> None:
    nov_wins = load_nov_windows(horizon_min)
    dec_wins = load_dec7_windows(horizon_min)
    presets = build_presets(horizon_min)

    for ds_label, wins in (
        (f"Nov29-30 BTC {horizon_min}m", nov_wins),
        (f"Dec7 BTC {horizon_min}m", dec_wins),
    ):
        print(f"\n==================== {ds_label} (n={len(wins)}) ====================")
        for fm in fill_modes:
            for pname, p in presets.items():
                lats = LATENCY_SWEEP if fm == "strict" else ((0.0, 0.0), (2.0, 3.0), (5.0, 5.0))
                for sub_l, cxl_l in lats:
                    s = evaluate_dataset(wins, p, submit_lat=sub_l, cancel_lat=cxl_l, fill_mode=fm)
                    print(_fmt_summary(pname, s))
                    all_rows.append({"preset": pname, **asdict(s)})


def main() -> None:
    parser = argparse.ArgumentParser(
        description="100% Zero-Binance Polymarket-Orderbook-Only Causal Backtest"
    )
    parser.add_argument("--horizon", type=int, choices=[5, 15], default=15)
    parser.add_argument("--fill-mode", choices=["strict", "bid_clear", "both"], default="strict")
    parser.add_argument("--audit-all", action="store_true", help="Run full 5m + 15m OOS audit")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    fill_modes: tuple[FillMode, ...] = (
        ("strict", "bid_clear") if args.fill_mode == "both" else (args.fill_mode,)
    )
    all_rows: list[dict[str, object]] = []

    if args.audit_all:
        _run_horizon(5, ("strict", "bid_clear"), all_rows)
        _run_horizon(15, ("strict", "bid_clear"), all_rows)
    else:
        _run_horizon(args.horizon, fill_modes, all_rows)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
