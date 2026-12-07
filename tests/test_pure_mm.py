"""Comprehensive unit tests for the zero-Binance PurePolyStateMachine."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from pydantic import ValidationError

from poly_mm.pure_mm import PurePolyParams, PurePolyStateMachine
from poly_mm.state_machine import (
    BookTop,
    CancelOrder,
    OrderIntent,
    PlaceMakerBid,
    PlaceTakerBuy,
    RequestMerge,
    WindowPhase,
)

SEC = 1_000_000_000
START_NS = 1_700_000_000 * SEC
END_5M_NS = START_NS + 300 * SEC


def _mk_sm(
    params: PurePolyParams | None = None,
    duration_sec: int = 300,
) -> PurePolyStateMachine:
    p = params or PurePolyParams()
    return PurePolyStateMachine(
        condition_id="0xpure_cond",
        window_start_ns=START_NS,
        window_end_ns=START_NS + duration_sec * SEC,
        params=p,
    )


def _book_pair(up_bid: float, spread: float = 0.01) -> tuple[BookTop, BookTop]:
    up_ask = round(min(0.99, up_bid + spread), 4)
    dn_ask = round(max(0.01, 1.0 - up_bid), 4)
    dn_bid = round(max(0.01, dn_ask - spread), 4)
    return BookTop(up_bid, up_ask, 100.0, 100.0), BookTop(dn_bid, dn_ask, 100.0, 100.0)


# ---------------------------------------------------------------------------
# 1. Zero-Binance purity, Buy-Only invariant, and pure L1 lifecycle
# ---------------------------------------------------------------------------


def test_zero_binance_and_forbidden_imports() -> None:
    """pure_mm.py must have zero Binance or legacy indicator module imports."""
    src_path = Path(__file__).resolve().parents[1] / "src" / "poly_mm" / "pure_mm.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    forbidden = {
        "binance",
        "pricing",
        "ma_regime",
        "chop_regime",
        "cross_asset",
        "mtf_trend",
        "session_regime",
    }
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    for mod in imported:
        for bad in forbidden:
            assert bad not in mod, f"Forbidden import detected in pure_mm.py: {mod}"


def test_pure_book_lifecycle_and_buy_only_invariant() -> None:
    """Full lifecycle runs purely on L1 book updates with spot_open=None and 0 SELL."""
    sm = _mk_sm()
    assert sm.spot_open is None
    assert sm.condition_id == "0xpure_cond"
    assert sm.window_start_ns == START_NS
    assert sm.window_end_ns == END_5M_NS

    all_actions: list[object] = []

    # Pre-open (< entry_start_sec=15s): blocked
    up, dn = _book_pair(0.62)
    acts = sm.on_book_update(START_NS + 5 * SEC, up, dn)
    assert acts == []
    assert sm.blocked_by_reason["pre_open"] == 1

    # Past entry_start_sec -> emits PlaceMakerBid on favorite side ("Up")
    t1 = START_NS + 20 * SEC
    acts = sm.on_book_update(t1, up, dn)
    all_actions.extend(acts)
    assert len(acts) == 1
    assert isinstance(acts[0], PlaceMakerBid)
    assert acts[0].outcome == "Up"
    assert acts[0].price == pytest.approx(0.62)
    assert acts[0].size == pytest.approx(25.0)
    assert acts[0].intent == OrderIntent.BUILD
    assert sm.phase == WindowPhase.BUILDING

    # Ack + venue accept + fill
    sm.on_order_acked("O-1", "Up", 0.62, 25.0, OrderIntent.BUILD, t1)
    sm.on_order_venue_accepted("O-1", t1 + 100_000_000)
    sm.on_fill("Up", 25.0, 0.62, is_taker=False, ts_ns=t1 + 2 * SEC, client_order_id="O-1")
    assert sm.up_shares == pytest.approx(25.0)
    assert sm.up_cost == pytest.approx(25.0 * 0.62)
    assert sm.maker_fills == 1
    assert sm.active_order is None

    # Tail TP_LOCK -> fill -> automatic RequestMerge -> merge complete
    t2 = START_NS + 100 * SEC
    up_win, dn_tail = BookTop(0.95, 0.96), BookTop(0.04, 0.05)
    acts = sm.on_book_update(t2, up_win, dn_tail)
    all_actions.extend(acts)
    assert len(acts) == 1 and isinstance(acts[0], PlaceMakerBid)
    assert acts[0].outcome == "Down" and acts[0].intent == OrderIntent.TP_LOCK
    sm.on_order_acked("O-2", "Down", 0.04, 25.0, OrderIntent.TP_LOCK, t2)
    sm.on_fill("Down", 25.0, 0.04, is_taker=False, ts_ns=t2 + SEC, client_order_id="O-2")
    assert sm.tp_cycles == 1

    acts = sm.on_book_update(t2 + 2 * SEC, up_win, dn_tail)
    all_actions.extend(acts)
    assert any(isinstance(a, RequestMerge) and a.matched_shares == 25.0 for a in acts)
    sm.on_merge_complete(25.0)
    assert sm.merged_shares == pytest.approx(25.0)
    assert sm.up_shares == 0.0 and sm.dn_shares == 0.0

    # Window expiry via on_timer
    acts = sm.on_timer(END_5M_NS)
    all_actions.extend(acts)
    assert sm.phase == WindowPhase.EXPIRED

    # Strict 0 SELL invariant across every action ever emitted
    allowed = (PlaceMakerBid, PlaceTakerBuy, CancelOrder, RequestMerge)
    for act in all_actions:
        assert isinstance(act, allowed)
        assert not hasattr(act, "side") or getattr(act, "side", "BUY") == "BUY"


def test_down_favorite_selection_from_book_only() -> None:
    """When Down is the CLOB favorite, state machine bids on Down."""
    sm = _mk_sm()
    up, dn = _book_pair(0.35)  # Down bid ~0.64, ask 0.65
    acts = sm.on_book_update(START_NS + 20 * SEC, up, dn)
    assert len(acts) == 1 and isinstance(acts[0], PlaceMakerBid)
    assert acts[0].outcome == "Down"
    assert acts[0].price == pytest.approx(0.64)


# ---------------------------------------------------------------------------
# 2. FIFO Lazy Requote, Post-Accept min_order_rest_sec & keep_cheap_resting_bid
# ---------------------------------------------------------------------------


def test_lazy_requote_and_min_order_rest_post_accept_guard() -> None:
    """Orders are never churned mid-flight pre-accept, inside lazy drift, or before rest_sec."""
    params = PurePolyParams(
        lazy_requote_max_ticks=2,
        min_order_rest_sec=3.0,
        book_shock_cents=0.20,
    )
    sm = _mk_sm(params)
    t0 = START_NS + 70 * SEC
    up, dn = _book_pair(0.60)
    acts = sm.on_book_update(t0, up, dn)
    assert isinstance(acts[0], PlaceMakerBid) and acts[0].price == pytest.approx(0.60)
    sm.on_order_acked("O-1", "Up", 0.60, 25.0, OrderIntent.BUILD, t0)

    # 1. Drift of +2 ticks (0.62) within lazy_requote_max_ticks=2 -> NO cancel
    assert sm.on_book_update(t0 + SEC, *_book_pair(0.62)) == []

    # 2. Upward drift of +4 ticks (0.64) while STILL pre-accept (accepted_ns is None) -> NO churn!
    assert sm.on_book_update(t0 + 2 * SEC, *_book_pair(0.64)) == []
    assert sm.active_order is not None and sm.active_order.accepted_ns is None

    # 3. Venue accepts at t0 + 2.5s; at t0 + 4.5s (only 2.0s post-accept < 3.0s) -> STILL NO churn!
    t_acc = t0 + int(2.5 * SEC)
    sm.on_order_venue_accepted("O-1", t_acc)
    assert sm.active_order.accepted_ns == t_acc
    assert sm.on_book_update(t_acc + 2 * SEC, *_book_pair(0.64)) == []

    # 4. At t_acc + 3.1s (>= min_order_rest_sec) -> now cancels with "requote"
    acts = sm.on_book_update(t_acc + int(3.1 * SEC), *_book_pair(0.64))
    assert len(acts) == 1 and isinstance(acts[0], CancelOrder)
    assert acts[0].reason == "requote"


def test_defensive_downward_requote_not_delayed_by_min_rest() -> None:
    """When book drops > lazy_requote_max_ticks below resting bid, cancel immediately."""
    params = PurePolyParams(
        lazy_requote_max_ticks=2,
        min_order_rest_sec=5.0,
        book_shock_cents=0.20,
    )
    sm = _mk_sm(params)
    t0 = START_NS + 70 * SEC
    sm.on_book_update(t0, *_book_pair(0.64))
    sm.on_order_acked("O-1", "Up", 0.64, 25.0, OrderIntent.BUILD, t0)
    sm.on_order_venue_accepted("O-1", t0 + 200_000_000)

    # Book drops 4 ticks to 0.60 only 0.5s after accept -> defensive "requote_down" immediately
    acts = sm.on_book_update(t0 + 700_000_000, *_book_pair(0.60))
    assert len(acts) == 1 and isinstance(acts[0], CancelOrder)
    assert acts[0].reason == "requote_down"


def test_keep_cheap_resting_bid_above_band_and_vwap() -> None:
    """keep_cheap_resting_bid preserves valid cheap bids when book moves above band or VWAP."""
    # Case A: book moves above entry_max_price
    sm_keep = _mk_sm(PurePolyParams(entry_max_price=0.88, keep_cheap_resting_bid=True))
    t0 = START_NS + 70 * SEC
    sm_keep.on_book_update(t0, *_book_pair(0.85))
    sm_keep.on_order_acked("O-1", "Up", 0.85, 25.0, OrderIntent.BUILD, t0)
    sm_keep.on_order_venue_accepted("O-1", t0 + 100_000_000)
    assert sm_keep.on_book_update(t0 + 5 * SEC, *_book_pair(0.91)) == []
    assert sm_keep.phase == WindowPhase.BUILDING

    # Case B: keep_cheap_resting_bid=False cancels it
    sm_drop = _mk_sm(PurePolyParams(entry_max_price=0.88, keep_cheap_resting_bid=False))
    sm_drop.on_book_update(t0, *_book_pair(0.85))
    sm_drop.on_order_acked("O-1", "Up", 0.85, 25.0, OrderIntent.BUILD, t0)
    acts = sm_drop.on_book_update(t0 + 5 * SEC, *_book_pair(0.91))
    assert len(acts) == 1 and isinstance(acts[0], CancelOrder)
    assert acts[0].reason == "price_out_of_band"


# ---------------------------------------------------------------------------
# 3. no_add_higher, early_ramp, max_flips=0, max_book_spread, entry_cutoff
# ---------------------------------------------------------------------------


def test_no_add_higher_and_add_cooldown() -> None:
    """no_add_higher blocks chasing above dominant VWAP while permitting same/lower adds."""
    params = PurePolyParams(
        early_ramp_sec=0.0,
        add_cooldown_sec=8.0,
        no_add_higher=True,
        order_size=25.0,
        max_net_shares=100.0,
    )
    sm = _mk_sm(params)
    t0 = START_NS + 20 * SEC
    sm.on_fill("Up", 25.0, 0.60, is_taker=False, ts_ns=t0)

    # Inside add_cooldown (t0 + 3s) -> blocked
    assert sm.on_book_update(t0 + 3 * SEC, *_book_pair(0.58)) == []
    assert sm.blocked_by_reason["add_cooldown"] == 1

    # After cooldown, higher price 0.63 > VWAP 0.60 -> blocked by no_add_higher
    assert sm.on_book_update(t0 + 10 * SEC, *_book_pair(0.63)) == []
    assert sm.blocked_by_reason["no_add_higher"] == 1

    # Same/lower price 0.59 <= VWAP 0.60 -> allowed
    acts = sm.on_book_update(t0 + 12 * SEC, *_book_pair(0.59))
    assert len(acts) == 1 and isinstance(acts[0], PlaceMakerBid)
    assert acts[0].outcome == "Up" and acts[0].price == pytest.approx(0.59)

    # With no_add_higher=False, higher price 0.63 IS allowed
    sm_allow = _mk_sm(PurePolyParams(early_ramp_sec=0.0, add_cooldown_sec=0.0, no_add_higher=False))
    sm_allow.on_fill("Up", 25.0, 0.60, is_taker=False, ts_ns=t0)
    acts = sm_allow.on_book_update(t0 + 2 * SEC, *_book_pair(0.63))
    assert len(acts) == 1 and isinstance(acts[0], PlaceMakerBid)


def test_early_ramp_cap_and_cutoff() -> None:
    """Early window caps inventory to early_cap_frac; final cutoff blocks and cancels BUILD."""
    params = PurePolyParams(
        early_ramp_sec=60.0,
        early_cap_frac=0.25,
        order_size=25.0,
        max_net_shares=100.0,
        add_cooldown_sec=0.0,
        entry_cutoff_sec=60.0,
    )
    sm = _mk_sm(params)
    sm.on_fill("Up", 25.0, 0.60, is_taker=False, ts_ns=START_NS + 20 * SEC)

    # At t+30s (< 60s), cap = 25 shares -> blocked by early_ramp_cap
    assert sm.on_book_update(START_NS + 30 * SEC, *_book_pair(0.59)) == []
    assert sm.blocked_by_reason["early_ramp_cap"] == 1

    # At t+65s (>= 60s), full 100-share cap unlocked -> emits add bid
    acts = sm.on_book_update(START_NS + 65 * SEC, *_book_pair(0.59))
    assert len(acts) == 1 and isinstance(acts[0], PlaceMakerBid)
    sm.on_order_acked("O-add", "Up", 0.59, 25.0, OrderIntent.BUILD, START_NS + 65 * SEC)

    # At tau=55s (<= entry_cutoff_sec=60s), on_timer cancels resting BUILD
    acts = sm.on_timer(END_5M_NS - 55 * SEC)
    assert len(acts) == 1 and isinstance(acts[0], CancelOrder)
    assert acts[0].reason == "entry_cutoff"


def test_max_flips_zero_blocks_reentry_after_sl() -> None:
    """max_flips=0 stops building after first stop-loss exit; max_flips=1 allows one reversal."""
    sm = _mk_sm(PurePolyParams(max_flips=0))
    t0 = START_NS + 30 * SEC
    sm.on_fill("Up", 25.0, 0.65, is_taker=False, ts_ns=t0)
    # Trigger HARD_SL and flatten
    acts = sm.on_book_update(t0 + 5 * SEC, BookTop(0.24, 0.25), BookTop(0.74, 0.75))
    assert any(isinstance(a, PlaceTakerBuy) and a.intent == OrderIntent.HARD_SL for a in acts)
    sm.on_fill("Down", 25.0, 0.75, is_taker=True, ts_ns=t0 + 6 * SEC, intent=OrderIntent.HARD_SL)
    assert sm.flips == 1 and sm.sl_exits == 1

    # Now flat, book favors Down at 0.75 -> blocked by max_flips!
    acts = sm.on_book_update(t0 + 10 * SEC, BookTop(0.24, 0.25), BookTop(0.74, 0.75))
    assert not any(isinstance(a, PlaceMakerBid) for a in acts)
    assert sm.blocked_by_reason["max_flips"] == 1

    # With max_flips=1, one reversal entry IS permitted
    sm1 = _mk_sm(PurePolyParams(max_flips=1))
    sm1.on_fill("Up", 25.0, 0.65, is_taker=False, ts_ns=t0)
    sm1.on_fill("Down", 25.0, 0.75, is_taker=True, ts_ns=t0 + 2 * SEC, intent=OrderIntent.HARD_SL)
    acts1 = sm1.on_book_update(t0 + 10 * SEC, BookTop(0.24, 0.25), BookTop(0.74, 0.75))
    assert any(isinstance(a, PlaceMakerBid) and a.outcome == "Down" for a in acts1)


def test_max_book_spread_guard() -> None:
    """Wide spread (MMs pull liquidity) blocks new builds and cancels resting BUILD."""
    sm = _mk_sm(PurePolyParams(max_book_spread=0.04))
    t0 = START_NS + 30 * SEC
    # Normal spread 0.01 -> enters
    acts = sm.on_book_update(t0, BookTop(0.62, 0.63), BookTop(0.37, 0.38))
    assert len(acts) == 1 and isinstance(acts[0], PlaceMakerBid)
    sm.on_order_acked("O-1", "Up", 0.62, 25.0, OrderIntent.BUILD, t0)

    # Spread blows out to 0.06 > 0.04 -> cancels resting BUILD with "wide_spread"
    acts = sm.on_book_update(t0 + 2 * SEC, BookTop(0.60, 0.66), BookTop(0.34, 0.40))
    assert len(acts) == 1 and isinstance(acts[0], CancelOrder)
    assert acts[0].reason == "wide_spread"
    assert sm.blocked_by_reason["wide_spread"] == 1


# ---------------------------------------------------------------------------
# 4. Orderbook-native microstructure guards: book_whipsaw & book_shock
# ---------------------------------------------------------------------------


def test_book_whipsaw_050_cross_guard_and_recovery() -> None:
    """Repeated 0.50 midpoint crosses pause BUILD until crosses age out of window."""
    params = PurePolyParams(
        book_whipsaw_max_crosses=3,
        book_whipsaw_window_sec=30.0,
        book_shock_cents=0.30,  # isolate whipsaw from shock
    )
    sm = _mk_sm(params)
    t = START_NS + 20 * SEC
    # 3 crosses across 0.50: Up(0.55) -> Dn(0.45) [#1] -> Up(0.55) [#2] -> Dn(0.45) [#3]
    sm.on_book_update(t, *_book_pair(0.55))
    sm.on_book_update(t + 2 * SEC, *_book_pair(0.45))
    sm.on_book_update(t + 4 * SEC, *_book_pair(0.55))
    acts = sm.on_book_update(t + 6 * SEC, *_book_pair(0.45))
    assert acts == []
    assert sm.blocked_by_reason["book_whipsaw"] == 1
    assert sm.get_metrics()["whipsaw_crosses"] == 3

    # Still blocked at t + 20s (all 3 crosses inside 30s window)
    assert sm.on_book_update(t + 20 * SEC, *_book_pair(0.40)) == []
    assert sm.blocked_by_reason["book_whipsaw"] == 2

    # At t + 33s, oldest cross (t+2s) has aged out -> only 2 crosses remain -> BUILD resumes!
    acts = sm.on_book_update(t + 33 * SEC, *_book_pair(0.40))
    assert len(acts) == 1 and isinstance(acts[0], PlaceMakerBid)
    assert acts[0].outcome == "Down"


def test_book_shock_adverse_only_ignores_noise_and_favorable() -> None:
    """book_shock cancels only on large adverse CLOB repricing, NOT 1-tick noise or favorable."""
    params = PurePolyParams(
        book_shock_cents=0.06,
        book_shock_window_sec=3.0,
        book_shock_cooldown_sec=4.0,
        lazy_requote_max_ticks=2,
    )
    sm = _mk_sm(params)
    t0 = START_NS + 30 * SEC
    acts = sm.on_book_update(t0, *_book_pair(0.66))
    assert isinstance(acts[0], PlaceMakerBid)
    sm.on_order_acked("O-1", "Up", 0.66, 25.0, OrderIntent.BUILD, t0)
    sm.on_order_venue_accepted("O-1", t0 + 100_000_000)

    # 1. Tiny 1-tick noise (0.66 -> 0.65) -> NO shock, NO cancel!
    assert sm.on_book_update(t0 + SEC, *_book_pair(0.65)) == []
    assert sm.phase == WindowPhase.BUILDING

    # 2. Large favorable jump (0.65 -> 0.74) -> NOT adverse, NO shock!
    assert sm.on_book_update(t0 + 2 * SEC, *_book_pair(0.74)) == []
    assert sm.phase == WindowPhase.BUILDING

    # 3. Large adverse crash (0.74 -> 0.66 = 8c >= 6c in 3s) -> immediate shock cancel + cooldown
    t_shock = t0 + 3 * SEC
    acts = sm.on_book_update(t_shock, *_book_pair(0.66))
    assert len(acts) == 1 and isinstance(acts[0], CancelOrder)
    assert acts[0].reason == "book_shock"
    assert sm.phase == WindowPhase.COOLDOWN
    sm.on_order_canceled("O-1")

    # 4. Inside 4s cooldown -> blocked
    assert sm.on_book_update(t_shock + 2 * SEC, *_book_pair(0.66)) == []
    assert sm.blocked_by_reason["book_shock_cooldown"] == 1

    # 5. After cooldown expires -> on_timer transitions to IDLE and next book resumes BUILD
    sm.on_timer(t_shock + 5 * SEC)
    assert sm.phase == WindowPhase.IDLE
    acts = sm.on_book_update(t_shock + 5 * SEC + 100_000_000, *_book_pair(0.66))
    assert len(acts) == 1 and isinstance(acts[0], PlaceMakerBid)


# ---------------------------------------------------------------------------
# 5. Clause 1: Tail TP_LOCK & Automatic RequestMerge
# ---------------------------------------------------------------------------


def test_tp_lock_tau_gate_profit_gate_and_merge() -> None:
    """TP_LOCK respects tp_min_tau_sec, tp_max_opp_price, tp_min_lock_profit, and auto-merges."""
    params = PurePolyParams(
        tp_lock_enabled=True,
        tp_max_opp_price=0.06,
        tp_min_lock_profit=0.02,
        tp_min_tau_sec=90.0,
    )
    sm = _mk_sm(params)
    sm.on_fill("Up", 40.0, 0.80, is_taker=False, ts_ns=START_NS + 40 * SEC)

    # Opp bid 0.08 > tp_max_opp_price (0.06) -> no TP_LOCK
    acts = sm.on_book_update(START_NS + 100 * SEC, BookTop(0.91, 0.92), BookTop(0.08, 0.09))
    assert not any(isinstance(a, PlaceMakerBid) and a.intent == OrderIntent.TP_LOCK for a in acts)

    # tau = 60s < tp_min_tau_sec (90s) even with opp=0.04 -> hold to settlement, no TP_LOCK
    acts = sm.on_book_update(END_5M_NS - 60 * SEC, BookTop(0.95, 0.96), BookTop(0.04, 0.05))
    assert not any(isinstance(a, PlaceMakerBid) and a.intent == OrderIntent.TP_LOCK for a in acts)

    # Fresh SM with sufficient tau=150s and opp=0.05 -> triggers TP_LOCK
    sm2 = _mk_sm(params)
    sm2.on_fill("Up", 40.0, 0.80, is_taker=False, ts_ns=START_NS + 40 * SEC)
    acts = sm2.on_book_update(END_5M_NS - 150 * SEC, BookTop(0.94, 0.95), BookTop(0.05, 0.06))
    assert len(acts) == 1 and isinstance(acts[0], PlaceMakerBid)
    assert acts[0].outcome == "Down" and acts[0].price == pytest.approx(0.05)
    assert acts[0].size == pytest.approx(40.0) and acts[0].intent == OrderIntent.TP_LOCK

    # Fill TP_LOCK -> auto RequestMerge -> on_merge_confirmed alias works
    sm2.on_fill("Down", 40.0, 0.05, is_taker=False, ts_ns=END_5M_NS - 145 * SEC)
    merge_act = sm2.check_merge(END_5M_NS - 144 * SEC)
    assert isinstance(merge_act, RequestMerge) and merge_act.matched_shares == pytest.approx(40.0)
    sm2.on_merge_confirmed(40.0)
    assert sm2.merged_shares == pytest.approx(40.0)
    assert sm2.up_shares == 0.0 and sm2.dn_shares == 0.0


# ---------------------------------------------------------------------------
# 6. Clause 2: Two-Stage Synthetic SL (SOFT_SL -> HARD_SL) & FAK Backoff
# ---------------------------------------------------------------------------


def test_two_stage_sl_escalation_and_hard_sl_backoff_never_locks_soft_sl() -> None:
    """SOFT_SL Maker -> HARD_SL Taker FAK; FAK rejects back off HARD_SL without locking SOFT_SL."""
    params = PurePolyParams(
        order_size=25.0,
        max_net_shares=100.0,
        soft_sl_loss_cents=0.22,
        soft_sl_opp_price=0.65,
        hard_sl_loss_cents=0.34,
        hard_sl_opp_price=0.72,
        hard_sl_max_taker_price=0.96,
        taker_fee_theta=0.05,
    )
    sm = _mk_sm(params)
    t0 = START_NS + 40 * SEC
    sm.on_fill("Up", 50.0, 0.60, is_taker=False, ts_ns=t0)

    # Stage 1: Down bid=0.65, ask=0.66 -> soft_loss = 0.25 >= 0.22, ask < 0.72 -> SOFT_SL clip=25
    acts = sm.on_book_update(t0 + 5 * SEC, BookTop(0.34, 0.35), BookTop(0.65, 0.66))
    assert len(acts) == 1 and isinstance(acts[0], PlaceMakerBid)
    assert acts[0].outcome == "Down" and acts[0].intent == OrderIntent.SOFT_SL
    assert acts[0].size == pytest.approx(25.0)
    sm.on_order_acked("S-1", "Down", 0.65, 25.0, OrderIntent.SOFT_SL, t0 + 5 * SEC)

    # Stage 2: Down jumps to 0.74/0.75 -> HARD_SL cancels S-1 (reserving 25sh) + sends 25sh FAK
    t_h1 = t0 + 10 * SEC
    acts = sm.on_book_update(t_h1, BookTop(0.25, 0.26), BookTop(0.74, 0.75))
    assert any(isinstance(a, CancelOrder) and a.client_order_id == "S-1" for a in acts)
    takers = [a for a in acts if isinstance(a, PlaceTakerBuy)]
    assert len(takers) == 1 and takers[0].shares == pytest.approx(25.0)
    assert takers[0].intent == OrderIntent.HARD_SL
    sm.on_order_canceled("S-1")
    sm.on_taker_submitted("H-1", t_h1, shares=25.0, intent=OrderIntent.HARD_SL)

    # FAK no-match reject #1 -> 200ms backoff on HARD_SL, MUST NOT lock out SOFT_SL!
    sm.on_order_rejected("H-1", reason="FAK no orders found to match", ts_ns=t_h1 + 10_000_000)
    acts_during_backoff = sm.on_book_update(
        t_h1 + 100_000_000, BookTop(0.25, 0.26), BookTop(0.74, 0.75)
    )
    assert sm.blocked_by_reason["hard_sl_backoff"] == 1
    assert not any(isinstance(a, PlaceTakerBuy) for a in acts_during_backoff)
    # Falls through to SOFT_SL Maker Bid!
    assert len(acts_during_backoff) == 1 and isinstance(acts_during_backoff[0], PlaceMakerBid)
    assert acts_during_backoff[0].intent == OrderIntent.SOFT_SL

    # After 200ms backoff expires -> HARD_SL retries with exact 1.00x (50 sh, no SOFT_SL acked)
    t_h2 = t_h1 + 250_000_000
    acts_retry = sm.on_book_update(t_h2, BookTop(0.25, 0.26), BookTop(0.74, 0.75))
    assert len(acts_retry) == 1 and isinstance(acts_retry[0], PlaceTakerBuy)
    assert acts_retry[0].shares == pytest.approx(50.0)
    sm.on_taker_submitted("H-2", t_h2, shares=50.0, intent=OrderIntent.HARD_SL)

    # Reject #2 -> escalates backoff to 400ms (still blocked at +300ms, retries at +450ms)
    sm.on_order_rejected("H-2", reason="FAK no orders found to match", ts_ns=t_h2 + 10_000_000)
    acts_300 = sm.on_book_update(t_h2 + 300_000_000, BookTop(0.25, 0.26), BookTop(0.74, 0.75))
    assert not any(isinstance(a, PlaceTakerBuy) for a in acts_300)
    assert any(isinstance(a, PlaceMakerBid) and a.intent == OrderIntent.SOFT_SL for a in acts_300)

    acts_450 = sm.on_book_update(t_h2 + 450_000_000, BookTop(0.25, 0.26), BookTop(0.74, 0.75))
    assert any(isinstance(a, PlaceTakerBuy) and a.shares == pytest.approx(50.0) for a in acts_450)


def test_hard_sl_max_taker_price_cap_falls_back_to_soft_sl() -> None:
    """When opp ask exceeds hard_sl_max_taker_price, HARD_SL is skipped and SOFT_SL still quotes."""
    sm = _mk_sm(PurePolyParams(hard_sl_max_taker_price=0.95))
    sm.on_fill("Up", 25.0, 0.60, is_taker=False, ts_ns=START_NS + 30 * SEC)
    acts = sm.on_book_update(START_NS + 40 * SEC, BookTop(0.02, 0.03), BookTop(0.96, 0.97))
    assert sm.blocked_by_reason["hard_sl_max_price"] == 1
    assert not any(isinstance(a, PlaceTakerBuy) for a in acts)
    assert any(isinstance(a, PlaceMakerBid) and a.intent == OrderIntent.SOFT_SL for a in acts)


# ---------------------------------------------------------------------------
# 7. Dynamic Sizing, Metrics & 5m / 15m / 1h Presets
# ---------------------------------------------------------------------------


def test_dynamic_order_size_and_metrics() -> None:
    """set_dynamic_order_size works while flat and locks once active or filled."""
    sm = _mk_sm()
    assert sm.set_dynamic_order_size(40.0, 120.0) is True
    assert sm.effective_order_size == pytest.approx(40.0)
    assert sm.effective_max_net_shares == pytest.approx(120.0)

    sm.on_fill("Up", 40.0, 0.60, is_taker=False, ts_ns=START_NS + 30 * SEC, fee=0.05)
    assert sm.set_dynamic_order_size(10.0) is False
    assert sm.total_fees == pytest.approx(0.05)

    m = sm.get_metrics()
    assert m["up_shares"] == pytest.approx(40.0)
    assert m["maker_fills"] == 1
    assert m["dominant_side"] == "Up"
    assert m["dominant_vwap"] == pytest.approx(0.60)
    snap = sm.pricing_snapshot()
    assert snap["spot_twap_open"] is None
    assert snap["p_twap_bs_up"] is None


def test_interval_presets_and_validation() -> None:
    """5m / 15m / 1h presets scale window timing, TP tau, whipsaw, and taker fee theta."""
    p5 = PurePolyParams.for_interval(5)
    p15 = PurePolyParams.for_interval(15)
    p60 = PurePolyParams.for_interval(60)
    p30 = PurePolyParams.for_interval(30, order_size=10.0)

    assert p5.interval_mins == 5 and p5.taker_fee_theta == pytest.approx(0.05)
    assert p15.interval_mins == 15 and p15.taker_fee_theta == pytest.approx(0.05)
    assert p60.interval_mins == 60 and p60.taker_fee_theta == pytest.approx(0.01)
    assert p5.entry_start_sec < p15.entry_start_sec < p60.entry_start_sec
    assert p5.entry_cutoff_sec < p15.entry_cutoff_sec < p60.entry_cutoff_sec
    assert p5.tp_min_tau_sec < p15.tp_min_tau_sec < p60.tp_min_tau_sec
    assert p30.interval_mins == 30 and p30.order_size == pytest.approx(10.0)

    with pytest.raises(ValidationError):
        PurePolyParams(entry_min_price=0.90, entry_max_price=0.60)
    with pytest.raises(ValidationError):
        PurePolyParams(order_size=150.0, max_net_shares=100.0)
    with pytest.raises(ValidationError):
        PurePolyParams(soft_sl_loss_cents=0.40, hard_sl_loss_cents=0.20)


def test_keep_cheap_resting_bid_under_no_add_higher_and_flat_shock() -> None:
    """Resting add bid <= VWAP survives upward book move; flat falling knife triggers shock."""
    params = PurePolyParams(
        early_ramp_sec=0.0,
        add_cooldown_sec=0.0,
        no_add_higher=True,
        keep_cheap_resting_bid=True,
        book_shock_cents=0.06,
        book_shock_window_sec=3.0,
        book_shock_cooldown_sec=4.0,
    )
    sm = _mk_sm(params)
    t0 = START_NS + 30 * SEC
    sm.on_fill("Up", 25.0, 0.62, is_taker=False, ts_ns=t0)

    # Place add bid at 0.59 <= VWAP 0.62
    acts = sm.on_book_update(t0 + SEC, *_book_pair(0.59))
    assert len(acts) == 1 and isinstance(acts[0], PlaceMakerBid)
    sm.on_order_acked("A-1", "Up", 0.59, 25.0, OrderIntent.BUILD, t0 + SEC)
    sm.on_order_venue_accepted("A-1", t0 + SEC + 100_000_000)

    # Book rises to 0.65 > VWAP 0.62 -> keep_cheap_resting_bid preserves resting 0.59 bid
    assert sm.on_book_update(t0 + 5 * SEC, *_book_pair(0.65)) == []
    assert sm.phase == WindowPhase.BUILDING

    # Flat falling-knife check: sharp 8c drop while flat blocks entry with book_shock cooldown
    sm_flat = _mk_sm(PurePolyParams(book_shock_cents=0.06, book_shock_window_sec=3.0))
    sm_flat.on_book_update(START_NS + 5 * SEC, *_book_pair(0.72))  # pre-open records 0.72
    acts_knife = sm_flat.on_book_update(START_NS + 20 * SEC, *_book_pair(0.72))
    assert len(acts_knife) == 1 and isinstance(acts_knife[0], PlaceMakerBid)
    # Do not ack -> simulate flat state when book drops 0.72 -> 0.64 inside 2s
    acts_drop = sm_flat.on_book_update(START_NS + 22 * SEC, *_book_pair(0.64))
    assert acts_drop == []
    assert sm_flat.phase == WindowPhase.COOLDOWN
    assert sm_flat.blocked_by_reason["book_shock"] == 1


def test_hard_sl_backoff_resets_on_fill_and_compat_helpers() -> None:
    """HARD_SL backoff resets after fill; Strategy compat helpers behave deterministically."""
    sm = _mk_sm()
    t0 = START_NS + 30 * SEC
    sm.on_fill("Up", 25.0, 0.65, is_taker=False, ts_ns=t0)
    assert sm.open_inventory_value_usdc() == pytest.approx(25.0 * 0.65)
    sm.on_taker_submitted("H-1", t0 + SEC, shares=25.0, intent=OrderIntent.HARD_SL)
    sm.on_order_rejected("H-1", reason="FAK no orders found to match", ts_ns=t0 + SEC + 10_000_000)
    assert sm.get_metrics()["hard_sl_rejects"] == 1

    sm.on_fill(
        "Down", 25.0, 0.75, is_taker=True, ts_ns=t0 + 2 * SEC,
        client_order_id="H-1", intent=OrderIntent.HARD_SL,
    )
    assert sm.get_metrics()["hard_sl_rejects"] == 0
    assert sm.open_inventory_value_usdc() == pytest.approx(25.0)
    # Merge poll re-emits after 15s if not yet confirmed
    m1 = sm.check_merge(t0 + 3 * SEC)
    assert isinstance(m1, RequestMerge) and m1.matched_shares == pytest.approx(25.0)
    assert sm.check_merge(t0 + 5 * SEC) is None
    m2 = sm.check_merge(t0 + 19 * SEC)
    assert isinstance(m2, RequestMerge) and m2.matched_shares == pytest.approx(25.0)


def test_champion_sticky_lead_hold_offset_and_post_tp_lockout() -> None:
    """Champion 15m: bid_offset_ticks, min_lead_hold_sec, sticky resting, post_tp_lockout."""
    p = PurePolyParams.for_interval(
        15,
        order_size=10.0,
        max_net_shares=10.0,
        entry_min_price=0.70,
        entry_max_price=0.92,
        bid_offset_ticks=1,
        lazy_requote_max_ticks=4,
        min_order_rest_sec=10.0,
        sticky_resting_bid=True,
        min_lead_hold_sec=15.0,
        book_shock_cents=0.0,
        tp_max_opp_price=0.04,
        tp_min_lock_profit=0.05,
        tp_min_tau_sec=90.0,
        post_tp_lockout=True,
    )
    sm = PurePolyStateMachine("cid-champ", START_NS, START_NS + 900 * SEC, p)
    up_ok, dn_ok = BookTop(0.75, 0.77), BookTop(0.23, 0.25)

    # Hold timer starts at 350s; at 360s only held 10s (<15s) -> blocked
    sm.on_book_update(START_NS + 350 * SEC, up_ok, dn_ok)
    assert sm.on_book_update(START_NS + 360 * SEC, up_ok, dn_ok) == []
    assert sm.blocked_by_reason["lead_hold_short"] == 1

    # At 366s held 16s >= 15s -> posts shaded bid (0.75 - 0.01 = 0.74)
    acts = sm.on_book_update(START_NS + 366 * SEC, up_ok, dn_ok)
    assert len(acts) == 1 and isinstance(acts[0], PlaceMakerBid)
    assert acts[0].price == pytest.approx(0.74)
    sm.on_order_acked("B-1", "Up", 0.74, 10.0, OrderIntent.BUILD, START_NS + 366 * SEC)
    sm.on_order_venue_accepted("B-1", START_NS + 367 * SEC)

    # Sticky resting bid survives transient wide spread & drop to 0.65 (>= 0.48), zero cancel churn!
    assert sm.on_book_update(START_NS + 370 * SEC, BookTop(0.74, 0.82), BookTop(0.18, 0.26)) == []
    assert sm.on_book_update(START_NS + 372 * SEC, BookTop(0.65, 0.67), BookTop(0.33, 0.35)) == []
    assert sm.active_order is not None and sm.cancels_by_reason == {}

    # Lead truly lost (< 0.48) -> cancels cleanly
    cxls = sm.on_book_update(START_NS + 375 * SEC, BookTop(0.45, 0.47), BookTop(0.53, 0.55))
    assert len(cxls) == 1 and isinstance(cxls[0], CancelOrder) and cxls[0].reason == "lead_lost"
    sm.on_order_canceled("B-1")

    # Fill + TP_LOCK -> post_tp_lockout blocks any second build
    sm.on_fill(
        "Up", 10.0, 0.74, is_taker=False, ts_ns=START_NS + 400 * SEC, intent=OrderIntent.BUILD
    )
    sm.on_fill(
        "Down", 10.0, 0.04, is_taker=False, ts_ns=START_NS + 420 * SEC, intent=OrderIntent.TP_LOCK
    )
    sm.on_merge_complete(10.0)
    assert sm.tp_cycles == 1
    assert sm.on_book_update(START_NS + 450 * SEC, up_ok, dn_ok) == []
    assert sm.blocked_by_reason["post_tp_lockout"] >= 1


def test_btc_5m_pure_taker_fak_lead_flips_desync_and_tp_lock() -> None:
    """A3_pure_taker_tp04: Capped-FAK, lead-flip gate, desync guard, SL off, TP_LOCK <=0.04."""
    p = PurePolyParams.for_interval(
        5,
        entry_mode="taker_fak",
        sl_enabled=False,
        order_size=5.0,
        max_net_shares=5.0,
        entry_start_sec=120.0,
        entry_cutoff_sec=60.0,
        early_ramp_sec=0.0,
        early_cap_frac=1.0,
        entry_min_price=0.88,
        entry_max_price=0.96,
        max_book_spread=0.03,
        max_window_lead_flips=1,
        reject_complement_desync=True,
        book_whipsaw_max_crosses=0,
        book_shock_cents=0.0,
        tp_lock_enabled=True,
        tp_max_opp_price=0.04,
        tp_min_lock_profit=0.03,
        tp_min_tau_sec=25.0,
        post_tp_lockout=True,
        taker_slip_cap=0.04,
    )
    sm = PurePolyStateMachine("cid-5m-fak", START_NS, START_NS + 300 * SEC, p)

    # Async WS complement desync (up_bid + dn_ask = 0.89 + 0.14 = 1.03) blocks new submit
    assert sm.on_book_update(
        START_NS + 125 * SEC, BookTop(0.89, 0.90), BookTop(0.11, 0.14)
    ) == []
    assert sm.blocked_by_reason["complement_desync"] == 1

    # Clean synced book in [0.88, 0.96] -> emits Capped Limit FAK PlaceTakerBuy(BUILD)
    acts = sm.on_book_update(START_NS + 130 * SEC, BookTop(0.89, 0.91), BookTop(0.09, 0.11))
    assert len(acts) == 1 and isinstance(acts[0], PlaceTakerBuy)
    assert acts[0].intent == OrderIntent.BUILD and acts[0].outcome == "Up"
    assert acts[0].max_price == pytest.approx(0.95)
    sm.on_taker_submitted("T-1", START_NS + 130 * SEC, shares=5.0, intent=OrderIntent.BUILD)
    sm.on_fill("Up", 5.0, 0.91, is_taker=True, ts_ns=START_NS + 131 * SEC, client_order_id="T-1")

    # SL is disabled: even if opp spikes to 0.80, zero SL emitted
    assert sm.on_book_update(
        START_NS + 140 * SEC, BookTop(0.20, 0.22), BookTop(0.78, 0.80)
    ) == []

    # Tail TP_LOCK <= 0.04 -> posts Maker Bid on Down
    tp_acts = sm.on_book_update(START_NS + 200 * SEC, BookTop(0.96, 0.97), BookTop(0.03, 0.04))
    assert len(tp_acts) == 1 and isinstance(tp_acts[0], PlaceMakerBid)
    assert tp_acts[0].intent == OrderIntent.TP_LOCK and tp_acts[0].price == pytest.approx(0.03)

    # 2 lead flips (Up -> Down -> Up) blocks a fresh window
    sm2 = PurePolyStateMachine("cid-5m-flp", START_NS, START_NS + 300 * SEC, p)
    sm2.on_book_update(START_NS + 20 * SEC, BookTop(0.60, 0.62), BookTop(0.38, 0.40))
    sm2.on_book_update(START_NS + 40 * SEC, BookTop(0.38, 0.40), BookTop(0.60, 0.62))
    sm2.on_book_update(START_NS + 60 * SEC, BookTop(0.60, 0.62), BookTop(0.38, 0.40))
    assert sm2.total_lead_flips == 2
    assert sm2.on_book_update(
        START_NS + 130 * SEC, BookTop(0.89, 0.91), BookTop(0.09, 0.11)
    ) == []
    assert sm2.blocked_by_reason["max_lead_flips"] == 1


# ---------------------------------------------------------------------------
# 8. Wave-2 P0/P1/P2 Hotfixes & Opt-In Extensions
# ---------------------------------------------------------------------------


def test_p0_partial_fill_does_not_trigger_add_cooldown_self_cancel() -> None:
    """Partial fill on a resting BUILD order must NOT self-cancel its resting remainder."""
    params = PurePolyParams.for_interval(
        15,
        order_size=8.0,
        max_net_shares=8.0,
        entry_start_sec=240.0,
        entry_cutoff_sec=120.0,
        entry_min_price=0.70,
        entry_max_price=0.92,
        add_cooldown_sec=12.0,
        no_add_higher=True,
        keep_cheap_resting_bid=True,
        book_shock_cents=0.0,
        book_whipsaw_max_crosses=0,
        min_lead_hold_sec=0.0,
    )
    sm = PurePolyStateMachine("cid-partial", START_NS, START_NS + 900 * SEC, params)
    t0 = START_NS + 300 * SEC
    acts = sm.on_book_update(t0, BookTop(0.80, 0.81), BookTop(0.19, 0.20))
    assert len(acts) == 1 and isinstance(acts[0], PlaceMakerBid)
    sm.on_order_acked("B-part", "Up", 0.80, 8.0, OrderIntent.BUILD, t0)
    sm.on_order_venue_accepted("B-part", t0 + 100_000_000)

    # Partial fill: 6.0 of 8.0 shares filled, order still open with 2.0 remainder
    t_fill = t0 + 2 * SEC
    sm.on_fill(
        "Up",
        6.0,
        0.80,
        is_taker=False,
        ts_ns=t_fill,
        client_order_id="B-part",
        intent=OrderIntent.BUILD,
        order_closed=False,
    )
    assert sm.active_order is not None
    assert sm.active_order.size == pytest.approx(2.0)
    assert sm.last_add_ns == 0

    # 6ms later: next book tick MUST NOT cancel the resting 2.0-share remainder via add_cooldown!
    acts_after = sm.on_book_update(t_fill + 6_000_000, BookTop(0.80, 0.81), BookTop(0.19, 0.20))
    assert acts_after == []
    assert "add_cooldown" not in sm.cancels_by_reason
    assert "add_cooldown" not in sm.blocked_by_reason
    assert sm.active_order is not None and sm.active_order.client_order_id == "B-part"

    # Once final 2.0 shares fill (order closes), last_add_ns IS set for any subsequent add
    sm2 = PurePolyStateMachine(
        "cid-partial2",
        START_NS,
        START_NS + 900 * SEC,
        params.model_copy(update={"max_net_shares": 16.0}),
    )
    sm2.on_order_acked("B-full", "Up", 0.80, 8.0, OrderIntent.BUILD, t0)
    sm2.on_fill(
        "Up",
        8.0,
        0.80,
        is_taker=False,
        ts_ns=t_fill,
        client_order_id="B-full",
        intent=OrderIntent.BUILD,
        order_closed=True,
    )
    assert sm2.active_order is None
    assert sm2.last_add_ns == t_fill
    assert sm2.on_book_update(t_fill + SEC, BookTop(0.79, 0.80), BookTop(0.20, 0.21)) == []
    assert sm2.blocked_by_reason["add_cooldown"] == 1


def test_p1_tp_lock_cancel_hysteresis_absorbs_flicker_and_cancels_beyond_band() -> None:
    """Resting TP_LOCK survives 0.04 <-> 0.05..0.08 flicker and cancels only above max + hyst."""
    params = PurePolyParams.for_interval(
        15,
        order_size=8.0,
        max_net_shares=8.0,
        entry_start_sec=240.0,
        entry_cutoff_sec=120.0,
        tp_lock_enabled=True,
        tp_max_opp_price=0.04,
        tp_min_lock_profit=0.05,
        tp_min_tau_sec=90.0,
        tp_cancel_hyst_cents=0.04,
        sl_enabled=True,
        soft_sl_opp_price=0.65,
        hard_sl_opp_price=0.72,
    )
    sm = PurePolyStateMachine("cid-tp-hyst", START_NS, START_NS + 900 * SEC, params)
    t0 = START_NS + 300 * SEC
    sm.on_fill("Up", 8.0, 0.85, is_taker=True, ts_ns=t0, intent=OrderIntent.BUILD)

    # Opposite bid hits 0.04 -> places TP_LOCK at 0.04
    t1 = START_NS + 400 * SEC
    acts = sm.on_book_update(t1, BookTop(0.95, 0.96), BookTop(0.04, 0.05))
    assert len(acts) == 1 and isinstance(acts[0], PlaceMakerBid)
    assert acts[0].intent == OrderIntent.TP_LOCK and acts[0].price == pytest.approx(0.04)
    sm.on_order_acked("TP-1", "Down", 0.04, 8.0, OrderIntent.TP_LOCK, t1)
    sm.on_order_venue_accepted("TP-1", t1 + 50_000_000)

    # Opposite bid flickers 0.04 -> 0.05 -> 0.08 (within 0.04 + 0.04 = 0.08) -> stays resting!
    assert sm.on_book_update(t1 + SEC, BookTop(0.94, 0.95), BookTop(0.05, 0.06)) == []
    assert sm.phase == WindowPhase.TP_LOCKING
    assert sm.on_book_update(t1 + 2 * SEC, BookTop(0.91, 0.92), BookTop(0.08, 0.09)) == []
    assert sm.phase == WindowPhase.TP_LOCKING
    assert sm.cancels_by_reason == {}

    # Opposite bid rises to 0.09 (> 0.04 + 0.04) -> cancels via hedge_condition_cleared
    cxls = sm.on_book_update(t1 + 3 * SEC, BookTop(0.90, 0.91), BookTop(0.09, 0.10))
    assert len(cxls) == 1 and isinstance(cxls[0], CancelOrder)
    assert cxls[0].reason == "hedge_condition_cleared"


def test_p2_taker_fak_min_lead_hold_tracks_ask_without_one_tick_mismatch() -> None:
    """In taker_fak mode, min_lead_hold_sec compares fav ask (not bid) against entry_min_price."""
    params = PurePolyParams.for_interval(
        15,
        entry_mode="taker_fak",
        sl_enabled=False,
        order_size=8.0,
        max_net_shares=8.0,
        entry_start_sec=240.0,
        entry_cutoff_sec=120.0,
        entry_min_price=0.85,
        entry_max_price=0.96,
        min_lead_hold_sec=15.0,
        max_book_spread=0.04,
        book_whipsaw_max_crosses=0,
        book_shock_cents=0.0,
    )
    sm = PurePolyStateMachine("cid-fak-hold", START_NS, START_NS + 900 * SEC, params)
    # Favorite book has bid=0.84 (< 0.85) and ask=0.85 (>= 0.85)
    up_edge, dn_edge = BookTop(0.84, 0.85), BookTop(0.15, 0.16)

    # At t=230s (pre_open), _update_mid starts hold timer because ask=0.85 >= 0.85
    sm.on_book_update(START_NS + 230 * SEC, up_edge, dn_edge)
    # At t=240s, only held 10s (< 15s) -> still blocked by lead_hold_short
    assert sm.on_book_update(START_NS + 240 * SEC, up_edge, dn_edge) == []
    assert sm.blocked_by_reason["lead_hold_short"] == 1

    # At t=246s, held 16s >= 15s at bid=0.84/ask=0.85 -> fires PlaceTakerBuy(BUILD)!
    acts = sm.on_book_update(START_NS + 246 * SEC, up_edge, dn_edge)
    assert len(acts) == 1 and isinstance(acts[0], PlaceTakerBuy)
    assert acts[0].intent == OrderIntent.BUILD and acts[0].outcome == "Up"

    # Maker mode still tracks fav_bid: bid=0.84 < 0.85 does NOT start hold timer
    sm_m = PurePolyStateMachine(
        "cid-mk-hold",
        START_NS,
        START_NS + 900 * SEC,
        params.model_copy(update={"entry_mode": "maker"}),
    )
    sm_m.on_book_update(START_NS + 230 * SEC, up_edge, dn_edge)
    assert sm_m.on_book_update(START_NS + 246 * SEC, up_edge, dn_edge) == []
    assert sm_m.blocked_by_reason["lead_hold_short"] >= 1


def test_skip_utc_hours_blocks_funding_hours_and_allows_others() -> None:
    """skip_utc_hours blocks new BUILD on configured UTC hours (0, 8, 16) and permits others."""
    base_day_sec = 1_765_065_600  # 2025-12-07 00:00:00 UTC (exact multiple of 86400)
    assert (base_day_sec // 3600) % 24 == 0
    params = PurePolyParams.for_interval(
        60,
        entry_mode="taker_fak",
        sl_enabled=False,
        order_size=5.0,
        max_net_shares=5.0,
        entry_start_sec=1440.0,
        entry_cutoff_sec=120.0,
        entry_min_price=0.78,
        entry_max_price=0.94,
        min_lead_hold_sec=0.0,
        max_book_spread=0.03,
        book_whipsaw_max_crosses=0,
        book_shock_cents=0.0,
        skip_utc_hours=(0, 8, 16),
    )
    up_ok, dn_ok = BookTop(0.83, 0.85), BookTop(0.15, 0.17)

    for hr in (0, 8, 16):
        ws = (base_day_sec + hr * 3600) * SEC
        sm = PurePolyStateMachine(f"cid-h{hr}", ws, ws + 3600 * SEC, params)
        acts = sm.on_book_update(ws + 1500 * SEC, up_ok, dn_ok)
        assert acts == []
        assert sm.blocked_by_reason["skip_utc_hour"] == 1

    for hr in (1, 9, 17):
        ws = (base_day_sec + hr * 3600) * SEC
        sm = PurePolyStateMachine(f"cid-h{hr}", ws, ws + 3600 * SEC, params)
        acts = sm.on_book_update(ws + 1500 * SEC, up_ok, dn_ok)
        assert len(acts) == 1 and isinstance(acts[0], PlaceTakerBuy)
        assert acts[0].intent == OrderIntent.BUILD

    with pytest.raises(ValidationError):
        PurePolyParams(skip_utc_hours=(24,))


def test_entry_band_schedule_resolves_dynamic_band_by_t_rel() -> None:
    """entry_band_schedule selects (p_min, p_max) by t_rel knot and validates bounds."""
    params = PurePolyParams.for_interval(
        15,
        entry_mode="taker_fak",
        sl_enabled=False,
        order_size=8.0,
        max_net_shares=8.0,
        entry_start_sec=120.0,
        entry_cutoff_sec=120.0,
        entry_min_price=0.75,
        entry_max_price=0.96,
        min_lead_hold_sec=0.0,
        max_book_spread=0.04,
        book_whipsaw_max_crosses=0,
        book_shock_cents=0.0,
        entry_band_schedule=((360.0, 0.87, 0.96), (780.0, 0.80, 0.94)),
    )
    sm = PurePolyStateMachine("cid-sched", START_NS, START_NS + 900 * SEC, params)
    assert sm._entry_band(200.0) == (0.87, 0.96)
    assert sm._entry_band(400.0) == (0.80, 0.94)
    assert sm._entry_band(800.0) == (0.75, 0.96)

    # At t_rel=200s (knot <= 360s: [0.87, 0.96]), ask=0.83 is below 0.87 -> blocked
    assert sm.on_book_update(
        START_NS + 200 * SEC, BookTop(0.82, 0.83), BookTop(0.17, 0.18)
    ) == []
    assert sm.blocked_by_reason["price_out_of_band"] == 1

    # At t_rel=400s (knot <= 780s: [0.80, 0.94]), ask=0.83 is inside [0.80, 0.94] -> enters!
    acts = sm.on_book_update(START_NS + 400 * SEC, BookTop(0.82, 0.83), BookTop(0.17, 0.18))
    assert len(acts) == 1 and isinstance(acts[0], PlaceTakerBuy)

    # At t_rel=400s, ask=0.95 exceeds knot upper bound 0.94 -> blocked!
    sm2 = PurePolyStateMachine("cid-sched2", START_NS, START_NS + 900 * SEC, params)
    assert sm2.on_book_update(
        START_NS + 400 * SEC, BookTop(0.94, 0.95), BookTop(0.05, 0.06)
    ) == []
    assert sm2.blocked_by_reason["price_out_of_band"] == 1

    with pytest.raises(ValidationError):
        PurePolyParams(entry_band_schedule=((360.0, 0.95, 0.85),))


def test_two_tranche_l1_plus_l0_early_breakout_and_late_pyramid() -> None:
    """Two-tranche L1+L0 buys 5sh early [0.75,0.85] (flips=0, hold=5s) and pyramids 5sh late."""
    params = PurePolyParams.for_interval(
        5,
        entry_mode="taker_fak",
        sl_enabled=False,
        order_size=5.0,
        max_net_shares=10.0,
        early_tranche_enabled=True,
        early_tranche_start_sec=15.0,
        early_tranche_end_sec=120.0,
        early_tranche_min_price=0.75,
        early_tranche_max_price=0.85,
        early_tranche_max_spread=0.02,
        early_tranche_min_lead_hold_sec=5.0,
        early_tranche_max_lead_flips=0,
        early_tranche_shares=5.0,
        entry_start_sec=120.0,
        entry_cutoff_sec=60.0,
        entry_min_price=0.88,
        entry_max_price=0.96,
        max_book_spread=0.03,
        max_window_lead_flips=1,
        no_add_higher=True,
        tp_lock_enabled=True,
        tp_max_opp_price=0.04,
        tp_min_lock_profit=0.03,
        tp_min_tau_sec=25.0,
        book_whipsaw_max_crosses=0,
        book_shock_cents=0.0,
    )
    sm = PurePolyStateMachine("cid-l1-l0", START_NS, START_NS + 300 * SEC, params)

    # Wide spread (3c > 2c) blocked during early tranche; 2c spread starts 5s hold timer
    assert sm.on_book_update(
        START_NS + 20 * SEC, BookTop(0.77, 0.80), BookTop(0.20, 0.23)
    ) == []
    assert sm.blocked_by_reason["early_wide_spread"] == 1
    assert sm.on_book_update(
        START_NS + 22 * SEC, BookTop(0.78, 0.80), BookTop(0.20, 0.22)
    ) == []
    assert sm.blocked_by_reason["early_lead_hold_short"] == 1

    # After 6s hold at t=26s -> fires 5sh Early Tranche (L1)
    acts1 = sm.on_book_update(START_NS + 26 * SEC, BookTop(0.78, 0.80), BookTop(0.20, 0.22))
    assert len(acts1) == 1 and isinstance(acts1[0], PlaceTakerBuy)
    assert acts1[0].outcome == "Up" and acts1[0].shares == pytest.approx(5.0)
    sm.on_taker_submitted("T-E1", START_NS + 26 * SEC, shares=5.0, intent=OrderIntent.BUILD)
    sm.on_fill(
        "Up",
        5.0,
        0.80,
        True,
        START_NS + 27 * SEC,
        fee=0.04,
        client_order_id="T-E1",
        intent=OrderIntent.BUILD,
    )
    assert sm._early_tranche_filled is True
    assert sm._late_tranche_filled is False

    # No second early entry before 120s
    assert sm.on_book_update(
        START_NS + 60 * SEC, BookTop(0.81, 0.82), BookTop(0.18, 0.19)
    ) == []

    # At t=130s, ask hits 0.90 inside [0.88, 0.96] -> pyramids 5sh Late Tranche (L0) on SAME side!
    acts2 = sm.on_book_update(START_NS + 130 * SEC, BookTop(0.89, 0.90), BookTop(0.10, 0.11))
    assert len(acts2) == 1 and isinstance(acts2[0], PlaceTakerBuy)
    assert acts2[0].outcome == "Up" and acts2[0].shares == pytest.approx(5.0)
    sm.on_taker_submitted("T-L1", START_NS + 130 * SEC, shares=5.0, intent=OrderIntent.BUILD)
    sm.on_fill(
        "Up",
        5.0,
        0.90,
        True,
        START_NS + 131 * SEC,
        fee=0.0225,
        client_order_id="T-L1",
        intent=OrderIntent.BUILD,
    )
    assert sm._late_tranche_filled is True
    assert sm.up_shares == pytest.approx(10.0)

    # Combined 10sh position gets ONE unified TP_LOCK when opposite hits 0.04
    tp_acts = sm.on_book_update(START_NS + 160 * SEC, BookTop(0.95, 0.96), BookTop(0.04, 0.05))
    assert len(tp_acts) == 1 and isinstance(tp_acts[0], PlaceMakerBid)
    assert tp_acts[0].intent == OrderIntent.TP_LOCK and tp_acts[0].size == pytest.approx(10.0)


def test_preopen_mr_5m_signal_probes_and_cutoff() -> None:
    """PreOpenMr5mStateMachine emits -90s/-65s probes, fires only in [-70,-65]s at ask<=0.51."""
    from poly_mm.har_mr_1h import Closed1mBar
    from poly_mm.preopen_mr_5m import (
        PreOpenMr5mParams,
        PreOpenMr5mStateMachine,
        compute_mr_price4_from_closes,
    )

    # Construct 260 synthetic 1m bars with sharp recent selloff -> positive MR score -> buy Up
    closes: list[float] = [50_000.0] * 200
    px = 50_000.0
    for i in range(60):
        px *= 0.9993 if i >= 45 else 0.99985
        closes.append(px)
    res = compute_mr_price4_from_closes(closes)
    assert res is not None
    score, rv60 = res
    assert score > 0.87 and rv60 >= 0.5

    class _FakeTracker:
        def _causal_bars(self, _cutoff_ns: int) -> list[Closed1mBar]:
            return [
                Closed1mBar(
                    open_ms=i * 60_000,
                    open=c,
                    high=c * 1.0001,
                    low=c * 0.9999,
                    close=c,
                )
                for i, c in enumerate(closes)
            ]

    sm = PreOpenMr5mStateMachine(
        "cid-preopen",
        START_NS,
        START_NS + 300 * SEC,
        PreOpenMr5mParams(),
        tracker=_FakeTracker(),
    )
    # At t_rel = -88s -> emits probe_90s, does NOT fire order yet
    assert sm.on_book_update(
        START_NS - 88 * SEC, BookTop(0.49, 0.50, 100.0, 500.0), BookTop(0.50, 0.51, 500.0, 100.0)
    ) == []
    probes_90 = sm.drain_probes()
    assert len(probes_90) == 1 and probes_90[0]["tag"] == "probe_90s"
    assert probes_90[0]["target_side"] == "Up" and probes_90[0]["ask_le_51"] is True

    # At t_rel = -67s -> emits probe_65s AND fires 5sh Capped-FAK at ask<=0.51
    acts = sm.on_book_update(
        START_NS - 67 * SEC, BookTop(0.49, 0.50, 100.0, 500.0), BookTop(0.50, 0.51, 500.0, 100.0)
    )
    assert len(acts) == 1 and isinstance(acts[0], PlaceTakerBuy)
    assert acts[0].outcome == "Up" and acts[0].shares == pytest.approx(5.0)
    assert acts[0].max_price <= 0.51
    probes_65 = sm.drain_probes()
    assert len(probes_65) == 1 and probes_65[0]["tag"] == "probe_65s"

    # Separate fresh window at t_rel = -62s (past -65s hard cutoff) -> NEVER enters!
    sm_late = PreOpenMr5mStateMachine(
        "cid-preopen-late",
        START_NS,
        START_NS + 300 * SEC,
        PreOpenMr5mParams(),
        tracker=_FakeTracker(),
    )
    assert sm_late.on_book_update(
        START_NS - 62 * SEC, BookTop(0.49, 0.50), BookTop(0.50, 0.51)
    ) == []
    assert sm_late.blocked_by_reason["post_preopen_cutoff"] == 1





