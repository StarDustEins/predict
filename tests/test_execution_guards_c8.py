"""Tests for C8 execution & regime guards:
- Submit-only Clip #2+ 30s momentum gate (add_min_signed_30s_bps)
- 10s favorable vertical-spike anti-chase guard (entry_max_fav_10s_bps)
- Causal 1m MA ribbon cross-pinch no-trade zone (ma_cross_pinch_*)
- Pre-accept cancel queueing, zombie-drop prevention, & adverse_inflight split
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
from nautilus_trader.model import ClientOrderId

from poly_mm.config import StrategyParams
from poly_mm.ma_regime import MARegimeSnapshot, MultiTimeframeMAEngine
from poly_mm.pricing import SpotShockMonitor
from poly_mm.state_machine import (
    BookTop,
    CancelOrder,
    OrderIntent,
    PlaceMakerBid,
    WindowStateMachine,
)
from tests.test_strategy_core import W_END, W_START, _build_registered_live_strategy

NS_PER_SEC = 1_000_000_000


def _feed_spot_ramp(
    sm: WindowStateMachine,
    start_sec: int,
    prices: list[float],
) -> int:
    ts = W_START
    for i, px in enumerate(prices):
        ts = W_START + (start_sec + i) * NS_PER_SEC
        sm.on_spot_tick(px, ts)
    return ts


def test_add_min_signed_30s_bps_submit_only_after_full_clip1() -> None:
    """Clip #2+ requires >= add_min_signed_30s_bps at submit, while partial C1 & resting C2 pass."""
    params = StrategyParams(
        clip_shares=5.0,
        max_net_shares=10.0,
        min_open_sec=10.0,
        early_ramp_sec=60.0,
        add_cooldown_sec=5.0,
        entry_min_price=0.53,
        entry_max_price=0.82,
        min_fair_prob=0.54,
        max_fair_overpay=-0.02,
        entry_min_signed_30s_bps=1.5,
        entry_signed_30s_cancel_hyst_bps=0.5,
        add_min_signed_30s_bps=3.5,
        spot_shock_pre_submit_guard=False,
        ma_enabled=False,
    )
    sm = WindowStateMachine("cond-add-mom", W_START, W_END, params)
    sm.set_spot_open(100.0)
    # Build 30s history: spot_open=100.00, start at +15bp then steady +2.0 bps over last 30s
    prices = [100.15 + (0.02 * i / 30.0) for i in range(65)]
    ts = _feed_spot_ramp(sm, 0, prices)
    # Spot at t=64s is 100.1927 (+19.3bp vs open -> p_fair~0.68), ret_30s=+2.0 bps (>=1.5, <3.5)
    assert 1.5 <= sm.shock_monitor.ret_30s_bps < 3.5

    # Book has Up favorite at 0.56 (p_fair well above 0.58)
    book_up = BookTop(bid=0.56, ask=0.57, bid_size=100.0, ask_size=100.0)
    book_dn = BookTop(bid=0.43, ask=0.44, bid_size=100.0, ask_size=100.0)

    # 1. Partial Clip #1 (2.0 < 5.0 - 1.0) MUST NOT be blocked by add_min_signed_30s_bps
    sm.on_fill("Up", qty=2.0, price=0.56, is_taker=False, ts_ns=ts)
    ts_p1 = ts + 6 * NS_PER_SEC
    sm.on_spot_tick(100.196, ts_p1)
    assert 1.5 <= sm.shock_monitor.ret_30s_bps < 3.5
    acts_partial = sm.on_book_update(ts_p1, book_up, book_dn)
    assert any(isinstance(a, PlaceMakerBid) and a.outcome == "Up" for a in acts_partial)

    # 2. Full Clip #1 (5.0 >= 5.0 - 1.0) MUST be blocked when ret_30s < 3.5 bps
    sm.on_fill("Up", qty=3.0, price=0.56, is_taker=False, ts_ns=ts_p1)
    ts_p2 = ts_p1 + 6 * NS_PER_SEC
    sm.on_spot_tick(100.200, ts_p2)
    assert 1.5 <= sm.shock_monitor.ret_30s_bps < 3.5
    acts_blocked = sm.on_book_update(ts_p2, book_up, book_dn)
    assert not any(isinstance(a, PlaceMakerBid) for a in acts_blocked)
    assert sm.blocked_by_reason.get("add_momentum_low", 0) >= 1

    # 3. Once 30s momentum rises >= 3.5 bps, Clip #2 submits cleanly
    ts2 = ts_p2 + 2 * NS_PER_SEC
    sm.on_spot_tick(100.230, ts2)  # +4.7 bps over 30s
    assert sm.shock_monitor.ret_30s_bps >= 3.5
    acts_add = sm.on_book_update(ts2, book_up, book_dn)
    placed = [a for a in acts_add if isinstance(a, PlaceMakerBid)]
    assert len(placed) == 1
    sm.on_order_acked("CID-C2", "Up", placed[0].price, placed[0].size, OrderIntent.BUILD, ts2)

    # 4. Submit-only: if ret_30s dips to ~2.0 bps (>= entry cancel floor 1.0, < add 3.5),
    # resting Clip #2 MUST NOT be canceled (zero 600ms cancel churn)!
    ts3 = ts2 + NS_PER_SEC
    sm.on_spot_tick(100.205, ts3)
    assert 1.5 <= sm.shock_monitor.ret_30s_bps < 3.5
    acts_hold = sm.on_book_update(ts3, book_up, book_dn)
    assert not any(isinstance(a, CancelOrder) for a in acts_hold)


def test_fav_spike_10s_blocks_and_cancels_resting_build() -> None:
    """Favorable 10s vertical spike >= entry_max_fav_10s_bps blocks & cancels resting BUILD."""
    mon = SpotShockMonitor()
    for sec in range(12):
        mon.update(100.0, (1_000 + sec) * NS_PER_SEC)
    mon.update(100.25, 1_012 * NS_PER_SEC)
    assert mon.ret_10s_bps == pytest.approx(25.0, abs=0.1)

    params = StrategyParams(
        clip_shares=5.0,
        max_net_shares=10.0,
        min_open_sec=10.0,
        entry_min_price=0.53,
        entry_max_price=0.82,
        min_fair_prob=0.54,
        max_fair_overpay=-0.01,
        entry_max_fav_10s_bps=22.0,
        spot_shock_pre_submit_guard=False,
        ma_enabled=False,
    )
    sm = WindowStateMachine("cond-fav10", W_START, W_END, params)
    sm.set_spot_open(100.0)
    ts = _feed_spot_ramp(sm, 0, [100.15] * 25 + [100.20] * 5)
    book_up = BookTop(bid=0.60, ask=0.61, bid_size=100.0, ask_size=100.0)
    book_dn = BookTop(bid=0.39, ask=0.40, bid_size=100.0, ask_size=100.0)

    # Normal move (+5 bps over 10s, +20 bps vs open) places BUILD bid
    acts = sm.on_book_update(ts, book_up, book_dn)
    placed = [a for a in acts if isinstance(a, PlaceMakerBid)]
    assert len(placed) == 1
    sm.on_order_acked("CID-SPIKE", "Up", placed[0].price, placed[0].size, OrderIntent.BUILD, ts)

    # Vertical +25 bps favorable spike in <10s cancels resting BUILD and blocks re-entry
    ts_spike = ts + 2 * NS_PER_SEC
    sm.on_spot_tick(100.45, ts_spike)
    assert sm.shock_monitor.ret_10s_bps >= 22.0
    acts_spike = sm.on_book_update(ts_spike, book_up, book_dn)
    assert any(isinstance(a, CancelOrder) and a.reason == "fav_spike_10s" for a in acts_spike)
    assert sm.blocked_by_reason.get("fav_spike_10s", 0) >= 1


def test_ma_cross_pinch_blocks_tug_of_war_and_releases_on_breakout() -> None:
    """1m MA ribbon cross-pinch blocks when p_fair < cap, and releases on p_fair >= cap."""
    params = StrategyParams(
        ma_enabled=True,
        ma_chop_enabled=False,
        ma_cross_pinch_ribbon_atr=0.65,
        ma_cross_pinch_anchor_atr=0.65,
        ma_cross_pinch_max_fair_prob=0.78,
    )
    snap = MARegimeSnapshot(
        ts_ns=W_START,
        spot=100.0,
        warm=True,
        atr_ready=True,
        atr_1m=1.0,
        atr_1m_bps=100.0,
        nearest_resistance_price=105.0,
        nearest_resistance_atr=5.0,
        nearest_resistance_bps=500.0,
        nearest_resistance_label="1h_sma200",
        resistance_confluence_count=1,
        nearest_support_price=95.0,
        nearest_support_atr=5.0,
        nearest_support_bps=500.0,
        nearest_support_label="5m_ema50",
        support_confluence_count=1,
        ma5_1m_stretch_atr=0.1,
        ma5_5m_stretch_atr=0.1,
        ribbon_width_atr=0.50,
        anchor_dist_atr=0.40,
        cross_count_15m=1,
        range_15m_ratio=1.2,
        is_ma_chop=False,
        bars_by_tf={"1m": 60},
        ready_wall_count=2,
        total_wall_count=2,
    )

    # Inside pinch with weak p_fair=0.65 -> blocked
    d_block = snap.evaluate_entry("Up", 100.0, False, params, p_fair=0.65)
    assert not d_block.allow
    assert d_block.block_reason == "ma_cross_pinch"

    # Inside pinch with strong breakout p_fair=0.80 (>=0.78) -> allowed!
    d_breakout = snap.evaluate_entry("Up", 100.0, False, params, p_fair=0.80)
    assert d_breakout.allow

    # Outside pinch (wide ribbon) -> allowed even at p_fair=0.65
    snap_wide = replace(snap, ribbon_width_atr=0.90)
    d_wide = snap_wide.evaluate_entry("Up", 100.0, False, params, p_fair=0.65)
    assert d_wide.allow

    # Ensure MultiTimeframeMAEngine stays backward-compatible when disabled (default 0.0)
    params_off = StrategyParams(ma_enabled=True)
    d_off = snap.evaluate_entry("Up", 100.0, False, params_off, p_fair=0.65)
    assert d_off.allow
    assert MultiTimeframeMAEngine.from_params(params) is not None


def test_pre_accept_cancel_queueing_zombie_prevention_and_adverse_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-accept emergency cancels flush on OrderAccepted; benign requotes defer & exclude adv."""
    params = StrategyParams()
    engine, strat, ctx, up_inst, _dn_inst, submitted, canceled = _build_registered_live_strategy(
        monkeypatch, params, strategy_id_str="BUY-ONLY-UNACKED-1"
    )
    try:
        t0 = W_START + 20 * NS_PER_SEC
        # 1. Submit maker order -> tracked as unaccepted until OrderAccepted arrives
        strat._execute_actions(ctx, [PlaceMakerBid("Up", 0.62, 5.0, OrderIntent.BUILD)], t0)
        assert len(submitted) == 1
        cid = submitted[0].client_order_id.value
        assert cid in strat._unaccepted_cids

        # 2. Benign pre-accept requote cancel: MUST NOT call cancel_order or lock _pending_cancel_id
        ctx.sm._pending_cancel_id = cid
        strat._execute_actions(ctx, [CancelOrder(cid, "requote")], t0 + 1_000_000)
        assert canceled == []
        assert cid not in strat._pending_cancel_cids
        assert ctx.sm._pending_cancel_id is None
        assert cid in strat._deferred_requote_cids
        assert not strat._is_adverse_inflight_fill(cid)

        # 3. Emergency pre-accept cancel: queued until OrderAccepted (no Nautilus drop)
        strat._execute_actions(ctx, [CancelOrder(cid, "cancel_on_move_500ms")], t0 + 2_000_000)
        assert canceled == []
        assert strat._deferred_emergency_cancels.get(cid) == "cancel_on_move_500ms"
        assert strat._is_adverse_inflight_fill(cid) is True

        # 4. OrderAccepted arrives -> immediately flushes queued emergency cancel with venue id!
        strat.on_order_accepted(
            SimpleNamespace(
                client_order_id=ClientOrderId(cid),
                instrument_id=up_inst.id,
                ts_event=t0 + 500_000_000,
            )
        )
        assert cid not in strat._unaccepted_cids
        assert cid not in strat._deferred_emergency_cancels
        assert canceled == [cid]

        # 5. Accepted benign requote cancel sets reason="requote" -> NOT flagged adverse_inflight
        strat._execute_actions(ctx, [PlaceMakerBid("Up", 0.64, 5.0, OrderIntent.BUILD)], t0 + 10**9)
        cid2 = submitted[1].client_order_id.value
        strat.on_order_accepted(
            SimpleNamespace(
                client_order_id=ClientOrderId(cid2),
                instrument_id=up_inst.id,
                ts_event=t0 + 1_200_000_000,
            )
        )
        strat._execute_actions(ctx, [CancelOrder(cid2, "requote")], t0 + 2_000_000_000)
        assert canceled == [cid, cid2]
        assert strat._is_adverse_inflight_fill(cid2) is False
    finally:
        engine.dispose()
