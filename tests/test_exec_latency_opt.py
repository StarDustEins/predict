"""Unit tests for execution latency optimizations and adverse-fill eliminations."""

from __future__ import annotations

import base64
import gc
from types import SimpleNamespace

import pytest
from nautilus_trader.adapters.polymarket import (
    PolymarketDataClientConfig,
    PolymarketExecutionClientConfig,
    PolymarketSignatureType,
)
from nautilus_trader.live import LiveExecutionEngineConfig, LiveNode
from nautilus_trader.model import (
    ClientOrderId,
    Currency,
    LiquiditySide,
    Money,
    Price,
    Quantity,
    QuoteTick,
)

from poly_mm.config import StrategyParams
from poly_mm.node import (
    LiveCredentials,
    build_live_exec_engine_config,
    build_live_node,
    build_polymarket_data_config,
    build_polymarket_exec_config,
    build_polymarket_instrument_config,
)
from poly_mm.state_machine import (
    BookTop,
    CancelOrder,
    OrderIntent,
    PlaceMakerBid,
    WindowStateMachine,
)
from poly_mm.storage import TradeStore
from tests.test_strategy_core import W_END, W_START, _build_registered_live_strategy

NS_PER_MS = 1_000_000
NS_PER_SEC = 1_000_000_000


def _dummy_creds() -> LiveCredentials:
    return LiveCredentials(
        private_key="0x" + "ab" * 32,
        api_key="test-key",
        api_secret=base64.b64encode(b"test-secret-bytes-for-polybolt").decode("ascii"),
        passphrase="test-pass",
        funder="0x" + "cd" * 20,
        signature_type=PolymarketSignatureType.PolyProxy,
        trader_id="POLY-LAT-TEST",
    )


def test_nautilus_low_latency_exec_and_engine_configs() -> None:
    """Verify tightened HTTP timeout, retry backoff, and LiveExecutionEngine inflight intervals."""
    creds = _dummy_creds()
    inst_cfg = build_polymarket_instrument_config(asset="BTC", interval_mins=5, periods=3)

    data_cfg = build_polymarket_data_config(
        asset="BTC",
        interval_mins=5,
        periods=3,
        credentials=creds,
        instrument_config=inst_cfg,
    )
    assert isinstance(data_cfg, PolymarketDataClientConfig)
    assert data_cfg.http_timeout_secs == 10

    exec_cfg = build_polymarket_exec_config(
        credentials=creds,
        instrument_config=inst_cfg,
    )
    assert isinstance(exec_cfg, PolymarketExecutionClientConfig)
    assert exec_cfg.heartbeat_enabled is True
    assert exec_cfg.max_retries == 3
    assert exec_cfg.http_timeout_secs == 10
    assert exec_cfg.retry_delay_initial_ms == 150
    assert exec_cfg.retry_delay_max_ms == 1000

    custom_exec = build_polymarket_exec_config(
        credentials=creds,
        instrument_config=inst_cfg,
        http_timeout_secs=8,
        retry_delay_initial_ms=100,
        retry_delay_max_ms=600,
    )
    assert custom_exec.http_timeout_secs == 8
    assert custom_exec.retry_delay_initial_ms == 100
    assert custom_exec.retry_delay_max_ms == 600

    engine_cfg = build_live_exec_engine_config(reconciliation=True)
    assert isinstance(engine_cfg, LiveExecutionEngineConfig)
    assert engine_cfg.reconciliation is True
    assert engine_cfg.inflight_check_interval_ms == 500
    assert engine_cfg.inflight_check_threshold_ms == 1500
    assert engine_cfg.inflight_check_retries == 5

    node = build_live_node(
        symbol="BTC",
        interval_mins=5,
        periods=3,
        credentials=creds,
        bypass_logging=True,
        exec_engine_config=engine_cfg,
    )
    assert isinstance(node, LiveNode)
    node = None
    gc.collect()


def test_min_order_rest_sec_uses_venue_accept_time_and_allows_downward_cancel() -> None:
    """min_order_rest_sec counts from venue acceptance, and never delays downward defense."""
    params = StrategyParams(
        clip_shares=5.0,
        max_net_shares=5.0,
        min_open_sec=8.0,
        entry_min_price=0.53,
        entry_max_price=0.85,
        min_fair_prob=0.54,
        max_fair_overpay=0.02,
        max_delta_cents_per_bp=0.0,
        lazy_requote_max_ticks=1,
        lazy_requote_max_age_sec=30.0,
        min_order_rest_sec=2.0,
        spot_shock_pre_submit_guard=False,
        ma_enabled=False,
    )
    sm = WindowStateMachine("cond-rest", W_START, W_END, params)
    t_sub = W_START + 20 * NS_PER_SEC
    sm.on_spot_tick(100_000.0, W_START)
    sm.on_spot_tick(100_250.0, t_sub)  # High fair prob ~0.78

    book_dn = BookTop(bid=0.28, ask=0.30)
    acts = sm.on_book_update(t_sub, BookTop(bid=0.65, ask=0.67), book_dn)
    assert len(acts) == 1 and isinstance(acts[0], PlaceMakerBid)
    assert acts[0].price == 0.65

    # Submitted at t_sub, accepted on venue 1.5s later (simulating live CLOB accept lag)
    sm.on_order_acked("CID-1", "Up", 0.65, 5.0, OrderIntent.BUILD, t_sub)
    t_acc = t_sub + 1_500 * NS_PER_MS
    sm.on_order_venue_accepted("CID-1", t_acc)
    assert sm.active_order is not None
    assert sm.active_order.accepted_ns == t_acc

    # 1ms after acceptance (1.501s after submit), upward +3c move MUST NOT churn!
    acts_up_early = sm.on_book_update(
        t_acc + 1 * NS_PER_MS,
        BookTop(bid=0.68, ask=0.70),
        book_dn,
    )
    assert acts_up_early == []

    # Still within 2.0s post-accept rest (1.9s post-accept), upward move still holds
    acts_up_mid = sm.on_book_update(
        t_acc + 1_900 * NS_PER_MS,
        BookTop(bid=0.68, ask=0.70),
        book_dn,
    )
    assert acts_up_mid == []

    # At 2.1s post-accept (>= 2.0s), upward +3c move triggers normal benign requote
    acts_up_ready = sm.on_book_update(
        t_acc + 2_100 * NS_PER_MS,
        BookTop(bid=0.68, ask=0.70),
        book_dn,
    )
    assert len(acts_up_ready) == 1
    assert isinstance(acts_up_ready[0], CancelOrder)
    assert acts_up_ready[0].reason == "requote"

    # Now verify defensive DOWNWARD reprice bypasses min_order_rest_sec IMMEDIATELY!
    sm.on_order_canceled("CID-1")
    t_sub2 = t_acc + 3_000 * NS_PER_MS
    sm.on_order_acked("CID-2", "Up", 0.68, 5.0, OrderIntent.BUILD, t_sub2)
    sm.on_order_venue_accepted("CID-2", t_sub2 + 500 * NS_PER_MS)
    # Only 100ms after accept, book drops -3c below our 0.68 resting bid -> cancel immediately!
    acts_dn = sm.on_book_update(
        t_sub2 + 600 * NS_PER_MS,
        BookTop(bid=0.65, ask=0.67),
        book_dn,
    )
    assert len(acts_dn) == 1
    assert isinstance(acts_dn[0], CancelOrder)
    assert acts_dn[0].client_order_id == "CID-2"
    assert acts_dn[0].reason == "requote_down"


def test_requote_down_queues_emergency_pre_accept_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Defensive downward requote_down must queue as emergency pre-accept cancel, not defer."""
    params = StrategyParams(min_order_rest_sec=2.0)
    engine, strat, ctx, up_inst, _dn_inst, submitted, canceled = _build_registered_live_strategy(
        monkeypatch, params, strategy_id_str="BUY-ONLY-LAT-1"
    )
    try:
        t0 = W_START + 20 * NS_PER_SEC
        strat._execute_actions(ctx, [PlaceMakerBid("Up", 0.65, 5.0, OrderIntent.BUILD)], t0)
        cid = submitted[0].client_order_id.value
        assert cid in strat._unaccepted_cids

        # Downward defensive cancel before OrderAccepted -> queued as emergency, flagged adverse
        strat._execute_actions(ctx, [CancelOrder(cid, "requote_down")], t0 + 100 * NS_PER_MS)
        assert canceled == []
        assert strat._deferred_emergency_cancels.get(cid) == "requote_down"
        assert strat._is_adverse_inflight_fill(cid) is True
        assert strat._cancel_queued_count == 1

        # On OrderAccepted, flushed immediately and pre-accept wait recorded
        strat.on_order_accepted(
            SimpleNamespace(
                client_order_id=ClientOrderId(cid),
                instrument_id=up_inst.id,
                ts_event=t0 + 900 * NS_PER_MS,
            )
        )
        assert canceled == [cid]
        metrics = strat.get_metrics()["execution_latency"]
        assert metrics["cancel_queued_count"] == 1
        assert metrics["accept_latency_p50_ms"] == pytest.approx(900.0)
        assert metrics["pre_accept_cancel_wait_p50_ms"] == pytest.approx(800.0)
    finally:
        engine.dispose()


def test_pre_submit_guard_blocks_near_threshold_burst_and_rounding_cliff() -> None:
    """spot_shock_pre_submit_guard stops 5ms burst cancels and <0.2c rounding-cliff churn."""
    params_guard = StrategyParams(
        clip_shares=5.0,
        max_net_shares=5.0,
        min_open_sec=8.0,
        entry_min_price=0.53,
        entry_max_price=0.85,
        min_fair_prob=0.54,
        max_fair_overpay=-0.015,
        max_delta_cents_per_bp=0.0,
        activity_burst_ratio_cap=1.8,
        activity_burst_min_adverse_bps=1.0,
        spot_shock_pre_submit_guard=True,
        ma_enabled=False,
    )
    sm = WindowStateMachine("cond-burst-guard", W_START, W_END, params_guard)
    sm.set_spot_open(100_000.0)
    t_base = W_START + 40 * NS_PER_SEC
    # Warm 25s baseline at 5 ticks/sec so activity_burst_ratio activates (~1.0 baseline)
    for sec in range(25):
        for k in range(5):
            sm.on_spot_tick(100_200.0, t_base + sec * NS_PER_SEC + k * 150 * NS_PER_MS)

    t_burst = t_base + 25 * NS_PER_SEC
    # Create a 3s activity burst right in the 85% pre-submit danger band (ratio in [1.53, 1.80))
    # with mild adverse 1500ms drift (~0.85 bps >= 0.75 * 1.0, < 1.0)
    for sec_off in range(3):
        for k in range(9):
            step = sec_off * 9 + k
            px = 100_200.0 - (0.85 * step / 26.0) * 10.0  # -0.85 bps total adverse move for Up
            sm.on_spot_tick(px, t_burst + sec_off * NS_PER_SEC + k * 90 * NS_PER_MS)
    t_eval = t_burst + 2 * NS_PER_SEC + 850 * NS_PER_MS
    assert 1.8 * 0.85 <= sm.shock_monitor.activity_burst_ratio < 1.8
    assert 0.75 <= -sm.shock_monitor.ret_3000ms_bps < 1.0

    p_up, _ = sm._fair_probs(t_eval)
    safe_bid = round(p_up - 0.04, 2)
    acts_burst = sm.on_book_update(
        t_eval,
        BookTop(bid=safe_bid, ask=safe_bid + 0.01),
        BookTop(bid=round(0.99 - safe_bid, 2), ask=round(1.0 - safe_bid, 2)),
    )
    assert not any(isinstance(a, PlaceMakerBid) for a in acts_burst)
    assert sm.blocked_by_reason.get("spot_shock_burst_active", 0) >= 1

    # 2. Rounding-cliff cushion test (<0.2c headroom on fresh submit blocked when guard=True)
    sm_cliff_on = WindowStateMachine("cond-cliff-on", W_START, W_END, params_guard)
    params_off = params_guard.model_copy(update={"spot_shock_pre_submit_guard": False})
    sm_cliff_off = WindowStateMachine("cond-cliff-off", W_START, W_END, params_off)

    t_c = W_START + 25 * NS_PER_SEC
    for sm_x in (sm_cliff_on, sm_cliff_off):
        sm_x.set_spot_open(100_000.0)
        sm_x.on_spot_tick(100_120.0, t_c)
    p_fair_c, _ = sm_cliff_on._fair_probs(t_c)
    raw_max = p_fair_c - 0.015
    # Pick a spot offset so raw_max sits only 0.0005 (0.05c) above a 0.01 tick boundary
    target_tick = int(raw_max * 100) / 100.0
    # Fine-tune spot via binary search so raw_max == target_tick + 0.0005
    lo, hi = 100_000.0, 100_400.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        sm_cliff_on.last_spot = mid
        p_m, _ = sm_cliff_on._fair_probs(t_c)
        if p_m - 0.015 < target_tick + 0.0005:
            lo = mid
        else:
            hi = mid
    cliff_spot = 0.5 * (lo + hi)
    for sm_x in (sm_cliff_on, sm_cliff_off):
        sm_x.last_spot = cliff_spot
        sm_x.last_spot_ts_ns = t_c
    b_up = BookTop(bid=target_tick, ask=round(target_tick + 0.01, 2))
    b_dn = BookTop(bid=round(0.99 - target_tick, 2), ask=round(1.0 - target_tick, 2))

    # With pre_submit_guard=False, submits right at the 0.05c cliff (legacy behavior preserved)
    acts_off = sm_cliff_off.on_book_update(t_c, b_up, b_dn)
    assert any(isinstance(a, PlaceMakerBid) and a.price == target_tick for a in acts_off)

    # With pre_submit_guard=True, blocks the doomed 0.05c-headroom submit cleanly
    acts_on = sm_cliff_on.on_book_update(t_c, b_up, b_dn)
    assert not any(isinstance(a, PlaceMakerBid) for a in acts_on)
    assert sm_cliff_on.blocked_by_reason.get("overpriced_vs_fair", 0) >= 1


def test_requote_inflight_fill_after_fair_drop_records_adverse_and_telemetry(
    monkeypatch: pytest.MonkeyPatch,
    pg_dsn: str,
) -> None:
    """Reproduces BTC5M-258: requote cancel swept after p_fair drops below fill_px -> adverse=1."""
    db_path = pg_dsn
    store = TradeStore(pg_dsn)
    params = StrategyParams(record_market_tape=True, tg_notify_fills=False)
    engine, strat, ctx, up_inst, _dn_inst, submitted, _canceled = _build_registered_live_strategy(
        monkeypatch, params, strategy_id_str="BUY-ONLY-LAT-2"
    )
    strat._store = store
    try:
        t0 = W_START + 20 * NS_PER_SEC
        ctx.book_up = BookTop(bid=0.75, ask=0.77)
        ctx.book_dn = BookTop(bid=0.23, ask=0.25)
        strat._execute_actions(ctx, [PlaceMakerBid("Up", 0.75, 5.0, OrderIntent.BUILD)], t0)
        cid = submitted[0].client_order_id.value

        # Accepted after 600ms
        strat.on_order_accepted(
            SimpleNamespace(
                client_order_id=ClientOrderId(cid),
                instrument_id=up_inst.id,
                ts_event=t0 + 600 * NS_PER_MS,
            )
        )
        # Benign requote cancel sent at +1200ms
        strat._execute_actions(ctx, [CancelOrder(cid, "requote")], t0 + 1_200 * NS_PER_MS)
        assert strat._is_adverse_inflight_fill(cid) is False

        # Before cancel completes, BTC dumps -> p_fair_up drops to 0.68 (< 0.75 fill price!)
        ctx.sm.last_p_twap_bs_up = 0.68
        assert (
            strat._is_adverse_inflight_fill(
                cid, fill_price=0.75, p_fair=0.68, intent=OrderIntent.BUILD
            )
            is True
        )
        # Benign requote where fill_price <= p_fair remains non-adverse
        assert (
            strat._is_adverse_inflight_fill(
                cid, fill_price=0.75, p_fair=0.78, intent=OrderIntent.BUILD
            )
            is False
        )

        # Deliver the dump fill -> persisted with adverse_inflight=1 in both fills & order_events
        usdc = Currency.from_str("USDC")
        strat.on_order_filled(
            SimpleNamespace(
                client_order_id=ClientOrderId(cid),
                instrument_id=up_inst.id,
                liquidity_side=LiquiditySide.MAKER,
                commission=Money(0.0, usdc),
                ts_event=t0 + 2_500 * NS_PER_MS,
                last_qty=Quantity(5.0, 2),
                last_px=Price(0.75, 2),
            )
        )
        store.flush()
        from poly_mm import db as _db

        conn = _db.connect(db_path)
        try:
            fill_row = conn.execute(
                "SELECT adverse_inflight FROM fills WHERE order_id = %s", (cid,)
            ).fetchone()
            ev_row = conn.execute(
                "SELECT adverse_inflight, reason FROM order_events "
                "WHERE order_id = %s AND event_type = 'FILLED'",
                (cid,),
            ).fetchone()
        finally:
            conn.close()
        assert fill_row == (1,)
        assert ev_row == (1, "requote")
    finally:
        store.close()
        engine.dispose()


def test_pre_accept_cancel_wait_persisted_on_cancel_sent_event(
    monkeypatch: pytest.MonkeyPatch,
    pg_dsn: str,
) -> None:
    """CANCEL_SENT flushed from CANCEL_QUEUED records exact pre-accept wait latency_ms."""
    db_path = pg_dsn
    store = TradeStore(pg_dsn)
    params = StrategyParams(record_market_tape=True)
    engine, strat, ctx, up_inst, _dn_inst, submitted, _canceled = _build_registered_live_strategy(
        monkeypatch, params, strategy_id_str="BUY-ONLY-LAT-3"
    )
    strat._store = store
    try:
        t0 = W_START + 20 * NS_PER_SEC
        strat._execute_actions(ctx, [PlaceMakerBid("Up", 0.62, 5.0, OrderIntent.BUILD)], t0)
        cid = submitted[0].client_order_id.value

        # Emergency cancel queued 200ms after submit; OrderAccepted arrives 1100ms after submit
        strat._execute_actions(
            ctx,
            [CancelOrder(cid, "cancel_on_move_500ms")],
            t0 + 200 * NS_PER_MS,
        )
        strat.on_order_accepted(
            SimpleNamespace(
                client_order_id=ClientOrderId(cid),
                instrument_id=up_inst.id,
                ts_event=t0 + 1_100 * NS_PER_MS,
            )
        )
        strat.on_order_canceled(
            SimpleNamespace(
                client_order_id=ClientOrderId(cid),
                instrument_id=up_inst.id,
                ts_event=t0 + 1_650 * NS_PER_MS,
            )
        )
        store.flush()
        from poly_mm import db as _db

        conn = _db.connect(db_path)
        try:
            rows = conn.execute(
                "SELECT event_type, latency_ms FROM order_events WHERE order_id = %s ORDER BY id",
                (cid,),
            ).fetchall()
        finally:
            conn.close()
        by_type = dict(rows)
        assert by_type["ACCEPTED"] == pytest.approx(1100.0)
        assert by_type["CANCEL_SENT"] == pytest.approx(900.0)
        assert by_type["CANCELED"] == pytest.approx(550.0)

        lat_metrics = strat.get_metrics()["execution_latency"]
        assert lat_metrics["accept_latency_p50_ms"] == pytest.approx(1100.0)
        assert lat_metrics["pre_accept_cancel_wait_p50_ms"] == pytest.approx(900.0)
        assert lat_metrics["cancel_latency_p50_ms"] == pytest.approx(550.0)
    finally:
        store.close()
        engine.dispose()


def test_spot_hot_path_skips_dynamic_sizing_while_order_resting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Binance spot ticks skip _refresh_window_sizing when a maker order is already resting."""
    params = StrategyParams(dynamic_sizing_enabled=True, min_open_sec=8.0)
    engine, strat, ctx, _up_inst, _dn_inst, _submitted, _canceled = (
        _build_registered_live_strategy(monkeypatch, params, strategy_id_str="BUY-ONLY-LAT-4")
    )
    try:
        ctx.book_up = BookTop(bid=0.60, ask=0.62)
        ctx.book_dn = BookTop(bid=0.38, ask=0.40)

        calls = 0

        def _counting_refresh(c: object, ts: int) -> None:
            nonlocal calls
            calls += 1

        monkeypatch.setattr(strat, "_refresh_window_sizing", _counting_refresh)

        def _spot_tick(px: float, ts_ns: int) -> QuoteTick:
            return QuoteTick(
                instrument_id=strat.config.spot_instrument_id,
                bid_price=Price(px, 2),
                ask_price=Price(px, 2),
                bid_size=Quantity(1.0, 2),
                ask_size=Quantity(1.0, 2),
                ts_event=ts_ns,
                ts_init=ts_ns,
            )

        t1 = W_START + 20 * NS_PER_SEC
        # While flat (active_order is None), spot tick refreshes sizing
        strat.on_quote(_spot_tick(100_050.0, t1))
        assert calls == 1

        # Once a maker bid is resting, spot hot path skips sizing for sub-ms Cancel-on-Move
        ctx.sm.on_order_acked("CID-REST", "Up", 0.60, 5.0, OrderIntent.BUILD, t1)
        strat.on_quote(_spot_tick(100_055.0, t1 + 100 * NS_PER_MS))
        assert calls == 1
    finally:
        engine.dispose()
