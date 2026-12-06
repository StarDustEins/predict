"""Deterministic unit tests for Wave 2 P0 live hardening fixes, C6-Tiered, and EQBAND."""

from __future__ import annotations

import asyncio
import time
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from nautilus_trader.adapters.polymarket import POLYMARKET_VENUE
from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
from nautilus_trader.common import LoggerConfig
from nautilus_trader.core import UUID4
from nautilus_trader.execution import MakerTakerFeeModel
from nautilus_trader.model import (
    AccountId,
    AccountType,
    BookType,
    ClientOrderId,
    Currency,
    LiquiditySide,
    Money,
    OmsType,
    OrderAccepted,
    OrderRejected,
    Price,
    Quantity,
    StrategyId,
    TraderId,
    VenueOrderId,
)
from pydantic import ValidationError

from poly_mm.backtest import BINANCE_VENUE, _make_binary_option, _make_spot_instrument
from poly_mm.config import BuyOnlyMMConfig, StrategyParams, load_params
from poly_mm.merge_worker import BatchMergeRedeemWorker, DryRunRelayerBackend
from poly_mm.sizing import compute_dynamic_sizing
from poly_mm.state_machine import (
    BookTop,
    OrderIntent,
    PlaceMakerBid,
    PlaceTakerBuy,
    WindowStateMachine,
)
from poly_mm.strategy import BuyOnlyFavoriteMMStrategy, _WindowContext

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
NS_PER_SEC = 1_000_000_000
NS_PER_MS = 1_000_000
W_START = 1_700_000_000 * NS_PER_SEC
W_END = W_START + 300 * NS_PER_SEC


def _make_sm(**overrides: Any) -> WindowStateMachine:
    params = StrategyParams(**overrides)
    return WindowStateMachine(
        condition_id="0xTEST",
        window_start_ns=W_START,
        window_end_ns=W_END,
        params=params,
    )


def _build_registered_strategy(
    monkeypatch: pytest.MonkeyPatch,
    params: StrategyParams,
    *,
    cond_id: str = "0xHARDEN",
    strategy_id_str: str = "BUY-ONLY-W2-1",
    merge_cb: Any | None = None,
    redeem_cb: Any | None = None,
) -> tuple[
    BacktestEngine,
    BuyOnlyFavoriteMMStrategy,
    _WindowContext,
    Any,
    Any,
    list[Any],
    list[str],
]:
    usdc = Currency.from_str("USDC")
    usdt = Currency.from_str("USDT")
    spot_inst = _make_spot_instrument("BTC")
    up_inst = _make_binary_option(cond_id, "UP", "Up", W_START, W_END, symbol="BTC")
    dn_inst = _make_binary_option(cond_id, "DN", "Down", W_START, W_END, symbol="BTC")

    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("MM-W2-TEST"),
            logging=LoggerConfig(bypass_logging=True),
        )
    )
    engine.add_venue(
        venue=BINANCE_VENUE,
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        starting_balances=[Money(100_000.0, usdt)],
        book_type=BookType.L1_MBP,
        fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
    )
    engine.add_venue(
        venue=POLYMARKET_VENUE,
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        starting_balances=[Money(5_000.0, usdc)],
        book_type=BookType.L1_MBP,
        fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
    )
    engine.add_instrument(spot_inst)
    engine.add_instrument(up_inst)
    engine.add_instrument(dn_inst)

    cfg = BuyOnlyMMConfig(
        spot_instrument_id=spot_inst.id,
        up_instrument_id=up_inst.id,
        down_instrument_id=dn_inst.id,
        condition_id=cond_id,
        window_start_ns=W_START,
        window_end_ns=W_END,
        params=params,
        merge_callback=merge_cb,
        redeem_callback=redeem_cb,
        strategy_id=StrategyId(strategy_id_str),
    )
    strat = BuyOnlyFavoriteMMStrategy(cfg)
    engine.add_strategy(strat)

    sm = WindowStateMachine(
        cond_id,
        W_START,
        W_END,
        strat.params,
        vol_estimator=strat._vol_estimator,
    )
    ctx = _WindowContext(cond_id, up_inst.id, dn_inst.id, sm)
    strat._windows[cond_id] = ctx
    strat._inst_to_window[up_inst.id] = (cond_id, "Up")
    strat._inst_to_window[dn_inst.id] = (cond_id, "Down")

    submitted: list[Any] = []
    canceled: list[str] = []
    monkeypatch.setattr(strat, "submit_order", submitted.append)
    monkeypatch.setattr(strat, "cancel_order", lambda cid: canceled.append(cid.value))
    return engine, strat, ctx, up_inst, dn_inst, submitted, canceled


def _make_reject(
    inst_id: Any,
    cid: str,
    reason: str,
    ts_ns: int,
    *,
    due_post_only: bool,
    strategy_id_str: str = "BUY-ONLY-W2-1",
) -> OrderRejected:
    return OrderRejected(
        trader_id=TraderId("MM-W2-TEST"),
        strategy_id=StrategyId(strategy_id_str),
        instrument_id=inst_id,
        client_order_id=ClientOrderId(cid),
        account_id=AccountId("POLYMARKET-001"),
        reason=reason,
        event_id=UUID4(),
        ts_event=ts_ns,
        ts_init=ts_ns,
        reconciliation=False,
        due_post_only=due_post_only,
    )


def _make_accepted(
    inst_id: Any,
    cid: str,
    ts_ns: int,
    *,
    strategy_id_str: str = "BUY-ONLY-W2-1",
) -> OrderAccepted:
    return OrderAccepted(
        trader_id=TraderId("MM-W2-TEST"),
        strategy_id=StrategyId(strategy_id_str),
        instrument_id=inst_id,
        client_order_id=ClientOrderId(cid),
        venue_order_id=VenueOrderId(f"V-{cid}"),
        account_id=AccountId("POLYMARKET-001"),
        event_id=UUID4(),
        ts_event=ts_ns,
        ts_init=ts_ns,
        reconciliation=False,
    )


# ======================================================================
# 1. FIX-1: HARD_SL 5.0s taker_inflight Guard + SOFT_SL/TP_LOCK Exclusion
# ======================================================================


def test_fix1_hard_sl_5s_inflight_guard_blocks_refire_and_soft_tp() -> None:
    sm = _make_sm(
        clip_shares=10.0,
        max_net_shares=20.0,
        soft_sl_loss_cents=0.24,
        soft_sl_opp_price=0.65,
        soft_sl_fair_prob=0.62,
        hard_sl_loss_cents=0.34,
        hard_sl_opp_price=0.70,
        hard_sl_fair_prob=0.66,
    )
    t_open = W_START
    t_fill = W_START + 20 * NS_PER_SEC
    t_sl = W_START + 40 * NS_PER_SEC

    sm.on_spot_tick(100_000.0, t_open)
    sm.on_fill("Up", 20.0, 0.68, is_taker=False, ts_ns=t_fill, intent=OrderIntent.BUILD)

    # Trigger HARD_SL
    sm.on_spot_tick(99_600.0, t_sl)
    hard_book_up = BookTop(bid=0.24, ask=0.26)
    hard_book_dn = BookTop(bid=0.73, ask=0.75)
    acts0 = sm.on_book_update(t_sl, hard_book_up, hard_book_dn)
    takers0 = [a for a in acts0 if isinstance(a, PlaceTakerBuy)]
    assert len(takers0) == 1
    assert takers0[0].shares == pytest.approx(20.0)
    sm.on_taker_submitted("HARD-1", t_sl, shares=20.0)

    # Must NOT refire at 1.5s, 3.5s, 4.9s
    for dt_ms in (1500, 3500, 4900):
        acts = sm.on_book_update(t_sl + dt_ms * NS_PER_MS, hard_book_up, hard_book_dn)
        assert not any(isinstance(a, (PlaceTakerBuy, PlaceMakerBid)) for a in acts)

    # While taker_inflight (< 5.0s), SOFT_SL and TP_LOCK must ALSO be blocked
    soft_acts = sm.on_book_update(
        t_sl + 2000 * NS_PER_MS,
        BookTop(bid=0.31, ask=0.33),
        BookTop(bid=0.67, ask=0.68),  # qualifies for SOFT_SL only, not HARD_SL
    )
    assert not any(isinstance(a, (PlaceTakerBuy, PlaceMakerBid)) for a in soft_acts)

    tp_acts = sm.on_book_update(
        t_sl + 2500 * NS_PER_MS,
        BookTop(bid=0.95, ask=0.96),
        BookTop(bid=0.04, ask=0.05),  # qualifies for TP_LOCK
    )
    assert not any(isinstance(a, (PlaceTakerBuy, PlaceMakerBid)) for a in tp_acts)

    # After 5.0s failsafe, HARD_SL DOES refire
    acts_after = sm.on_book_update(t_sl + 5000 * NS_PER_MS, hard_book_up, hard_book_dn)
    takers_after = [a for a in acts_after if isinstance(a, PlaceTakerBuy)]
    assert len(takers_after) == 1
    assert takers_after[0].shares == pytest.approx(20.0)


def test_fix1_partial_fill_retains_inflight_and_close_or_cancel_clears() -> None:
    sm = _make_sm(
        clip_shares=10.0,
        max_net_shares=20.0,
        hard_sl_loss_cents=0.34,
        hard_sl_opp_price=0.70,
        hard_sl_fair_prob=0.66,
    )
    t_sl = W_START + 40 * NS_PER_SEC
    sm.on_spot_tick(100_000.0, W_START)
    sm.on_fill("Up", 20.0, 0.68, is_taker=False, ts_ns=W_START + 20 * NS_PER_SEC)
    sm.on_spot_tick(99_600.0, t_sl)
    sm.on_taker_submitted("HARD-P1", t_sl, shares=20.0)

    # Partial fill (8 of 20 shares, order_closed=False): MUST remain in flight
    sm.on_fill(
        "Down",
        8.0,
        0.74,
        is_taker=True,
        ts_ns=t_sl + 500 * NS_PER_MS,
        client_order_id="HARD-P1",
        intent=OrderIntent.HARD_SL,
        order_closed=False,
    )
    assert sm._pending_taker_sl_id == "HARD-P1"
    assert sm._pending_taker_sl_remaining == pytest.approx(12.0)
    assert sm._is_taker_sl_inflight(t_sl + 1000 * NS_PER_MS) is True

    acts_mid = sm.on_book_update(
        t_sl + 1000 * NS_PER_MS,
        BookTop(bid=0.24, ask=0.26),
        BookTop(bid=0.73, ask=0.75),
    )
    assert not any(isinstance(a, (PlaceTakerBuy, PlaceMakerBid)) for a in acts_mid)

    # Second partial fill with order_closed=True clears inflight immediately
    sm.on_fill(
        "Down",
        4.0,
        0.75,
        is_taker=True,
        ts_ns=t_sl + 1200 * NS_PER_MS,
        client_order_id="HARD-P1",
        intent=OrderIntent.HARD_SL,
        order_closed=True,
    )
    assert sm._pending_taker_sl_id is None
    assert sm._pending_taker_sl_remaining == 0.0

    # Remaining 8 shares can now immediately trigger a fresh HARD_SL
    acts_next = sm.on_book_update(
        t_sl + 1300 * NS_PER_MS,
        BookTop(bid=0.24, ask=0.26),
        BookTop(bid=0.73, ask=0.75),
    )
    takers_next = [a for a in acts_next if isinstance(a, PlaceTakerBuy)]
    assert len(takers_next) == 1
    assert takers_next[0].shares == pytest.approx(8.0)

    # Cancel / reject / expire clears inflight cleanly
    sm.on_taker_submitted("HARD-P2", t_sl + 1300 * NS_PER_MS, shares=8.0)
    assert sm._is_taker_sl_inflight(t_sl + 1400 * NS_PER_MS) is True
    sm.on_order_canceled("HARD-P2")
    assert sm._pending_taker_sl_id is None
    assert sm._pending_taker_sl_remaining == 0.0


def test_fix1_strategy_passes_shares_and_order_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = StrategyParams()
    engine, strat, ctx, _up, dn_inst, submitted, _canceled = _build_registered_strategy(
        monkeypatch, params, strategy_id_str="BUY-ONLY-F1-STRAT"
    )
    try:
        t0 = W_START + 40 * NS_PER_SEC
        ctx.sm.on_spot_tick(100_000.0, W_START)
        ctx.sm.on_fill("Up", 12.0, 0.68, is_taker=False, ts_ns=W_START + 20 * NS_PER_SEC)

        strat._execute_actions(
            ctx,
            [PlaceTakerBuy("Down", 12.0, 0.78, OrderIntent.HARD_SL)],
            t0,
        )
        assert len(submitted) == 1
        cid = submitted[0].client_order_id.value
        assert ctx.sm._pending_taker_sl_id == cid
        assert ctx.sm._pending_taker_sl_remaining == pytest.approx(12.0)

        # Simulate partial fill with open order (is_closed=False)
        monkeypatch.setattr(strat, "_is_order_closed", lambda _cid: False)
        fill_partial = SimpleNamespace(
            client_order_id=ClientOrderId(cid),
            instrument_id=dn_inst.id,
            liquidity_side=LiquiditySide.TAKER,
            commission=None,
            ts_event=t0 + 200 * NS_PER_MS,
            last_qty=Quantity(5.0, 2),
            last_px=Price(0.75, 2),
        )
        strat.on_order_filled(fill_partial)  # type: ignore[arg-type]
        assert ctx.sm._pending_taker_sl_id == cid
        assert ctx.sm._pending_taker_sl_remaining == pytest.approx(7.0)
        assert cid in strat._order_to_window

        # Simulate final fill with closed order (is_closed=True)
        monkeypatch.setattr(strat, "_is_order_closed", lambda _cid: True)
        fill_final = SimpleNamespace(
            client_order_id=ClientOrderId(cid),
            instrument_id=dn_inst.id,
            liquidity_side=LiquiditySide.TAKER,
            commission=None,
            ts_event=t0 + 400 * NS_PER_MS,
            last_qty=Quantity(7.0, 2),
            last_px=Price(0.76, 2),
        )
        strat.on_order_filled(fill_final)  # type: ignore[arg-type]
        assert ctx.sm._pending_taker_sl_id is None
        assert ctx.sm._pending_taker_sl_remaining == 0.0
        assert cid not in strat._order_to_window
    finally:
        engine.dispose()


# ======================================================================
# 2. FIX-2: _recycled_cash_credit Anti-Double-Count + 120s TTL + 180s Guard
# ======================================================================


def test_fix2_recycled_cash_anti_double_count_120s_ttl_and_180s_rebase_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = StrategyParams(dynamic_sizing_enabled=True, min_redeem_usdc=1.0)
    merges: list[tuple[str, float]] = []
    redeems: list[tuple[str, float]] = []
    engine, strat, ctx, _up, _dn, _sub, _can = _build_registered_strategy(
        monkeypatch,
        params,
        strategy_id_str="BUY-ONLY-F2",
        merge_cb=lambda c, s: merges.append((c, s)),
        redeem_cb=lambda c, u: redeems.append((c, u)),
    )
    try:
        mono_now = [1000.0]
        monkeypatch.setattr(time, "monotonic", lambda: mono_now[0])
        acct_free = [100.0]
        monkeypatch.setattr(strat, "_account_balance_pair", lambda: (acct_free[0], acct_free[0]))

        # Initially settled: withdrawal rebase allowed
        assert strat._allow_withdrawal_rebase() is True

        # --- Case 1: Reverse-order merge (CLOB already increased by full $50) ---
        strat._handle_merge_request("0xM1", 50.0, W_START + 30 * NS_PER_SEC)
        assert strat._merge_enqueue_acct_free["0xM1"] == pytest.approx(100.0)
        acct_free[0] = 150.0  # CLOB synced BEFORE confirm_merge!
        strat.confirm_merge("0xM1", 50.0)
        assert strat._recycled_cash_credit == pytest.approx(0.0)
        assert strat._free_collateral() == pytest.approx(150.0)
        # Rebase guard active for 180s post-confirm
        assert strat._allow_withdrawal_rebase() is False
        mono_now[0] += 179.0
        assert strat._allow_withdrawal_rebase() is False
        mono_now[0] += 2.0
        assert strat._allow_withdrawal_rebase() is True

        # --- Case 2: Partial reflection ($20 reflected out of $50 -> only $30 credited) ---
        acct_free[0] = 150.0
        strat._handle_merge_request("0xM2", 50.0, W_START + 40 * NS_PER_SEC)
        acct_free[0] = 170.0
        strat.confirm_merge("0xM2", 50.0)
        assert strat._recycled_cash_credit == pytest.approx(30.0)
        assert strat._free_collateral() == pytest.approx(200.0)

        # --- Case 3: 120s failsafe TTL retains credit past 60s and expires after 120s ---
        mono_now[0] += 60.0  # < 120s TTL
        assert strat._free_collateral() == pytest.approx(200.0)
        assert strat._recycled_cash_credit == pytest.approx(30.0)
        assert strat._allow_withdrawal_rebase() is False

        mono_now[0] += 61.0  # 121s total > 120s TTL
        assert strat._free_collateral() == pytest.approx(170.0)
        assert strat._recycled_cash_credit == pytest.approx(0.0)
        # Still inside 180s post-confirm window -> rebase still blocked
        assert strat._allow_withdrawal_rebase() is False
        mono_now[0] += 60.0  # 181s total
        assert strat._allow_withdrawal_rebase() is True

        # --- Case 4: Reverse-order confirm_redeem ---
        acct_free[0] = 200.0
        ctx.sm.set_spot_open(100_000.0)
        ctx.sm.on_fill("Up", 25.0, 0.60, is_taker=False, ts_ns=W_START + 20 * NS_PER_SEC)
        ctx.resolved_winner = "Up"
        strat._on_window_expiring(ctx, W_END + 10 * NS_PER_SEC)
        assert strat._redeem_enqueue_acct_free[ctx.condition_id] == pytest.approx(200.0)
        # CLOB syncs +$25 before confirm_redeem fires
        acct_free[0] = 225.0
        strat.confirm_redeem(ctx.condition_id, 25.0)
        assert strat._recycled_cash_credit == pytest.approx(0.0)
        assert strat._free_collateral() == pytest.approx(225.0)
        assert strat._allow_withdrawal_rebase() is False
    finally:
        engine.dispose()


# ======================================================================
# 3. FIX-3: Adaptive Post-Only Reject Backoff + SOFT_SL 0ms + TP_LOCK Buffer
# ======================================================================


def test_fix3_adaptive_po_backoff_soft_sl_zero_and_tp_lock_buffer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = StrategyParams(tick_size=0.01)
    engine, strat, ctx, up_inst, dn_inst, submitted, _canceled = _build_registered_strategy(
        monkeypatch, params, strategy_id_str="BUY-ONLY-F3"
    )
    try:
        monkeypatch.setattr(strat, "_free_collateral", lambda: 100.0)
        t0 = W_START + 20 * NS_PER_SEC

        # 1. Adaptive post-only escalation: 150ms -> 350ms -> 600ms -> 600ms
        strat._order_to_window["PO-1"] = (ctx.condition_id, OrderIntent.BUILD)
        strat.on_order_rejected(
            _make_reject(
                up_inst.id, "PO-1", "POST_ONLY_WOULD_MATCH", t0,
                due_post_only=True, strategy_id_str="BUY-ONLY-F3",
            )
        )
        assert ctx.consecutive_po_rejects == 1
        assert ctx.reject_backoff_until_ns == t0 + 150 * NS_PER_MS

        t1 = t0 + 200 * NS_PER_MS
        strat._order_to_window["PO-2"] = (ctx.condition_id, OrderIntent.BUILD)
        strat.on_order_rejected(
            _make_reject(
                up_inst.id, "PO-2", "POST_ONLY_WOULD_MATCH", t1,
                due_post_only=True, strategy_id_str="BUY-ONLY-F3",
            )
        )
        assert ctx.consecutive_po_rejects == 2
        assert ctx.reject_backoff_until_ns == t1 + 350 * NS_PER_MS

        t2 = t1 + 400 * NS_PER_MS
        strat._order_to_window["PO-3"] = (ctx.condition_id, OrderIntent.BUILD)
        strat.on_order_rejected(
            _make_reject(
                up_inst.id, "PO-3", "POST_ONLY_WOULD_MATCH", t2,
                due_post_only=True, strategy_id_str="BUY-ONLY-F3",
            )
        )
        assert ctx.consecutive_po_rejects == 3
        assert ctx.reject_backoff_until_ns == t2 + 600 * NS_PER_MS

        # on_order_accepted resets consecutive_po_rejects back to 0 -> next reject is 150ms
        t3 = t2 + 700 * NS_PER_MS
        strat._order_to_window["OK-1"] = (ctx.condition_id, OrderIntent.BUILD)
        strat.on_order_accepted(
            _make_accepted(up_inst.id, "OK-1", t3, strategy_id_str="BUY-ONLY-F3")
        )
        assert ctx.consecutive_po_rejects == 0

        t4 = t3 + 100 * NS_PER_MS
        strat._order_to_window["PO-4"] = (ctx.condition_id, OrderIntent.BUILD)
        strat.on_order_rejected(
            _make_reject(
                up_inst.id, "PO-4", "POST_ONLY_WOULD_MATCH", t4,
                due_post_only=True, strategy_id_str="BUY-ONLY-F3",
            )
        )
        assert ctx.consecutive_po_rejects == 1
        assert ctx.reject_backoff_until_ns == t4 + 150 * NS_PER_MS

        # 2. SOFT_SL post-only reject gets 0ms backoff (never starved into HARD_SL)
        t5 = t4 + 200 * NS_PER_MS
        prev_backoff = ctx.reject_backoff_until_ns
        strat._order_to_window["SL-1"] = (ctx.condition_id, OrderIntent.SOFT_SL)
        strat.on_order_rejected(
            _make_reject(
                dn_inst.id, "SL-1", "POST_ONLY_WOULD_MATCH", t5,
                due_post_only=True, strategy_id_str="BUY-ONLY-F3",
            )
        )
        assert ctx.reject_backoff_until_ns == prev_backoff  # unchanged (0ms added)

        # 3. TP_LOCK "min size" reject gets 250ms -> 500ms -> 1000ms + 1-tick buffer for 3s
        t6 = t5 + 100 * NS_PER_MS
        strat._order_to_window["TP-1"] = (ctx.condition_id, OrderIntent.TP_LOCK)
        strat.on_order_rejected(
            _make_reject(
                dn_inst.id, "TP-1", "invalid amount for a marketable BUY order (min size $1)",
                t6, due_post_only=False, strategy_id_str="BUY-ONLY-F3",
            )
        )
        assert ctx.consecutive_tp_min_size_rejects == 1
        assert ctx.reject_backoff_until_ns == t6 + 250 * NS_PER_MS
        assert ctx.tp_lock_extra_buffer_until_ns == t6 + 3 * NS_PER_SEC

        # After 250ms backoff, <$1 TP_LOCK submits 1 tick lower (0.05 -> 0.04)
        strat._execute_actions(
            ctx,
            [PlaceMakerBid("Down", 0.05, 10.0, OrderIntent.TP_LOCK)],  # $0.50 < $1
            t6 + 250 * NS_PER_MS,
        )
        assert len(submitted) == 1
        assert submitted[-1].price.as_double() == pytest.approx(0.04)
        assert ctx.sm.active_order is not None
        assert ctx.sm.active_order.price == pytest.approx(0.04)

        # 2nd and 3rd TP_LOCK min-size rejects escalate to 500ms and 1000ms
        t7 = t6 + 300 * NS_PER_MS
        strat._order_to_window["TP-2"] = (ctx.condition_id, OrderIntent.TP_LOCK)
        strat.on_order_rejected(
            _make_reject(
                dn_inst.id, "TP-2", "lower than minimum order size",
                t7, due_post_only=False, strategy_id_str="BUY-ONLY-F3",
            )
        )
        assert ctx.reject_backoff_until_ns == t7 + 500 * NS_PER_MS

        t8 = t7 + 600 * NS_PER_MS
        strat._order_to_window["TP-3"] = (ctx.condition_id, OrderIntent.TP_LOCK)
        strat.on_order_rejected(
            _make_reject(
                dn_inst.id, "TP-3", "Order below min size",
                t8, due_post_only=False, strategy_id_str="BUY-ONLY-F3",
            )
        )
        assert ctx.reject_backoff_until_ns == t8 + 1000 * NS_PER_MS

        # After 3s extra buffer expires, TP_LOCK submits at original action.price (0.05)
        strat._execute_actions(
            ctx,
            [PlaceMakerBid("Down", 0.05, 10.0, OrderIntent.TP_LOCK)],
            t8 + 3 * NS_PER_SEC,
        )
        assert submitted[-1].price.as_double() == pytest.approx(0.05)

        # Non-TP_LOCK "min size" reject still gets 5.0s backoff
        t9 = t8 + 4 * NS_PER_SEC
        strat._order_to_window["BLD-1"] = (ctx.condition_id, OrderIntent.BUILD)
        strat.on_order_rejected(
            _make_reject(
                up_inst.id, "BLD-1", "invalid amount: below min size",
                t9, due_post_only=False, strategy_id_str="BUY-ONLY-F3",
            )
        )
        assert ctx.reject_backoff_until_ns == t9 + 5 * NS_PER_SEC
    finally:
        engine.dispose()


# ======================================================================
# 4. FIX-4: Event-Driven Fast Merge Wake
# ======================================================================


async def test_fix4_enqueue_merge_wakes_loop_without_waiting_full_poll_sec() -> None:
    backend = DryRunRelayerBackend()
    worker = BatchMergeRedeemWorker(
        backend=backend,
        min_merge_shares=1.0,
        merge_poll_sec=30.0,
        redeem_poll_sec=300.0,
        merge_settle_debounce_sec=0.25,
    )
    await worker.start()
    try:
        t0 = time.monotonic()
        # Rapid multi-fills in the same second should batch into a single relayer tx
        worker.enqueue_merge("0xFAST_A", 10.0)
        await asyncio.sleep(0.02)
        worker.enqueue_merge("0xFAST_B", 15.0)

        for _ in range(100):
            if worker.stats.merge_batches >= 1:
                break
            await asyncio.sleep(0.05)
        elapsed = time.monotonic() - t0

        assert worker.stats.merge_batches == 1
        assert worker.stats.merged_markets == 2
        assert backend.merge_history == [{"0xFAST_A": 10.0, "0xFAST_B": 15.0}]
        # Must wake via event + 1.5s debounce, well under 30.0s poll_sec
        assert elapsed < 5.0
    finally:
        await worker.stop()
    assert worker.is_running is False


# ======================================================================
# 5. C6-Tiered: Fair-Prob-Tiered Discount in Build & Cancel-on-Move
# ======================================================================


def test_c6_tiered_effective_max_fair_overpay_build_and_no_false_cancel() -> None:
    # Validation enforces 0.0 or [0.5, 0.99]
    with pytest.raises(ValidationError):
        StrategyParams(high_fair_prob_thresh=0.40)
    with pytest.raises(ValidationError):
        StrategyParams(high_fair_prob_thresh=1.0)

    # Disabled (default 0.0) preserves exact legacy behavior
    sm_legacy = _make_sm(max_fair_overpay=-0.035, high_fair_prob_thresh=0.0)
    assert sm_legacy._effective_max_fair_overpay(0.75) == pytest.approx(-0.035)
    assert sm_legacy._effective_max_fair_overpay(0.90) == pytest.approx(-0.035)

    # C6-Tiered switches cleanly at 0.81
    sm = _make_sm(
        max_fair_overpay=-0.035,
        high_fair_prob_thresh=0.81,
        high_fair_max_overpay=-0.005,
        entry_max_price=0.85,
        cancel_on_move_enabled=True,
        cancel_min_edge=0.005,
        ma_enabled=False,
    )
    assert sm._effective_max_fair_overpay(0.809) == pytest.approx(-0.035)
    assert sm._effective_max_fair_overpay(0.810) == pytest.approx(-0.005)
    assert sm._effective_max_fair_overpay(0.90) == pytest.approx(-0.005)

    # Drive spot so p_up is ~0.75 (< 0.81): bid at p_up - 0.01 must be blocked as overpriced
    t_eval = W_START + 20 * NS_PER_SEC
    sm.on_spot_tick(100_000.0, W_START)
    sm.on_spot_tick(100_250.0, t_eval)
    p_up_mid, _ = sm._fair_probs(t_eval)
    assert 0.65 <= p_up_mid < 0.81
    mid_bid = round(p_up_mid - 0.01, 2)
    acts_mid = sm.on_book_update(
        t_eval,
        BookTop(bid=mid_bid, ask=round(mid_bid + 0.01, 2)),
        BookTop(bid=round(1.0 - mid_bid - 0.02, 2), ask=round(1.0 - mid_bid - 0.01, 2)),
    )
    assert not any(isinstance(a, PlaceMakerBid) for a in acts_mid)
    assert sm.blocked_by_reason.get("overpriced_vs_fair", 0) >= 1

    # Drive spot higher so p_up >= 0.81: bid at 0.82 (within high_fair_max_overpay=-0.005) succeeds!
    t_hi = W_START + 30 * NS_PER_SEC
    sm.on_spot_tick(100_500.0, t_hi)
    p_up_hi, _ = sm._fair_probs(t_hi)
    assert p_up_hi >= 0.81
    hi_bid = min(0.85, round(p_up_hi - 0.01, 2))
    acts_hi = sm.on_book_update(
        t_hi,
        BookTop(bid=hi_bid, ask=round(hi_bid + 0.01, 2)),
        BookTop(bid=round(1.0 - hi_bid - 0.02, 2), ask=round(1.0 - hi_bid - 0.01, 2)),
    )
    bids_hi = [a for a in acts_hi if isinstance(a, PlaceMakerBid)]
    assert len(bids_hi) == 1
    assert bids_hi[0].price == pytest.approx(hi_bid)

    # Ack resting high-conviction bid and send a tiny spot tick: MUST NOT self-cancel!
    sm.on_order_acked("HI-1", "Up", hi_bid, bids_hi[0].size, OrderIntent.BUILD, t_hi)
    cancels = sm.on_spot_tick(100_499.0, t_hi + 200 * NS_PER_MS)
    assert cancels == []
    assert sm.cancels_by_reason.get("fair_value_breach", 0) == 0


# ======================================================================
# 6. EQBAND_12_to_10: Adaptive Equity-Band Kelly + Production Config
# ======================================================================


def test_eqband_12_to_10_taper_and_production_config() -> None:
    # Validation rejects invalid taper bounds
    with pytest.raises(ValidationError):
        StrategyParams(
            dynamic_sizing_enabled=True,
            dynamic_alpha_high_eq_pct=0.10,
            dynamic_alpha_taper_start_usdc=500.0,
            dynamic_alpha_taper_end_usdc=250.0,
        )

    btc = load_params(CONFIG_DIR / "btc_5m_compounding_ma_merge.json")

    # Verify all Wave 2 production config parameters
    assert btc.max_fair_overpay == pytest.approx(-0.035)
    assert btc.high_fair_prob_thresh == pytest.approx(0.81)
    assert btc.high_fair_max_overpay == pytest.approx(-0.005)
    assert btc.add_cooldown_sec == pytest.approx(10.0)
    assert btc.activity_burst_min_adverse_bps == pytest.approx(1.0)
    assert btc.entry_min_signed_30s_bps == pytest.approx(1.5)
    assert btc.add_min_signed_30s_bps == pytest.approx(3.5)
    assert btc.entry_max_fav_10s_bps == pytest.approx(22.0)
    assert btc.ma_cross_pinch_ribbon_atr == pytest.approx(0.65)
    assert btc.ma_cross_pinch_anchor_atr == pytest.approx(0.65)
    assert btc.ma_cross_pinch_max_fair_prob == pytest.approx(0.78)
    assert btc.ma_wall_confluence_block_atr == pytest.approx(0.60)
    assert btc.tp_min_tau_sec == pytest.approx(90.0)
    assert btc.spot_shock_pre_submit_guard is True
    assert btc.soft_sl_cooldown_sec == pytest.approx(0.0)
    assert btc.soft_sl_clip_multiple == pytest.approx(2.0)
    assert btc.taker_slip_cap == pytest.approx(0.02)
    assert btc.merge_poll_sec == pytest.approx(3.0)
    assert btc.entry_max_price == pytest.approx(0.82)
    assert btc.dynamic_max_risk_pct == pytest.approx(0.08)
    assert btc.dynamic_alpha_high_eq_pct == pytest.approx(0.07)
    assert btc.dynamic_alpha_taper_start_usdc == pytest.approx(250.0)
    assert btc.dynamic_alpha_taper_end_usdc == pytest.approx(500.0)
    assert btc.dynamic_max_drawdown_stop_pct == pytest.approx(0.40)

    # Verify exact effective alpha points (8% -> 7% taper across $250 -> $500):
    # $100 -> 0.08  -> floor(100*0.08/0.674)=11  -> 5/10
    # $250 -> 0.08  -> floor(250*0.08/0.674)=29  -> 14/28
    # $375 -> 0.075 -> floor(375*0.075/0.674)=41 -> 20/40
    # $500 -> 0.07  -> floor(500*0.07/0.674)=51  -> 25/50
    # $800 -> 0.07  -> floor(800*0.07/0.674)=83  -> 41/82
    expected = [
        (100.0, 5.0, 10.0),
        (250.0, 14.0, 28.0),
        (375.0, 20.0, 40.0),
        (500.0, 25.0, 50.0),
        (800.0, 41.0, 82.0),
    ]
    for eq, exp_clip, exp_max in expected:
        dec = compute_dynamic_sizing(
            equity_usdc=eq,
            free_usdc=eq,
            peak_equity_usdc=eq,
            params=btc,
            sigma_1m_bps=20.0,
        )
        assert dec.pause_build is False
        assert (dec.clip_shares, dec.max_net_shares) == (exp_clip, exp_max), (
            f"eq=${eq}: got ({dec.clip_shares}, {dec.max_net_shares}), want ({exp_clip}, {exp_max})"
        )

    # Disabled taper (dynamic_alpha_high_eq_pct=0.0) keeps flat dynamic_max_risk_pct
    flat_08 = btc.model_copy(update={"dynamic_alpha_high_eq_pct": 0.0})
    dec_flat_500 = compute_dynamic_sizing(
        equity_usdc=500.0,
        free_usdc=500.0,
        peak_equity_usdc=500.0,
        params=flat_08,
        sigma_1m_bps=20.0,
    )
    # floor(500*0.08/0.674) = 59 -> 29/58
    assert (dec_flat_500.clip_shares, dec_flat_500.max_net_shares) == (29.0, 58.0)


def test_anti_falling_knife_and_pre_submit_spot_shock_guards() -> None:
    # 1. Anti-falling-knife blocks 1st BUILD entry when 30s signed return < 0bp
    sm = _make_sm(
        entry_min_signed_30s_bps=0.0,
        max_fair_overpay=0.0,
        min_open_sec=8.0,
    )
    sm.on_spot_tick(100_000.0, W_START)
    # Rise to 100_500 (+50bp) by t=15s, then pull back to 100_450 (-5bp over 30s!) at t=45s
    sm.on_spot_tick(100_500.0, W_START + 15 * NS_PER_SEC)
    sm.on_spot_tick(100_450.0, W_START + 45 * NS_PER_SEC)
    book_up = BookTop(bid=0.65, ask=0.66)
    book_dn = BookTop(bid=0.34, ask=0.35)
    acts_blocked = sm.on_book_update(W_START + 45 * NS_PER_SEC, book_up, book_dn)
    assert not any(isinstance(a, PlaceMakerBid) for a in acts_blocked)
    assert sm.blocked_by_reason.get("anti_falling_knife", 0) >= 1

    # Once 30s momentum turns non-negative (100_520 at t=46s >= 100_500), entry is allowed
    sm.on_spot_tick(100_520.0, W_START + 46 * NS_PER_SEC)
    acts_ok = sm.on_book_update(W_START + 46 * NS_PER_SEC, book_up, book_dn)
    assert any(isinstance(a, PlaceMakerBid) and a.intent == OrderIntent.BUILD for a in acts_ok)

    # 2. Pre-submit active spot_shock guard blocks new BUILD during active 500ms shock
    sm2 = _make_sm(
        max_fair_overpay=0.0,
        min_open_sec=8.0,
        spot_shock_pre_submit_guard=True,
        spot_shock_500ms_bps=3.5,
    )
    sm2.on_spot_tick(100_000.0, W_START)
    sm2.on_spot_tick(100_400.0, W_START + 15 * NS_PER_SEC)
    # Sharp -6bp adverse tick in 200ms while active_order is None
    sm2.on_spot_tick(100_340.0, W_START + 15 * NS_PER_SEC + 200 * NS_PER_MS)
    acts_shock = sm2.on_book_update(
        W_START + 15 * NS_PER_SEC + 250 * NS_PER_MS, book_up, book_dn
    )
    assert not any(isinstance(a, PlaceMakerBid) for a in acts_shock)
    assert sm2.blocked_by_reason.get("spot_shock_active", 0) >= 1


def test_hwm_not_inflated_by_temporary_recycled_cash_credit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = load_params(CONFIG_DIR / "btc_5m_compounding_ma_merge.json")
    _, strat, ctx, _, _, _, _ = _build_registered_strategy(
        monkeypatch, params, cond_id="0xHWM_GUARD", strategy_id_str="BUY-ONLY-W2-HWM"
    )
    cur_free = [100.0]
    monkeypatch.setattr(strat, "_account_balance_pair", lambda: (cur_free[0], cur_free[0]))

    # Baseline flat observation locks real HWM = $100.0
    t1 = W_START + 15 * NS_PER_SEC
    dec1 = strat._refresh_window_sizing(ctx, t1)
    assert dec1 is not None
    assert strat._bankroll_tracker.peak_equity_usdc == pytest.approx(100.0)

    # Simulate stale AccountState + confirm_merge creating +$18 temporary recycled credit -> $118
    strat._recycled_cash_credit = 18.0
    strat._recycled_cash_updated_at = time.monotonic()
    dec2 = strat._refresh_window_sizing(ctx, t1 + NS_PER_SEC)
    assert dec2 is not None
    # HWM MUST stay anchored at real settled $100.0, NOT inflated to fake $118.0!
    assert strat._bankroll_tracker.peak_equity_usdc == pytest.approx(100.0)

    # When AccountState settles at $96.0 and credit clears, DD is 4.0% (no fake 11.9% brake!)
    strat._recycled_cash_credit = 0.0
    cur_free[0] = 96.0
    dec3 = strat._refresh_window_sizing(ctx, t1 + 2 * NS_PER_SEC)
    assert dec3 is not None
    assert dec3.drawdown_pct == pytest.approx(0.04, abs=1e-4)
    assert dec3.brake_active is False


def test_live_account_refresh_and_hwm_guards_across_all_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify query_account refresh on live merges/redeems/heartbeats & HWM guards everywhere."""
    import asyncio
    from collections.abc import Sequence

    from nautilus_trader.common import TimeEvent
    from nautilus_trader.core import UUID4
    from nautilus_trader.model import AccountId

    from poly_mm.merge_worker import BatchMergeRedeemWorker
    from poly_mm.strategy import BuyOnlyFavoriteMMStrategy

    params = load_params(CONFIG_DIR / "btc_5m_compounding_ma_merge.json")
    engine, strat, ctx, _up, _dn, _sub, _can = _build_registered_strategy(
        monkeypatch, params, cond_id="0xLIVE_SYNC", strategy_id_str="BUY-ONLY-SYNC"
    )
    try:
        mono_now = [5000.0]
        monkeypatch.setattr(time, "monotonic", lambda: mono_now[0])
        cur_free = [100.0]
        monkeypatch.setattr(strat, "_account_balance_pair", lambda: (cur_free[0], cur_free[0]))

        queried_ids: list[AccountId] = []
        fake_acct_id = AccountId("POLYMARKET-001")
        monkeypatch.setattr(strat, "_live_account_id", lambda: fake_acct_id)
        monkeypatch.setattr(strat, "query_account", lambda aid: queried_ids.append(aid))

        # 1. Backtest mode (up_instrument_id set) MUST NOT call query_account
        assert strat.config.up_instrument_id is not None
        assert strat._request_live_account_refresh(force=True) is False
        assert queried_ids == []

        # Simulate rolling live mode (up_instrument_id=None, is_running=True)
        monkeypatch.setattr(strat.config, "up_instrument_id", None)
        monkeypatch.setattr(BuyOnlyFavoriteMMStrategy, "is_running", property(lambda _self: True))

        # 2. confirm_merge immediately triggers query_account(acct.id)
        strat._handle_merge_request("0xM_SYNC", 16.0, W_START + 30 * NS_PER_SEC)
        strat.confirm_merge("0xM_SYNC", 16.0)
        assert len(queried_ids) == 1
        assert queried_ids[-1] == fake_acct_id
        assert strat._recycled_cash_credit == pytest.approx(16.0)

        # 3. live_heartbeat while _recycled_cash_credit > 0 MUST NOT inflate HWM
        strat._bankroll_tracker.evaluate(
            equity_usdc=100.0,
            free_usdc=100.0,
            params=params,
            sigma_1m_bps=12.0,
            is_flat=True,
            allow_hwm_update=True,
        )
        assert strat._bankroll_tracker.peak_equity_usdc == pytest.approx(100.0)

        mono_now[0] += 35.0
        hb_ts = W_START + 60 * NS_PER_SEC
        hb_ev = TimeEvent("live_heartbeat", UUID4(), hb_ts, hb_ts)
        strat.on_time_event(hb_ev)
        assert len(queried_ids) == 2
        # Provisional $116 equity MUST NOT raise HWM above $100
        assert strat._bankroll_tracker.peak_equity_usdc == pytest.approx(100.0)

        # 4. Real $116 arrives -> credit clears -> next flat heartbeat updates HWM to $116
        cur_free[0] = 116.0
        mono_now[0] += 60.0
        strat.on_time_event(hb_ev)
        assert strat._recycled_cash_credit == pytest.approx(0.0)
        assert strat._bankroll_tracker.peak_equity_usdc == pytest.approx(116.0)
        assert strat._bankroll_tracker.last_decision is not None
        assert strat._bankroll_tracker.last_decision.drawdown_pct == pytest.approx(0.0)

        # 5. Pending redeem bridge also blocks HWM inflation in prune & live_heartbeat
        strat._pending_redeem_usdc["0xAUTO_SETTLE"] = (20.0, mono_now[0])
        strat._redeem_enqueue_acct_free["0xAUTO_SETTLE"] = 116.0
        cur_free[0] = 136.0  # Simulate v2 auto-settlement landing BEFORE pending_redeem cleared
        mono_now[0] += 35.0
        strat.on_time_event(hb_ev)
        # Double-counted $156 MUST NOT inflate HWM above $116!
        assert strat._bankroll_tracker.peak_equity_usdc == pytest.approx(116.0)

        # Also test _prune_expired_windows does NOT inflate HWM while bridge is active
        strat._prune_expired_windows(W_END + 10 * NS_PER_SEC)
        assert strat._bankroll_tracker.peak_equity_usdc == pytest.approx(116.0)

        # 6. Merge worker auto-settled drop triggers clear_pending_redeem + query_account
        class _AutoSettledBackend:
            async def merge_batch(self, requests: dict[str, float]) -> str | None:
                return None

            async def redeem_batch(self, condition_ids: Sequence[str]) -> str | None:
                raise RuntimeError("no balance to redeem")

        worker = BatchMergeRedeemWorker(
            backend=_AutoSettledBackend(),
            min_redeem_usdc=1.0,
            redeem_grace_sec=0.0,
            on_redeem_dropped=strat.clear_pending_redeem,
        )
        worker.enqueue_redeem("0xAUTO_SETTLE", 20.0)
        before_q = len(queried_ids)
        assert asyncio.run(worker.flush_redeems()) == 0
        assert "0xAUTO_SETTLE" not in strat._pending_redeem_usdc
        assert len(queried_ids) == before_q + 1

        # Next flat heartbeat now sees clean settled $136 and updates HWM to $136
        mono_now[0] += 35.0
        strat.on_time_event(hb_ev)
        assert strat._bankroll_tracker.peak_equity_usdc == pytest.approx(136.0)
    finally:
        engine.dispose()
