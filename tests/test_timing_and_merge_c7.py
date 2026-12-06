"""Deterministic unit tests for Wave 2 C7 timing, taker dust TP_LOCK, and M3-BUG-1..4."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import pytest
from nautilus_trader.model import ClientOrderId, Currency, LiquiditySide, Money, Price, Quantity

from poly_mm.config import StrategyParams, load_params
from poly_mm.merge_worker import BatchMergeRedeemWorker, DryRunRelayerBackend
from poly_mm.state_machine import (
    BookTop,
    CancelOrder,
    OrderIntent,
    PlaceMakerBid,
    PlaceTakerBuy,
    RequestMerge,
    WindowPhase,
    WindowStateMachine,
)
from tests.test_live_hardening_c6 import (
    CONFIG_DIR,
    NS_PER_MS,
    NS_PER_SEC,
    W_END,
    W_START,
    _build_registered_strategy,
    _make_sm,
)


def _make_fake_fill(
    inst_id: Any,
    cid: str,
    qty: float,
    price: float,
    ts_ns: int,
    *,
    is_taker: bool = True,
    fee: float = 0.0,
) -> SimpleNamespace:
    usdc = Currency.from_str("USDC")
    return SimpleNamespace(
        client_order_id=ClientOrderId(cid),
        instrument_id=inst_id,
        liquidity_side=LiquiditySide.TAKER if is_taker else LiquiditySide.MAKER,
        commission=Money(fee, usdc) if fee > 0.0 else None,
        ts_event=ts_ns,
        last_qty=Quantity.from_str(f"{qty:.4f}"),
        last_px=Price.from_str(f"{price:.4f}"),
    )


# ======================================================================
# 1. C7 Early Conviction Floor
# ======================================================================


def test_c7_early_conviction_floor() -> None:
    params = StrategyParams(
        min_open_sec=12.0,
        min_fair_prob=0.54,
        early_min_fair_sec=30.0,
        early_min_fair_prob=0.65,
        max_fair_overpay=0.0,
        max_delta_cents_per_bp=0.0,
    )
    sm = WindowStateMachine("0xEARLY", W_START, W_END, params)
    sm.on_spot_tick(100_000.0, W_START)

    # At t_rel=15s (< 30s), +10bp gives p_fair ~ 0.60 (> 0.54, < 0.65) -> blocked!
    t15 = W_START + 15 * NS_PER_SEC
    sm.on_spot_tick(100_100.0, t15)
    p_up_15, _ = sm._fair_probs(t15)
    assert 0.55 < p_up_15 < 0.64

    book_up_60 = BookTop(bid=0.57, ask=0.58)
    book_dn_60 = BookTop(bid=0.42, ask=0.43)
    acts_blocked = sm.on_book_update(t15, book_up_60, book_dn_60)
    assert not any(isinstance(a, PlaceMakerBid) for a in acts_blocked)
    assert sm.blocked_by_reason.get("early_fair_prob_low", 0) >= 1

    # At t_rel=16s (< 30s), +22bp gives p_fair > 0.65 -> allowed!
    t16 = W_START + 16 * NS_PER_SEC
    sm.on_spot_tick(100_220.0, t16)
    p_up_16, _ = sm._fair_probs(t16)
    assert p_up_16 >= 0.66
    book_up_70 = BookTop(bid=0.64, ask=0.65)
    book_dn_70 = BookTop(bid=0.35, ask=0.36)
    acts_high = sm.on_book_update(t16, book_up_70, book_dn_70)
    assert any(isinstance(a, PlaceMakerBid) and a.intent == OrderIntent.BUILD for a in acts_high)

    # At t_rel=30s (>= 30s), p_fair ~ 0.60 is now allowed by base min_fair_prob=0.54
    t30 = W_START + 30 * NS_PER_SEC
    sm.on_spot_tick(100_100.0, t30)
    p_up_30, _ = sm._fair_probs(t30)
    assert 0.55 < p_up_30 < 0.64
    acts_after = sm.on_book_update(t30, book_up_60, book_dn_60)
    assert any(isinstance(a, PlaceMakerBid) and a.intent == OrderIntent.BUILD for a in acts_after)

    # Disabled when early_min_fair_sec == 0.0 -> t_rel=15s with p_fair ~ 0.60 is allowed
    sm_off = _make_sm(
        min_open_sec=12.0,
        min_fair_prob=0.54,
        early_min_fair_sec=0.0,
        early_min_fair_prob=0.65,
        max_fair_overpay=0.0,
        max_delta_cents_per_bp=0.0,
    )
    sm_off.on_spot_tick(100_000.0, W_START)
    sm_off.on_spot_tick(100_100.0, t15)
    acts_off = sm_off.on_book_update(t15, book_up_60, book_dn_60)
    assert any(isinstance(a, PlaceMakerBid) and a.intent == OrderIntent.BUILD for a in acts_off)


# ======================================================================
# 2. C7 Anti-Falling-Knife Submit-vs-Cancel Hysteresis
# ======================================================================


def test_c7_anti_falling_knife_submit_vs_cancel_hysteresis() -> None:
    sm = _make_sm(
        min_open_sec=8.0,
        entry_min_signed_30s_bps=0.0,
        entry_signed_30s_cancel_hyst_bps=0.5,
        max_fair_overpay=0.0,
        max_delta_cents_per_bp=0.0,
        cancel_on_move_enabled=False,
    )
    sm.on_spot_tick(100_000.0, W_START)
    # Build positive 30s baseline: 100_400 at t=15s, 100_420 at t=45s (+2bp)
    sm.on_spot_tick(100_400.0, W_START + 15 * NS_PER_SEC)
    sm.on_spot_tick(100_400.0, W_START + 16 * NS_PER_SEC)
    sm.on_spot_tick(100_400.0, W_START + 17 * NS_PER_SEC)
    sm.on_spot_tick(100_420.0, W_START + 45 * NS_PER_SEC)

    book_up = BookTop(bid=0.65, ask=0.66)
    book_dn = BookTop(bid=0.34, ask=0.35)
    acts_sub = sm.on_book_update(W_START + 45 * NS_PER_SEC, book_up, book_dn)
    bids = [a for a in acts_sub if isinstance(a, PlaceMakerBid)]
    assert len(bids) == 1
    sm.on_order_acked(
        "O-HYST-1",
        "Up",
        bids[0].price,
        bids[0].size,
        OrderIntent.BUILD,
        W_START + 45 * NS_PER_SEC,
    )

    # Dip to -0.3bp over 30s (inside 0.5bp deadband): resting BUILD MUST stay alive
    t46 = W_START + 46 * NS_PER_SEC
    sm.on_spot_tick(100_397.0, t46)  # (100397 - 100400) / 100400 * 1e4 = -0.2988 bps
    assert -0.5 < sm.shock_monitor.ret_30s_bps < 0.0
    acts_hold = sm.on_book_update(t46, book_up, book_dn)
    assert not any(isinstance(a, CancelOrder) for a in acts_hold)
    assert sm.active_order is not None

    # Dip to -0.6bp over 30s (breaches -0.5bp cancel floor): resting BUILD MUST cancel
    t47 = W_START + 47 * NS_PER_SEC
    sm.on_spot_tick(100_394.0, t47)  # (100394 - 100400) / 100400 * 1e4 = -0.5976 bps
    assert sm.shock_monitor.ret_30s_bps < -0.5
    acts_cancel = sm.on_book_update(t47, book_up, book_dn)
    cancels = [a for a in acts_cancel if isinstance(a, CancelOrder)]
    assert len(cancels) == 1
    assert cancels[0].reason == "anti_falling_knife"

    # Once flat/no active order, a new submit at -0.3bp is STILL blocked by strict 0.0bp floor
    sm.on_order_canceled("O-HYST-1")
    t48 = W_START + 48 * NS_PER_SEC
    sm.on_spot_tick(100_397.0, t48)
    assert -0.5 < sm.shock_monitor.ret_30s_bps < 0.0
    acts_new = sm.on_book_update(t48, book_up, book_dn)
    assert not any(isinstance(a, PlaceMakerBid) for a in acts_new)
    assert sm.blocked_by_reason.get("anti_falling_knife", 0) >= 2


# ======================================================================
# 3. C7 Notional-Gated IOC Taker Dust TP_LOCK & tp_max_opp_price=0.0
# ======================================================================


def test_c7_notional_gated_ioc_taker_dust_tp_lock() -> None:
    params = StrategyParams(
        min_open_sec=12.0,
        tp_max_opp_price=0.0,
        tp_dust_opp_price=0.02,
        tp_dust_min_margin_cents=0.04,
        tp_min_tau_sec=30.0,
        tp_taker_max_ask=0.02,
        tp_taker_min_notional_usdc=1.02,
        max_fair_overpay=0.0,
    )
    t_eval = W_START + 180 * NS_PER_SEC  # tau = 120s >= 30s

    # Case A: tp_max_opp_price=0.0 cleanly disables passive TP at 0.05-0.08
    sm_a = WindowStateMachine("0xTP_A", W_START, W_END, params)
    sm_a.on_spot_tick(100_000.0, W_START)
    sm_a.on_spot_tick(100_600.0, t_eval)
    sm_a.on_fill("Up", 20.0, 0.70, is_taker=False, ts_ns=W_START + 30 * NS_PER_SEC)
    acts_a = sm_a.on_book_update(
        t_eval,
        BookTop(bid=0.93, ask=0.94),
        BookTop(bid=0.06, ask=0.07),
    )
    assert not any(
        isinstance(a, (PlaceMakerBid, PlaceTakerBuy)) and a.intent == OrderIntent.TP_LOCK
        for a in acts_a
    )

    # Case B: opp_ask=0.02, 16 sh -> notional $0.32 < $1.02 -> fallback to passive maker TP_LOCK
    sm_b = WindowStateMachine("0xTP_B", W_START, W_END, params)
    sm_b.on_spot_tick(100_000.0, W_START)
    sm_b.on_spot_tick(100_800.0, t_eval)
    sm_b.on_fill("Up", 16.0, 0.70, is_taker=False, ts_ns=W_START + 30 * NS_PER_SEC)
    acts_b = sm_b.on_book_update(
        t_eval,
        BookTop(bid=0.98, ask=0.99),
        BookTop(bid=0.01, ask=0.02),
    )
    assert not any(isinstance(a, PlaceTakerBuy) for a in acts_b)
    maker_tps = [
        a for a in acts_b if isinstance(a, PlaceMakerBid) and a.intent == OrderIntent.TP_LOCK
    ]
    assert len(maker_tps) == 1
    assert maker_tps[0].outcome == "Down"
    assert maker_tps[0].price == pytest.approx(0.01)
    assert maker_tps[0].size == pytest.approx(16.0)

    # Case C: opp_ask=0.02, 60 sh -> notional $1.20 >= $1.02 -> IOC PlaceTakerBuy(TP_LOCK)
    sm_c = WindowStateMachine("0xTP_C", W_START, W_END, params)
    sm_c.on_spot_tick(100_000.0, W_START)
    sm_c.on_spot_tick(100_800.0, t_eval)
    sm_c.on_fill("Up", 60.0, 0.70, is_taker=False, ts_ns=W_START + 30 * NS_PER_SEC)
    acts_c = sm_c.on_book_update(
        t_eval,
        BookTop(bid=0.98, ask=0.99),
        BookTop(bid=0.01, ask=0.02),
    )
    taker_tps = [
        a for a in acts_c if isinstance(a, PlaceTakerBuy) and a.intent == OrderIntent.TP_LOCK
    ]
    assert len(taker_tps) == 1
    assert taker_tps[0].outcome == "Down"
    assert taker_tps[0].shares == pytest.approx(60.0)
    assert taker_tps[0].max_price == pytest.approx(0.02)
    assert sm_c.phase == WindowPhase.TP_LOCKING

    # Case D: taker_inflight dedup prevents duplicate taker or maker TP while IOC is in flight
    sm_c.on_taker_submitted("T-TP-1", t_eval, shares=60.0)
    acts_d = sm_c.on_book_update(
        t_eval + 500 * NS_PER_MS,
        BookTop(bid=0.98, ask=0.99),
        BookTop(bid=0.01, ask=0.02),
    )
    assert not any(isinstance(a, (PlaceTakerBuy, PlaceMakerBid)) for a in acts_d)

    # Case E: Resting maker TP_LOCK on opp is canceled first without double-buying
    sm_e = WindowStateMachine("0xTP_E", W_START, W_END, params)
    sm_e.on_spot_tick(100_000.0, W_START)
    sm_e.on_spot_tick(100_800.0, t_eval)
    sm_e.on_fill("Up", 60.0, 0.70, is_taker=False, ts_ns=W_START + 30 * NS_PER_SEC)
    sm_e.on_order_acked("M-TP-1", "Down", 0.01, 60.0, OrderIntent.TP_LOCK, t_eval - NS_PER_SEC)
    acts_e1 = sm_e.on_book_update(
        t_eval,
        BookTop(bid=0.98, ask=0.99),
        BookTop(bid=0.01, ask=0.02),
    )
    assert any(isinstance(a, CancelOrder) and a.reason == "tp_taker_lock" for a in acts_e1)
    assert not any(isinstance(a, PlaceTakerBuy) for a in acts_e1)

    sm_e.on_order_canceled("M-TP-1")
    acts_e2 = sm_e.on_book_update(
        t_eval + 100 * NS_PER_MS,
        BookTop(bid=0.98, ask=0.99),
        BookTop(bid=0.01, ask=0.02),
    )
    assert any(
        isinstance(a, PlaceTakerBuy)
        and a.intent == OrderIntent.TP_LOCK
        and a.shares == pytest.approx(60.0)
        for a in acts_e2
    )


# ======================================================================
# 4. M3-BUG-1: Unsettled HARD_SL Fill Spend Prevents Phantom Credit
# ======================================================================


def test_m3_bug1_hard_sl_fill_and_merge_zero_phantom_credit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params = StrategyParams(dynamic_sizing_enabled=True, min_merge_shares=1.0)
    merges: list[tuple[str, float]] = []
    engine, strat, ctx, _up_inst, dn_inst, _sub, _can = _build_registered_strategy(
        monkeypatch,
        params,
        cond_id="0xM3BUG1",
        strategy_id_str="BUY-ONLY-M3B1",
        merge_cb=lambda c, s: merges.append((c, s)),
    )
    try:
        acct_free = [88.94]
        monkeypatch.setattr(strat, "_account_balance_pair", lambda: (acct_free[0], acct_free[0]))
        # Seed baseline _last_reported_acct_free = 88.94
        assert strat._free_collateral() == pytest.approx(88.94)

        # Already holding 18 sh Up (earlier fill already reflected in $88.94)
        ctx.sm.on_fill("Up", 18.0, 0.65, is_taker=False, ts_ns=W_START + 20 * NS_PER_SEC)

        # HARD_SL fills 18 sh Down @ 0.8689 ($15.6402) BEFORE AccountState updates from $88.94!
        t_sl = W_START + 80 * NS_PER_SEC
        strat._order_to_window["O-HARD-SL"] = ("0xM3BUG1", OrderIntent.HARD_SL)
        fill_ev = _make_fake_fill(dn_inst.id, "O-HARD-SL", 18.0, 0.8689, t_sl, is_taker=True)
        strat.on_order_filled(fill_ev)

        assert merges == [("0xM3BUG1", 18.0)]
        assert strat._unsettled_fill_spend == pytest.approx(18.0 * 0.8689, abs=1e-4)
        # Snapshot adjusted by unsettled fill spend -> $73.30 (not stale $88.94!)
        assert strat._merge_enqueue_acct_free["0xM3BUG1"] == pytest.approx(
            88.94 - 18.0 * 0.8689, abs=1e-4
        )

        # AccountState settles both -$15.6402 and +$18.00 -> $91.2998 (~$91.30)
        acct_free[0] = 88.94 - 18.0 * 0.8689 + 18.0
        strat.confirm_merge("0xM3BUG1", 18.0)

        # ZERO phantom _recycled_cash_credit!
        assert strat._recycled_cash_credit == pytest.approx(0.0, abs=1e-4)
        assert strat._unsettled_fill_spend == pytest.approx(0.0)
        assert strat._free_collateral() == pytest.approx(acct_free[0], abs=1e-4)
    finally:
        engine.dispose()


# ======================================================================
# 5. M3-BUG-2: Zero Stranded Matched Dust in _check_merge
# ======================================================================


def test_m3_bug2_tail_chunk_coalesces_into_pending_merge() -> None:
    sm = _make_sm(min_merge_shares=1.0, merge_poll_sec=3.0)
    t1 = W_START + 40 * NS_PER_SEC
    sm.on_fill("Up", 18.0, 0.65, is_taker=False, ts_ns=t1)
    sm.on_fill("Down", 17.73, 0.30, is_taker=True, ts_ns=t1 + 10 * NS_PER_MS)

    req1 = sm.check_merge(t1 + 10 * NS_PER_MS)
    assert req1 == RequestMerge(condition_id="0xTEST", matched_shares=pytest.approx(17.73))
    assert sm.pending_merge_shares == pytest.approx(17.73)

    # 50ms later (< 3.0s poll_sec), sub-min_merge_shares tail 0.27 sh arrives -> MUST coalesce!
    sm.on_fill("Down", 0.27, 0.30, is_taker=True, ts_ns=t1 + 60 * NS_PER_MS)
    req2 = sm.check_merge(t1 + 60 * NS_PER_MS)
    assert req2 is not None
    assert req2.matched_shares == pytest.approx(18.0)
    assert sm.pending_merge_shares == pytest.approx(18.0)

    # No spurious re-emit when unrequested == 0 and poll_sec not elapsed
    assert sm.check_merge(t1 + 100 * NS_PER_MS) is None

    sm.on_merge_confirmed(18.0)
    assert sm.up_shares == 0.0
    assert sm.dn_shares == 0.0
    assert sm.pending_merge_shares == 0.0


# ======================================================================
# 6. M3-BUG-3: Per-condition_id Merge Settle/Coalesce Debounce
# ======================================================================


async def test_m3_bug3_per_cid_merge_settle_debounce(monkeypatch: pytest.MonkeyPatch) -> None:
    mono_now = [100.0]
    monkeypatch.setattr("poly_mm.merge_worker.time.monotonic", lambda: mono_now[0])

    backend = DryRunRelayerBackend()
    worker = BatchMergeRedeemWorker(
        backend=backend,
        min_merge_shares=1.0,
        merge_poll_sec=30.0,
        merge_settle_debounce_sec=2.5,
    )

    worker.enqueue_merge("0xA", 17.73)
    worker.enqueue_merge("0xB", 10.0)

    # At t=101.0 (1.0s < 2.5s): neither condition is mature
    mono_now[0] = 101.0
    assert await worker.flush_merges() == 0
    assert backend.merge_history == []

    # At t=102.0: tail chunk updates 0xA -> resets 0xA debounce timer to 102.0 (0xB stays at 100.0)
    mono_now[0] = 102.0
    worker.enqueue_merge("0xA", 18.00)

    # At t=103.0: 0xB is mature (3.0s >= 2.5s), 0xA is NOT (1.0s < 2.5s)
    mono_now[0] = 103.0
    assert await worker.flush_merges() == 1
    assert backend.merge_history == [{"0xB": 10.0}]
    assert worker.pending_merges() == {"0xA": 18.00}

    # At t=104.5: 0xA is now mature (2.5s since 102.0) -> flushes full coalesced 18.00 sh!
    mono_now[0] = 104.5
    assert await worker.flush_merges() == 1
    assert backend.merge_history == [{"0xB": 10.0}, {"0xA": 18.00}]
    assert worker.pending_merges() == {}


async def test_m3_bug3_poll_loop_flushes_promptly_after_debounce() -> None:
    backend = DryRunRelayerBackend()
    worker = BatchMergeRedeemWorker(
        backend=backend,
        min_merge_shares=1.0,
        merge_poll_sec=30.0,
        redeem_poll_sec=300.0,
        merge_settle_debounce_sec=0.20,
    )
    await worker.start()
    try:
        t0 = time.monotonic()
        worker.enqueue_merge("0xBURST", 17.73)
        await asyncio.sleep(0.05)
        worker.enqueue_merge("0xBURST", 18.00)

        for _ in range(60):
            if worker.stats.merge_batches >= 1:
                break
            await asyncio.sleep(0.05)
        elapsed = time.monotonic() - t0

        assert worker.stats.merge_batches == 1
        assert backend.merge_history == [{"0xBURST": 18.00}]
        assert 0.20 <= elapsed < 2.0
    finally:
        await worker.stop()


# ======================================================================
# 7. M3-BUG-4: Post-Expiry Redeem Grace Delay & INFO Log on Auto-Settled
# ======================================================================


async def test_m3_bug4_redeem_grace_delay_and_info_log(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    mono_now = [1000.0]
    monkeypatch.setattr("poly_mm.merge_worker.time.monotonic", lambda: mono_now[0])

    backend = DryRunRelayerBackend()
    worker = BatchMergeRedeemWorker(
        backend=backend,
        min_redeem_usdc=1.0,
        redeem_grace_sec=120.0,
    )

    worker.enqueue_redeem("0xWIN1", 25.0)
    # Within grace period -> deferred
    mono_now[0] = 1060.0
    assert await worker.flush_redeems() == 0
    mono_now[0] = 1119.0
    assert await worker.flush_redeems() == 0
    assert backend.redeem_history == []

    # force=True flushes immediately despite grace period
    assert await worker.flush_redeems(force=True) == 1
    assert backend.redeem_history == [["0xWIN1"]]

    # Normal flush executes once redeem_grace_sec elapses
    mono_now[0] = 1200.0
    worker.enqueue_redeem("0xWIN2", 30.0)
    mono_now[0] = 1320.0
    assert await worker.flush_redeems() == 1
    assert backend.redeem_history == [["0xWIN1"], ["0xWIN2"]]

    # Auto-settled zero-balance redeem after grace logs at INFO, not WARNING
    class _AutoSettledBackend:
        async def merge_batch(self, requests: dict[str, float]) -> str | None:
            return None

        async def redeem_batch(self, condition_ids: Sequence[str]) -> str | None:
            raise RuntimeError("no balance to redeem")

    worker_auto = BatchMergeRedeemWorker(
        backend=_AutoSettledBackend(),
        min_redeem_usdc=1.0,
        redeem_grace_sec=120.0,
    )
    mono_now[0] = 2000.0
    worker_auto.enqueue_redeem("0xAUTO", 18.0)
    mono_now[0] = 2121.0
    with caplog.at_level(logging.INFO, logger="poly_mm.merge_worker"):
        assert await worker_auto.flush_redeems() == 0
    assert worker_auto.stats.empty_dropped == 1
    assert worker_auto.pending_redeems() == {}
    assert not any(rec.levelno >= logging.WARNING for rec in caplog.records)
    assert any(rec.levelno == logging.INFO for rec in caplog.records)


# ======================================================================
# 8. Production Config & Backward-Compatible Static Config Validation
# ======================================================================


def test_c7_production_btc_config_and_zero_regression_static_configs() -> None:
    btc = load_params(CONFIG_DIR / "btc_5m_compounding_ma_merge.json")
    assert btc.min_open_sec == pytest.approx(12.0)
    assert btc.entry_cutoff_sec == pytest.approx(30.0)
    assert btc.entry_cutoff_pct == pytest.approx(0.9)
    assert btc.early_ramp_override_fair_prob == pytest.approx(1.0)
    assert btc.ma_wall_caution_atr == pytest.approx(0.0)
    assert btc.ma5_5m_max_counter_trend_atr == pytest.approx(2.5)
    assert btc.early_min_fair_sec == pytest.approx(30.0)
    assert btc.early_min_fair_prob == pytest.approx(0.65)
    assert btc.entry_signed_30s_cancel_hyst_bps == pytest.approx(0.5)
    assert btc.tp_max_opp_price == pytest.approx(0.0)
    assert btc.tp_dust_opp_price == pytest.approx(0.02)
    assert btc.tp_dust_min_margin_cents == pytest.approx(0.04)
    assert btc.tp_min_tau_sec == pytest.approx(30.0)
    assert btc.tp_taker_max_ask == pytest.approx(0.02)
    assert btc.tp_taker_min_notional_usdc == pytest.approx(1.02)
    assert btc.merge_settle_debounce_sec == pytest.approx(2.5)
    assert btc.redeem_grace_sec == pytest.approx(120.0)
    assert btc.redeem_poll_sec == pytest.approx(60.0)

    # All other legacy favorite_mm configs load cleanly with opt-in C7 fields disabled by default
    other_configs = sorted(
        p
        for p in CONFIG_DIR.glob("*.json")
        if p.name != "btc_5m_compounding_ma_merge.json"
        and load_params(p).strategy_type == "favorite_mm"
    )
    assert len(other_configs) == 16
    for cfg_path in other_configs:
        p = load_params(cfg_path)
        assert p.early_min_fair_sec == 0.0, cfg_path.name
        assert p.early_min_fair_prob == 0.0, cfg_path.name
        assert p.entry_signed_30s_cancel_hyst_bps == 0.0, cfg_path.name
        assert p.tp_taker_max_ask == 0.0, cfg_path.name
        assert p.ma5_5m_max_counter_trend_atr == 0.0, cfg_path.name
