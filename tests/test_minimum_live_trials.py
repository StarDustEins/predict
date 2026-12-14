"""Regression checks for the scoped December BTC minimum-size live trial."""

from pathlib import Path

import pytest

from poly_mm.config import load_params
from poly_mm.har_mr_1h import NS_PER_SEC, Btc1hHarMrParams, Btc1hHarMrStateMachine
from poly_mm.intel import MarketIntelSnapshot
from poly_mm.service import build_multi_strategy_runtime, load_service_manifest
from poly_mm.sizing import compute_dynamic_sizing
from poly_mm.state_machine import BookTop, OrderIntent

ROOT = Path(__file__).resolve().parents[1] / "config" / "research"


@pytest.mark.parametrize("case", [
    "up", "down", "stale", "missing", "flow", "thin", "open", "late", "small", "clock",
])
def test_distance_entry(case):
    p = load_params(ROOT / "btc_1h_trend_distance_v2_live.json")
    start = 1_800_000_000 * NS_PER_SEC
    sm = Btc1hHarMrStateMachine(
        "test", start, start + 3600 * NS_PER_SEC, Btc1hHarMrParams.model_validate(p.har_mr_1h),
    )
    t = start + {"late": 3515, "clock": 1204}.get(case, 1205) * NS_PER_SEC
    sm.distance_anchor = None if case == "open" else 90_000
    sm.set_intel_snapshot(MarketIntelSnapshot(
        binance_ts_ns=t, dvol_ts_ns=t, spot_rv_60m_bps=6,
        dvol_1m_bps=None if case == "missing" else 6, btc_ret_5m_bps=5,
        perp_ofi_5m=0.23 if case == "flow" else 0.01,
    ))
    price = {"down": 89_400, "small": 90_010}.get(case, 90_600)
    sm.on_spot_tick(price, t - (6 if case == "stale" else 1) * NS_PER_SEC)
    sm.on_spot_tick(90_000, t)
    up = BookTop(0.92, 0.93, 10, 4 if case == "thin" else 5)
    dn = BookTop(0.07, 0.08, 10, 10)
    if case == "down":
        up, dn = dn, up
    orders = sm.on_book_update(t, up, dn)
    if case in ("up", "down"):
        (order,) = orders
        assert order.outcome.lower() == case
        assert order.shares == 5 and order.max_price == 0.94
        sm.on_taker_submitted("one", t, 5, order.intent)
        sm.on_order_rejected("one", "no orders found to match", t + 1, order.intent)
        sm.on_spot_tick(price, t + 9 * NS_PER_SEC)
        up.ask_size += 1
        assert not sm.on_book_update(t + 10 * NS_PER_SEC, up, dn)
    else:
        assert not orders


def test_live_limits_and_no_reentry_after_restart():
    m = load_service_manifest(ROOT / "live_service_btc_min_trials.json")
    total = sum(s.allocated_budget_pct or 0 for s in m.enabled_strategies if s.mode == "live")
    # The current live manifest leaves 12% unallocated in addition to the cash reserve.
    assert total == pytest.approx(.58)
    assert m.portfolio_risk.cash_reserve_pct == pytest.approx(.30)
    rt = build_multi_strategy_runtime(m, dry_run=True, tg_enabled=False)
    try:
        slots = {str(s.strategy_id): s for s in rt.slots}
        for sid, cap in (("POLY-LIVE-CREV15MV3", 0.51), ("POLY-LIVE-TD1HV2", 0.94)):
            s = slots[sid]
            assert s.mode == "live" and s.strategy.use_binance_feed
            st = s.strategy
            if sid == "POLY-LIVE-CREV15MV3":
                assert s.spec.allocated_budget_pct == pytest.approx(.04)
                assert st._persistent_v4
                sm = st._build_window_state_machine(
                    condition_id="v4", window_start_ns=0, window_end_ns=900 * NS_PER_SEC,
                )
                assert sm.params.persistent_v4 and sm.params.retry_zero_fill_v3
            st._live_realtime_mode = True
            start = st._trial_started_ns + 1
            assert st._allows_minimum_trial(start, OrderIntent.BUILD, 5, cap)
            assert not st._allows_minimum_trial(start - 2, OrderIntent.BUILD, 5, cap)
            assert not st._allows_minimum_trial(start, OrderIntent.BUILD, 6, cap)
            assert not st._allows_minimum_trial(start, OrderIntent.BUILD, 5, cap + 0.01)
            assert not st._allows_minimum_trial(start, OrderIntent.BUILD, 5, 0.19)
            for budget in (90 * s.spec.allocated_budget_pct, 5000):
                size = compute_dynamic_sizing(
                    equity_usdc=budget, free_usdc=budget, peak_equity_usdc=budget,
                    params=s.params, portfolio_risk_scale=1.5,
                )
                assert not size.pause_build and size.max_net_shares == size.clip_shares == 5
    finally:
        rt.close()
