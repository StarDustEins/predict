"""Regression tests for multi-interval Almach (15m/1h/4h/1d) and ShadowPaper P0/P1 fixes."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from nautilus_trader.model import InstrumentId, StrategyId

from poly_mm.almach_btc5m import (
    AlmachBtc5mParams,
    AlmachBtc5mRegimeTracker,
    AlmachBtc5mStateMachine,
)
from poly_mm.config import BuyOnlyMMConfig, StrategyParams, load_params
from poly_mm.har_mr_1h import Closed1mBar, HarMr1hTracker
from poly_mm.node import (
    POLYMARKET_UPDOWN_SERIES_IDS,
    build_polymarket_multi_interval_instrument_config,
)
from poly_mm.paper import ShadowPaperBuyOnlyMMStrategy
from poly_mm.pricing import RollingSubsampledVolEstimator
from poly_mm.service import SharedWarmupCoordinator
from poly_mm.state_machine import (
    BookTop,
    OrderIntent,
    PlaceMakerBid,
    PlaceTakerBuy,
    RequestMerge,
)
from poly_mm.storage import TradeStore
from poly_mm.strategy import BuyOnlyFavoriteMMStrategy, _WindowContext

RESEARCH_DIR = Path(__file__).resolve().parents[1] / "config" / "research"
_NS_PER_SEC = 1_000_000_000


def test_all_four_almach_multi_interval_paper_configs_load_and_validate() -> None:
    """All 4 new Almach Shadow Paper configs (15m/1h/4h/1d) validate cleanly."""
    specs = [
        ("btc_15m_almach_paper.json", 15, False, True, False),
        ("btc_1h_almach_paper.json", 60, True, True, False),
        ("btc_4h_almach_paper.json", 240, True, True, False),
        ("btc_1d_almach_paper.json", 1440, True, False, True),
    ]
    for fname, iv, expect_har, expect_hard_sl, expect_soft_sl in specs:
        p = load_params(RESEARCH_DIR / fname)
        assert p.symbol == "BTC"
        assert p.interval_mins == iv
        assert p.strategy_type == "almach_btc5m"
        assert p.twap_window_sec == pytest.approx(60.0)
        assert p.dynamic_sizing_enabled is False
        assert p.paper_initial_bankroll_usdc == pytest.approx(100.0)
        alm = AlmachBtc5mParams.model_validate(p.almach_btc5m)
        assert alm.interval_mins == iv
        assert alm.twap_window_sec == pytest.approx(60.0)
        assert alm.use_har_vol is expect_har
        assert alm.hard_sl_enabled is expect_hard_sl
        assert alm.soft_sl_enabled is expect_soft_sl
        assert alm.require_bs_fair_value is True


def test_matches_symbol_isolates_human_slug_1h_and_1d_from_5m_15m_4h() -> None:
    """Human-slug 1h/1d Polymarket markets NEVER leak into 5m/15m/4h BTC strategies."""
    slugs_by_interval = {
        5: "btc-updown-5m-1765152000",
        15: "btc-updown-15m-1765152000",
        60: "bitcoin-up-or-down-december-8-2pm-et",
        240: "btc-updown-4h-1765152000",
        1440: "bitcoin-up-or-down-on-december-8",
    }
    alt_1d_slug = "btc-updown-1d-1765152000"

    for iv in (5, 15, 60, 240, 1440):
        cfg = BuyOnlyMMConfig(
            spot_instrument_id=None,  # type: ignore[arg-type]
            params=StrategyParams(symbol="BTC", interval_mins=iv),
            strategy_id=StrategyId(f"POLY-MATCH-BTC{iv}"),
        )
        strat = BuyOnlyFavoriteMMStrategy(cfg, use_binance_feed=False)
        for target_iv, slug in slugs_by_interval.items():
            inst = SimpleNamespace(info={"market_slug": slug, "question": ""})
            assert strat._matches_symbol(inst) is (iv == target_iv), (
                f"interval={iv} mismatch for slug={slug}"
            )
        inst_alt_1d = SimpleNamespace(info={"market_slug": alt_1d_slug, "question": ""})
        assert strat._matches_symbol(inst_alt_1d) is (iv == 1440)


def test_node_multi_interval_btc_1d_and_4h_use_series_ids() -> None:
    """BTC 1d (1440m) maps to series_id=41 and 4h/1d single-interval routes via series_ids."""
    assert POLYMARKET_UPDOWN_SERIES_IDS[("btc", 1440)] == 41

    cfg_1d = build_polymarket_multi_interval_instrument_config([("BTC", 1440)])
    assert cfg_1d.event_slug_builder is None
    assert cfg_1d.series_ids is not None
    assert 41 in cfg_1d.series_ids

    cfg_4h = build_polymarket_multi_interval_instrument_config([("BTC", 240)])
    assert cfg_4h.event_slug_builder is None
    assert cfg_4h.series_ids is not None
    assert 10331 in cfg_4h.series_ids


def test_shadow_paper_post_only_crossing_rejected_and_merge_releases_bankroll(
    pg_dsn: str,
) -> None:
    """ShadowPaper rejects crossing Post-Only bids, isolates bankroll, and releases merged USDC."""
    store = TradeStore(pg_dsn)
    p = load_params(RESEARCH_DIR / "btc_15m_almach_paper.json")
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=None,  # type: ignore[arg-type]
        params=p,
        store=store,
        strategy_id=StrategyId("POLY-PAPER-TESTALM15M"),
    )
    strat = ShadowPaperBuyOnlyMMStrategy(cfg, use_binance_feed=True)

    # Bankroll isolation & cancel_all_orders safety
    assert strat._account_balance_pair() is None
    assert strat._allow_withdrawal_rebase() is False
    strat.cancel_all_orders(InstrumentId.from_str("TEST.POLYMARKET"))
    strat._safe_cancel_all_orders(InstrumentId.from_str("TEST.POLYMARKET"))

    # Create active window context with crossing book (bid=0.90 >= best_ask=0.90)
    t0 = 1_765_152_000 * _NS_PER_SEC
    sm = strat._create_state_machine(
        condition_id="0xshadow_po_test",
        window_start_ns=t0,
        window_end_ns=t0 + 900 * _NS_PER_SEC,
    )
    ctx = _WindowContext(
        condition_id="0xshadow_po_test",
        up_instrument_id=InstrumentId.from_str("UP-TOKEN.POLYMARKET"),
        down_instrument_id=InstrumentId.from_str("DN-TOKEN.POLYMARKET"),
        sm=sm,
        book_up=BookTop(bid=0.89, ask=0.90, bid_size=100.0, ask_size=100.0),
        book_dn=BookTop(bid=0.10, ask=0.11, bid_size=100.0, ask_size=100.0),
    )
    strat._windows[ctx.condition_id] = ctx

    # Submit crossing Post-Only Maker bid -> must be rejected on arrival, NOT filled at 0% fee
    t_sub = t0 + 350 * _NS_PER_SEC
    strat._execute_actions(
        ctx,
        [
            PlaceMakerBid(
                outcome="Up",
                price=0.90,
                size=5.0,
                intent=OrderIntent.BUILD,
            )
        ],
        ts_ns=t_sub,
    )
    assert len(strat._shadow_orders) == 1
    strat._step_shadow_orders(t_sub + 1 * _NS_PER_SEC)
    assert len(strat._shadow_orders) == 0
    assert sm.maker_fills == 0
    assert sm.up_shares == 0.0
    assert ctx.reject_backoff_until_ns > t_sub
    assert ctx.consecutive_po_rejects == 1
    assert strat._rejected_post_only_count == 1

    # Merged shares must reduce _shadow_locked_usdc() so virtual bankroll recycles
    sm.up_shares = 5.0
    sm.dn_shares = 5.0
    strat._shadow_window_cost[ctx.condition_id] = 4.4
    assert strat._shadow_locked_usdc() == pytest.approx(4.4)
    sm.merged_shares = 5.0
    assert strat._shadow_locked_usdc() == pytest.approx(0.0)


def test_almach_multi_interval_har_bs_5m_vel_sl_and_1d_maker_only() -> None:
    """Almach SM supports HAR-BS + RV floor, 5m velocity SL, 100% Maker 1d, and dual_band MERGE."""
    # 1. Seed HarMr1hTracker with 120 realistic 1m bars
    har = HarMr1hTracker()
    base_ms = 1_765_144_800_000
    bars = [
        Closed1mBar(
            open_ms=base_ms + i * 60_000,
            open=90_000.0 + (i % 5 - 2) * 15.0,
            high=90_040.0 + (i % 5 - 2) * 15.0,
            low=89_960.0 + (i % 5 - 2) * 15.0,
            close=90_000.0 + ((i + 1) % 5 - 2) * 15.0,
            volume=10.0,
            taker_buy_base=5.0,
        )
        for i in range(120)
    ]
    assert har.seed_closed_1m_bars(bars) == 120

    # 2. BTC 1d (hard_sl_enabled=False, soft_sl_enabled=True, use_har_vol=True)
    p_1d = AlmachBtc5mParams.model_validate(
        load_params(RESEARCH_DIR / "btc_1d_almach_paper.json").almach_btc5m
    )
    t0 = 1_765_152_000 * _NS_PER_SEC
    t_end = t0 + 86_400 * _NS_PER_SEC
    sm_1d = AlmachBtc5mStateMachine(
        condition_id="0xtest_1d",
        params=p_1d,
        window_start_ns=t0,
        window_end_ns=t_end,
        regime_tracker=AlmachBtc5mRegimeTracker(),
        har_tracker=har,
    )
    # Feed spot open anchor + verify HAR-BS fair probability is computed
    sm_1d.on_spot_tick(90_000.0, t0 + 2 * _NS_PER_SEC)
    sm_1d.on_spot_tick(90_500.0, t0 + 2_000 * _NS_PER_SEC)
    book_up = BookTop(bid=0.74, ask=0.76, bid_size=50.0, ask_size=50.0)
    book_dn = BookTop(bid=0.24, ask=0.26, bid_size=50.0, ask_size=50.0)
    sm_1d.decide(t0 + 2_000 * _NS_PER_SEC, book_up, book_dn)
    assert sm_1d.last_p_twap_bs_up is not None
    assert 0.50 < sm_1d.last_p_twap_bs_up < 1.0

    # Simulate Up fill at 0.74, then deep crash: hard_sl_enabled=False must NEVER emit Taker SL
    sm_1d.on_fill("Up", 5.0, 0.74, False, t0 + 2_005 * _NS_PER_SEC, intent=OrderIntent.BUILD)
    sm_1d.on_spot_tick(88_000.0, t0 + 4_000 * _NS_PER_SEC)
    crash_up = BookTop(bid=0.20, ask=0.22, bid_size=50.0, ask_size=50.0)
    crash_dn = BookTop(bid=0.78, ask=0.80, bid_size=50.0, ask_size=50.0)
    acts = sm_1d.decide(t0 + 4_000 * _NS_PER_SEC, crash_up, crash_dn)
    assert not any(isinstance(a, PlaceTakerBuy) for a in acts)
    assert any(
        isinstance(a, PlaceMakerBid) and a.intent == OrderIntent.SOFT_SL and a.outcome == "Down"
        for a in acts
    )

    # 3. Verify 5m-velocity spot ring retains >65s history when hard_sl_vel_lookback_sec=300
    p_1h = AlmachBtc5mParams.model_validate(
        load_params(RESEARCH_DIR / "btc_1h_almach_paper.json").almach_btc5m
    )
    sm_1h = AlmachBtc5mStateMachine(
        condition_id="0xtest_1h",
        params=p_1h,
        window_start_ns=t0,
        window_end_ns=t0 + 3600 * _NS_PER_SEC,
        har_tracker=har,
    )
    for sec in range(0, 360, 10):
        sm_1h.on_spot_tick(90_000.0 - sec * 1.0, t0 + sec * _NS_PER_SEC)
    vel_300 = sm_1h._spot_return_bps(t0 + 350 * _NS_PER_SEC, 300.0)
    assert vel_300 is not None
    assert vel_300 < -30.0  # ~300 USD / 90_000 = -33.3 bps over 300s

    # 4. Verify dual_band on_merge_confirmed() race fix + multi_cycle_merge_release
    p_15m = AlmachBtc5mParams.model_validate(
        load_params(RESEARCH_DIR / "btc_15m_almach_paper.json").almach_btc5m
    )
    sm_15m = AlmachBtc5mStateMachine(
        condition_id="0xtest_15m",
        params=p_15m,
        window_start_ns=t0,
        window_end_ns=t0 + 900 * _NS_PER_SEC,
    )
    sm_15m.on_spot_tick(90_000.0, t0 + 1 * _NS_PER_SEC)
    sm_15m.window_mode = "mode_b"
    sm_15m.on_fill("Up", 5.0, 0.40, False, t0 + 50 * _NS_PER_SEC, intent=OrderIntent.BUILD)
    sm_15m.on_fill("Down", 5.0, 0.48, False, t0 + 90 * _NS_PER_SEC, intent=OrderIntent.TP_LOCK)
    m_act = sm_15m.check_merge(t0 + 100 * _NS_PER_SEC)
    assert isinstance(m_act, RequestMerge)
    # Simulate window_mode flipping to mode_a before on_merge_confirmed arrives 2.5s later
    sm_15m.window_mode = "mode_a"
    sm_15m.on_merge_confirmed(5.0)
    assert sm_15m.risk_increasing_cost_usdc == pytest.approx(0.0)
    assert sm_15m.up_min_fill_px == pytest.approx(1.0)
    assert sm_15m.mode_b_pair_cycles == 1
    assert sm_15m.mode_a_tp_cycles == 0

    # 5. Verify require_bs_fair_value + max_open_anchor_lag_sec fails closed on late anchor
    sm_late = AlmachBtc5mStateMachine(
        condition_id="0xtest_late",
        params=p_15m,
        window_start_ns=t0,
        window_end_ns=t0 + 900 * _NS_PER_SEC,
    )
    # First spot arrives 30s late (> max_open_anchor_lag_sec=10s) -> spot_open stays None
    sm_late.on_spot_tick(90_000.0, t0 + 30 * _NS_PER_SEC)
    assert sm_late.spot_open is None
    late_acts = sm_late.decide(
        t0 + 400 * _NS_PER_SEC,
        BookTop(bid=0.90, ask=0.91, bid_size=50.0, ask_size=50.0),
        BookTop(bid=0.09, ask=0.10, bid_size=50.0, ask_size=50.0),
    )
    assert late_acts == []


def test_shared_warmup_coordinator_seeds_vol_estimators() -> None:
    """SharedWarmupCoordinator seeds registered RollingSubsampledVolEstimator from 1m bars."""
    est = RollingSubsampledVolEstimator(
        default_sigma_1m_bps=12.0,
        lookback_sec=3600.0,
        sample_sec=60.0,
        iv_scale=1.0,
    )
    coord = SharedWarmupCoordinator()
    coord.register(StrategyParams(symbol="BTC", interval_mins=60), vol_estimator=est)
    base_ms = 1_765_144_800_000
    bars = [
        Closed1mBar(
            open_ms=base_ms + i * 60_000,
            open=90_000.0,
            high=90_100.0,
            low=89_900.0,
            close=90_000.0 + (20.0 if i % 2 == 0 else -20.0),
            volume=10.0,
            taker_buy_base=5.0,
        )
        for i in range(20)
    ]
    seeded = coord._seed_vol_estimators("BTC", bars)
    assert seeded == 20
    assert est.sample_count >= 15


def test_almach_5m_live_is_phase1_pure_mode_a_and_dual_band_resting_order_no_fallthrough() -> None:
    """Live 5m stays pure Mode A (no Mode B falling-knife); dual_band owns resting Mode B orders."""
    p_5m = load_params(RESEARCH_DIR / "btc_5m_almach_live.json")
    alm_5m = AlmachBtc5mParams.model_validate(p_5m.almach_btc5m)
    assert alm_5m.regime_mode == "mode_a"
    assert alm_5m.mode_b_enabled is False
    assert alm_5m.hard_sl_enabled is True
    assert alm_5m.hard_sl_opp_price == pytest.approx(0.48)

    # Resting Mode B order in dual_band during t < mode_a_start_sec must NOT be cancelled
    # by Mode A's early_open_toxicity_guard on momentary spread flicker.
    p_15m = AlmachBtc5mParams.model_validate(
        load_params(RESEARCH_DIR / "btc_15m_almach_paper.json").almach_btc5m
    )
    t0 = 1_765_152_000 * _NS_PER_SEC
    sm = AlmachBtc5mStateMachine(
        condition_id="0xdual_band_no_fallthrough",
        params=p_15m,
        window_start_ns=t0,
        window_end_ns=t0 + 900 * _NS_PER_SEC,
    )
    sm.on_spot_tick(90_000.0, t0 + 1 * _NS_PER_SEC)
    sm.on_spot_tick(89_920.0, t0 + 40 * _NS_PER_SEC)
    # Book: Up is underdog @ 0.36/0.37 (tight spread <= 0.04, t=40s < mode_a_start_sec=300s)
    acts1 = sm.decide(
        t0 + 40 * _NS_PER_SEC,
        BookTop(bid=0.36, ask=0.37, bid_size=50.0, ask_size=50.0),
        BookTop(bid=0.63, ask=0.64, bid_size=50.0, ask_size=50.0),
    )
    assert any(isinstance(a, PlaceMakerBid) and a.outcome == "Up" for a in acts1)
    sm.on_order_acked("mb-ord-1", "Up", 0.36, 5.0, OrderIntent.BUILD, t0 + 40 * _NS_PER_SEC)

    # Next tick: momentary spread widens to 0.05 (> max_book_spread=0.04) -> must NOT cancel!
    acts2 = sm.decide(
        t0 + 41 * _NS_PER_SEC,
        BookTop(bid=0.36, ask=0.41, bid_size=50.0, ask_size=50.0),
        BookTop(bid=0.59, ask=0.64, bid_size=50.0, ask_size=50.0),
    )
    assert acts2 == []
    assert sm.blocked_by_reason.get("early_open_toxicity_guard", 0) == 0

