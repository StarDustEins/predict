"""Regression tests for the 2026-12-08 P0 live forensic bugfixes."""

from __future__ import annotations

from pathlib import Path

import pytest

from poly_mm.almach_btc5m import AlmachBtc5mParams, AlmachBtc5mStateMachine
from poly_mm.config import load_params
from poly_mm.har_mr_1h import Btc1hHarMrParams, Btc1hHarMrStateMachine, HarMr1hTracker
from poly_mm.pure_mm import PurePolyParams, PurePolyStateMachine
from poly_mm.state_machine import BookTop, OrderIntent, PlaceTakerBuy

NS_PER_SEC = 1_000_000_000
REPO_ROOT = Path(__file__).resolve().parents[1]


def test_har_mr_1h_enforces_entry_min_price_blocks_sub_floor_ask() -> None:
    """HAR-1h/4h must block asks below entry_min_price even when p_fair exceeds p_min."""
    w_start_sec = 1_796_724_000  # 10:00 UTC (non-funding hour)
    w_start_ns = w_start_sec * NS_PER_SEC
    w_end_ns = (w_start_sec + 3600) * NS_PER_SEC
    tracker = HarMr1hTracker()
    sm = Btc1hHarMrStateMachine(
        "0xhar_min_px_test",
        w_start_ns,
        w_end_ns,
        Btc1hHarMrParams(
            entry_start_sec=1800.0,
            early_p_min=0.66,
            late_p_min=0.66,
            entry_min_price=0.66,
            entry_max_price=0.94,
            min_taker_ev=0.02,
        ),
        tracker=tracker,
    )
    sm.set_spot_open(47_500.0)
    t_eval = w_start_ns + 3033 * NS_PER_SEC
    # Spot rally puts p_fair_up around ~0.68-0.75 while CLOB ask is depressed at 0.56
    sm.on_spot_tick(47_580.0, t_eval)
    acts_low = sm.on_book_update(
        t_eval,
        BookTop(0.54, 0.56, 50.0, 50.0),
        BookTop(0.44, 0.46, 50.0, 50.0),
    )
    assert acts_low == []
    assert sm.blocked_by_reason.get("price_out_of_band", 0) >= 1

    # Once ask is at or above entry_min_price (0.66) with sufficient EV, entry is allowed
    sm.on_spot_tick(47_750.0, t_eval + NS_PER_SEC)
    acts_ok = sm.on_book_update(
        t_eval + NS_PER_SEC,
        BookTop(0.66, 0.68, 50.0, 50.0),
        BookTop(0.32, 0.34, 50.0, 50.0),
    )
    assert len(acts_ok) == 1
    assert isinstance(acts_ok[0], PlaceTakerBuy)
    assert acts_ok[0].outcome == "Up"

    # Both live JSON configs explicitly carry entry_min_price into Btc1hHarMrParams
    p1h = load_params(REPO_ROOT / "config/research/btc_1h_har_mr_taker.json")
    p4h = load_params(REPO_ROOT / "config/research/btc_4h_har_mr_live.json")
    assert p1h.har_mr_1h is not None and p4h.har_mr_1h is not None
    assert Btc1hHarMrParams.model_validate(p1h.har_mr_1h).entry_min_price == pytest.approx(0.66)
    assert Btc1hHarMrParams.model_validate(p4h.har_mr_1h).entry_min_price == pytest.approx(0.68)


def test_pure_mm_build_fak_rejection_exponential_backoff() -> None:
    """Rejected BUILD FAK orders trigger exponential backoff instead of rapid retry spam."""
    w_start_ns = 1_796_700_000 * NS_PER_SEC
    w_end_ns = w_start_ns + 900 * NS_PER_SEC
    params = PurePolyParams.for_interval(
        15,
        entry_mode="taker_fak",
        entry_start_sec=60.0,
        entry_min_price=0.90,
        entry_max_price=0.96,
        min_lead_hold_sec=0.0,
        max_window_lead_flips=-1,
        sl_enabled=False,
        tp_lock_enabled=False,
        order_size=5.0,
        max_net_shares=5.0,
    )
    sm = PurePolyStateMachine("0xpure_backoff", w_start_ns, w_end_ns, params)
    b_up, b_dn = BookTop(0.91, 0.92, 50.0, 50.0), BookTop(0.08, 0.09, 50.0, 50.0)
    t0 = w_start_ns + 100 * NS_PER_SEC

    acts1 = sm.on_book_update(t0, b_up, b_dn)
    assert len(acts1) == 1 and isinstance(acts1[0], PlaceTakerBuy)
    sm.on_taker_submitted("B-1", t0, shares=5.0, intent=OrderIntent.BUILD)
    sm.on_order_rejected("B-1", "no orders found to match", t0 + 100_000_000, OrderIntent.BUILD)

    # 1s later (< 2s backoff): blocked with taker_build_backoff
    acts_blocked = sm.on_book_update(t0 + 1 * NS_PER_SEC, b_up, b_dn)
    assert acts_blocked == []
    assert sm.blocked_by_reason.get("taker_build_backoff", 0) == 1

    # 2.5s later (>= 2s backoff): allowed again; second reject backs off 5s
    acts2 = sm.on_book_update(t0 + int(2.5 * NS_PER_SEC), b_up, b_dn)
    assert len(acts2) == 1 and isinstance(acts2[0], PlaceTakerBuy)
    sm.on_taker_submitted("B-2", t0 + int(2.5 * NS_PER_SEC), shares=5.0, intent=OrderIntent.BUILD)
    sm.on_order_rejected(
        "B-2", "FAK no match", t0 + int(2.6 * NS_PER_SEC), OrderIntent.BUILD
    )
    assert sm.on_book_update(t0 + int(6.0 * NS_PER_SEC), b_up, b_dn) == []
    assert sm.blocked_by_reason.get("taker_build_backoff", 0) == 2


def test_almach_btc5m_build_fak_rejection_exponential_backoff() -> None:
    """Almach Mode A Taker/Hybrid FAK rejections back off cleanly and reset on fill."""
    w_start_ns = 1_796_700_000 * NS_PER_SEC
    w_end_ns = w_start_ns + 300 * NS_PER_SEC
    params = AlmachBtc5mParams(
        mode_a_entry_mode="taker_fak",
        mode_a_start_sec=30.0,
        mode_a_cutoff_sec=30.0,
        mode_a_min_price=0.85,
        mode_a_max_price=0.96,
        mode_a_min_edge_bs=0.0,
        order_size=5.0,
        max_net_shares=10.0,
    )
    sm = AlmachBtc5mStateMachine(
        condition_id="0xalm_backoff",
        window_start_ns=w_start_ns,
        window_end_ns=w_end_ns,
        params=params,
    )
    sm.set_spot_open(50_000.0)
    t0 = w_start_ns + 120 * NS_PER_SEC
    sm.on_spot_tick(50_300.0, t0)
    b_up, b_dn = BookTop(0.89, 0.90, 50.0, 50.0), BookTop(0.10, 0.11, 50.0, 50.0)

    acts1 = sm.on_book_update(t0, b_up, b_dn)
    assert len(acts1) == 1 and isinstance(acts1[0], PlaceTakerBuy)
    sm.on_taker_submitted("A-1", t0, shares=5.0, intent=OrderIntent.BUILD)
    sm.on_order_rejected("A-1", "no orders found to match", t0 + 100_000_000, OrderIntent.BUILD)

    assert sm.on_book_update(t0 + 1 * NS_PER_SEC, b_up, b_dn) == []
    assert sm.blocked_by_reason.get("taker_build_backoff", 0) == 1

    acts2 = sm.on_book_update(t0 + int(2.5 * NS_PER_SEC), b_up, b_dn)
    assert len(acts2) == 1 and isinstance(acts2[0], PlaceTakerBuy)
    sm.on_taker_submitted("A-2", t0 + int(2.5 * NS_PER_SEC), shares=5.0, intent=OrderIntent.BUILD)
    sm.on_fill(
        "Up",
        5.0,
        0.90,
        True,
        t0 + int(2.6 * NS_PER_SEC),
        client_order_id="A-2",
        intent=OrderIntent.BUILD,
    )
    assert sm._tbld_rej == 0 and sm._tbld_until == 0


def test_demoted_paper_heartbeat_never_poisons_bankroll_dd_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hot-demoted shadow paper strategies must NOT evaluate equity=0 into dd=100% PAUSE=dd_stop."""
    from nautilus_trader.model import StrategyId

    from poly_mm.config import StrategyParams
    from poly_mm.strategy import BuyOnlyFavoriteMMStrategy, BuyOnlyMMConfig

    params = StrategyParams(
        dynamic_sizing_enabled=True,
    )
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=None,  # type: ignore[arg-type]
        params=params,
        strategy_id=StrategyId("DEMOTED-DD-GUARD"),
        allocated_budget_pct=0.20,
        initial_equity_usdc=20.0,
        initial_peak_equity_usdc=20.0,
    )
    strat = BuyOnlyFavoriteMMStrategy(cfg, use_binance_feed=False)
    strat.apply_risk_directive(
        tier="DEMOTED_PAPER",
        allocated_budget_pct=0.0,
        risk_scale=0.0,
        force_min_bet=True,
        demoted_to_paper=True,
    )
    monkeypatch.setattr(strat, "_sizing_balances", lambda: (0.0, 0.0))

    line = strat.format_live_heartbeat_line(1_796_700_000 * NS_PER_SEC)
    assert "DEMOTED-PAPER" in line
    assert "dd_stop" not in line
    assert "dd=100.0%" not in line
    assert strat._bankroll_tracker.last_decision is None


def test_classic_dec6_parallel_paper_slot_loads_exact_baseline_with_ma_warmup() -> None:
    """POLY-PAPER-CLASSIC5M restores Dec 6 C7/C8 Maker+MA+SL baseline in Shadow Paper."""
    import gc

    from poly_mm.service import build_multi_strategy_runtime, load_service_manifest

    manifest = load_service_manifest(
        REPO_ROOT / "config/research/live_service_btc_hybrid_1h_har.json"
    )
    rt = build_multi_strategy_runtime(manifest, dry_run=True, tg_enabled=False)
    try:
        by_id = {str(s.strategy_id): s for s in rt.slots}
        assert "POLY-LIVE-CLASSIC5M" in by_id
        slot = by_id["POLY-LIVE-CLASSIC5M"]
        assert slot.mode == "live"
        assert slot.label == "Classic-5m-Dec6"
        assert slot.params.strategy_type == "favorite_mm"
        assert slot.params.entry_min_price == pytest.approx(0.53)
        assert slot.params.entry_max_price == pytest.approx(0.82)
        assert slot.params.dynamic_max_risk_pct == pytest.approx(0.08)
        assert slot.params.dynamic_max_clip_shares == pytest.approx(5.0)
        assert slot.params.dynamic_max_net_shares_cap == pytest.approx(10.0)
        assert slot.params.ma_enabled is True
        assert slot.params.session_regime_enabled is False
        assert slot.params.cross_asset_enabled is False
        assert slot.params.chop_regime_enabled is False
        assert slot.strategy.use_binance_feed is True
        assert rt.warmup.ma_count >= 1
    finally:
        del rt
        gc.collect()


def test_shadow_paper_restores_cumulative_volume_across_restarts(pg_dsn: str) -> None:
    """ShadowPaperBuyOnlyMMStrategy restores _shadow_volume_usdc alongside PnL for accurate ROI."""
    from nautilus_trader.model import StrategyId

    from poly_mm.config import BuyOnlyMMConfig, StrategyParams
    from poly_mm.paper import ShadowPaperBuyOnlyMMStrategy
    from poly_mm.storage import TradeStore

    store = TradeStore(pg_dsn)
    try:
        store.record_window_result(
            mode="PAPER",
            strategy_id="POLY-ALMACH-BTC5M",
            symbol="BTC",
            interval_mins=5,
            condition_id="0xprev_paper_1",
            winner="Up",
            resolution_source="spot",
            side_traded="Up",
            spot_open=47500.0,
            spot_close=47600.0,
            up_shares=10.0,
            dn_shares=0.0,
            merged_shares=0.0,
            total_cost=100.85,
            total_fees=0.0,
            payout=110.0,
            net_pnl=9.15,
            cumulative_pnl=9.15,
            maker_fills=1,
            taker_fills=0,
            flips=0,
        )
        store.flush(timeout_sec=5.0)
        cfg = BuyOnlyMMConfig(
            spot_instrument_id=None,  # type: ignore[arg-type]
            params=StrategyParams(symbol="BTC", interval_mins=5),
            store=store,
            strategy_id=StrategyId("POLY-ALMACH-BTC5M"),
        )
        shadow = ShadowPaperBuyOnlyMMStrategy(cfg, use_binance_feed=False)
        assert shadow._live_wins == 1
        assert shadow._live_cumulative_pnl == pytest.approx(9.15)
        assert shadow._shadow_volume_usdc == pytest.approx(100.85)
    finally:
        store.close()


def test_window_state_machine_shadow_post_only_reject_does_not_crash() -> None:
    """WindowStateMachine (Classic-5m-Dec6) must handle shadow post-only & FAK rejections."""
    from nautilus_trader.model import InstrumentId, StrategyId

    from poly_mm.config import BuyOnlyMMConfig, StrategyParams
    from poly_mm.paper import ShadowPaperBuyOnlyMMStrategy
    from poly_mm.state_machine import PlaceMakerBid
    from poly_mm.strategy import _WindowContext

    p = StrategyParams(symbol="BTC", interval_mins=5, strategy_type="favorite_mm")
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=None,  # type: ignore[arg-type]
        params=p,
        strategy_id=StrategyId("POLY-PAPER-CLASSIC5M"),
    )
    shadow = ShadowPaperBuyOnlyMMStrategy(cfg, maker_latency_ms=100, use_binance_feed=False)
    start_ns = 1_796_700_000 * NS_PER_SEC
    end_ns = start_ns + 300 * NS_PER_SEC
    sm = shadow._create_state_machine(
        condition_id="0xclassic_po",
        window_start_ns=start_ns,
        window_end_ns=end_ns,
    )
    ctx = _WindowContext(
        condition_id="0xclassic_po",
        up_instrument_id=InstrumentId.from_str("0xclassic_po-up.POLYMARKET"),
        down_instrument_id=InstrumentId.from_str("0xclassic_po-dn.POLYMARKET"),
        sm=sm,
        book_up=BookTop(bid=0.65, ask=0.65, bid_size=50.0, ask_size=50.0),
        book_dn=BookTop(bid=0.34, ask=0.35, bid_size=50.0, ask_size=50.0),
    )
    shadow._windows["0xclassic_po"] = ctx
    t0 = start_ns + 50 * NS_PER_SEC
    shadow._execute_actions(ctx, [PlaceMakerBid("Up", 0.65, 5.0, OrderIntent.BUILD)], t0)
    assert len(shadow._shadow_orders) == 1
    # Arrival crosses ask=0.65 -> triggers shadow_post_only_crossed rejection without AttributeError
    shadow._step_shadow_orders(t0 + 200_000_000)
    assert len(shadow._shadow_orders) == 0
    assert sm.active_order is None
    assert shadow._rejected_post_only_count == 1


def test_causal_warmup_filters_market_tape_by_symbol(pg_dsn: str) -> None:
    """ETH rows writing eth spot into market_tape.eth_mid must never contaminate BTC warmup."""
    from poly_mm.analytics.catalog_backtest import load_causal_spot_warmup_from_pg
    from poly_mm.db import connect, ensure_schema

    conn = connect(pg_dsn)
    ensure_schema(conn)
    base_ms = 1_796_700_000_000
    with conn.cursor() as cur:
        cur.executemany(
        """
        INSERT INTO market_tape (
            ts, ts_ms, ts_bj, symbol, interval_mins, condition_id,
            window_start_sec, window_end_sec, t_rel, btc_mid, eth_mid
        ) VALUES (
            to_timestamp(%s / 1000.0), %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
        )
        """,
        [
            (base_ms - 60_000, base_ms - 60_000, "test", "BTC", 5, "0xw1", 0, 300, 10.0, 90_000.0, None),
            (base_ms - 59_000, base_ms - 59_000, "test", "ETH", 5, "0xw1", 0, 300, 10.0, None, 3_100.0),
            (base_ms - 30_000, base_ms - 30_000, "test", "btc", 5, "0xw1", 0, 300, 10.0, 90_120.0, None),
            (base_ms - 29_000, base_ms - 29_000, "test", "ETH", 5, "0xw1", 0, 300, 10.0, None, 3_105.0),
        ],
    )
    conn.close()

    btc_ticks = load_causal_spot_warmup_from_pg(
        pg_dsn,
        symbol="BTC",
        cutoff_ns=base_ms * 1_000_000,
        lookback_hours=1.0,
    )
    assert [px for _, px in btc_ticks] == [90_000.0, 90_120.0]


def test_almach_mid_window_restart_seeds_spot_open_from_har_tracker() -> None:
    """Almach 4h/1d mid-window restarts must seed spot_open from HarMr1hTracker historical open."""
    from poly_mm.almach_btc5m import AlmachBtc5mParams, AlmachBtc5mStateMachine
    from poly_mm.har_mr_1h import Closed1mBar, HarMr1hTracker

    tracker = HarMr1hTracker()
    window_start_ms = 1_796_702_400_000  # exact UTC hour boundary
    window_start_ns = window_start_ms * 1_000_000
    window_end_ns = window_start_ns + 4 * 3600 * 1_000_000_000
    # Feed historical closed 1m bars at exact window_start_ms
    tracker.seed_closed_1m_bars(
        [
            Closed1mBar(
                open_ms=window_start_ms,
                open=91_234.5,
                high=91_300.0,
                low=91_100.0,
                close=91_250.0,
                volume=10.0,
                taker_buy_base=5.0,
            ),
            Closed1mBar(
                open_ms=window_start_ms + 60_000,
                open=91_250.0,
                high=91_400.0,
                low=91_200.0,
                close=91_350.0,
                volume=12.0,
                taker_buy_base=6.0,
            ),
        ]
    )
    sm = AlmachBtc5mStateMachine(
        condition_id="0xalmach_4h_restart",
        window_start_ns=window_start_ns,
        window_end_ns=window_end_ns,
        params=AlmachBtc5mParams(interval_mins=240, max_open_anchor_lag_sec=30.0),
        har_tracker=tracker,
    )
    # Simulate tick arriving 2 hours after window start (lag >> 30s)
    sm.on_spot_tick(91_500.0, window_start_ns + 7200 * 1_000_000_000)
    assert sm.spot_open == pytest.approx(91_234.5)
