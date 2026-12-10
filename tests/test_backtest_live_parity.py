"""Comprehensive unit & integration tests for Backtest-vs-Live data, execution, and parity."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from nautilus_trader.execution import DefaultFillModel
from nautilus_trader.model import InstrumentId, StrategyId

from poly_mm.analytics import (
    DEFAULT_CANCEL_LATENCY_MS,
    DEFAULT_INSERT_LATENCY_MS,
    ParityAuditReport,
    compute_backtest_live_parity,
    ingest_pg_tape_to_catalog,
    load_causal_spot_warmup_from_pg,
    load_windows_from_catalog,
    load_windows_from_pg_tape,
    run_framework_backtest,
)
from poly_mm.db import connect as pg_connect
from poly_mm.db import ensure_schema
from poly_mm.backtest import NS_PER_MS, NS_PER_SEC, generate_multi_regime_windows
from poly_mm.config import BuyOnlyMMConfig, StrategyParams
from poly_mm.har_mr_1h import Closed1mBar, HarMr1hTracker
from poly_mm.ma_regime import MultiTimeframeMAEngine
from poly_mm.paper import ShadowPaperBuyOnlyMMStrategy
from poly_mm.state_machine import BookTop, CancelOrder, OrderIntent, PlaceMakerBid, PlaceTakerBuy
from poly_mm.storage import TradeStore
from poly_mm.strategy import _WindowContext


def _create_rich_pg_tape_db(dsn: str) -> None:
    """Create a PG schema with L1 size columns, multi-strategy duplicates, and window_results."""
    conn = pg_connect(dsn)
    ensure_schema(conn)
    try:
        w0_start = 1_796_600_000
        w0_end = w0_start + 300
        # Sparse duplicate strategy (2 rows) vs rich strategy (5 rows with real L1 sizes)
        for step in range(2):
            conn.execute(
                """
                INSERT INTO market_tape (
                    ts, ts_ms, ts_bj, strategy_id, symbol, interval_mins, condition_id,
                    window_start_sec, window_end_sec, t_rel, btc_mid, spot_open,
                    up_bid, up_ask, dn_bid, dn_ask, up_bid_sz, up_ask_sz, dn_bid_sz, dn_ask_sz
                ) VALUES (
                    to_timestamp(%s / 1000.0), %s, '', %s, 'BTC', 5, '0xcond_dedupe',
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                )
                """,
                (
                    (w0_start + step * 30) * 1000,
                    (w0_start + step * 30) * 1000,
                    "SPARSE-STRAT",
                    w0_start,
                    w0_end,
                    float(step * 30),
                    95_000.0,
                    95_000.0,
                    0.50,
                    0.52,
                    0.48,
                    0.50,
                    10.0,
                    10.0,
                    10.0,
                    10.0,
                ),
            )
        for step in range(5):
            conn.execute(
                """
                INSERT INTO market_tape (
                    ts, ts_ms, ts_bj, strategy_id, symbol, interval_mins, condition_id,
                    window_start_sec, window_end_sec, t_rel, btc_mid, spot_open,
                    up_bid, up_ask, dn_bid, dn_ask, up_bid_sz, up_ask_sz, dn_bid_sz, dn_ask_sz
                ) VALUES (
                    to_timestamp(%s / 1000.0), %s, '', %s, 'BTC', 5, '0xcond_dedupe',
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                )
                """,
                (
                    (w0_start + step * 20) * 1000,
                    (w0_start + step * 20) * 1000,
                    "RICH-STRAT",
                    w0_start,
                    w0_end,
                    float(step * 20),
                    95_000.0 + step * 10.0,
                    95_000.0,
                    0.55 + step * 0.02,
                    0.57 + step * 0.02,
                    0.43 - step * 0.02,
                    0.45 - step * 0.02,
                    12.5 + step,
                    37.25 + step,
                    22.0 + step,
                    44.5 + step,
                ),
            )
        conn.execute(
            """
            INSERT INTO window_results (
                settled_at_utc, settled_at_bj, mode, strategy_id, symbol, interval_mins,
                condition_id, winner, resolution_source, side_traded,
                spot_open, spot_close, up_shares, dn_shares, merged_shares,
                total_cost, total_fees, payout, net_pnl, cumulative_pnl,
                maker_fills, taker_fills, flips
            ) VALUES (
                '2026-12-01T00:00:00+00:00', '', 'LIVE', 'RICH-STRAT', 'BTC', 5,
                '0xcond_dedupe', 'Up', 'exchange', 'Up',
                95000.0, 95100.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0,
                0, 0, 0
            )
            """
        )

        # Window 1: late-starting tape with NULL spot_open (must NOT leak future tick!)
        # and explicit exchange winner='Down' with NULL L1 sizes (safe fallback)
        w1_start = w0_end
        w1_end = w1_start + 300
        for step in range(3):
            conn.execute(
                """
                INSERT INTO market_tape (
                    ts, ts_ms, ts_bj, strategy_id, symbol, interval_mins, condition_id,
                    window_start_sec, window_end_sec, t_rel, btc_mid, spot_open,
                    up_bid, up_ask, dn_bid, dn_ask,
                    up_bid_sz, up_ask_sz, dn_bid_sz, dn_ask_sz
                ) VALUES (
                    to_timestamp(%s / 1000.0), %s, '', %s, 'BTC', 5, '0xcond_late_noleak',
                    %s, %s, %s, %s, NULL,
                    %s, %s, %s, %s, NULL, 0.0, NULL, NULL
                )
                """,
                (
                    (w1_start + 45 + step * 20) * 1000,
                    (w1_start + 45 + step * 20) * 1000,
                    "RICH-STRAT",
                    w1_start,
                    w1_end,
                    float(45 + step * 20),
                    94_200.0 - step * 50.0,
                    0.20,
                    0.22,
                    0.78,
                    0.80,
                ),
            )
        conn.execute(
            """
            INSERT INTO window_results (
                settled_at_utc, settled_at_bj, mode, strategy_id, symbol, interval_mins,
                condition_id, winner, resolution_source, side_traded,
                spot_open, spot_close, up_shares, dn_shares, merged_shares,
                total_cost, total_fees, payout, net_pnl, cumulative_pnl,
                maker_fills, taker_fills, flips
            ) VALUES (
                '2026-12-01T00:05:00+00:00', '', 'LIVE', 'RICH-STRAT', 'BTC', 5,
                '0xcond_late_noleak', 'Down', 'exchange', '',
                NULL, NULL, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0,
                0, 0, 0
            )
            """
        )
    finally:
        conn.close()


def test_pg_tape_dedupe_l1_sizes_causal_spot_open_and_parquet_roundtrip(
    tmp_path: Path, pg_dsn: str
) -> None:
    """PG tape dedupes condition_id, keeps L1 sizes, avoids leaks, and round-trips."""
    _create_rich_pg_tape_db(pg_dsn)

    windows = load_windows_from_pg_tape(
        pg_dsn,
        symbol="BTC",
        interval_mins=5,
        default_l1_size=88.0,
    )
    assert len(windows) == 2

    w0, w1 = windows[0], windows[1]
    assert w0.condition_id == "0xcond_dedupe"
    assert w0.winner == "Up"
    assert w0.spot_open == pytest.approx(95_000.0)
    up_ticks_w0 = [t for t in w0.ticks if t.instrument_id == w0.up_instrument.id]
    dn_ticks_w0 = [t for t in w0.ticks if t.instrument_id == w0.down_instrument.id]
    # Picked RICH-STRAT (5 ticks) instead of SPARSE-STRAT (2 ticks)
    assert len(up_ticks_w0) == 5
    assert len(dn_ticks_w0) == 5
    # Exact L1 bid/ask sizes preserved
    assert up_ticks_w0[0].bid_size.as_double() == pytest.approx(12.5)
    assert up_ticks_w0[0].ask_size.as_double() == pytest.approx(37.25)
    assert dn_ticks_w0[0].bid_size.as_double() == pytest.approx(22.0)
    assert dn_ticks_w0[0].ask_size.as_double() == pytest.approx(44.5)

    # Window 1 started 45s late with NULL spot_open -> must NOT leak 94200 into spot_open!
    assert w1.condition_id == "0xcond_late_noleak"
    assert w1.spot_open == pytest.approx(0.0)
    assert w1.winner == "Down"
    up_ticks_w1 = [t for t in w1.ticks if t.instrument_id == w1.up_instrument.id]
    assert len(up_ticks_w1) == 3
    # Null / 0.0 sizes fell back cleanly to default_l1_size
    assert up_ticks_w1[0].bid_size.as_double() == pytest.approx(88.0)
    assert up_ticks_w1[0].ask_size.as_double() == pytest.approx(88.0)

    # Full ParquetDataCatalog round-trip preserves sizes, timestamps, spot_open, and winner!
    cat_dir = tmp_path / "parquet_cat"
    ingest_summary = ingest_pg_tape_to_catalog(
        pg_dsn,
        cat_dir,
        symbol="BTC",
        interval_mins=5,
        default_l1_size=88.0,
    )
    assert ingest_summary.windows_ingested == 2

    reloaded = load_windows_from_catalog(cat_dir, symbol="BTC", interval_mins=5)
    assert len(reloaded) == 2
    rw0, rw1 = reloaded[0], reloaded[1]
    assert rw0.condition_id == "0xcond_dedupe"
    assert rw0.winner == "Up"
    assert rw0.spot_open == pytest.approx(95_000.0)
    assert rw1.condition_id == "0xcond_late_noleak"
    assert rw1.winner == "Down"
    assert rw1.spot_open == pytest.approx(0.0)

    rup0 = [t for t in rw0.ticks if t.instrument_id == rw0.up_instrument.id]
    assert len(rup0) == 5
    assert [t.ts_event for t in rup0] == [t.ts_event for t in up_ticks_w0]
    assert rup0[0].bid_size.as_double() == pytest.approx(12.5)
    assert rup0[0].ask_size.as_double() == pytest.approx(37.25)


@pytest.mark.parametrize(
    "strategy_type,interval_mins",
    [
        ("favorite_mm", 5),
        ("pure_poly", 5),
        ("mtf_sniper", 15),
        ("btc_1h_har_mr", 60),
        ("btc_5m_preopen_mr", 5),
        ("twap_endgame", 5),
        ("almach_btc5m", 5),
    ],
)
def test_run_framework_backtest_supports_all_registered_strategies(
    strategy_type: str,
    interval_mins: int,
) -> None:
    """run_framework_backtest dispatches all 7 StrategyRegistry types with FillModel & latency."""
    params = StrategyParams(
        symbol="BTC",
        interval_mins=interval_mins,
        strategy_type=strategy_type,  # type: ignore[arg-type]
        clip_shares=5.0,
        max_net_shares=15.0,
        min_order_shares=5.0,
        taker_fee_theta=0.05,
    )
    windows = generate_multi_regime_windows(
        n_windows=2,
        seed=17,
        interval_mins=interval_mins,
        symbol="BTC",
    )
    res = run_framework_backtest(
        params,
        windows=windows,
        seed=17,
        initial_bankroll_usdc=500.0,
    )
    assert res.summary.n_windows == 2
    assert res.summary.sell_orders_submitted == 0
    assert res.metrics.run_info["Strategy type"] == strategy_type
    assert res.metrics.run_info["Insert latency ms"] == DEFAULT_INSERT_LATENCY_MS
    assert res.metrics.run_info["Cancel latency ms"] == DEFAULT_CANCEL_LATENCY_MS
    assert res.metrics.run_info["Liquidity consumption"] is True
    json.dumps(res.metrics.to_dict(), allow_nan=False)


def test_framework_backtest_fill_model_and_causal_warmup_no_future_leak(
    tmp_path: Path, pg_dsn: str
) -> None:
    """FillModel limits maker fills and causal warmup strictly excludes >= start_ns."""
    params = StrategyParams(
        symbol="BTC",
        interval_mins=5,
        strategy_type="favorite_mm",
        clip_shares=10.0,
        max_net_shares=30.0,
        min_order_shares=5.0,
        ma_enabled=True,
    )
    windows = generate_multi_regime_windows(n_windows=4, seed=9, interval_mins=5, symbol="BTC")
    first_start = windows[0].start_ns

    # Build warmup ticks spanning BEFORE and AFTER first_start; only < first_start may enter!
    warmup_ticks: list[tuple[int, float]] = []
    for sec in range(-3600, 0, 15):
        warmup_ticks.append((first_start + sec * NS_PER_SEC, 95_000.0 + sec * 0.05))
    # Poison future tick after window start (must NEVER be seeded into pre-window warmup)
    future_poison_ts = first_start + 60 * NS_PER_SEC
    warmup_ticks.append((future_poison_ts, 999_999.0))

    ma_engine = MultiTimeframeMAEngine.from_params(params)
    har_tracker = HarMr1hTracker()
    past_bars = [
        Closed1mBar(
            open_ms=(first_start // NS_PER_MS) - 120_000,
            open=94_900.0,
            high=95_050.0,
            low=94_850.0,
            close=95_000.0,
        ),
        # Future bar closing AFTER first_start -> must be dropped causally!
        Closed1mBar(
            open_ms=(first_start // NS_PER_MS),
            open=95_000.0,
            high=999_999.0,
            low=95_000.0,
            close=999_999.0,
        ),
    ]

    res_conservative = run_framework_backtest(
        params,
        windows=windows,
        seed=9,
        latency_ms=50,
        fill_model=DefaultFillModel(prob_fill_on_limit=0.0, prob_slippage=0.0, random_seed=9),
        warmup_spot_ticks=warmup_ticks,
        warmup_1m_bars=past_bars,
        ma_engine=ma_engine,
        har_mr_tracker=har_tracker,
    )
    res_full = run_framework_backtest(
        params,
        windows=windows,
        seed=9,
        latency_ms=50,
        fill_model=DefaultFillModel(prob_fill_on_limit=1.0, prob_slippage=0.0, random_seed=9),
    )

    assert res_conservative.summary.sell_orders_submitted == 0
    assert res_full.summary.sell_orders_submitted == 0
    # Conservative prob_fill_on_limit=0.0 cannot have more maker fills than 1.0
    assert res_conservative.summary.maker_fills <= res_full.summary.maker_fills
    # MA engine received pre-window closed 1m bars and NEVER ingested the 999_999 poison tick
    closed_1m = list(ma_engine._tf_states["1m"].closed_bars)
    assert len(closed_1m) > 0
    assert all(b.high < 500_000.0 for b in closed_1m)
    assert har_tracker.last_spot_price is not None and har_tracker.last_spot_price < 500_000.0

    # Verify PG causal warmup loader strictly filters ts_ns < cutoff_ns
    _create_rich_pg_tape_db(pg_dsn)
    cutoff_ns = (1_796_600_000 + 40) * NS_PER_SEC
    loaded_warmup = load_causal_spot_warmup_from_pg(pg_dsn, symbol="BTC", cutoff_ns=cutoff_ns)
    assert len(loaded_warmup) > 0
    assert all(ts < cutoff_ns for ts, _ in loaded_warmup)


def test_shadow_paper_taker_l1_depth_partial_fill_and_reject(pg_dsn: str) -> None:
    """ShadowPaper enforces strict L1 ask_size checks on Taker FAK (reject & partial)."""
    store = TradeStore(pg_dsn)
    params = StrategyParams(
        symbol="BTC",
        interval_mins=5,
        strategy_type="pure_poly",
        clip_shares=10.0,
        max_net_shares=30.0,
        min_order_shares=5.0,
        taker_fee_theta=0.05,
    )
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=None,  # type: ignore[arg-type]
        params=params,
        store=store,
        strategy_id=StrategyId("POLY-PAPER-FAK-DEPTH"),
    )
    shadow = ShadowPaperBuyOnlyMMStrategy(cfg, taker_latency_ms=100, use_binance_feed=False)

    t0 = 1_796_650_000 * NS_PER_SEC
    sm = shadow._create_state_machine(
        condition_id="0xfak_depth",
        window_start_ns=t0,
        window_end_ns=t0 + 300 * NS_PER_SEC,
    )
    ctx = _WindowContext(
        condition_id="0xfak_depth",
        up_instrument_id=InstrumentId.from_str("0xfak_depth-up.POLYMARKET"),
        down_instrument_id=InstrumentId.from_str("0xfak_depth-dn.POLYMARKET"),
        sm=sm,
        # Ask price crosses (0.88 <= 0.90), but ask_size=3.0 < min_order_shares=5.0!
        book_up=BookTop(bid=0.87, ask=0.88, bid_size=20.0, ask_size=3.0),
        book_dn=BookTop(bid=0.11, ask=0.12, bid_size=20.0, ask_size=20.0),
    )
    shadow._windows[ctx.condition_id] = ctx

    # 1. Insufficient L1 depth -> full FAK reject ("no orders found to match")
    t1 = t0 + 60 * NS_PER_SEC
    shadow._execute_actions(
        ctx,
        [PlaceTakerBuy(outcome="Up", shares=10.0, max_price=0.90, intent=OrderIntent.BUILD)],
        t1,
    )
    shadow._step_shadow_orders(t1 + 150 * NS_PER_MS)
    assert sm.taker_fills == 0
    assert sm.up_shares == pytest.approx(0.0)
    stats1 = shadow.get_shadow_markout_stats()
    assert stats1["fak_rejects"] == 1
    assert stats1["fak_depth_rejects"] == 1

    # 2. Partial L1 depth (min_order_shares=5.0 <= ask_size=6.5 < qty=10.0) -> partial fill at 6.5!
    ctx.book_up = BookTop(bid=0.87, ask=0.88, bid_size=20.0, ask_size=6.5)
    t2 = t1 + 10 * NS_PER_SEC
    shadow._execute_actions(
        ctx,
        [PlaceTakerBuy(outcome="Up", shares=10.0, max_price=0.90, intent=OrderIntent.BUILD)],
        t2,
    )
    shadow._step_shadow_orders(t2 + 150 * NS_PER_MS)
    assert sm.taker_fills == 1
    assert sm.up_shares == pytest.approx(6.5)
    expected_fee = 6.5 * 0.05 * 0.88 * (1.0 - 0.88)
    assert sm.total_fees == pytest.approx(expected_fee, abs=1e-6)
    stats2 = shadow.get_shadow_markout_stats()
    assert stats2["partial_taker_fills"] == 1

    # 3. Price above max_price -> full reject
    ctx.book_up = BookTop(bid=0.91, ask=0.92, bid_size=20.0, ask_size=50.0)
    t3 = t2 + 10 * NS_PER_SEC
    shadow._execute_actions(
        ctx,
        [PlaceTakerBuy(outcome="Up", shares=5.0, max_price=0.90, intent=OrderIntent.BUILD)],
        t3,
    )
    shadow._step_shadow_orders(t3 + 150 * NS_PER_MS)
    assert sm.taker_fills == 1
    assert shadow.get_shadow_markout_stats()["fak_rejects"] == 2
    store.close()


def test_shadow_paper_maker_persistence_queue_cancel_race_and_markout(pg_dsn: str) -> None:
    """ShadowPaper enforces crossing persistence, queue priority, cancel-race, and +5s markout."""
    store = TradeStore(pg_dsn)
    params = StrategyParams(
        symbol="BTC",
        interval_mins=5,
        strategy_type="favorite_mm",
        clip_shares=5.0,
        max_net_shares=25.0,
        min_order_shares=5.0,
        tick_size=0.01,
    )
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=None,  # type: ignore[arg-type]
        params=params,
        store=store,
        strategy_id=StrategyId("POLY-PAPER-MAKER-REAL"),
    )
    shadow = ShadowPaperBuyOnlyMMStrategy(
        cfg,
        maker_latency_ms=100,
        cancel_latency_ms=400,
        use_binance_feed=True,
        strict_maker_cross=True,
        maker_min_cross_ticks=2,
        maker_queue_ahead_ratio=0.5,
    )
    shadow._last_spot_mid = 95_000.0

    t0 = 1_796_660_000 * NS_PER_SEC
    sm = shadow._create_state_machine(
        condition_id="0xmaker_real",
        window_start_ns=t0,
        window_end_ns=t0 + 300 * NS_PER_SEC,
    )
    ctx = _WindowContext(
        condition_id="0xmaker_real",
        up_instrument_id=InstrumentId.from_str("0xmaker_real-up.POLYMARKET"),
        down_instrument_id=InstrumentId.from_str("0xmaker_real-dn.POLYMARKET"),
        sm=sm,
        book_up=BookTop(bid=0.60, ask=0.61, bid_size=100.0, ask_size=100.0),
        book_dn=BookTop(bid=0.39, ask=0.40, bid_size=100.0, ask_size=100.0),
    )
    shadow._windows[ctx.condition_id] = ctx

    # 1. Rest maker bid @ 0.60 -> accepted after 100ms
    t1 = t0 + 30 * NS_PER_SEC
    shadow._execute_actions(
        ctx,
        [PlaceMakerBid(outcome="Up", price=0.60, size=5.0, intent=OrderIntent.BUILD)],
        t1,
    )
    shadow._step_shadow_orders(t1 + 150 * NS_PER_MS)
    assert len(shadow._shadow_orders) == 1
    order_cid = next(iter(shadow._shadow_orders))
    assert shadow._shadow_orders[order_cid].accepted is True
    assert shadow._shadow_orders[order_cid].queue_ahead_shares == pytest.approx(50.0)

    # 2. Single-tick strict cross (ask=0.59) -> must NOT fill on 1st tick (maker_min_cross_ticks=2)!
    ctx.book_up = BookTop(bid=0.58, ask=0.59, bid_size=40.0, ask_size=40.0)
    shadow._step_shadow_orders(t1 + 300 * NS_PER_MS)
    assert sm.maker_fills == 0
    assert len(shadow._shadow_orders) == 1

    # 3. Second consecutive crossing tick (ask=0.59) -> NOW fills passively at 0.60!
    shadow._step_shadow_orders(t1 + 500 * NS_PER_MS)
    assert sm.maker_fills == 1
    assert sm.up_shares == pytest.approx(5.0)
    assert shadow._shadow_adverse_fills == 0

    # 4. Advance +5.5s with worse CLOB mid (0.55) and lower spot -> negative +5s markout!
    ctx.book_up = BookTop(bid=0.54, ask=0.56, bid_size=50.0, ask_size=50.0)
    shadow._last_spot_mid = 94_900.0
    shadow._step_shadow_orders(t1 + 6 * NS_PER_SEC)
    mk = shadow.get_shadow_markout_stats()
    assert mk["markout_5s_count"] == 1
    assert mk["markout_5s_negative_count"] == 1
    assert mk["markout_5s_toxic_rate"] == pytest.approx(1.0)
    assert mk["avg_markout_5s_clob"] == pytest.approx(0.55 - 0.60, abs=1e-6)
    assert mk["avg_markout_5s_spot_bps"] < 0.0
    assert "mk5s=-5.00c(n=1)" in shadow.format_live_heartbeat_line(t1 + 6 * NS_PER_SEC)

    # 5. Second maker bid -> cancel initiated -> touch during cancel RTT fills adversely!
    ctx.book_up = BookTop(bid=0.55, ask=0.56, bid_size=50.0, ask_size=50.0)
    t2 = t1 + 10 * NS_PER_SEC
    shadow._execute_actions(
        ctx,
        [PlaceMakerBid(outcome="Up", price=0.55, size=5.0, intent=OrderIntent.BUILD)],
        t2,
    )
    shadow._step_shadow_orders(t2 + 150 * NS_PER_MS)
    cid2 = next(iter(shadow._shadow_orders))
    shadow._execute_actions(
        ctx,
        [CancelOrder(client_order_id=cid2, reason="move")],
        t2 + 200 * NS_PER_MS,
    )
    ctx.book_up = BookTop(bid=0.54, ask=0.55, bid_size=50.0, ask_size=50.0)
    shadow._step_shadow_orders(t2 + 350 * NS_PER_MS)
    assert sm.maker_fills == 2
    assert shadow._shadow_adverse_fills == 1
    store.close()


def test_compute_backtest_live_parity_end_to_end_and_json_report(
    tmp_path: Path, pg_dsn: str
) -> None:
    """compute_backtest_live_parity replays market_tape through BacktestEngine vs PG."""
    store = TradeStore(pg_dsn)

    # Generate 2 deterministic windows and write their quotes into market_tape
    params = StrategyParams(
        symbol="BTC",
        interval_mins=5,
        strategy_type="pure_poly",
        clip_shares=5.0,
        max_net_shares=5.0,
        min_order_shares=5.0,
        taker_fee_theta=0.05,
        pure_poly={
            "entry_mode": "taker_fak",
            "entry_start_sec": 30.0,
            "entry_cutoff_sec": 30.0,
            "entry_min_price": 0.70,
            "entry_max_price": 0.96,
            "min_lead_hold_sec": 0.0,
            "max_window_lead_flips": -1,
            "sl_enabled": False,
            "tp_lock_enabled": False,
            "order_size": 5.0,
            "max_net_shares": 5.0,
        },
    )

    t0 = 1_796_700_000
    for idx, (cid, winner, up_px) in enumerate(
        [("0xpar_w0", "Up", 0.84), ("0xpar_w1", "Down", 0.50)]
    ):
        ws = t0 + idx * 300
        we = ws + 300
        for sec in range(0, 290, 1):
            if idx == 0 and sec >= 40:
                ub, ua, db, da = up_px - 0.01, up_px, 1.0 - up_px - 0.01, 1.0 - up_px
            else:
                ub, ua, db, da = 0.49, 0.51, 0.49, 0.51
            store.record_market_tape(
                ts_ms=(ws + sec) * 1000,
                symbol="BTC",
                interval_mins=5,
                condition_id=cid,
                window_start_sec=ws,
                window_end_sec=we,
                t_rel=float(sec),
                btc_mid=None,
                eth_mid=None,
                spot_open=None,
                up_bid=ub,
                up_ask=ua,
                dn_bid=db,
                dn_ask=da,
                phase="ACTIVE",
                strategy_id="POLY-PURE-TEST5M",
            )

        if idx == 0:
            # Record matching live fill & result for window 0 (5 shares @ 0.84, winner=Up)
            fee0 = 5.0 * 0.05 * 0.84 * 0.16
            cost0 = 5.0 * 0.84 + fee0
            store.record_fill(
                mode="LIVE",
                symbol="BTC",
                interval_mins=5,
                condition_id=cid,
                order_id="LIVE-ORD-1",
                outcome="Up",
                side="BUY",
                intent="BUILD",
                liquidity="TAKER",
                qty=5.0,
                price=0.84,
                fee=fee0,
                strategy_id="POLY-PURE-TEST5M",
            )
            store.record_window_result(
                mode="LIVE",
                symbol="BTC",
                interval_mins=5,
                condition_id=cid,
                winner=winner,
                resolution_source="exchange",
                side_traded="Up",
                spot_open=None,
                spot_close=None,
                up_shares=5.0,
                dn_shares=0.0,
                merged_shares=0.0,
                total_cost=cost0,
                total_fees=fee0,
                payout=5.0,
                net_pnl=5.0 - cost0,
                cumulative_pnl=5.0 - cost0,
                maker_fills=0,
                taker_fills=1,
                flips=0,
                strategy_id="POLY-PURE-TEST5M",
            )
        else:
            # Window 1 had no trades in live (50/50 flat book)
            store.record_window_result(
                mode="LIVE",
                symbol="BTC",
                interval_mins=5,
                condition_id=cid,
                winner=winner,
                resolution_source="exchange",
                side_traded="",
                spot_open=None,
                spot_close=None,
                up_shares=0.0,
                dn_shares=0.0,
                merged_shares=0.0,
                total_cost=0.0,
                total_fees=0.0,
                payout=0.0,
                net_pnl=0.0,
                cumulative_pnl=0.0,
                maker_fills=0,
                taker_fills=0,
                flips=0,
                strategy_id="POLY-PURE-TEST5M",
            )
    store.flush(timeout_sec=5.0)
    store.close()

    report = compute_backtest_live_parity(
        pg_dsn,
        strategy_id="POLY-PURE-TEST5M",
        params=params,
        insert_latency_ms=100,
        cancel_latency_ms=100,
    )
    assert isinstance(report, ParityAuditReport)
    assert report.windows_compared == 2
    assert report.live.traded_windows == 1
    assert report.backtest.traded_windows == 1
    assert report.trade_count_delta == 0
    assert report.trade_count_parity_ratio == pytest.approx(1.0)
    assert report.window_agreement_rate == pytest.approx(1.0)
    assert report.avg_entry_price_delta == pytest.approx(0.0, abs=1e-4)
    assert report.maker_ratio_delta == pytest.approx(0.0, abs=1e-6)
    assert report.win_rate_delta == pytest.approx(0.0, abs=1e-6)
    assert abs(report.fee_delta) < 0.05
    assert report.mismatches == []

    # JSON serialization must be valid and strictly finite
    raw_json = report.to_json()
    parsed = json.loads(raw_json)
    assert parsed["strategy_id"] == "POLY-PURE-TEST5M"
    assert parsed["windows_compared"] == 2
    assert parsed["mismatch_count"] == 0

    # Non-existent strategy_id produces a clean zero-window report
    empty_rep = compute_backtest_live_parity(
        pg_dsn,
        strategy_id="UNKNOWN-STRAT",
        params=params,
    )
    assert empty_rep.windows_compared == 0
    assert empty_rep.mismatches == []
    json.loads(empty_rep.to_json())
