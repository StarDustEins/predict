"""Unit & BacktestEngine integration tests for PaperBuyOnlyMMStrategy and `poly-mm paper`."""

from __future__ import annotations

import gc
import json
import tracemalloc
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

from nautilus_trader.adapters.polymarket import POLYMARKET_VENUE
from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
from nautilus_trader.common import LoggerConfig
from nautilus_trader.execution import (
    MakerTakerFeeModel,
    ProbabilityPriceFeeModel,
    StaticLatencyModel,
)
from nautilus_trader.model import (
    AccountType,
    BookType,
    Currency,
    InstrumentClose,
    InstrumentCloseType,
    InstrumentId,
    Money,
    OmsType,
    Price,
    Quantity,
    QuoteTick,
    StrategyId,
    TraderId,
)
from typer.testing import CliRunner

from poly_mm.backtest import BINANCE_VENUE, _make_binary_option, _make_spot_instrument
from poly_mm.cli import app
from poly_mm.config import BuyOnlyMMConfig, StrategyParams, load_params
from poly_mm.paper import PaperBuyOnlyMMStrategy
from poly_mm.state_machine import OrderIntent, WindowStateMachine
from poly_mm.strategy import _WindowContext

runner = CliRunner()
_NS = 1_000_000_000


def _quote(inst_id: InstrumentId, bid: float, ask: float, ts_ns: int) -> QuoteTick:
    return QuoteTick(
        instrument_id=inst_id,
        bid_price=Price(bid, 2),
        ask_price=Price(ask, 2),
        bid_size=Quantity(100.0, 2),
        ask_size=Quantity(100.0, 2),
        ts_event=ts_ns,
        ts_init=ts_ns,
    )


def _build_paper_backtest_engine(
    *,
    t0: int,
    t_end: int,
    condition_id: str,
    taker_fee_theta: float = 0.05,
    base_latency_ms: int = 100,
    cancel_latency_ms: int = 100,
):
    engine = BacktestEngine(
        BacktestEngineConfig(
            trader_id=TraderId("PAPER-BT-001"),
            logging=LoggerConfig(bypass_logging=True),
        )
    )
    usdc = Currency.from_str("USDC")
    engine.add_venue(
        venue=BINANCE_VENUE,
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        starting_balances=[Money(100_000.0, usdc)],
        book_type=BookType.L1_MBP,
        fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
    )
    engine.add_venue(
        venue=POLYMARKET_VENUE,
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        starting_balances=[Money(1_000_000.0, usdc)],
        book_type=BookType.L1_MBP,
        fee_model=ProbabilityPriceFeeModel(Decimal("0"), Decimal(str(taker_fee_theta))),
        latency_model=StaticLatencyModel(
            base_latency_nanos=base_latency_ms * 1_000_000,
            cancel_latency_nanos=cancel_latency_ms * 1_000_000,
        ),
    )
    spot_inst = _make_spot_instrument("BTC")
    up_inst = _make_binary_option(
        condition_id=condition_id,
        token_suffix="UP",
        outcome="Up",
        activation_ns=t0,
        expiration_ns=t_end,
        symbol="BTC",
    )
    dn_inst = _make_binary_option(
        condition_id=condition_id,
        token_suffix="DN",
        outcome="Down",
        activation_ns=t0,
        expiration_ns=t_end,
        symbol="BTC",
    )
    engine.add_instrument(spot_inst)
    engine.add_instrument(up_inst)
    engine.add_instrument(dn_inst)
    return engine, spot_inst.id, up_inst.id, dn_inst.id


def test_paper_strategy_native_matching_fill_merge_markout_and_settlement(tmp_path: Path) -> None:
    """PaperBuyOnlyMMStrategy runs 100% through native NautilusTrader matching + timers."""
    params = StrategyParams(
        symbol="BTC",
        interval_mins=5,
        clip_shares=25.0,
        max_net_shares=100.0,
        min_open_sec=10.0,
        entry_cutoff_sec=40.0,
        maker_entry_edge=0.02,
        max_fair_overpay=0.00,
        max_delta_cents_per_bp=0.0,
        tp_min_margin_cents=0.10,
        tp_max_opp_price=0.20,
        min_merge_shares=10.0,
    )
    t0 = 1_796_470_000 * _NS
    t_end = t0 + 300 * _NS
    engine, spot_id, up_id, dn_id = _build_paper_backtest_engine(
        t0=t0,
        t_end=t_end,
        condition_id="0xPAPER_TEST",
    )

    cfg = BuyOnlyMMConfig(
        spot_instrument_id=spot_id,
        up_instrument_id=up_id,
        down_instrument_id=dn_id,
        condition_id="0xPAPER_TEST",
        window_start_ns=t0,
        window_end_ns=t_end,
        params=params,
        strategy_id=StrategyId("PAPER-TEST-001"),
    )
    strat = PaperBuyOnlyMMStrategy(
        cfg,
        base_latency_ms=100,
        cancel_latency_ms=100,
        merge_delay_sec=10.0,
        data_dir=tmp_path,
    )
    engine.add_strategy(strat)

    data = [
        # Establish open spot at t0
        _quote(spot_id, 50000.0, 50000.0, t0),
        # Spot rallies at t0+20s -> favorite Up around ~0.73, place passive Maker bid at 0.70
        _quote(spot_id, 50120.0, 50120.0, t0 + 20 * _NS),
        _quote(up_id, 0.70, 0.72, t0 + 21 * _NS),
        _quote(dn_id, 0.28, 0.30, t0 + 21 * _NS + 1),
        # Advance clock past 100ms base latency so BUY @ 0.70 rests on the book before dipping
        _quote(up_id, 0.70, 0.72, t0 + 21 * _NS + 500_000_000),
        # Market dips through resting Maker bid at t0+22s -> native Rust matching fills passively
        _quote(up_id, 0.68, 0.70, t0 + 22 * _NS),
        # 6s later spot rallies further -> 5s markout evaluated cleanly
        _quote(spot_id, 50300.0, 50300.0, t0 + 28 * _NS),
        # Strong rally -> Down drops to 0.04/0.06 -> old BUILD cancels, TP_LOCK rests on Down
        _quote(up_id, 0.94, 0.96, t0 + 120 * _NS),
        _quote(dn_id, 0.04, 0.06, t0 + 120 * _NS + 1),
        # Flush cancel on Up (>200ms) and submit latency on Down so TP_LOCK @ 0.04 rests
        _quote(up_id, 0.94, 0.96, t0 + 120 * _NS + 500_000_000),
        _quote(dn_id, 0.04, 0.06, t0 + 121 * _NS),
        _quote(dn_id, 0.03, 0.04, t0 + 122 * _NS),
        # Advance past 10s merge delay -> simulated merge confirmed
        _quote(spot_id, 50320.0, 50320.0, t0 + 140 * _NS),
        # Advance past window end + 5s housekeeping grace -> timer settles & prunes cleanly
        _quote(spot_id, 50350.0, 50350.0, t_end + 12 * _NS),
    ]
    engine.add_data(data)
    engine.run()

    summary = strat.get_paper_summary()
    assert summary["execution_engine"] == "SandboxExecutionClient"
    assert summary["orders_submitted"] >= 2
    assert summary["sell_orders_submitted"] == 0
    assert summary["maker_fills"] >= 2
    assert len(strat.ledger.markout_5s_samples) >= 1
    assert strat.ledger.markout_5s_samples[0] > 0.0
    assert summary["merges_completed"] >= 1
    assert summary["merged_shares"] >= 25.0
    assert summary["windows_settled"] == 1
    assert summary["realized_pnl"] > 0.0

    status_file = tmp_path / "paper_status.json"
    events_file = tmp_path / "paper_events.jsonl"
    assert status_file.exists()
    assert events_file.exists()
    status = json.loads(status_file.read_text())
    assert status["windows_settled"] == 1
    assert status["realized_pnl"] > 0.0
    assert "blocked_by_reason" in status
    assert "sigma_1m_bps" in status
    assert status["sigma_1m_bps"] > 0.0
    assert "active_window_snapshots" in status
    engine.dispose()


def test_btc_5m_paper_config_and_cli_dry_run(tmp_path: Path) -> None:
    params = load_params("config/btc_5m_paper.json")
    assert params.interval_mins == 5
    assert params.maker_entry_edge == 0.030
    assert params.max_fair_overpay == -0.02
    assert params.entry_cutoff_sec == 60.0
    assert params.entry_cutoff_pct == 0.80
    assert params.max_delta_cents_per_bp == 0.0
    assert params.spot_shock_3000ms_bps == 3.0
    assert params.tp_min_tau_sec == 30.0
    assert params.max_flips == 0

    res = runner.invoke(
        app,
        [
            "paper",
            "--config",
            "config/btc_5m_paper.json",
            "--proxy",
            "http://127.0.0.1:10819",
            "--data-dir",
            str(tmp_path / "paper_out"),
            "--dry-run",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Paper Trading Dry-Run Validation" in res.output
    assert "SandboxExecutionClient" in res.output
    assert "http://127.0.0.1:10819" in res.output


def test_paper_clock_skew_zero_spurious_cooldown_or_pre_open_cancels(tmp_path: Path) -> None:
    """2-second Binance vs Polymarket clock skew must cause ZERO cooldown/pre_open cancels."""
    params = StrategyParams(
        symbol="BTC",
        interval_mins=5,
        clip_shares=25.0,
        max_net_shares=100.0,
        min_open_sec=10.0,
        entry_cutoff_sec=40.0,
        maker_entry_edge=0.02,
        max_fair_overpay=0.00,
        max_delta_cents_per_bp=0.0,
        spot_shock_500ms_bps=3.5,
        cancel_cooldown_ms=3000,
    )
    t0 = 1_796_470_000 * _NS
    t_end = t0 + 300 * _NS
    skew_ns = 2 * _NS  # Polymarket ts_event lags Binance ts_event by 2.0 seconds

    engine, spot_id, up_id, dn_id = _build_paper_backtest_engine(
        t0=t0,
        t_end=t_end,
        condition_id="0xSKEW_TEST",
    )
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=spot_id,
        up_instrument_id=up_id,
        down_instrument_id=dn_id,
        condition_id="0xSKEW_TEST",
        window_start_ns=t0,
        window_end_ns=t_end,
        params=params,
        strategy_id=StrategyId("PAPER-SKEW-001"),
    )
    strat = PaperBuyOnlyMMStrategy(
        cfg,
        base_latency_ms=100,
        cancel_latency_ms=100,
        merge_delay_sec=10.0,
        data_dir=tmp_path,
    )
    engine.add_strategy(strat)

    def _skewed_quote(inst_id: InstrumentId, bid: float, ask: float, ts_event: int, ts_init: int):
        return QuoteTick(
            instrument_id=inst_id,
            bid_price=Price(bid, 2),
            ask_price=Price(ask, 2),
            bid_size=Quantity(100.0, 2),
            ask_size=Quantity(100.0, 2),
            ts_event=ts_event,
            ts_init=ts_init,
        )

    data: list[QuoteTick] = [
        _quote(spot_id, 50000.0, 50000.0, t0),
        _quote(up_id, 0.70, 0.72, t0 + 5 * _NS),
        _quote(dn_id, 0.28, 0.30, t0 + 5 * _NS),
    ]
    # 1. Cross min_open_sec=10s on Binance, then receive 2s-skewed Polymarket quotes
    t_open_cross = t0 + 10_500_000_000
    data.append(_quote(spot_id, 50150.0, 50150.0, t_open_cross))
    for i in range(10):
        init_ts = t_open_cross + (i + 1) * 50_000_000
        poly_event_ts = init_ts - skew_ns  # < min_open_sec!
        data.append(_skewed_quote(up_id, 0.70, 0.72, poly_event_ts, init_ts))
        data.append(_skewed_quote(dn_id, 0.28, 0.30, poly_event_ts, init_ts + 1))

    # 2. Trigger real -5 bps adverse shock at t0 + 20s -> cancel_on_move_500ms
    t_shock = t0 + 20 * _NS
    data.append(_quote(spot_id, 50150.0, 50150.0, t_shock))
    data.append(_quote(spot_id, 50120.0, 50120.0, t_shock + 200_000_000))

    # 3. Advance past 3s cooldown, submit fresh bid, interleave 20 skewed Polymarket quotes
    t_after_cd = t_shock + 3_500_000_000
    data.append(_quote(spot_id, 50150.0, 50150.0, t_after_cd))
    for i in range(20):
        b_ts = t_after_cd + (i + 1) * 40_000_000
        p_event_ts = b_ts - skew_ns
        data.append(_quote(spot_id, 50150.0, 50150.0, b_ts))
        data.append(_skewed_quote(up_id, 0.70, 0.72, p_event_ts, b_ts + 1))
        data.append(_skewed_quote(dn_id, 0.28, 0.30, p_event_ts, b_ts + 2))

    # 4. Passive fill with skewed Polymarket ts_event
    fill_init_ts = t_after_cd + 1_200_000_000
    data.append(_skewed_quote(up_id, 0.68, 0.70, fill_init_ts - skew_ns, fill_init_ts))

    engine.add_data(data)
    engine.run()

    summary = strat.get_paper_summary()
    assert summary["cancels_by_reason"].get("cancel_on_move_500ms", 0) >= 1
    assert summary["cancels_by_reason"].get("pre_open", 0) == 0
    assert summary["cancels_by_reason"].get("cooldown", 0) == 0
    assert summary["maker_fills"] >= 1
    engine.dispose()


def test_paper_settle_unsubscribes_prunes_instrument_close_and_heartbeat_rss(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Native housekeeping settles (preferring InstrumentClose), unsubscribes & logs RSS."""
    params = StrategyParams(symbol="BTC", interval_mins=5)
    spot_id = InstrumentId.from_str("BTCUSDT.BINANCE")
    up_id = InstrumentId.from_str("0xPRUNE-UP.POLYMARKET")
    dn_id = InstrumentId.from_str("0xPRUNE-DN.POLYMARKET")
    t0 = 1_796_470_000 * _NS
    t_end = t0 + 300 * _NS

    cfg = BuyOnlyMMConfig(
        spot_instrument_id=spot_id,
        params=params,
        strategy_id=StrategyId("PAPER-PRUNE-001"),
    )
    strat = PaperBuyOnlyMMStrategy(cfg, data_dir=tmp_path)

    unsub_quotes: list[InstrumentId] = []
    unsub_closes: list[InstrumentId] = []
    canceled_all: list[InstrumentId] = []
    monkeypatch.setattr(strat, "unsubscribe_quotes", unsub_quotes.append)
    monkeypatch.setattr(strat, "unsubscribe_instrument_close", unsub_closes.append)
    monkeypatch.setattr(strat, "cancel_all_orders", canceled_all.append)

    sm = WindowStateMachine("0xPRUNE", t0, t_end, params, vol_estimator=strat._vol_estimator)
    sm.on_fill("Down", 25.0, 0.60, is_taker=False, ts_ns=t0 + 30 * _NS, intent=OrderIntent.BUILD)
    ctx = _WindowContext("0xPRUNE", up_id, dn_id, sm)
    strat._windows["0xPRUNE"] = ctx
    strat._inst_to_window[up_id] = ("0xPRUNE", "Up")
    strat._inst_to_window[dn_id] = ("0xPRUNE", "Down")
    strat._order_to_window["PAPER-STALE-1"] = ("0xPRUNE", OrderIntent.BUILD)
    strat._pending_cancel_cids.add("PAPER-STALE-1")
    strat._pending_instruments["0xEXPIRED_SINGLE"] = {
        "Up": SimpleNamespace(expiration_ns=t0 + 60 * _NS),  # type: ignore[dict-item]
    }
    strat._window_cost["0xPRUNE"] = 15.0

    # Deliver official Polymarket InstrumentClose resolving Down=1.00 (overrides spot TWAP!)
    strat.on_instrument_close(
        InstrumentClose(
            instrument_id=dn_id,
            close_price=Price(1.00, 2),
            close_type=InstrumentCloseType.SETTLEMENT,
            ts_event=t_end + _NS,
            ts_init=t_end + _NS,
        )
    )
    assert ctx.resolved_winner == "Down"

    # Trigger native window_housekeeping timer past t_end + 5s grace
    strat.on_time_event(SimpleNamespace(name="window_housekeeping", ts_event=t_end + 6 * _NS))

    assert set(unsub_quotes) == {up_id, dn_id}
    assert set(unsub_closes) == {up_id, dn_id}
    assert set(canceled_all) == {up_id, dn_id}
    assert "0xPRUNE" not in strat._windows
    assert up_id not in strat._inst_to_window
    assert dn_id not in strat._inst_to_window
    assert "PAPER-STALE-1" not in strat._order_to_window
    assert "PAPER-STALE-1" not in strat._pending_cancel_cids
    assert "0xEXPIRED_SINGLE" not in strat._pending_instruments
    assert strat.ledger.resolved_by_exchange == 1
    assert strat.ledger.realized_pnl == 10.0  # 25 * $1.00 - $15.00

    # Verify paper_heartbeat runs gc.collect() and records positive rss_mb in paper_status.json
    gc_calls = 0
    real_gc_collect = gc.collect

    def _spy_gc_collect() -> int:
        nonlocal gc_calls
        gc_calls += 1
        return real_gc_collect()

    monkeypatch.setattr("poly_mm.paper.gc.collect", _spy_gc_collect)
    strat.on_time_event(SimpleNamespace(name="paper_heartbeat", ts_event=t_end + 65 * _NS))
    assert gc_calls == 1
    status = json.loads((tmp_path / "paper_status.json").read_text())
    assert isinstance(status["rss_mb"], float)
    assert status["rss_mb"] > 0.0
    assert isinstance(status["phys_footprint_mb"], float)
    assert status["phys_footprint_mb"] > 0.0
    assert status["resolved_by_exchange"] == 1


def test_paper_200k_ticks_flat_memory_and_throttle(tmp_path: Path) -> None:
    """200k synthetic spot ticks must stay flat in memory and throttle redundant book evals."""
    params = StrategyParams(
        symbol="BTC",
        interval_mins=5,
        clip_shares=25.0,
        max_net_shares=100.0,
        min_open_sec=10.0,
        entry_cutoff_sec=40.0,
        spot_shock_500ms_bps=3.5,
    )
    spot_id = InstrumentId.from_str("BTCUSDT.BINANCE")
    up_id = InstrumentId.from_str("0xMEM-UP.POLYMARKET")
    dn_id = InstrumentId.from_str("0xMEM-DN.POLYMARKET")
    t0 = 1_796_470_000 * _NS
    t_end = t0 + 300 * _NS

    cfg = BuyOnlyMMConfig(
        spot_instrument_id=spot_id,
        params=params,
        strategy_id=StrategyId("PAPER-MEM-001"),
    )
    strat = PaperBuyOnlyMMStrategy(cfg, data_dir=tmp_path)
    sm = WindowStateMachine("0xMEM", t0, t_end, params, vol_estimator=strat._vol_estimator)
    ctx = _WindowContext("0xMEM", up_id, dn_id, sm)
    strat._windows["0xMEM"] = ctx
    strat._inst_to_window[up_id] = ("0xMEM", "Up")
    strat._inst_to_window[dn_id] = ("0xMEM", "Down")
    strat._window_cost["0xMEM"] = 0.0

    # Prime window open & neutral book (no orders placed so no live engine needed)
    strat.on_quote(_quote(spot_id, 70000.0, 70000.0, t0))
    strat.on_quote(_quote(up_id, 0.50, 0.52, t0 + 15 * _NS))
    strat.on_quote(_quote(dn_id, 0.48, 0.50, t0 + 15 * _NS))

    # Measure Python heap delta across 200,000 high-frequency Binance spot ticks (1ms apart)
    gc.collect()
    tracemalloc.start()
    try:
        base_current, _ = tracemalloc.get_traced_memory()
        base_ts = t0 + 16 * _NS
        for i in range(200_000):
            ts = base_ts + i * 1_000_000  # 1ms spacing = 200s total inside the 5m window
            px = 70000.5 + (i % 4) * 0.002  # < $0.01 jitter -> exercises 50ms eval throttle
            strat.on_quote(_quote(spot_id, px, px + 0.01, ts))
        gc.collect()
        after_current, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    heap_growth_mb = (after_current - base_current) / (1024.0 * 1024.0)
    assert heap_growth_mb < 5.0, f"Unexpected heap growth over 200k ticks: {heap_growth_mb:.2f} MiB"
    assert len(sm.shock_monitor._buf_500) <= 502
    assert len(sm.shock_monitor._buf_1500) <= 1502
    assert len(sm.shock_monitor._buf_3000) <= 3002
    assert len(sm.shock_monitor._sec_counts) <= 60
    assert len(sm.shock_monitor._sec_prices) <= 305
    assert len(strat._spot_twap) <= 600
    assert strat._vol_estimator.sample_count <= 60
    assert strat.ledger.spot_ticks == 200_001


def test_telegram_notifier_noop_throttle_and_async_delivery(monkeypatch) -> None:
    """TelegramNotifier must be O(1) no-op when unconfigured and non-blocking when enabled."""
    from poly_mm.telegram import TelegramNotifier

    disabled = TelegramNotifier.from_env(env={})
    assert disabled.enabled is False
    assert disabled.send("hello") is False
    assert disabled.send_throttled("k", "hello") is False

    posted: list[str] = []

    class _Resp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    class _FakeOpener:
        def open(self, req, timeout=8.0):
            _ = timeout
            posted.append(json.loads(req.data.decode("utf-8"))["text"])
            return _Resp()

    monkeypatch.setattr(TelegramNotifier, "_build_opener", staticmethod(lambda _p: _FakeOpener()))
    notifier = TelegramNotifier(bot_token="123:ABC", chat_id="999")
    assert notifier.enabled is True
    assert notifier.send("msg-1") is True
    assert notifier.send_throttled("dup", "alert-1", min_interval_sec=60.0) is True
    assert notifier.send_throttled("dup", "alert-2", min_interval_sec=60.0) is False
    notifier.stop(wait_sec=2.0)

    assert posted == ["msg-1", "alert-1"]
    assert notifier.sent_count == 2
    assert notifier.error_count == 0


def test_sqlite_trade_store_and_emoji_tg_formatters(tmp_path: Path) -> None:
    """TradeStore persists fills/windows/capital events via WAL and formats emoji TG alerts."""
    from poly_mm.storage import TradeStore
    from poly_mm.telegram import format_fill_alert, format_window_alert

    db_path = tmp_path / "trades.db"
    store = TradeStore(db_path)
    store.record_fill(
        mode="LIVE",
        symbol="BTC",
        interval_mins=5,
        condition_id="0xWIN1",
        order_id="O-1",
        outcome="Up",
        intent="BUILD",
        liquidity="MAKER",
        qty=5.0,
        price=0.58,
        fee=0.0,
        spot_mid=43500.0,
    )
    store.record_capital_event(
        mode="LIVE",
        symbol="BTC",
        interval_mins=5,
        condition_id="0xWIN1",
        event_type="MERGE",
        amount_usdc=5.0,
    )
    store.record_window_result(
        mode="LIVE",
        symbol="BTC",
        interval_mins=5,
        condition_id="0xWIN1",
        winner="Up",
        resolution_source="instrument_close",
        side_traded="Up",
        spot_open=43450.0,
        spot_close=43550.0,
        up_shares=0.0,
        dn_shares=0.0,
        merged_shares=5.0,
        total_cost=3.30,
        total_fees=0.0,
        payout=5.0,
        net_pnl=1.70,
        cumulative_pnl=1.70,
        maker_fills=2,
        taker_fills=0,
        flips=0,
    )
    store.flush()
    summary = TradeStore.query_summary(db_path, mode="LIVE")
    w5, l5, pnl5 = TradeStore.query_target_stats(
        db_path, mode="LIVE", symbol="BTC", interval_mins=5
    )
    w15, l15, pnl15 = TradeStore.query_target_stats(
        db_path, mode="LIVE", symbol="BTC", interval_mins=15
    )
    store.close()

    assert (w5, l5, pnl5) == (1, 0, 1.70)
    assert (w15, l15, pnl15) == (0, 0, 0.0)
    assert summary["exists"] is True
    assert summary["fills"]["total_fills"] == 1
    assert summary["fills"]["maker_fills"] == 1
    assert summary["windows"]["traded_windows"] == 1
    assert summary["windows"]["wins"] == 1
    assert summary["windows"]["total_pnl"] == 1.70
    assert len(summary["recent_windows"]) == 1

    res = runner.invoke(app, ["stats", "--db", str(db_path), "--mode", "LIVE"])
    assert res.exit_code == 0, res.output
    assert "SQLite Trade Ledger" in res.output
    assert "+1.70" in res.output

    fill_msg = format_fill_alert(
        mode="LIVE",
        time_bj="12-06 10:45:00",
        symbol="BTC",
        interval_mins=5,
        outcome="Up",
        amount_usdc=2.90,
        price=0.58,
        qty=5.0,
        intent="BUILD",
        book_up_bid=0.58,
        book_up_ask=0.60,
        book_dn_bid=0.40,
        book_dn_ask=0.42,
    )
    assert "⚡ 实盘开仓\n\n" in fill_msg
    assert "🕐 10:45:00" in fill_msg
    assert "🎯 BTC 5m · 买Up" in fill_msg
    assert "💵 $2.90 (5股)" in fill_msg
    assert "📈 58¢ · 1.72x" in fill_msg
    assert "盘口" not in fill_msg

    win_msg = format_window_alert(
        mode="PAPER",
        time_bj="12-06 10:45:05",
        symbol="BTC",
        interval_mins=5,
        side_label="Up",
        amount_usdc=23.00,
        net_pnl=2.00,
        cumulative_pnl=15.20,
        wins=4,
        losses=2,
    )
    assert "🟢 模拟结算\n\n" in win_msg
    assert "🎯 BTC 5m\n" in win_msg
    assert "Up" not in win_msg and "Down" not in win_msg
    assert "💵 投入 $23.00" in win_msg
    assert "💰 盈亏 +$2.00" in win_msg
    assert "📊 累计 +$15.20" in win_msg
    assert "🏆 胜率 66.7% (4/6)" in win_msg


