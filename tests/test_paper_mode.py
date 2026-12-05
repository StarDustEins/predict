"""Unit tests for real-time PaperBuyOnlyMMStrategy and `poly-mm paper` CLI."""

from __future__ import annotations

import gc
import json
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

from nautilus_trader.model import InstrumentId, Price, Quantity, QuoteTick, StrategyId
from typer.testing import CliRunner

from poly_mm.cli import app
from poly_mm.config import BuyOnlyMMConfig, StrategyParams, load_params
from poly_mm.paper import PaperBuyOnlyMMStrategy
from poly_mm.state_machine import BookTop, OrderIntent, WindowStateMachine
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


def test_paper_strategy_maker_fill_merge_markout_and_settlement(tmp_path: Path) -> None:
    params = StrategyParams(
        symbol="BTC",
        interval_mins=5,
        clip_shares=25.0,
        max_net_shares=100.0,
        min_open_sec=10.0,
        entry_cutoff_sec=40.0,
        maker_entry_edge=0.02,
        tp_min_margin_cents=0.10,
        tp_max_opp_price=0.20,
        min_merge_shares=10.0,
    )
    spot_id = InstrumentId.from_str("BTCUSDT.BINANCE")
    up_id = InstrumentId.from_str("0xTEST-UP.POLYMARKET")
    dn_id = InstrumentId.from_str("0xTEST-DN.POLYMARKET")

    t0 = 1_796_470_000 * _NS
    t_end = t0 + 300 * _NS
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

    sm = WindowStateMachine(
        condition_id="0xPAPER_TEST",
        window_start_ns=t0,
        window_end_ns=t_end,
        params=params,
        vol_estimator=strat._vol_estimator,
    )
    ctx = _WindowContext(
        condition_id="0xPAPER_TEST",
        up_instrument_id=up_id,
        down_instrument_id=dn_id,
        sm=sm,
    )
    strat._windows["0xPAPER_TEST"] = ctx
    strat._inst_to_window[up_id] = ("0xPAPER_TEST", "Up")
    strat._inst_to_window[dn_id] = ("0xPAPER_TEST", "Down")
    strat._window_cost["0xPAPER_TEST"] = 0.0

    # Establish open spot at t0
    strat.on_quote(_quote(spot_id, 50000.0, 50000.0, t0))
    # Spot trends up at t0+20s -> favorite Up around 0.72, place resting Maker bid
    strat.on_quote(_quote(spot_id, 50120.0, 50120.0, t0 + 20 * _NS))
    strat.on_quote(_quote(up_id, 0.70, 0.72, t0 + 21 * _NS))
    strat.on_quote(_quote(dn_id, 0.28, 0.30, t0 + 21 * _NS))
    assert strat.ledger.orders_submitted >= 1
    assert strat.ledger.sell_orders_submitted == 0

    # Market dips through resting Maker bid at t0+22s -> fills passively
    resting_px = next(iter(strat._resting.values())).price
    strat.on_quote(_quote(up_id, max(0.01, resting_px - 0.02), resting_px, t0 + 22 * _NS))
    assert strat.ledger.maker_fills >= 1

    # 6s later spot continues up -> 5s markout evaluated cleanly
    strat.on_quote(_quote(spot_id, 50300.0, 50300.0, t0 + 28 * _NS))
    assert len(strat.ledger.markout_5s_samples) >= 1
    assert strat.ledger.markout_5s_samples[0] > 0.0

    # Strong rally -> Down drops to 0.05 -> old BUILD cancels, TP_LOCK Maker bid placed on Down
    strat.on_quote(_quote(up_id, 0.94, 0.96, t0 + 120 * _NS))
    strat.on_quote(_quote(dn_id, 0.04, 0.06, t0 + 120 * _NS))
    # Advance past 100ms cancel latency + 100ms placement latency so TP_LOCK bid is live
    strat.on_quote(_quote(dn_id, 0.04, 0.06, t0 + 121 * _NS))
    # Down ask touches resting TP bid -> filled -> RequestMerge queued
    strat.on_quote(_quote(dn_id, 0.02, 0.03, t0 + 122 * _NS))
    # Advance past merge delay -> merge confirmed
    strat.on_quote(_quote(spot_id, 50320.0, 50320.0, t0 + 140 * _NS))
    assert strat.ledger.merges_completed >= 1
    assert strat.ledger.merged_shares >= 25.0

    # Settle after window end
    strat.on_quote(_quote(spot_id, 50350.0, 50350.0, t_end + 5 * _NS))
    assert strat.ledger.windows_settled == 1
    assert strat.ledger.realized_pnl > 0.0
    assert strat.ledger.sell_orders_submitted == 0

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
    assert isinstance(BookTop(0.5, 0.51), BookTop)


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
    assert params.max_flips == 1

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
        spot_shock_500ms_bps=3.5,
        cancel_cooldown_ms=3000,
    )
    spot_id = InstrumentId.from_str("BTCUSDT.BINANCE")
    up_id = InstrumentId.from_str("0xSKEW-UP.POLYMARKET")
    dn_id = InstrumentId.from_str("0xSKEW-DN.POLYMARKET")

    t0 = 1_796_470_000 * _NS
    t_end = t0 + 300 * _NS
    skew_ns = 2 * _NS  # Polymarket ts_event lags Binance ts_event by 2.0 seconds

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
    sm = WindowStateMachine(
        condition_id="0xSKEW_TEST",
        window_start_ns=t0,
        window_end_ns=t_end,
        params=params,
        vol_estimator=strat._vol_estimator,
    )
    ctx = _WindowContext(
        condition_id="0xSKEW_TEST",
        up_instrument_id=up_id,
        down_instrument_id=dn_id,
        sm=sm,
    )
    strat._windows["0xSKEW_TEST"] = ctx
    strat._inst_to_window[up_id] = ("0xSKEW_TEST", "Up")
    strat._inst_to_window[dn_id] = ("0xSKEW_TEST", "Down")
    strat._window_cost["0xSKEW_TEST"] = 0.0

    # Prime window open & initial book right at pre_open boundary
    strat.on_quote(_quote(spot_id, 50000.0, 50000.0, t0))
    strat.on_quote(_quote(up_id, 0.70, 0.72, t0 + 5 * _NS))
    strat.on_quote(_quote(dn_id, 0.28, 0.30, t0 + 5 * _NS))

    # 1. Pre-open boundary under 2s skew:
    #    Binance crosses t0 + 10.5s (past min_open_sec=10s) -> submits Maker bid;
    #    Polymarket arrives immediately after with ts_event = t0 + 8.5s (< min_open_sec!).
    t_open_cross = t0 + 10_500_000_000
    strat.on_quote(_quote(spot_id, 50150.0, 50150.0, t_open_cross))
    assert strat.ledger.orders_submitted == 1
    assert len(strat._resting) == 1

    for i in range(10):
        poly_ts = t_open_cross - skew_ns + i * 50_000_000  # 8.5s .. 8.95s < 10s
        strat.on_quote(_quote(up_id, 0.70, 0.72, poly_ts))
        strat.on_quote(_quote(dn_id, 0.28, 0.30, poly_ts))

    assert strat.ledger.cancels_by_reason.get("pre_open", 0) == 0
    assert len(strat._resting) == 1

    # 2. Cancel-on-Move + cooldown boundary under 2s skew:
    #    Trigger real -5 bps adverse shock on Binance at t0 + 20.0s -> cancel_on_move_500ms,
    #    setting cancel_cooldown_until_ns = t0 + 23.0s.
    t_shock = t0 + 20 * _NS
    strat.on_quote(_quote(spot_id, 50150.0, 50150.0, t_shock))
    strat.on_quote(_quote(spot_id, 50120.0, 50120.0, t_shock + 200_000_000))
    assert strat.ledger.cancels_by_reason.get("cancel_on_move_500ms", 0) == 1

    # Advance past 3s cooldown on Binance -> fresh Maker bid submitted at t0 + 23.5s
    t_after_cd = t_shock + 3_500_000_000
    strat.on_quote(_quote(spot_id, 50150.0, 50150.0, t_after_cd))
    assert len(strat._resting) == 1
    resting_order = next(iter(strat._resting.values()))
    assert resting_order.cancel_effective_ns is None

    # Interleave 20 Polymarket quotes whose ts_event is 2s behind Binance (t0 + 21.5s..22.5s),
    # strictly < cancel_cooldown_until_ns (t0 + 23.2s) if raw ts_event were trusted!
    for i in range(20):
        b_ts = t_after_cd + (i + 1) * 40_000_000
        p_ts = b_ts - skew_ns
        strat.on_quote(_quote(spot_id, 50150.0, 50150.0, b_ts))
        strat.on_quote(_quote(up_id, 0.70, 0.72, p_ts))
        strat.on_quote(_quote(dn_id, 0.28, 0.30, p_ts))

    assert strat.ledger.cancels_by_reason.get("cooldown", 0) == 0
    assert strat.ledger.cancels_by_reason.get("pre_open", 0) == 0
    assert len(strat._resting) == 1

    # Resting order fills cleanly even when the fill quote carries a 2s-lagged Polymarket ts_event
    fill_px = next(iter(strat._resting.values())).price
    strat.on_quote(
        _quote(up_id, max(0.01, fill_px - 0.02), fill_px, t_after_cd + 1_000_000_000 - skew_ns)
    )
    assert strat.ledger.maker_fills == 1
    assert strat.ledger.cancels_by_reason.get("cooldown", 0) == 0
    assert strat.ledger.cancels_by_reason.get("pre_open", 0) == 0


def test_paper_settle_unsubscribes_prunes_and_heartbeat_logs_rss(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Settlement must unsubscribe expired streams, prune maps, and heartbeat logs rss_mb."""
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

    unsubscribed: list[InstrumentId] = []
    monkeypatch.setattr(strat, "unsubscribe_quotes", unsubscribed.append)

    sm = WindowStateMachine("0xPRUNE", t0, t_end, params, vol_estimator=strat._vol_estimator)
    ctx = _WindowContext("0xPRUNE", up_id, dn_id, sm)
    strat._windows["0xPRUNE"] = ctx
    strat._inst_to_window[up_id] = ("0xPRUNE", "Up")
    strat._inst_to_window[dn_id] = ("0xPRUNE", "Down")
    strat._order_to_window["PAPER-STALE-1"] = ("0xPRUNE", OrderIntent.BUILD)
    strat._pending_instruments["0xEXPIRED_SINGLE"] = {
        "Up": SimpleNamespace(expiration_ns=t0 + 60 * _NS),  # type: ignore[dict-item]
    }
    strat._window_cost["0xPRUNE"] = 0.0

    # Trigger window settlement past t_end + 2s
    strat.on_quote(_quote(spot_id, 50000.0, 50000.0, t_end + 5 * _NS))

    assert set(unsubscribed) == {up_id, dn_id}
    assert "0xPRUNE" not in strat._windows
    assert up_id not in strat._inst_to_window
    assert dn_id not in strat._inst_to_window
    assert "PAPER-STALE-1" not in strat._order_to_window
    assert "0xEXPIRED_SINGLE" not in strat._pending_instruments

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

    # Prime window open and books
    strat.on_quote(_quote(spot_id, 70000.0, 70000.0, t0))
    strat.on_quote(_quote(up_id, 0.65, 0.67, t0 + 15 * _NS))
    strat.on_quote(_quote(dn_id, 0.33, 0.35, t0 + 15 * _NS))

    # Measure Python heap delta across 200,000 high-frequency Binance spot ticks (1ms apart)
    gc.collect()
    tracemalloc.start()
    try:
        base_current, _ = tracemalloc.get_traced_memory()
        base_ts = t0 + 16 * _NS
        for i in range(200_000):
            ts = base_ts + i * 1_000_000  # 1ms spacing = 200s total inside the 5m window
            px = 70050.0 + (i % 4) * 0.002  # < $0.01 jitter -> exercises 50ms eval throttle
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
