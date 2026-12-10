"""Unit and integration tests for BTC 5m v5 core primitives:
- Blended fast+slow RollingSubsampledVolEstimator
- Real-time CrossAssetConfirmMonitor (ETH vs BTC)
- UTC Session Regime Scheduler
- WindowStateMachine anti-self-cancel toggles, vol floor, & BUILD-only guard isolation
- Strict 1-Clip & session-scaled dynamic sizing
- Multi-symbol Binance feed & BuyOnlyFavoriteMMStrategy ETH quote routing
"""

from __future__ import annotations

import gc
import math
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
from nautilus_trader.adapters.polymarket import POLYMARKET_VENUE
from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
from nautilus_trader.common import LoggerConfig, TimeEvent
from nautilus_trader.core import UUID4
from nautilus_trader.execution import MakerTakerFeeModel
from nautilus_trader.model import (
    AccountType,
    BookType,
    ClientOrderId,
    Currency,
    InstrumentId,
    Money,
    OmsType,
    Price,
    Quantity,
    QuoteTick,
    StrategyId,
    Symbol,
    TraderId,
    Venue,
)
from pydantic import ValidationError

from poly_mm.backtest import BINANCE_VENUE, _make_binary_option, _make_spot_instrument
from poly_mm.config import BuyOnlyMMConfig, StrategyParams, load_params
from poly_mm.cross_asset import CrossAssetConfirmMonitor
from poly_mm.node import build_binance_data_config
from poly_mm.pricing import RollingSubsampledVolEstimator
from poly_mm.session_regime import evaluate_session_regime
from poly_mm.sizing import BankrollTracker, compute_dynamic_sizing
from poly_mm.state_machine import (
    BookTop,
    CancelOrder,
    OrderIntent,
    PlaceMakerBid,
    PlaceTakerBuy,
    WindowStateMachine,
)
from poly_mm.storage import TradeStore
from poly_mm.strategy import BuyOnlyFavoriteMMStrategy, _WindowContext

NS_PER_SEC = 1_000_000_000
NS_PER_MS = 1_000_000

# 2026-12-06 04:00:00 UTC == 12:00:00 BJ (day session)
UTC_DAY_START = 1_796_529_600
# 2026-12-06 14:00:00 UTC == 22:00:00 BJ (night fakeout session)
UTC_NIGHT_START = 1_796_565_600
# 2026-12-06 18:00:00 UTC == 02:00:00 BJ (late_night session)
UTC_LATE_START = 1_796_580_000


def test_fast_slow_vol_estimator_reacts_to_shock_and_preserves_legacy() -> None:
    legacy = RollingSubsampledVolEstimator(
        default_sigma_1m_bps=12.0,
        lookback_sec=900.0,
        sample_sec=15.0,
        iv_scale=1.0,
        min_sigma_1m_bps=5.0,
        max_sigma_1m_bps=60.0,
        fast_lookback_sec=0.0,
    )
    blended = RollingSubsampledVolEstimator(
        default_sigma_1m_bps=12.0,
        lookback_sec=900.0,
        sample_sec=15.0,
        iv_scale=1.0,
        min_sigma_1m_bps=5.0,
        max_sigma_1m_bps=60.0,
        fast_lookback_sec=180.0,
    )

    # 12 minutes of calm ~6 bp/m oscillation
    px = 100_000.0
    t_ms = 1_000_000
    for i in range(49):
        step = 0.0003 * (1 if i % 2 == 0 else -1)
        px *= 1.0 + step
        t_ms += 15_000
        legacy.update(px, t_ms)
        blended.update(px, t_ms)

    assert math.isclose(legacy.sigma_1m_bps, blended.sigma_1m_bps, rel_tol=1e-9)

    # 3 minutes of sudden 25 bp per 15s shock (equivalent to ~50 bp/m)
    for i in range(12):
        step = 0.0025 * (1 if i % 2 == 0 else -1)
        px *= 1.0 + step
        t_ms += 15_000
        legacy.update(px, t_ms)
        blended.update(px, t_ms)

    # Blended estimator picks up the fast regime jump immediately while slow lags behind
    assert blended.sigma_1m_bps > legacy.sigma_1m_bps * 1.4
    assert blended.sigma_1m_bps >= 35.0


def test_cross_asset_monitor_returns_opposite_and_staleness() -> None:
    mon = CrossAssetConfirmMonitor(lookback_sec=60.0, max_stale_ms=5000)

    t0 = 1_000_000
    mon.update_primary(100_000.0, t0)
    mon.update_reference(3_000.0, t0)

    # Insufficient horizon span (< 30s) -> not ready
    mon.update_primary(100_050.0, t0 + 10_000)
    mon.update_reference(3_001.5, t0 + 10_000)
    snap_short = mon.snapshot(t0 + 10_000)
    assert snap_short.ready is False
    assert snap_short.stale is False

    # At +60s: BTC +10bp, ETH +15bp -> ETH leads Up by +5bp
    mon.update_primary(100_100.0, t0 + 60_000)
    mon.update_reference(3_004.5, t0 + 60_000)
    snap_lead = mon.snapshot(t0 + 60_000)
    assert snap_lead.ready is True
    assert snap_lead.stale is False
    assert math.isclose(snap_lead.primary_ret_bps, 10.0, abs_tol=0.05)
    assert math.isclose(snap_lead.ref_ret_bps, 15.0, abs_tol=0.05)
    assert snap_lead.relative_lead_bps("Up") > 4.9
    assert snap_lead.is_opposite("Up", deadband_bps=0.5) is False

    # Stale reference feed (> 5000ms) marks snapshot stale and unready
    snap_stale = mon.snapshot(t0 + 66_000)
    assert snap_stale.stale is True
    assert snap_stale.ready is False

    # Fresh tick with ETH moving negative while BTC moves positive -> opposite!
    mon2 = CrossAssetConfirmMonitor(lookback_sec=60.0, max_stale_ms=5000)
    mon2.update_primary(100_000.0, t0)
    mon2.update_reference(3_000.0, t0)
    mon2.update_primary(100_050.0, t0 + 60_000)  # +5bp
    mon2.update_reference(2_998.5, t0 + 60_000)  # -5bp
    snap_opp = mon2.snapshot(t0 + 60_000)
    assert snap_opp.ready is True
    assert snap_opp.is_opposite("Up", deadband_bps=0.5) is True
    assert snap_opp.relative_lead_bps("Up") < -9.5


def test_session_regime_utc_mapping_and_validation() -> None:
    disabled = StrategyParams(session_regime_enabled=False, cross_asset_min_rel_bps=-1.0)
    prof_off = evaluate_session_regime(UTC_NIGHT_START * NS_PER_SEC, disabled)
    assert prof_off.name == "day"
    assert prof_off.risk_mult == 1.0
    assert prof_off.pause_build is False
    assert prof_off.min_eth_rel_bps == -1.0

    enabled = StrategyParams(
        session_regime_enabled=True,
        session_night_utc_hours=(13, 14, 15, 16),
        session_night_risk_mult=0.5,
        session_late_night_risk_mult=0.85,
        session_night_min_sigma_1m_bps=14.0,
        session_night_min_eth_rel_bps=-2.0,
        session_pause_utc_ranges=((805, 820),),  # 13:25-13:40 UTC
        cross_asset_min_rel_bps=None,
    )
    day_prof = evaluate_session_regime(UTC_DAY_START * NS_PER_SEC, enabled)
    assert day_prof.name == "day"
    assert day_prof.bj_hour == 12
    assert day_prof.risk_mult == 1.0
    assert day_prof.min_eth_rel_bps is None

    night_prof = evaluate_session_regime(UTC_NIGHT_START * NS_PER_SEC, enabled)
    assert night_prof.name == "night"
    assert night_prof.utc_hour == 14
    assert night_prof.bj_hour == 22
    assert night_prof.risk_mult == 0.5
    assert night_prof.min_sigma_1m_bps == 14.0
    assert night_prof.min_eth_rel_bps == -2.0

    # 13:30 UTC falls inside (805, 820) pause window
    pause_ns = (UTC_NIGHT_START - 1800) * NS_PER_SEC  # 13:30 UTC
    pause_prof = evaluate_session_regime(pause_ns, enabled)
    assert pause_prof.name == "paused"
    assert pause_prof.pause_build is True
    assert pause_prof.risk_mult == 0.0

    late_prof = evaluate_session_regime(UTC_LATE_START * NS_PER_SEC, enabled)
    assert late_prof.name == "late_night"
    assert late_prof.bj_hour == 2
    assert late_prof.risk_mult == 0.85

    with pytest.raises(ValidationError):
        StrategyParams(session_night_utc_hours=(24,))
    with pytest.raises(ValidationError):
        StrategyParams(session_pause_utc_ranges=((500, 400),))

    p_sym = StrategyParams(cross_asset_symbol=" ethusdt ")
    assert p_sym.cross_asset_symbol == "ETH"


def test_state_machine_rest_sec_keep_cheap_and_build_only_isolation() -> None:
    params = StrategyParams(
        clip_shares=5.0,
        max_net_shares=5.0,
        min_open_sec=10.0,
        entry_cutoff_sec=30.0,
        entry_cutoff_pct=0.90,
        entry_min_price=0.53,
        entry_max_price=0.85,
        min_fair_prob=0.54,
        max_fair_overpay=-0.015,
        max_delta_cents_per_bp=0.0,
        lazy_requote_max_ticks=0,
        min_order_rest_sec=2.0,
        keep_cheap_resting_bid=True,
        spot_shock_500ms_bps=3.5,
        spot_shock_pre_submit_guard=False,
        ma_enabled=False,
        session_regime_enabled=True,
        session_night_utc_hours=(13, 14, 15, 16),
        session_night_min_sigma_1m_bps=14.0,
        session_night_min_eth_rel_bps=-2.0,
        cross_asset_enabled=True,
        cross_asset_block_opposite=True,
        soft_sl_loss_cents=0.34,
        soft_sl_opp_price=0.74,
        soft_sl_fair_prob=0.68,
        hard_sl_loss_cents=0.42,
        hard_sl_opp_price=0.78,
        hard_sl_fair_prob=0.72,
    )
    t0 = UTC_NIGHT_START * NS_PER_SEC
    t_end = t0 + 300 * NS_PER_SEC
    mon = CrossAssetConfirmMonitor(lookback_sec=60.0, max_stale_ms=5000)
    sm = WindowStateMachine("cond-v5", t0, t_end, params, cross_asset_monitor=mon)
    sm.set_spot_open(100_000.0)

    # Warm BTC (+10bp) & ETH (+15bp) over 60s -> ETH leads BTC cleanly (+5bp >= -2bp)
    mon.update_primary(100_000.0, (UTC_NIGHT_START + 1) * 1000)
    mon.update_reference(3_000.0, (UTC_NIGHT_START + 1) * 1000)
    ts_62 = (UTC_NIGHT_START + 62) * NS_PER_SEC
    mon.update_primary(100_100.0, (UTC_NIGHT_START + 62) * 1000)
    mon.update_reference(3_004.5, (UTC_NIGHT_START + 62) * 1000)
    sm.on_spot_tick(100_100.0, ts_62)

    p_up, _ = sm._fair_probs(ts_62)
    bid_px = round(p_up - 0.03, 2)
    b_up = BookTop(bid=bid_px, ask=bid_px + 0.01, bid_size=100.0, ask_size=100.0)
    b_dn = BookTop(
        bid=round(0.99 - bid_px, 2),
        ask=round(1.00 - bid_px, 2),
        bid_size=100.0,
        ask_size=100.0,
    )

    acts = sm.on_book_update(ts_62 + 100 * NS_PER_MS, b_up, b_dn)
    bids = [a for a in acts if isinstance(a, PlaceMakerBid)]
    assert len(bids) == 1
    sm.on_order_acked(
        "M1",
        "Up",
        bids[0].price,
        bids[0].size,
        OrderIntent.BUILD,
        ts_62 + 100 * NS_PER_MS,
    )

    # 1. Within min_order_rest_sec=2.0 (at +0.5s), a 1-tick move MUST NOT trigger requote
    b_up_up1 = BookTop(
        bid=round(bids[0].price + 0.01, 2),
        ask=round(bids[0].price + 0.02, 2),
        bid_size=100.0,
        ask_size=100.0,
    )
    acts_hold = sm.on_book_update(ts_62 + 600 * NS_PER_MS, b_up_up1, b_dn)
    assert not any(isinstance(a, CancelOrder) for a in acts_hold)

    # 2. keep_cheap_resting_bid keeps resting bid when <= max_allowed_bid
    max_ok = round(p_up - 0.015, 2)
    if b_up_up1.bid <= max_ok:
        b_up_hi = BookTop(
            bid=round(max_ok + 0.02, 2),
            ask=round(max_ok + 0.03, 2),
            bid_size=100.0,
            ask_size=100.0,
        )
        acts_keep = sm.on_book_update(ts_62 + 700 * NS_PER_MS, b_up_hi, b_dn)
        assert not any(isinstance(a, CancelOrder) for a in acts_keep)

    # 3. Emergency cancel_on_move_500ms MUST bypass min_order_rest_sec immediately!
    sm.on_spot_tick(100_100.0, ts_62 + 650 * NS_PER_MS)
    acts_shock = sm.on_spot_tick(100_040.0, ts_62 + 900 * NS_PER_MS, b_up_up1, b_dn)
    assert any(
        isinstance(a, CancelOrder) and a.reason == "cancel_on_move_500ms"
        for a in acts_shock
    )
    sm.on_order_canceled("M1")

    # 4. Test ETH divergence blocking BUILD, while never blocking HARD_SL!
    ts_80 = (UTC_NIGHT_START + 80) * NS_PER_SEC
    # ETH flips negative while BTC stays positive -> opposite!
    mon.update_primary(100_120.0, (UTC_NIGHT_START + 80) * 1000)
    mon.update_reference(2_997.0, (UTC_NIGHT_START + 80) * 1000)
    sm.on_spot_tick(100_120.0, ts_80)
    acts_blk = sm.on_book_update(ts_80 + 100 * NS_PER_MS, b_up, b_dn)
    assert not any(isinstance(a, PlaceMakerBid) for a in acts_blk)
    assert sm.blocked_by_reason.get("eth_opposite", 0) >= 1

    # Inject Up position and crash spot Down so HARD_SL triggers despite ETH block
    sm.on_fill(
        "Up",
        5.0,
        0.70,
        False,
        ts_80 + 200 * NS_PER_MS,
        client_order_id="M2",
        intent=OrderIntent.BUILD,
    )
    # Force an active session pause too via replacing params reference for exit isolation check
    ts_85 = (UTC_NIGHT_START + 85) * NS_PER_SEC
    mon.update_primary(99_700.0, (UTC_NIGHT_START + 85) * 1000)
    mon.update_reference(3_020.0, (UTC_NIGHT_START + 85) * 1000)
    sm.on_spot_tick(99_700.0, ts_85)
    b_up_crash = BookTop(bid=0.14, ask=0.15, bid_size=100.0, ask_size=100.0)
    b_dn_crash = BookTop(bid=0.84, ask=0.85, bid_size=100.0, ask_size=100.0)
    acts_exit = sm.on_book_update(ts_85 + 100 * NS_PER_MS, b_up_crash, b_dn_crash)
    assert any(isinstance(a, PlaceTakerBuy) and a.intent == OrderIntent.HARD_SL for a in acts_exit)


def test_dynamic_sizing_strict_1clip_under_liq_cap_and_session_scale() -> None:
    params = StrategyParams(
        dynamic_sizing_enabled=True,
        dynamic_max_risk_pct=0.08,
        dynamic_clip_ratio=1.0,
        dynamic_ref_entry_price=0.674,
        dynamic_min_clip_shares=5.0,
        dynamic_max_clip_shares=75.0,
        dynamic_max_net_shares_cap=150.0,
        dynamic_min_free_reserve_pct=0.25,
    )
    # At high equity ($2000 -> ~237 > liq_clip_cap 75), strict 1-Clip caps both to 75
    d_high = compute_dynamic_sizing(
        equity_usdc=2000.0,
        free_usdc=2000.0,
        peak_equity_usdc=2000.0,
        params=params,
        sigma_1m_bps=15.0,
        session_risk_mult=1.0,
    )
    assert d_high.clip_shares == 75.0
    assert d_high.max_net_shares == 75.0
    assert d_high.capped_by_liquidity is True

    # Night session scale 0.50 halves risk budget cleanly and tags reason
    d_day = compute_dynamic_sizing(
        equity_usdc=200.0,
        free_usdc=200.0,
        peak_equity_usdc=200.0,
        params=params,
        sigma_1m_bps=15.0,
        session_risk_mult=1.0,
    )
    d_night = BankrollTracker(initial_equity_usdc=200.0).evaluate(
        equity_usdc=200.0,
        free_usdc=200.0,
        params=params,
        sigma_1m_bps=15.0,
        is_flat=True,
        session_risk_mult=0.5,
    )[0]
    assert d_night.clip_shares < d_day.clip_shares
    assert d_night.clip_shares == d_night.max_net_shares
    assert "session_scale" in d_night.reason


def test_binance_multi_symbol_and_strategy_eth_quote_routing() -> None:
    b_cfg = build_binance_data_config(symbol="BTC", extra_symbols=("ETH", "btc", "SOLUSDT"))
    assert list(b_cfg.instrument_provider.load_ids) == [
        "BTCUSDT.BINANCE",
        "ETHUSDT.BINANCE",
        "SOLUSDT.BINANCE",
    ]

    btc_id = InstrumentId(Symbol("BTCUSDT"), Venue("BINANCE"))
    eth_id = InstrumentId(Symbol("ETHUSDT"), Venue("BINANCE"))
    t0 = UTC_NIGHT_START * NS_PER_SEC
    t_end = t0 + 300 * NS_PER_SEC
    up_inst = _make_binary_option(
        condition_id="0xETHROUTE",
        token_suffix="UP",
        outcome="Up",
        activation_ns=t0,
        expiration_ns=t_end,
        symbol="BTC",
    )
    dn_inst = _make_binary_option(
        condition_id="0xETHROUTE",
        token_suffix="DN",
        outcome="Down",
        activation_ns=t0,
        expiration_ns=t_end,
        symbol="BTC",
    )
    params = StrategyParams(
        cross_asset_enabled=True,
        cross_asset_symbol="ETH",
        cross_asset_lookback_sec=60.0,
        ma_enabled=False,
    )
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=btc_id,
        cross_asset_instrument_id=eth_id,
        up_instrument_id=up_inst.id,
        down_instrument_id=dn_inst.id,
        condition_id="0xETHROUTE",
        window_start_ns=t0,
        window_end_ns=t_end,
        params=params,
        strategy_id=StrategyId("POLY-V5-ROUTE"),
    )
    strat = BuyOnlyFavoriteMMStrategy(cfg)
    assert strat._cross_asset_monitor is not None
    strat._windows["0xETHROUTE"] = _WindowContext(
        condition_id="0xETHROUTE",
        up_instrument_id=up_inst.id,
        down_instrument_id=dn_inst.id,
        sm=WindowStateMachine(
            "0xETHROUTE",
            t0,
            t_end,
            params,
            cross_asset_monitor=strat._cross_asset_monitor,
        ),
    )

    def mk_quote(inst_id: InstrumentId, px: str, ts_ns: int) -> QuoteTick:
        return QuoteTick(
            instrument_id=inst_id,
            bid_price=Price.from_str(px),
            ask_price=Price.from_str(px),
            bid_size=Quantity.from_str("1"),
            ask_size=Quantity.from_str("1"),
            ts_event=ts_ns,
            ts_init=ts_ns,
        )

    strat.on_quote(mk_quote(btc_id, "100000.00", (UTC_NIGHT_START + 1) * NS_PER_SEC))
    strat.on_quote(mk_quote(eth_id, "3000.00", (UTC_NIGHT_START + 1) * NS_PER_SEC))
    strat.on_quote(mk_quote(btc_id, "100100.00", (UTC_NIGHT_START + 62) * NS_PER_SEC))
    strat.on_quote(mk_quote(eth_id, "3006.00", (UTC_NIGHT_START + 62) * NS_PER_SEC))

    snap = strat._cross_asset_monitor.snapshot((UTC_NIGHT_START + 62) * 1000)
    assert snap.ready is True
    assert math.isclose(snap.primary_ret_bps, 10.0, abs_tol=0.05)
    assert math.isclose(snap.ref_ret_bps, 20.0, abs_tol=0.05)


def test_v5_candidate_config_loads_cleanly() -> None:
    cfg_path = (
        Path(__file__).resolve().parents[1] / "config" / "research" / "btc_5m_v5_candidate.json"
    )
    if not cfg_path.exists():
        pytest.skip("btc_5m_v5_candidate.json not generated yet")
    params = load_params(cfg_path)
    assert params.symbol == "BTC"
    assert params.interval_mins == 5
    assert params.vol_iv_scale >= 0.95
    assert params.vol_fast_lookback_sec > 0.0
    assert params.dynamic_clip_ratio == 1.0
    assert params.session_regime_enabled is True
    assert params.cross_asset_enabled is True


def test_trade_store_market_tape_order_events_and_backpressure(
    pg_dsn: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = pg_dsn
    store = TradeStore(pg_dsn, max_queue=32)
    t_ms = UTC_NIGHT_START * 1000 + 62_123
    try:
        assert store.record_market_tape(
            ts_ms=t_ms,
            symbol="BTC",
            interval_mins=5,
            condition_id="0xTAPE",
            window_start_sec=UTC_NIGHT_START,
            window_end_sec=UTC_NIGHT_START + 300,
            t_rel=62.123,
            btc_mid=100_120.5,
            eth_mid=3_005.25,
            spot_open=100_000.0,
            up_bid=0.66,
            up_ask=0.67,
            dn_bid=0.33,
            dn_ask=0.34,
            sigma_1m_bps=16.5,
            p_fair_up=0.68123,
            session="night",
            eth_ready=True,
            btc_ret_60s_bps=12.0,
            eth_ret_60s_bps=18.0,
            eth_rel_up_bps=6.0,
            phase="BUILDING",
            up_shares=5.0,
            dn_shares=0.0,
        )
        assert store.record_order_event(
            ts_ms=t_ms + 640,
            symbol="BTC",
            interval_mins=5,
            condition_id="0xTAPE",
            order_id="O-001",
            event_type="ACCEPTED",
            outcome="Up",
            intent="BUILD",
            price=0.66,
            qty=5.0,
            latency_ms=640.0,
            btc_mid=100_120.5,
            eth_mid=3_005.25,
            up_bid=0.66,
            up_ask=0.67,
            dn_bid=0.33,
            dn_ask=0.34,
            p_fair_up=0.68123,
            sigma_1m_bps=16.5,
            session="night",
            eth_rel_bps=6.0,
        )
        store.flush(timeout_sec=3.0)

        # At >=75% queue utilization, backpressure sheds market_tape but keeps order_events
        monkeypatch.setattr(store._queue, "qsize", lambda: 24)
        assert (
            store.record_market_tape(
                ts_ms=t_ms + 1000,
                symbol="BTC",
                interval_mins=5,
                condition_id="0xTAPE",
                window_start_sec=UTC_NIGHT_START,
                window_end_sec=UTC_NIGHT_START + 300,
                t_rel=63.123,
            )
            is False
        )
        assert store.tape_dropped == 1
        assert store.write_errors == 0
        assert store.record_order_event(
            ts_ms=t_ms + 1200,
            symbol="BTC",
            interval_mins=5,
            condition_id="0xTAPE",
            order_id="O-002",
            event_type="FILLED",
            outcome="Up",
            intent="BUILD",
            price=0.66,
            qty=5.0,
            latency_ms=800.0,
        )
        store.flush(timeout_sec=3.0)
    finally:
        store.close(wait_sec=2.0)

    from poly_mm import db as _db

    con = _db.connect(db_path)
    try:
        tape_rows = con.execute("SELECT * FROM market_tape").fetchall()
        oe_rows = con.execute("SELECT * FROM order_events ORDER BY id").fetchall()
        assert len(tape_rows) == 1
        assert len(oe_rows) == 2
        assert store.writes_committed == 3
    finally:
        con.close()


def test_strategy_live_tape_order_events_and_heartbeat(
    pg_dsn: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = pg_dsn
    store = TradeStore(pg_dsn)
    t0 = UTC_NIGHT_START * NS_PER_SEC
    t_end = t0 + 300 * NS_PER_SEC

    usdc = Currency.from_str("USDC")
    usdt = Currency.from_str("USDT")
    btc_inst = _make_spot_instrument("BTC")
    eth_inst = _make_spot_instrument("ETH")
    up_inst = _make_binary_option("0xCANARY", "UP", "Up", t0, t_end, symbol="BTC")
    dn_inst = _make_binary_option("0xCANARY", "DN", "Down", t0, t_end, symbol="BTC")

    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("MM-V5-CANARY-TEST"),
            logging=LoggerConfig(bypass_logging=False),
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
        starting_balances=[Money(100.0, usdc)],
        book_type=BookType.L1_MBP,
        fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
    )
    engine.add_instrument(btc_inst)
    engine.add_instrument(eth_inst)
    engine.add_instrument(up_inst)
    engine.add_instrument(dn_inst)

    params = StrategyParams(
        clip_shares=5.0,
        max_net_shares=5.0,
        min_order_shares=5.0,
        min_open_sec=10.0,
        entry_cutoff_sec=30.0,
        entry_cutoff_pct=0.9,
        entry_min_price=0.53,
        entry_max_price=0.82,
        min_fair_prob=0.54,
        max_fair_overpay=-0.015,
        max_delta_cents_per_bp=0.0,
        vol_iv_scale=1.0,
        vol_fast_lookback_sec=180.0,
        ma_enabled=False,
        session_regime_enabled=True,
        session_night_utc_hours=(13, 14, 15, 16),
        session_night_min_sigma_1m_bps=14.0,
        session_night_min_eth_rel_bps=-2.0,
        cross_asset_enabled=True,
        cross_asset_symbol="ETH",
        cross_asset_lookback_sec=60.0,
        record_market_tape=True,
        record_market_tape_interval_ms=1000,
    )
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=btc_inst.id,
        cross_asset_instrument_id=eth_inst.id,
        up_instrument_id=up_inst.id,
        down_instrument_id=dn_inst.id,
        condition_id="0xCANARY",
        window_start_ns=t0,
        window_end_ns=t_end,
        params=params,
        store=store,
        strategy_id=StrategyId("POLY-V5-CANARY"),
    )
    strat = BuyOnlyFavoriteMMStrategy(cfg)
    engine.add_strategy(strat)

    sm = WindowStateMachine(
        "0xCANARY",
        t0,
        t_end,
        params,
        vol_estimator=strat._vol_estimator,
        twap_tracker=strat._spot_twap,
        cross_asset_monitor=strat._cross_asset_monitor,
    )
    ctx = _WindowContext("0xCANARY", up_inst.id, dn_inst.id, sm)
    strat._windows["0xCANARY"] = ctx
    strat._inst_to_window[up_inst.id] = ("0xCANARY", "Up")
    strat._inst_to_window[dn_inst.id] = ("0xCANARY", "Down")

    submitted: list[object] = []
    canceled: list[str] = []
    monkeypatch.setattr(strat, "submit_order", submitted.append)
    monkeypatch.setattr(strat, "cancel_order", lambda cid: canceled.append(cid.value))

    def mk_q(inst_id: InstrumentId, bid: str, ask: str, ts_ns: int) -> QuoteTick:
        return QuoteTick(
            instrument_id=inst_id,
            bid_price=Price.from_str(bid),
            ask_price=Price.from_str(ask),
            bid_size=Quantity.from_str("100"),
            ask_size=Quantity.from_str("100"),
            ts_event=ts_ns,
            ts_init=ts_ns,
        )

    try:
        # Warm BTC & ETH across 60s (t+1s -> t+62s): ETH leads BTC (+15bp vs +10bp)
        strat.on_quote(mk_q(btc_inst.id, "100000.00", "100000.00", t0 + 1 * NS_PER_SEC))
        strat.on_quote(mk_q(eth_inst.id, "3000.00", "3000.00", t0 + 1 * NS_PER_SEC))
        strat.on_quote(mk_q(btc_inst.id, "100100.00", "100100.00", t0 + 62 * NS_PER_SEC))
        strat.on_quote(mk_q(eth_inst.id, "3004.50", "3004.50", t0 + 62 * NS_PER_SEC))

        # Feed Up/Down quotes -> triggers SUBMIT_MAKER + 1st market_tape row
        p_up, _ = sm._fair_probs(t0 + 62 * NS_PER_SEC)
        bid_px = f"{round(p_up - 0.03, 2):.2f}"
        ask_px = f"{round(p_up - 0.02, 2):.2f}"
        opp_b = f"{round(0.97 - (p_up - 0.03), 2):.2f}"
        opp_a = f"{round(0.98 - (p_up - 0.03), 2):.2f}"
        strat.on_quote(mk_q(up_inst.id, bid_px, ask_px, t0 + 62 * NS_PER_SEC + 100 * NS_PER_MS))
        strat.on_quote(mk_q(dn_inst.id, opp_b, opp_a, t0 + 62 * NS_PER_SEC + 200 * NS_PER_MS))

        # Quote 400ms later (<1s throttle) skips tape; +1100ms writes 2nd row
        strat.on_quote(mk_q(up_inst.id, bid_px, ask_px, t0 + 62 * NS_PER_SEC + 600 * NS_PER_MS))
        strat.on_quote(mk_q(up_inst.id, bid_px, ask_px, t0 + 63 * NS_PER_SEC + 300 * NS_PER_MS))

        assert len(submitted) == 1
        cid1 = submitted[0].client_order_id.value  # type: ignore[attr-defined]
        assert cid1 in strat._order_submit_ts_ms

        # Simulate OrderAccepted monotonically after the t=63.3s quote (1640ms after t=62.2s submit)
        strat.on_order_accepted(
            SimpleNamespace(
                client_order_id=ClientOrderId(cid1),
                instrument_id=up_inst.id,
                ts_event=t0 + 63 * NS_PER_SEC + 840 * NS_PER_MS,
            )
        )

        # Simulate spot drop trigger cancel + Canceled +628ms later
        strat.on_quote(mk_q(btc_inst.id, "100030.00", "100030.00", t0 + 64 * NS_PER_SEC))
        assert len(canceled) == 1
        strat.on_order_canceled(
            SimpleNamespace(
                client_order_id=ClientOrderId(cid1),
                instrument_id=up_inst.id,
                ts_event=t0 + 64 * NS_PER_SEC + 628 * NS_PER_MS,
            )
        )
        assert cid1 not in strat._order_submit_ts_ms
        assert cid1 not in strat._order_cancel_ts_ms
        assert cid1 not in strat._order_outcome_map

        # Heartbeat executes cleanly and formats sess=night & eth=...
        hb_ts = t0 + 65 * NS_PER_SEC
        strat.on_time_event(
            TimeEvent(
                name="live_heartbeat",
                event_id=UUID4(),
                ts_event=hb_ts,
                ts_init=hb_ts,
            )
        )
        hb_line = strat.format_live_heartbeat_line(hb_ts)
        assert "sess=night" in hb_line
        assert "eth=3004.50(" in hb_line
        store.flush(timeout_sec=3.0)
    finally:
        store.close(wait_sec=2.0)
        engine.dispose()
        gc.collect()

    from psycopg.rows import dict_row

    from poly_mm import db as _db

    con = _db.connect(db_path)
    con.row_factory = dict_row
    try:
        tapes = con.execute("SELECT * FROM market_tape ORDER BY ts_ms").fetchall()
        oes = con.execute("SELECT * FROM order_events ORDER BY id").fetchall()
        assert len(tapes) == 2
        assert tapes[0]["session"] == "night"
        assert tapes[0]["eth_ready"] == 1
        assert float(tapes[0]["btc_mid"]) == pytest.approx(100100.0)
        assert float(tapes[0]["eth_mid"]) == pytest.approx(3004.5)
        assert [r["event_type"] for r in oes] == [
            "SUBMIT_MAKER",
            "ACCEPTED",
            "CANCEL_SENT",
            "CANCELED",
        ]
        assert float(oes[1]["latency_ms"]) == pytest.approx(1640.0)
        assert float(oes[3]["latency_ms"]) == pytest.approx(628.0)
    finally:
        con.close()


def test_v5_live_canary_config_and_audit_script(
    pg_dsn: str,
) -> None:
    cfg_path = (
        Path(__file__).resolve().parents[1] / "config" / "research" / "btc_5m_v5_live_canary.json"
    )
    params = load_params(cfg_path)
    assert params.clip_shares == 5.0
    assert params.max_net_shares == 5.0
    assert params.min_order_shares == 5.0
    assert params.dynamic_sizing_enabled is False
    assert params.max_session_loss_usdc == 15.0
    assert params.record_market_tape is True
    assert params.cross_asset_enabled is True
    assert params.session_regime_enabled is True

    db_path = pg_dsn
    store = TradeStore(pg_dsn)
    t_ms = UTC_NIGHT_START * 1000
    try:
        for i in range(6):
            store.record_market_tape(
                ts_ms=t_ms + (60 + i) * 1000,
                symbol="BTC",
                interval_mins=5,
                condition_id="0xAUD1",
                window_start_sec=UTC_NIGHT_START,
                window_end_sec=UTC_NIGHT_START + 300,
                t_rel=float(60 + i),
                btc_mid=100_000.0 + i * 10.0,
                eth_mid=3_000.0 + i * 0.5,
                spot_open=100_000.0,
                up_bid=0.60 + i * 0.01,
                up_ask=0.61 + i * 0.01,
                dn_bid=0.39 - i * 0.01,
                dn_ask=0.40 - i * 0.01,
                sigma_1m_bps=15.0,
                p_fair_up=0.62,
                session="night",
                eth_ready=True,
                eth_rel_up_bps=3.0,
                phase="BUILDING",
                up_shares=5.0,
                dn_shares=0.0,
            )
        store.record_order_event(
            ts_ms=t_ms + 61_000,
            symbol="BTC",
            interval_mins=5,
            condition_id="0xAUD1",
            order_id="O1",
            event_type="SUBMIT_MAKER",
            outcome="Up",
            intent="BUILD",
            price=0.61,
            qty=5.0,
        )
        store.record_order_event(
            ts_ms=t_ms + 61_640,
            symbol="BTC",
            interval_mins=5,
            condition_id="0xAUD1",
            order_id="O1",
            event_type="ACCEPTED",
            outcome="Up",
            intent="BUILD",
            latency_ms=640.0,
        )
        store.record_fill(
            mode="LIVE",
            symbol="BTC",
            interval_mins=5,
            condition_id="0xAUD1",
            order_id="O1",
            outcome="Up",
            intent="BUILD",
            liquidity="MAKER",
            qty=5.0,
            price=0.61,
        )
        store.record_window_result(
            mode="LIVE",
            symbol="BTC",
            interval_mins=5,
            condition_id="0xAUD1",
            winner="Up",
            resolution_source="POLYMARKET_CLOSE",
            side_traded="Up",
            spot_open=100_000.0,
            spot_close=100_050.0,
            up_shares=5.0,
            dn_shares=0.0,
            merged_shares=0.0,
            total_cost=3.05,
            total_fees=0.0,
            payout=5.0,
            net_pnl=1.95,
            cumulative_pnl=1.95,
            maker_fills=1,
            taker_fills=0,
            flips=0,
        )
        store.flush(timeout_sec=3.0)
    finally:
        store.close(wait_sec=2.0)

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "audit_v5_live_canary.py"
    proc = subprocess.run(
        [sys.executable, str(script_path), db_path],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "BTC 5m v5 Live Canary Audit" in proc.stdout
    assert "Night (21-00 BJ)" in proc.stdout
    assert "SUBMIT -> ACCEPTED: n=1 p50=640.0ms" in proc.stdout
    assert "ETH mid coverage=100.0%" in proc.stdout


