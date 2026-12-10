"""Unit and NautilusTrader 2.0 integration tests for the Buy-Only Favorite-Side MM core."""

from __future__ import annotations

import json
import math
from decimal import Decimal
from pathlib import Path

import pytest
from nautilus_trader.adapters.polymarket import POLYMARKET_VENUE, PolymarketFeeModel
from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
from nautilus_trader.common import LoggerConfig
from nautilus_trader.core import UUID4
from nautilus_trader.execution import MakerTakerFeeModel
from nautilus_trader.model import (
    AccountId,
    AccountType,
    AssetClass,
    BinaryOption,
    BookType,
    ClientOrderId,
    Currency,
    CurrencyPair,
    InstrumentId,
    Money,
    OmsType,
    OrderRejected,
    OrderSide,
    Price,
    Quantity,
    QuoteTick,
    StrategyId,
    Symbol,
    TraderId,
    Venue,
)
from pydantic import ValidationError

from poly_mm.config import BuyOnlyMMConfig, StrategyParams, load_params
from poly_mm.pricing import (
    EwmaVolEstimator,
    RollingSubsampledVolEstimator,
    SpotShockMonitor,
    SpotTwapTracker,
    binary_fair_prob_up,
    effective_taker_price,
    polymarket_taker_fee,
    round_down_tick,
    round_up_tick,
    twap_binary_delta_cents_per_bp,
    twap_binary_fair_prob_up,
)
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
from poly_mm.strategy import BuyOnlyFavoriteMMStrategy

NS_PER_SEC = 1_000_000_000
NS_PER_MS = 1_000_000
W_START = 1_700_000_000 * NS_PER_SEC
W_END = W_START + 300 * NS_PER_SEC  # 5m window


# ======================================================================
# 1. Config & PyO3 StrategyConfig Tests
# ======================================================================


def test_strategy_params_defaults_and_json_loading(tmp_path: Path) -> None:
    params = StrategyParams()
    assert params.symbol == "BTC"
    assert params.interval_mins == 5
    assert params.taker_fee_theta == 0.05
    assert params.clip_shares == 25.0
    assert params.max_net_shares == 100.0
    assert params.min_open_sec == 8.0
    assert params.entry_cutoff_sec == 60.0
    assert params.entry_cutoff_pct == 0.80
    assert params.entry_min_price == 0.53
    assert params.entry_max_price == 0.92
    assert params.min_fair_prob == 0.54
    assert params.max_fair_overpay == 0.00
    assert params.max_delta_cents_per_bp == 1.35
    assert params.max_pyramid_cents == 0.12
    assert params.early_ramp_sec == 60.0
    assert params.early_ramp_max_inv_pct == 0.25
    assert params.early_ramp_override_fair_prob == 0.72
    assert params.pullback_throttle_inv_pct == 0.25
    assert params.pullback_throttle_30s_bps == 4.0
    assert params.spot_shock_3000ms_bps == 3.0
    assert params.activity_burst_ratio_cap == 1.8
    assert params.activity_burst_min_adverse_bps == 1.0
    assert params.max_flips == 1
    assert params.post_flip_min_fair_prob == 0.72
    assert params.tp_max_opp_price == 0.06
    assert params.tp_dust_opp_price == 0.04
    assert params.tp_min_tau_sec == 30.0
    assert params.soft_sl_opp_price == 0.65
    assert params.soft_sl_loss_cents == 0.24
    assert params.soft_sl_fair_prob == 0.62
    assert params.soft_sl_clip_multiple == 1.0
    assert params.soft_sl_cooldown_sec == 5.0
    assert params.hard_sl_opp_price == 0.70
    assert params.hard_sl_loss_cents == 0.34
    assert params.hard_sl_fair_prob == 0.66
    assert params.max_tp_cycles == 1
    assert params.cross_deadband_bps == 5.0
    assert params.max_open_crosses == 4
    assert params.chop_filter_enabled is False
    assert params.twap_window_sec == 60.0
    assert params.vol_lookback_sec == 900.0
    assert params.vol_sample_sec == 15.0
    assert params.vol_iv_scale == 0.80
    assert params.default_sigma_1m_bps == 22.0
    assert params.min_sigma_1m_bps == 10.0
    assert params.max_sigma_1m_bps == 55.0
    assert params.min_free_balance_usdc == 0.0
    assert params.max_session_loss_usdc == 0.0

    cfg_path = tmp_path / "full_size.json"
    cfg_path.write_text(
        json.dumps(
            {
                "symbol": "ETH",
                "interval_mins": 15,
                "taker_fee_theta": 0.05,
                "clip_shares": 500.0,
                "max_net_shares": 2000.0,
            }
        ),
        encoding="utf-8",
    )
    loaded = load_params(cfg_path)
    assert loaded.symbol == "ETH"
    assert loaded.interval_mins == 15
    assert loaded.clip_shares == 500.0
    assert loaded.max_net_shares == 2000.0


def test_strategy_params_forbids_extra_and_validates_bounds() -> None:
    with pytest.raises(ValidationError):
        StrategyParams.model_validate({"unknown_param": 123})

    with pytest.raises(ValidationError):
        StrategyParams(entry_min_price=0.92, entry_max_price=0.90)

    with pytest.raises(ValidationError):
        StrategyParams(min_free_balance_usdc=-1.0)

    with pytest.raises(ValidationError):
        StrategyParams(max_session_loss_usdc=-0.5)


def test_pyo3_buy_only_mm_config_preserves_strategy_id() -> None:
    spot_id = InstrumentId.from_str("BTCUSDT.BINANCE")
    up_id = InstrumentId.from_str("cond1-up.POLYMARKET")
    dn_id = InstrumentId.from_str("cond1-dn.POLYMARKET")
    sid = StrategyId("POLY-MM-001")
    params = StrategyParams(clip_shares=50.0)

    config = BuyOnlyMMConfig(
        spot_instrument_id=spot_id,
        up_instrument_id=up_id,
        down_instrument_id=dn_id,
        condition_id="cond1",
        window_start_ns=W_START,
        window_end_ns=W_END,
        params=params,
        strategy_id=sid,
    )
    assert config.strategy_id == sid
    assert config.spot_instrument_id == spot_id
    assert config.params.clip_shares == 50.0

    strategy = BuyOnlyFavoriteMMStrategy(config)
    assert strategy.strategy_id == sid
    assert strategy.config.condition_id == "cond1"


# ======================================================================
# 2. Pricing, Fee, Vol & Shock Monitor Tests
# ======================================================================


def test_binary_fair_prob_up_behavior() -> None:
    sigma_1s = (15.0 / 10_000.0) / math.sqrt(60.0)

    # At-the-money near 0.5
    p_atm = binary_fair_prob_up(100_000.0, 100_000.0, 150.0, sigma_1s)
    assert 0.49 < p_atm < 0.51

    # Higher spot -> higher prob, clamped inside [0.001, 0.999] while tau > 0
    p_up = binary_fair_prob_up(100_200.0, 100_000.0, 150.0, sigma_1s)
    p_dn = binary_fair_prob_up(99_800.0, 100_000.0, 150.0, sigma_1s)
    assert p_up > 0.70
    assert p_dn < 0.30
    assert binary_fair_prob_up(150_000.0, 100_000.0, 10.0, sigma_1s) == 0.999
    assert binary_fair_prob_up(50_000.0, 100_000.0, 10.0, sigma_1s) == 0.001

    # Exact 1.0 / 0.0 / 0.5 at expiry
    assert binary_fair_prob_up(100_001.0, 100_000.0, 0.0, sigma_1s) == 1.0
    assert binary_fair_prob_up(99_999.0, 100_000.0, 0.0, sigma_1s) == 0.0
    assert binary_fair_prob_up(100_000.0, 100_000.0, 0.0, sigma_1s) == 0.5


def test_polymarket_taker_fee_and_effective_price() -> None:
    # 5m/15m theta = 0.05: max fee at p = 0.50 is 1.25% of shares
    assert polymarket_taker_fee(100.0, 0.50, 0.05) == pytest.approx(1.25)
    assert polymarket_taker_fee(25.0, 0.60, 0.05) == pytest.approx(25.0 * 0.05 * 0.60 * 0.40)

    # 1h/4h theta = 0.01
    assert polymarket_taker_fee(100.0, 0.50, 0.01) == pytest.approx(0.25)
    assert effective_taker_price(0.62, 0.05) == pytest.approx(0.62 + 0.05 * 0.62 * 0.38)
    assert effective_taker_price(0.62, 0.01) == pytest.approx(0.62 + 0.01 * 0.62 * 0.38)
    assert effective_taker_price(0.999, 0.05) == 0.999


def test_tick_rounding_no_float_drift() -> None:
    assert round_down_tick(0.57 - 0.01, 0.01) == 0.56
    assert round_up_tick(0.56 + 0.01, 0.01) == 0.57
    assert round_down_tick(0.629, 0.01) == 0.62
    assert round_up_tick(0.621, 0.01) == 0.63


def test_ewma_vol_estimator_causal_updates() -> None:
    vol = EwmaVolEstimator(default_sigma_1m_bps=15.0, alpha=0.20)
    init_sigma = vol.sigma_1s
    assert vol.sigma_1m_bps == pytest.approx(15.0, rel=1e-4)

    # Sub-second tick does not trigger a 1s sample update
    vol.update(100_000.0, 1_000)
    vol.update(100_500.0, 1_500)
    assert vol.sigma_1s == init_sigma

    # Large 1s jump increases online EWMA volatility
    vol.update(100_500.0, 2_000)
    assert vol.sigma_1s > init_sigma


def test_spot_shock_monitor_shocks_open_crosses_and_chop() -> None:
    mon = SpotShockMonitor(cross_deadband_bps=1.5)
    mon.set_spot_open(100_000.0)

    # 500ms drop of -4 bps
    mon.update(100_000.0, 1_000)
    mon.update(99_960.0, 1_400)
    assert mon.ret_500ms_bps == pytest.approx(-4.0, abs=1e-6)
    assert mon.ret_1500ms_bps == pytest.approx(-4.0, abs=1e-6)

    # Further drift within 1500ms -> -6 bps over 1500ms
    mon.update(99_940.0, 2_200)
    assert mon.ret_1500ms_bps == pytest.approx(-6.0, abs=1e-6)

    # Micro-flicker within 1.5 bps deadband does NOT increment open_crosses
    mon2 = SpotShockMonitor(cross_deadband_bps=1.5)
    mon2.set_spot_open(100_000.0)
    mon2.update(100_010.0, 1_000)  # +1.0 bp (inside deadband)
    mon2.update(99_990.0, 2_000)  # -1.0 bp (inside deadband)
    assert mon2.open_crosses == 0

    # Genuine crossings above/below deadband increment open_crosses
    mon2.update(100_030.0, 3_000)  # +3 bp -> sign +1
    mon2.update(99_970.0, 4_000)  # -3 bp -> sign -1 (cross #1)
    mon2.update(100_030.0, 5_000)  # +3 bp -> sign +1 (cross #2)
    assert mon2.open_crosses == 2

    # Clean directional trend is NOT chop
    trend = SpotShockMonitor()
    for i in range(20):
        trend.update(100_000.0 + i * 20.0, 1_000 + i * 2_000)
    assert not trend.is_chop()

    # Repeated high-amplitude swings trigger recalibrated 15s/60s 4bp 4-flip dual-EMA chop
    choppy = SpotShockMonitor()
    choppy.update(100_000.0, 0)
    ts = 1_000
    for cycle in range(6):
        sign = 1.0 if cycle % 2 == 0 else -1.0
        for _ in range(4):
            choppy.update(100_000.0 + sign * 250.0, ts)
            ts += 4_000
    assert choppy.is_chop()


# ======================================================================
# 3. WindowStateMachine Core Logic Tests
# ======================================================================


def _make_sm(**param_overrides: object) -> WindowStateMachine:
    params = StrategyParams(**param_overrides)
    return WindowStateMachine(
        condition_id="cond-btc-5m",
        window_start_ns=W_START,
        window_end_ns=W_END,
        params=params,
    )


def test_zero_pre_open_and_favorite_side_entry() -> None:
    sm = _make_sm()
    book_up = BookTop(bid=0.68, ask=0.70, bid_size=100.0, ask_size=100.0)
    book_dn = BookTop(bid=0.30, ask=0.32, bid_size=100.0, ask_size=100.0)

    # Capture spot_open at t_rel = 0s
    assert sm.on_spot_tick(100_000.0, W_START, book_up, book_dn) == []
    assert sm.spot_open == 100_000.0

    # Pre-open at t_rel = 5s (< min_open_sec=10s) -> ZERO quoting
    actions = sm.on_spot_tick(100_250.0, W_START + 5 * NS_PER_SEC, book_up, book_dn)
    assert actions == []
    assert sm.phase == WindowPhase.IDLE

    # After min_open_sec (t_rel = 15s) -> favorite Up bid inside [0.54, 0.90]
    actions = sm.on_spot_tick(100_250.0, W_START + 15 * NS_PER_SEC, book_up, book_dn)
    assert len(actions) == 1
    act = actions[0]
    assert isinstance(act, PlaceMakerBid)
    assert act.outcome == "Up"
    assert act.intent == OrderIntent.BUILD
    assert 0.54 <= act.price <= 0.68
    assert act.size == 25.0

    # Price above entry_max_price (0.92) -> no quote
    sm_hi = _make_sm()
    sm_hi.on_spot_tick(100_000.0, W_START)
    hi_up = BookTop(bid=0.93, ask=0.95)
    lo_dn = BookTop(bid=0.05, ask=0.07)
    assert sm_hi.on_spot_tick(100_800.0, W_START + 15 * NS_PER_SEC, hi_up, lo_dn) == []
    assert sm_hi.blocked_by_reason.get("price_out_of_band", 0) >= 1


def test_lazy_requote_preserves_fifo_queue() -> None:
    sm = _make_sm(lazy_requote_max_ticks=1, lazy_requote_max_age_sec=30.0)
    t0 = W_START + 15 * NS_PER_SEC
    sm.on_spot_tick(100_000.0, W_START)
    sm.on_spot_tick(100_300.0, t0)  # High fair prob ~0.81

    book_up = BookTop(bid=0.65, ask=0.67)
    book_dn = BookTop(bid=0.33, ask=0.35)
    actions = sm.on_book_update(t0, book_up, book_dn)
    assert len(actions) == 1 and isinstance(actions[0], PlaceMakerBid)
    assert actions[0].price == 0.65

    sm.on_order_acked("CID-1", "Up", 0.65, 25.0, OrderIntent.BUILD, t0)

    # 1-tick drift within 30s -> NO cancel/requote (FIFO preserved)
    actions_1tick = sm.on_book_update(t0 + 10 * NS_PER_SEC, BookTop(bid=0.66, ask=0.68), book_dn)
    assert actions_1tick == []

    # 2-tick drift -> triggers cancel for requote
    actions_2tick = sm.on_book_update(t0 + 12 * NS_PER_SEC, BookTop(bid=0.67, ask=0.69), book_dn)
    assert len(actions_2tick) == 1
    assert isinstance(actions_2tick[0], CancelOrder)
    assert actions_2tick[0].client_order_id == "CID-1"
    assert actions_2tick[0].reason == "requote"

    # Age >= 30s also triggers stale_order cancel even at identical price
    sm.on_order_canceled("CID-1")
    sm.on_order_acked("CID-2", "Up", 0.65, 25.0, OrderIntent.BUILD, t0)
    actions_stale = sm.on_book_update(t0 + 31 * NS_PER_SEC, book_up, book_dn)
    assert len(actions_stale) == 1
    assert isinstance(actions_stale[0], CancelOrder)
    assert actions_stale[0].reason == "stale_order"


def test_cancel_on_move_shock_and_cooldown() -> None:
    sm = _make_sm(spot_shock_500ms_bps=3.5, cancel_cooldown_ms=1500)
    t0 = W_START + 20 * NS_PER_SEC
    book_up = BookTop(bid=0.65, ask=0.67)
    book_dn = BookTop(bid=0.33, ask=0.35)

    sm.on_spot_tick(100_000.0, W_START)
    sm.on_spot_tick(100_300.0, t0)
    sm.on_order_acked("CID-UP-1", "Up", 0.65, 25.0, OrderIntent.BUILD, t0)

    # Adverse -4 bps shock in 400ms -> immediate CancelOrder + COOLDOWN
    t_shock = t0 + 400 * NS_PER_MS
    actions = sm.on_spot_tick(100_300.0 * (1.0 - 4.0 / 10_000.0), t_shock, book_up, book_dn)
    assert len(actions) == 1
    assert isinstance(actions[0], CancelOrder)
    assert actions[0].client_order_id == "CID-UP-1"
    assert actions[0].reason == "cancel_on_move_500ms"
    assert sm.phase == WindowPhase.COOLDOWN
    assert sm.cancels_by_reason["cancel_on_move_500ms"] == 1

    sm.on_order_canceled("CID-UP-1")

    # Still inside 1500ms cooldown -> blocked from quoting
    assert sm.on_book_update(t_shock + 500 * NS_PER_MS, book_up, book_dn) == []

    # After 1500ms cooldown expires -> quoting resumes
    resumed = sm.on_book_update(t_shock + 1600 * NS_PER_MS, book_up, book_dn)
    assert len(resumed) == 1 and isinstance(resumed[0], PlaceMakerBid)


def test_pyramid_guard_blocks_add_higher() -> None:
    sm = _make_sm(max_pyramid_cents=0.03, add_cooldown_sec=6.0)
    t0 = W_START + 20 * NS_PER_SEC
    sm.on_spot_tick(100_000.0, W_START)
    sm.on_spot_tick(100_350.0, t0)

    # Initial fill: 25 Up at 0.60
    sm.on_fill("Up", 25.0, 0.60, is_taker=False, ts_ns=t0)
    assert sm.dominant_side == "Up"
    assert sm.dominant_vwap == pytest.approx(0.60)

    # After add_cooldown_sec, bid at 0.66 (> 0.60 + 0.03) is BLOCKED by Pyramid Guard
    t1 = t0 + 10 * NS_PER_SEC
    actions_high = sm.on_book_update(t1, BookTop(bid=0.66, ask=0.68), BookTop(bid=0.32, ask=0.34))
    assert actions_high == []

    # Bid at 0.62 (<= 0.60 + 0.03) is ALLOWED
    actions_ok = sm.on_book_update(t1, BookTop(bid=0.62, ask=0.64), BookTop(bid=0.36, ask=0.38))
    assert len(actions_ok) == 1
    assert isinstance(actions_ok[0], PlaceMakerBid)
    assert actions_ok[0].outcome == "Up"
    assert actions_ok[0].price == 0.62


def test_tp_lock_and_request_merge() -> None:
    sm = _make_sm(min_merge_shares=10.0)
    t0 = W_START + 20 * NS_PER_SEC
    sm.on_spot_tick(100_000.0, W_START)
    sm.on_spot_tick(100_600.0, t0)

    # Long 25 Up at 0.60
    sm.on_fill("Up", 25.0, 0.60, is_taker=False, ts_ns=t0)

    # Opposite Down at 0.12 does NOT prematurely trigger TP_LOCK (tp_max_opp_price=0.06)
    t1 = t0 + 5 * NS_PER_SEC
    hold_actions = sm.on_book_update(t1, BookTop(bid=0.87, ask=0.88), BookTop(bid=0.12, ask=0.13))
    assert not any(
        isinstance(a, PlaceMakerBid) and a.intent == OrderIntent.TP_LOCK for a in hold_actions
    )

    # Opposite Down drops to 0.05 / 0.06 -> locked margin = 1.0 - (0.60 + 0.05) = 0.35 >= 0.10
    t_tp = t0 + 8 * NS_PER_SEC
    actions = sm.on_book_update(t_tp, BookTop(bid=0.94, ask=0.95), BookTop(bid=0.05, ask=0.06))
    assert len(actions) == 1
    act = actions[0]
    assert isinstance(act, PlaceMakerBid)
    assert act.outcome == "Down"
    assert act.price == 0.05
    assert act.size == 25.0
    assert act.intent == OrderIntent.TP_LOCK
    assert sm.phase == WindowPhase.TP_LOCKING

    # Opposite TP_LOCK fills -> matched = 25 -> RequestMerge emitted, flips unchanged (0)
    sm.on_order_acked("CID-TP", "Down", 0.05, 25.0, OrderIntent.TP_LOCK, t_tp)
    sm.on_fill(
        "Down",
        25.0,
        0.05,
        is_taker=False,
        ts_ns=t_tp + NS_PER_SEC,
        client_order_id="CID-TP",
        intent=OrderIntent.TP_LOCK,
    )
    assert sm.flips == 0
    assert sm.matched_shares == 25.0

    merge_actions = sm.on_book_update(
        t_tp + 2 * NS_PER_SEC,
        BookTop(bid=0.94, ask=0.95),
        BookTop(bid=0.05, ask=0.06),
    )
    assert any(
        isinstance(a, RequestMerge) and a.condition_id == "cond-btc-5m" and a.matched_shares == 25.0
        for a in merge_actions
    )

    sm.on_merge_confirmed(25.0)
    assert sm.merged_shares == 25.0
    assert sm.up_shares == 0.0
    assert sm.dn_shares == 0.0


def test_two_stage_synthetic_stop_loss_with_dynamic_theta_and_max_flips() -> None:
    t0 = W_START + 20 * NS_PER_SEC
    t1 = W_START + 40 * NS_PER_SEC

    # Stage 1 Soft SL (Maker) vs Stage 2 Hard SL (Taker IOC) sensitivity to theta
    # Hold 25 Up at VWAP 0.64; Down book = 0.69 bid / 0.70 ask, fair(Down) > 0.66:
    # - theta=0.05: eff_ask = 0.70 + 0.05*0.70*0.30 = 0.7105 -> loss = 0.3505 >= 0.34 -> HARD_SL
    # - theta=0.01: eff_ask = 0.70 + 0.01*0.70*0.30 = 0.7021 -> loss = 0.3421 >= 0.34;
    #   using VWAP 0.635: theta=0.05 -> loss = 0.3455 >= 0.34 (HARD_SL),
    #   theta=0.01 -> loss = 0.3371 < 0.34 (SOFT_SL since 0.69+0.635-1=0.325 >= 0.24)
    sm_5m = _make_sm(taker_fee_theta=0.05, max_flips=1)
    sm_1h = _make_sm(taker_fee_theta=0.01, max_flips=1)

    for sm in (sm_5m, sm_1h):
        sm.on_spot_tick(100_000.0, W_START)
        sm.on_fill("Up", 25.0, 0.635, is_taker=False, ts_ns=t0)
        # Spot drops so fair_prob(Down) ~ 0.85 >= hard_sl_fair_prob (0.66)
        sm.on_spot_tick(99_720.0, t1)

    book_up = BookTop(bid=0.29, ask=0.31)
    book_dn = BookTop(bid=0.69, ask=0.70)

    actions_1h = sm_1h.on_book_update(t1, book_up, book_dn)
    assert len(actions_1h) == 1
    assert isinstance(actions_1h[0], PlaceMakerBid)
    assert actions_1h[0].outcome == "Down"
    assert actions_1h[0].intent == OrderIntent.SOFT_SL
    assert actions_1h[0].size == 25.0

    actions_5m = sm_5m.on_book_update(t1, book_up, book_dn)
    assert len(actions_5m) == 1
    assert isinstance(actions_5m[0], PlaceTakerBuy)
    assert actions_5m[0].outcome == "Down"
    assert actions_5m[0].shares == 25.0
    assert actions_5m[0].max_price == pytest.approx(0.73)
    assert actions_5m[0].intent == OrderIntent.HARD_SL

    # Complete 1st Hard SL -> flips == 1; with max_flips=1, 1 high-conviction reversal is allowed
    fee = polymarket_taker_fee(25.0, 0.70, 0.05)
    sm_5m.on_fill(
        "Down",
        25.0,
        0.70,
        is_taker=True,
        ts_ns=t1 + NS_PER_SEC,
        fee=fee,
        intent=OrderIntent.HARD_SL,
    )
    assert sm_5m.flips == 1
    assert sm_5m.taker_fills == 1
    sm_5m.on_merge_confirmed(25.0)

    # Reversal entry #1 allowed because p_fair(Down) >= post_flip_min_fair_prob (0.68)
    t2 = t1 + 15 * NS_PER_SEC
    reentry_actions = sm_5m.on_book_update(
        t2, BookTop(bid=0.25, ask=0.27), BookTop(bid=0.73, ask=0.75)
    )
    assert len(reentry_actions) == 1
    assert isinstance(reentry_actions[0], PlaceMakerBid)
    assert reentry_actions[0].outcome == "Down"
    assert reentry_actions[0].intent == OrderIntent.BUILD

    # Fill reversal entry #1, then hit a 2nd SL -> flips == 2 -> 2nd reversal MUST be blocked!
    sm_5m.on_fill("Down", 25.0, 0.73, is_taker=False, ts_ns=t2 + NS_PER_SEC)
    assert sm_5m.reversals_entered == 1
    sm_5m.on_spot_tick(100_350.0, t2 + 10 * NS_PER_SEC)
    sm_5m.on_fill(
        "Up",
        25.0,
        0.70,
        is_taker=True,
        ts_ns=t2 + 11 * NS_PER_SEC,
        intent=OrderIntent.HARD_SL,
    )
    assert sm_5m.flips == 2
    sm_5m.on_merge_confirmed(25.0)

    blocked_2nd = sm_5m.on_book_update(
        t2 + 20 * NS_PER_SEC, BookTop(bid=0.75, ask=0.77), BookTop(bid=0.23, ask=0.25)
    )
    assert not any(isinstance(a, (PlaceMakerBid, PlaceTakerBuy)) for a in blocked_2nd)
    assert sm_5m.blocked_by_reason.get("max_flips", 0) >= 1


def test_hard_sl_reserves_inflight_soft_sl_no_overshoot_and_max_flips_zero() -> None:
    """HARD_SL must reserve in-flight SOFT_SL shares so cancel-RTT fills never overshoot 0."""
    # Scenario A: SOFT_SL fills in cancel RTT -> flat 0, zero overshoot, max_flips=0 blocks re-entry
    sm = _make_sm(
        clip_shares=25.0,
        max_net_shares=100.0,
        soft_sl_loss_cents=0.24,
        soft_sl_opp_price=0.65,
        soft_sl_fair_prob=0.62,
        hard_sl_loss_cents=0.34,
        hard_sl_opp_price=0.70,
        hard_sl_fair_prob=0.66,
        max_flips=0,
    )
    sm.on_spot_tick(100_000.0, W_START)
    t1 = W_START + 20 * NS_PER_SEC
    sm.on_fill("Up", 100.0, 0.68, is_taker=False, ts_ns=t1, intent=OrderIntent.BUILD)

    # Trigger SOFT_SL on Down for 25 shares
    sm.on_spot_tick(99_750.0, t1 + 10 * NS_PER_SEC)
    soft_actions = sm.on_book_update(
        t1 + 10 * NS_PER_SEC, BookTop(bid=0.32, ask=0.34), BookTop(bid=0.66, ask=0.68)
    )
    soft_bids = [a for a in soft_actions if isinstance(a, PlaceMakerBid)]
    assert len(soft_bids) == 1 and soft_bids[0].intent == OrderIntent.SOFT_SL
    assert soft_bids[0].size == pytest.approx(25.0)
    sm.on_order_acked("SOFT-1", "Down", 0.66, 25.0, OrderIntent.SOFT_SL, t1 + 10 * NS_PER_SEC)

    # Sudden jump to HARD_SL while SOFT-1 (25 sh Down) is still live in-flight!
    sm.on_spot_tick(99_600.0, t1 + 12 * NS_PER_SEC)
    hard_actions = sm.on_book_update(
        t1 + 12 * NS_PER_SEC, BookTop(bid=0.26, ask=0.28), BookTop(bid=0.71, ask=0.73)
    )
    cancels = [a for a in hard_actions if isinstance(a, CancelOrder)]
    takers = [a for a in hard_actions if isinstance(a, PlaceTakerBuy)]
    assert len(cancels) == 1 and cancels[0].client_order_id == "SOFT-1"
    assert len(takers) == 1
    assert takers[0].shares == pytest.approx(75.0)  # 100 - 25 reserved!

    # Both HARD_SL (75) and in-flight SOFT-1 (25) fill -> exact flat 0, ZERO overshoot!
    sm.on_taker_submitted("HARD-1", t1 + 12 * NS_PER_SEC)
    sm.on_fill(
        "Down",
        75.0,
        0.73,
        is_taker=True,
        ts_ns=t1 + 12 * NS_PER_SEC + 50_000_000,
        client_order_id="HARD-1",
        intent=OrderIntent.HARD_SL,
    )
    sm.on_fill(
        "Down",
        25.0,
        0.66,
        is_taker=False,
        ts_ns=t1 + 12 * NS_PER_SEC + 95_000_000,
        client_order_id="SOFT-1",
        intent=OrderIntent.SOFT_SL,
    )
    assert sm.net_shares == pytest.approx(0.0)
    assert sm.dominant_side is None
    assert sm.sl_exits == 1
    assert sm.flips == 1

    # With max_flips=0, any post-SL BUILD on Down must be strictly blocked!
    after_sl = sm.on_book_update(
        t1 + 20 * NS_PER_SEC, BookTop(bid=0.22, ask=0.24), BookTop(bid=0.76, ask=0.78)
    )
    assert not any(isinstance(a, (PlaceMakerBid, PlaceTakerBuy)) for a in after_sl)
    assert sm.blocked_by_reason.get("max_flips", 0) >= 1

    # Scenario B: SOFT-1 cancels cleanly after 120ms -> immediate sweep of remaining 25 shares
    sm2 = _make_sm(
        clip_shares=25.0,
        max_net_shares=100.0,
        soft_sl_loss_cents=0.24,
        soft_sl_opp_price=0.65,
        soft_sl_fair_prob=0.62,
        hard_sl_loss_cents=0.34,
        hard_sl_opp_price=0.70,
        hard_sl_fair_prob=0.66,
        max_flips=0,
    )
    sm2.on_spot_tick(100_000.0, W_START)
    sm2.on_fill("Up", 100.0, 0.68, is_taker=False, ts_ns=t1, intent=OrderIntent.BUILD)
    sm2.on_order_acked("SOFT-2", "Down", 0.66, 25.0, OrderIntent.SOFT_SL, t1 + 10 * NS_PER_SEC)
    sm2.on_spot_tick(99_600.0, t1 + 12 * NS_PER_SEC)
    h2 = sm2.on_book_update(
        t1 + 12 * NS_PER_SEC, BookTop(bid=0.26, ask=0.28), BookTop(bid=0.71, ask=0.73)
    )
    assert [a for a in h2 if isinstance(a, PlaceTakerBuy)][0].shares == pytest.approx(75.0)
    sm2.on_taker_submitted("HARD-2A", t1 + 12 * NS_PER_SEC)
    sm2.on_fill(
        "Down",
        75.0,
        0.73,
        is_taker=True,
        ts_ns=t1 + 12 * NS_PER_SEC + 50_000_000,
        client_order_id="HARD-2A",
        intent=OrderIntent.HARD_SL,
    )
    # SOFT-2 cancels cleanly -> next book update sweeps the exact remaining 25 shares
    sm2.on_order_canceled("SOFT-2")
    h2_rem = sm2.on_book_update(
        t1 + 12 * NS_PER_SEC + 120_000_000,
        BookTop(bid=0.26, ask=0.28),
        BookTop(bid=0.71, ask=0.73),
    )
    rem_takers = [a for a in h2_rem if isinstance(a, PlaceTakerBuy)]
    assert len(rem_takers) == 1 and rem_takers[0].shares == pytest.approx(25.0)


def test_chop_filter_and_open_crosses_block_entries() -> None:
    # 1. Chop filter blocks entries when explicitly enabled even if max_open_crosses is relaxed
    sm_chop = _make_sm(chop_filter_enabled=True, max_open_crosses=999)
    sm_chop.on_spot_tick(100_000.0, W_START)
    ts = W_START + 12 * NS_PER_SEC
    for cycle in range(6):
        sign = 1.0 if cycle % 2 == 0 else -1.0
        for _ in range(4):
            sm_chop.on_spot_tick(100_000.0 + sign * 250.0, ts)
            ts += 4 * NS_PER_SEC
    assert sm_chop.shock_monitor.is_chop()

    # Push spot up so fair_prob > 0.70; chop filter must still block BUILD
    sm_chop.on_spot_tick(100_300.0, ts)
    blocked = sm_chop.on_book_update(
        ts, BookTop(bid=0.65, ask=0.67), BookTop(bid=0.33, ask=0.35)
    )
    assert blocked == []
    assert sm_chop.blocked_by_reason.get("chop_filter", 0) >= 1

    # 2. max_open_crosses blocks entries even when chop_filter_enabled=False
    sm_cross = _make_sm(chop_filter_enabled=False, max_open_crosses=2, cross_deadband_bps=5.0)
    sm_cross.on_spot_tick(100_000.0, W_START)
    sm_cross.on_spot_tick(100_080.0, W_START + 12 * NS_PER_SEC)  # +8bp (>5bp deadband)
    sm_cross.on_spot_tick(99_920.0, W_START + 15 * NS_PER_SEC)  # -8bp -> cross #1
    sm_cross.on_spot_tick(100_250.0, W_START + 18 * NS_PER_SEC)  # +25bp -> cross #2
    assert sm_cross.shock_monitor.open_crosses == 2
    assert (
        sm_cross.on_book_update(
            W_START + 20 * NS_PER_SEC,
            BookTop(bid=0.65, ask=0.67),
            BookTop(bid=0.33, ask=0.35),
        )
        == []
    )
    assert sm_cross.blocked_by_reason.get("max_open_crosses", 0) >= 1


def test_strictly_buy_only_invariant() -> None:
    """Walk through BUILD, TP_LOCK, SOFT_SL, HARD_SL and verify zero SELL actions exist."""
    sm = _make_sm()
    all_actions: list[object] = []

    sm.on_spot_tick(100_000.0, W_START)
    all_actions.extend(
        sm.on_spot_tick(
            100_300.0,
            W_START + 15 * NS_PER_SEC,
            BookTop(bid=0.65, ask=0.67),
            BookTop(bid=0.33, ask=0.35),
        )
    )
    sm.on_fill("Up", 25.0, 0.65, is_taker=False, ts_ns=W_START + 16 * NS_PER_SEC)
    all_actions.extend(
        sm.on_book_update(
            W_START + 25 * NS_PER_SEC,
            BookTop(bid=0.87, ask=0.88),
            BookTop(bid=0.12, ask=0.13),
        )
    )
    all_actions.extend(
        sm.on_spot_tick(
            99_700.0,
            W_START + 40 * NS_PER_SEC,
            BookTop(bid=0.35, ask=0.37),
            BookTop(bid=0.63, ask=0.64),
        )
    )

    assert len(all_actions) > 0
    for act in all_actions:
        assert isinstance(act, (PlaceMakerBid, PlaceTakerBuy, CancelOrder, RequestMerge))
        assert not hasattr(act, "side")


# ======================================================================
# 4. NautilusTrader 2.0 Strategy Smoke & BacktestEngine Integration Tests
# ======================================================================


def _build_btc_spot_instrument() -> CurrencyPair:
    btc = Currency.from_str("BTC")
    usdt = Currency.from_str("USDT")
    return CurrencyPair(
        instrument_id=InstrumentId.from_str("BTCUSDT.BINANCE"),
        raw_symbol=Symbol("BTCUSDT"),
        base_currency=btc,
        quote_currency=usdt,
        price_precision=2,
        size_precision=4,
        price_increment=Price.from_str("0.01"),
        size_increment=Quantity.from_str("0.0001"),
        ts_event=0,
        ts_init=0,
    )


def _build_poly_binary_option(
    cond_id: str,
    token_suffix: str,
    outcome: str,
    activation_ns: int = W_START,
    expiration_ns: int = W_END,
) -> BinaryOption:
    usdc = Currency.from_str("USDC")
    sym = f"{cond_id}-{token_suffix}"
    return BinaryOption(
        instrument_id=InstrumentId(Symbol(sym), POLYMARKET_VENUE),
        raw_symbol=Symbol(sym),
        asset_class=AssetClass.CRYPTOCURRENCY,
        currency=usdc,
        activation_ns=activation_ns,
        expiration_ns=expiration_ns,
        price_precision=2,
        size_precision=2,
        price_increment=Price.from_str("0.01"),
        size_increment=Quantity.from_str("0.01"),
        ts_event=0,
        ts_init=0,
        outcome=outcome,
        description=f"BTC Up or Down 5m ({outcome})",
        info={"condition_id": cond_id},
    )


def _quote(inst_id: InstrumentId, bid: str, ask: str, size: str, ts_ns: int) -> QuoteTick:
    return QuoteTick(
        instrument_id=inst_id,
        bid_price=Price.from_str(bid),
        ask_price=Price.from_str(ask),
        bid_size=Quantity.from_str(size),
        ask_size=Quantity.from_str(size),
        ts_event=ts_ns,
        ts_init=ts_ns,
    )


def test_nautilus2_strategy_backtest_smoke_and_zero_sells() -> None:
    usdc = Currency.from_str("USDC")
    usdt = Currency.from_str("USDT")

    spot_inst = _build_btc_spot_instrument()
    up_inst = _build_poly_binary_option("0xabc", "up", "Up")
    dn_inst = _build_poly_binary_option("0xabc", "dn", "Down")

    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("MM-TEST-001"),
            logging=LoggerConfig(bypass_logging=True),
        )
    )
    engine.add_venue(
        venue=Venue("BINANCE"),
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        starting_balances=[Money(10_000.0, usdt)],
        fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
        book_type=BookType.L1_MBP,
    )
    engine.add_venue(
        venue=POLYMARKET_VENUE,
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        starting_balances=[Money(10_000.0, usdc)],
        fee_model=PolymarketFeeModel(),
        book_type=BookType.L1_MBP,
    )

    engine.add_instrument(spot_inst)
    engine.add_instrument(up_inst)
    engine.add_instrument(dn_inst)

    merges_seen: list[tuple[str, float]] = []

    def on_merge(cid: str, shares: float) -> None:
        merges_seen.append((cid, shares))
        strategy.confirm_merge(cid, shares)

    cfg = BuyOnlyMMConfig(
        spot_instrument_id=spot_inst.id,
        up_instrument_id=up_inst.id,
        down_instrument_id=dn_inst.id,
        condition_id="0xabc",
        window_start_ns=W_START,
        window_end_ns=W_END,
        params=StrategyParams(clip_shares=25.0, max_net_shares=50.0, min_merge_shares=10.0),
        merge_callback=on_merge,
        strategy_id=StrategyId("BUY-ONLY-MM-1"),
    )
    strategy = BuyOnlyFavoriteMMStrategy(cfg)
    engine.add_strategy(strategy)

    # Stream: open -> favorite Up entry -> maker fill -> Up wins -> TP_LOCK Down fill -> Merge
    ticks = [
        _quote(spot_inst.id, "100000.00", "100000.00", "1.0000", W_START),
        _quote(up_inst.id, "0.50", "0.52", "100.00", W_START + 1 * NS_PER_SEC),
        _quote(dn_inst.id, "0.48", "0.50", "100.00", W_START + 1 * NS_PER_SEC),
        # t = +15s: BTC rallies +30 bps -> Up favorite, strategy posts post-only BUY bid at 0.65
        _quote(spot_inst.id, "100300.00", "100300.00", "1.0000", W_START + 15 * NS_PER_SEC),
        _quote(up_inst.id, "0.65", "0.67", "100.00", W_START + 15 * NS_PER_SEC + 10 * NS_PER_MS),
        _quote(dn_inst.id, "0.33", "0.35", "100.00", W_START + 15 * NS_PER_SEC + 20 * NS_PER_MS),
        # t = +18s: Up ask touches 0.65 -> fills our resting maker BUY bid
        _quote(up_inst.id, "0.63", "0.65", "100.00", W_START + 18 * NS_PER_SEC),
        # t = +30s: BTC rips higher -> Down drops to 0.05/0.06 -> TP_LOCK BUY bid on Down at 0.05
        _quote(spot_inst.id, "100800.00", "100800.00", "1.0000", W_START + 30 * NS_PER_SEC),
        _quote(up_inst.id, "0.94", "0.95", "100.00", W_START + 30 * NS_PER_SEC + 10 * NS_PER_MS),
        _quote(dn_inst.id, "0.05", "0.06", "100.00", W_START + 30 * NS_PER_SEC + 20 * NS_PER_MS),
        # t = +32s: Down ask dips to 0.05 -> fills TP_LOCK -> triggers merge_callback!
        _quote(dn_inst.id, "0.04", "0.05", "100.00", W_START + 32 * NS_PER_SEC),
    ]
    engine.add_data(ticks)
    engine.run()

    # Verify strictly ZERO SELL orders submitted in the entire backtest
    orders = engine.cache.orders()
    assert len(orders) >= 2
    assert all(o.side == OrderSide.BUY for o in orders)

    # Verify fills, TP_LOCK merge, and metrics
    metrics = strategy.get_metrics()
    assert metrics["orders_submitted"] >= 2
    assert metrics["maker_fills"] >= 2
    assert metrics["merges_requested"] >= 1
    assert metrics["merged_shares"] == pytest.approx(25.0)
    assert merges_seen == [("0xabc", 25.0)]
    assert "0xabc" in metrics["windows"]

    # Verify OrderRejected(due_post_only=True) clears state cleanly without crashing
    rej = OrderRejected(
        trader_id=TraderId("MM-TEST-001"),
        strategy_id=StrategyId("BUY-ONLY-MM-1"),
        instrument_id=up_inst.id,
        client_order_id=ClientOrderId("O-TEST-POST-ONLY"),
        account_id=AccountId("POLYMARKET-001"),
        reason="POST_ONLY_WOULD_MATCH",
        event_id=UUID4(),
        ts_event=W_START + 35 * NS_PER_SEC,
        ts_init=W_START + 35 * NS_PER_SEC,
        reconciliation=False,
        due_post_only=True,
    )
    strategy.on_order_rejected(rej)
    assert strategy.get_metrics()["rejected_post_only"] == 1

    engine.dispose()


def test_nautilus2_cancel_on_move_and_hard_sl_backtest() -> None:
    """Exercise Cancel-on-Move cancel_order(ClientOrderId) and IOC Hard SL inside BacktestEngine."""
    usdc = Currency.from_str("USDC")
    usdt = Currency.from_str("USDT")

    spot_inst = _build_btc_spot_instrument()
    up_inst = _build_poly_binary_option("0xsl", "up", "Up")
    dn_inst = _build_poly_binary_option("0xsl", "dn", "Down")

    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("MM-SL-001"),
            logging=LoggerConfig(bypass_logging=True),
        )
    )
    engine.add_venue(
        venue=Venue("BINANCE"),
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        starting_balances=[Money(10_000.0, usdt)],
        fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
        book_type=BookType.L1_MBP,
    )
    engine.add_venue(
        venue=POLYMARKET_VENUE,
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        starting_balances=[Money(10_000.0, usdc)],
        fee_model=PolymarketFeeModel(),
        book_type=BookType.L1_MBP,
    )
    engine.add_instrument(spot_inst)
    engine.add_instrument(up_inst)
    engine.add_instrument(dn_inst)

    cfg = BuyOnlyMMConfig(
        spot_instrument_id=spot_inst.id,
        up_instrument_id=up_inst.id,
        down_instrument_id=dn_inst.id,
        condition_id="0xsl",
        window_start_ns=W_START,
        window_end_ns=W_END,
        params=StrategyParams(clip_shares=25.0, taker_fee_theta=0.05),
        strategy_id=StrategyId("BUY-ONLY-SL-1"),
    )
    strategy = BuyOnlyFavoriteMMStrategy(cfg)
    engine.add_strategy(strategy)

    ticks = [
        _quote(spot_inst.id, "100000.00", "100000.00", "1.0000", W_START),
        # t = +15s: Up favorite, post resting maker BUY at 0.65
        _quote(spot_inst.id, "100300.00", "100300.00", "1.0000", W_START + 15 * NS_PER_SEC),
        _quote(up_inst.id, "0.65", "0.67", "100.00", W_START + 15 * NS_PER_SEC + 10 * NS_PER_MS),
        _quote(dn_inst.id, "0.33", "0.35", "100.00", W_START + 15 * NS_PER_SEC + 20 * NS_PER_MS),
        # t = +15.3s: -4 bps adverse spot shock -> triggers Cancel-on-Move via ClientOrderId
        _quote(
            spot_inst.id,
            "100255.00",
            "100255.00",
            "1.0000",
            W_START + 15 * NS_PER_SEC + 300 * NS_PER_MS,
        ),
        # t = +20s (after cooldown): re-post Up BUY at 0.65 and get filled
        _quote(spot_inst.id, "100300.00", "100300.00", "1.0000", W_START + 20 * NS_PER_SEC),
        _quote(up_inst.id, "0.65", "0.67", "100.00", W_START + 20 * NS_PER_SEC + 10 * NS_PER_MS),
        _quote(up_inst.id, "0.64", "0.65", "100.00", W_START + 21 * NS_PER_SEC),
        # t = +35s: sharp reversal -> Down becomes favorite with ask 0.70 -> IOC Hard SL BUY Down
        _quote(spot_inst.id, "99600.00", "99600.00", "1.0000", W_START + 35 * NS_PER_SEC),
        _quote(up_inst.id, "0.29", "0.31", "100.00", W_START + 35 * NS_PER_SEC + 10 * NS_PER_MS),
        _quote(dn_inst.id, "0.68", "0.70", "100.00", W_START + 35 * NS_PER_SEC + 20 * NS_PER_MS),
    ]
    engine.add_data(ticks)
    engine.run()

    orders = engine.cache.orders()
    assert all(o.side == OrderSide.BUY for o in orders)
    metrics = strategy.get_metrics()
    assert metrics["cancels_by_reason"].get("cancel_on_move_500ms", 0) >= 1
    assert metrics["taker_fills"] >= 1
    assert metrics["windows"]["0xsl"]["flips"] == 1
    engine.dispose()


def test_dynamic_instrument_discovery_pairs_up_down() -> None:
    usdc = Currency.from_str("USDC")
    usdt = Currency.from_str("USDT")

    spot_inst = _build_btc_spot_instrument()
    up_inst = _build_poly_binary_option("0xdyn", "up", "Up")
    dn_inst = _build_poly_binary_option("0xdyn", "dn", "Down")

    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("MM-DYN-001"),
            logging=LoggerConfig(bypass_logging=True),
        )
    )
    engine.add_venue(
        venue=Venue("BINANCE"),
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        starting_balances=[Money(10_000.0, usdt)],
        fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
        book_type=BookType.L1_MBP,
    )
    engine.add_venue(
        venue=POLYMARKET_VENUE,
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        starting_balances=[Money(10_000.0, usdc)],
        fee_model=PolymarketFeeModel(),
        book_type=BookType.L1_MBP,
    )
    engine.add_instrument(spot_inst)
    engine.add_instrument(up_inst)
    engine.add_instrument(dn_inst)

    # No up/down instrument IDs in config -> dynamic discovery via on_start / on_instrument
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=spot_inst.id,
        strategy_id=StrategyId("BUY-ONLY-DYN-1"),
    )
    strategy = BuyOnlyFavoriteMMStrategy(cfg)
    engine.add_strategy(strategy)

    ticks = [
        _quote(spot_inst.id, "100000.00", "100000.00", "1.0000", W_START),
        _quote(spot_inst.id, "100300.00", "100300.00", "1.0000", W_START + 15 * NS_PER_SEC),
        _quote(up_inst.id, "0.65", "0.67", "100.00", W_START + 15 * NS_PER_SEC + 10 * NS_PER_MS),
        _quote(dn_inst.id, "0.33", "0.35", "100.00", W_START + 15 * NS_PER_SEC + 20 * NS_PER_MS),
    ]
    engine.add_data(ticks)
    engine.run()

    metrics = strategy.get_metrics()
    assert "0xdyn" in metrics["windows"]
    assert metrics["orders_submitted"] >= 1
    engine.dispose()


def test_state_machine_monotonic_ts_and_spot_eval_throttle() -> None:
    """Out-of-order timestamps never regress time; throttle never blocks Cancel-on-Move."""
    sm = _make_sm(min_open_sec=10.0, spot_shock_500ms_bps=3.5, cancel_cooldown_ms=3000)
    t0 = W_START + 15 * NS_PER_SEC
    book_up = BookTop(bid=0.65, ask=0.67)
    book_dn = BookTop(bid=0.33, ask=0.35)

    sm.on_spot_tick(100_000.0, W_START)
    actions = sm.on_spot_tick(100_300.0, t0, book_up, book_dn)
    assert len(actions) == 1 and isinstance(actions[0], PlaceMakerBid)
    sm.on_order_acked("CID-MONO", "Up", 0.65, 25.0, OrderIntent.BUILD, t0)

    # 1. Out-of-order book update with ts_ns before min_open_sec must NOT trigger pre_open cancel
    actions_old = sm.on_book_update(W_START + 5 * NS_PER_SEC, book_up, book_dn)
    assert actions_old == []
    assert sm.cancels_by_reason.get("pre_open", 0) == 0

    # 2. Sub-50ms spot tick with <$0.01 move throttles redundant on_book_update
    eval_calls = 0
    orig_on_book_update = sm.on_book_update

    def _counting_book_update(*args, **kwargs):
        nonlocal eval_calls
        eval_calls += 1
        return orig_on_book_update(*args, **kwargs)

    sm.on_book_update = _counting_book_update  # type: ignore[method-assign]
    assert sm.on_spot_tick(100_300.005, t0 + 10 * NS_PER_MS, book_up, book_dn) == []
    assert eval_calls == 0

    # 3. Fast-path Cancel-on-Move still fires IMMEDIATELY even within 50ms!
    shock_actions = sm.on_spot_tick(100_255.0, t0 + 20 * NS_PER_MS, book_up, book_dn)
    assert len(shock_actions) == 1
    assert isinstance(shock_actions[0], CancelOrder)
    assert shock_actions[0].reason == "cancel_on_move_500ms"


def test_strategy_prunes_and_unsubscribes_expired_windows_preserving_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BuyOnlyFavoriteMMStrategy must unsubscribe expired windows while keeping metrics intact."""
    spot_inst = _build_btc_spot_instrument()
    up_inst = _build_poly_binary_option("0xexp", "up", "Up")
    dn_inst = _build_poly_binary_option("0xexp", "dn", "Down")

    cfg = BuyOnlyMMConfig(
        spot_instrument_id=spot_inst.id,
        strategy_id=StrategyId("BUY-ONLY-PRUNE-1"),
    )
    strat = BuyOnlyFavoriteMMStrategy(cfg)
    unsubscribed: list[InstrumentId] = []
    monkeypatch.setattr(strat, "unsubscribe_quotes", unsubscribed.append)

    sm = WindowStateMachine(
        "0xexp",
        W_START,
        W_END,
        strat.params,
        vol_estimator=strat._vol_estimator,
    )
    sm.on_fill("Up", 25.0, 0.60, is_taker=False, ts_ns=W_START + 20 * NS_PER_SEC)
    from poly_mm.strategy import _WindowContext

    strat._windows["0xexp"] = _WindowContext("0xexp", up_inst.id, dn_inst.id, sm)
    strat._inst_to_window[up_inst.id] = ("0xexp", "Up")
    strat._inst_to_window[dn_inst.id] = ("0xexp", "Down")
    strat._order_to_window["O-STALE"] = ("0xexp", OrderIntent.BUILD)

    strat._prune_expired_windows(W_END + 10 * NS_PER_SEC)

    assert set(unsubscribed) == {up_inst.id, dn_inst.id}
    assert "0xexp" not in strat._windows
    assert up_inst.id not in strat._inst_to_window
    assert dn_inst.id not in strat._inst_to_window
    assert "O-STALE" not in strat._order_to_window

    metrics = strat.get_metrics()
    assert metrics["maker_fills"] == 1
    assert "0xexp" in metrics["windows"]
    assert metrics["windows"]["0xexp"]["phase"] == WindowPhase.EXPIRED.value


# ======================================================================
# 5. Stage-2 Strategy Alignment Tests (P0–P2)
# ======================================================================


def test_twap_binary_fair_prob_up_variance_reduction_and_final_window_blending() -> None:
    sigma_1s = (22.0 / 10_000.0) / math.sqrt(60.0)

    # 1. tau >= 60s: eff_tau = tau - 40s reduces variance -> stronger ITM probability than spot BS
    p_spot_bs = binary_fair_prob_up(100_200.0, 100_000.0, 120.0, sigma_1s)
    p_twap_bs = twap_binary_fair_prob_up(
        100_200.0, 100_000.0, 120.0, sigma_1s, twap_window_sec=60.0
    )
    p_equiv = binary_fair_prob_up(100_200.0, 100_000.0, 80.0, sigma_1s)
    assert p_twap_bs == pytest.approx(p_equiv, abs=1e-9)
    assert p_twap_bs > p_spot_bs

    # 2. 0 < tau < 60s: blends realized final-window TWAP + tau^3 / (3 * 3600)
    # 40s locked at 100_300, 20s left at 99_950 -> expected TWAP = 100_183.33
    tau = 20.0
    locked_sum = 40.0 * 100_300.0
    p_final = twap_binary_fair_prob_up(
        99_950.0,
        100_000.0,
        tau,
        sigma_1s,
        twap_window_sec=60.0,
        locked_twap_sum=locked_sum,
        locked_twap_sec=40.0,
    )
    # Spot (99_950) is below open (100_000), yet locked TWAP makes Up strongly favored
    expected_twap = (locked_sum + tau * 99_950.0) / 60.0
    eff_tau = (tau**3) / (3.0 * 3600.0)
    expected_z = math.log(expected_twap / 100_000.0) / (sigma_1s * math.sqrt(eff_tau))
    expected_prob = max(0.001, min(0.999, 0.5 * (1.0 + math.erf(expected_z / math.sqrt(2.0)))))
    assert p_final == pytest.approx(expected_prob, abs=1e-9)
    assert p_final > 0.90

    # 3. Continuity at tau = 60s (eff_tau = 20s from both sides)
    p_above = twap_binary_fair_prob_up(100_150.0, 100_000.0, 60.0, sigma_1s, twap_window_sec=60.0)
    p_below = twap_binary_fair_prob_up(100_150.0, 100_000.0, 59.999, sigma_1s, twap_window_sec=60.0)
    assert abs(p_above - p_below) < 0.002


def test_spot_twap_tracker_time_weighted_and_bounded_memory() -> None:
    tracker = SpotTwapTracker(window_sec=60.0)

    # First 30s at 100.0 (even with heavy burst of ticks!), next 30s at 102.0 -> exact TWAP = 101.0
    tracker.update(100.0, 0)
    for ms in range(100, 10_000, 50):
        tracker.update(100.0, ms)
    tracker.update(102.0, 30_000)
    tracker.update(102.0, 60_000)

    assert tracker.twap(end_ms=60_000) == pytest.approx(101.0, abs=1e-6)
    lsum, lsec = tracker.interval_stats(15_000, 45_000)
    assert lsec == pytest.approx(30.0, abs=1e-6)
    assert lsum / lsec == pytest.approx(101.0, abs=1e-6)

    # High tick rate: 650 ticks/s over 120s (78,000 ticks) stays strictly bounded (<= 600 entries)
    hf = SpotTwapTracker(window_sec=60.0)
    for i in range(78_000):
        ts_ms = (i * 1000) // 650
        hf.update(50_000.0 + (i % 10) * 0.1, ts_ms)
    assert len(hf) <= 600
    twap_val = hf.twap()
    assert twap_val is not None
    assert 50_000.0 <= twap_val <= 50_001.0


def test_rolling_subsampled_vol_estimator_iv_scale_and_impulse_immunity() -> None:
    vol = RollingSubsampledVolEstimator(
        default_sigma_1m_bps=22.0,
        lookback_sec=900.0,
        sample_sec=15.0,
        iv_scale=0.80,
        min_sigma_1m_bps=10.0,
        max_sigma_1m_bps=55.0,
    )
    ewma = EwmaVolEstimator(default_sigma_1m_bps=22.0, alpha=0.15)

    # Cold prior applies 0.80x IV scale
    assert vol.realized_sigma_1m_bps == pytest.approx(22.0, rel=1e-4)
    assert vol.sigma_1m_bps == pytest.approx(22.0 * 0.80, rel=1e-4)

    # Warm up 15 minutes (60 samples every 15s) with calm ~15 bps/min oscillating moves
    px = 100_000.0
    ts_ms = 0
    for i in range(65):
        sign = 1.0 if i % 2 == 0 else -1.0
        px = 100_000.0 * (1.0 + sign * 7.5 / 10_000.0)
        vol.update(px, ts_ms)
        ewma.update(px, ts_ms)
        ts_ms += 15_000
    assert vol.sample_count <= 60
    pre_impulse_vol = vol.sigma_1m_bps

    # Sudden 1-second +100bp impulse: old 1s EWMA explodes, while 15s subsampled vol ignores 1s tick
    # and even after 15s stays bounded and calm!
    ewma.update(px * 1.01, ts_ms - 14_000)  # 1s after last tick -> EWMA blows up!
    vol.update(px * 1.01, ts_ms - 14_000)  # ignored (<15s)
    assert vol.sigma_1m_bps == pytest.approx(pre_impulse_vol, abs=1e-9)
    assert ewma.sigma_1m_bps > 100.0

    # Even once sampled on the next 15s bar, 900s window + 55bp clamp keeps sigma_eff calm
    vol.update(px * 1.01, ts_ms)
    assert vol.sample_count <= 60
    assert vol.realized_sigma_1m_bps <= 55.0 + 1e-6
    assert vol.sigma_1m_bps <= 55.0 * 0.80 + 1e-6
    assert vol.sigma_1m_bps < ewma.sigma_1m_bps * 0.5


def test_clob_anchored_quoting_overpriced_guard_and_com_alignment() -> None:
    sm = _make_sm(max_fair_overpay=0.03, cancel_min_edge=0.005)
    t0 = W_START + 15 * NS_PER_SEC
    sm.on_spot_tick(100_000.0, W_START)
    # Move spot up so p_fair(Up) is around ~0.68
    sm.on_spot_tick(100_120.0, t0)
    p_up, _ = sm._fair_probs(t0)
    assert 0.60 < p_up < 0.78

    # 1. Book best bid is p_fair + 0.02 (within max_fair_overpay=0.03) -> quote AT best_bid_peg
    rich_ok_bid = round_down_tick(p_up + 0.02, 0.01)
    book_up_ok = BookTop(bid=rich_ok_bid, ask=round(rich_ok_bid + 0.02, 2))
    book_dn_ok = BookTop(bid=round(1.0 - rich_ok_bid - 0.02, 2), ask=round(1.0 - rich_ok_bid, 2))
    actions = sm.on_book_update(t0, book_up_ok, book_dn_ok)
    assert len(actions) == 1
    assert isinstance(actions[0], PlaceMakerBid)
    assert actions[0].outcome == "Up"
    assert actions[0].price == pytest.approx(rich_ok_bid)
    sm.on_order_acked("CID-RICH", "Up", rich_ok_bid, 25.0, OrderIntent.BUILD, t0)

    # 2. Calm spot tick right after: CoM must NOT self-cancel a valid bid within max_fair_overpay
    com_actions = sm.on_spot_tick(100_120.0, t0 + 200 * NS_PER_MS)
    assert com_actions == []
    assert sm.cancels_by_reason.get("fair_value_breach", 0) == 0

    # 3. Book jumps to p_fair + 0.06 (> max_fair_overpay=0.03) -> cancel & record overpriced_vs_fair
    overpriced_bid = round_down_tick(p_up + 0.06, 0.01)
    book_up_hi = BookTop(bid=overpriced_bid, ask=round(overpriced_bid + 0.02, 2))
    cancel_actions = sm.on_book_update(t0 + 1 * NS_PER_SEC, book_up_hi, book_dn_ok)
    assert len(cancel_actions) == 1
    assert isinstance(cancel_actions[0], CancelOrder)
    assert cancel_actions[0].reason == "overpriced_vs_fair"
    assert sm.blocked_by_reason.get("overpriced_vs_fair", 0) >= 1
    sm.on_order_canceled("CID-RICH")

    # 4. Re-post at rich_ok_bid, then gradually drift spot down (avoiding velocity shock)
    #    until order.price - p_fair > max_fair_overpay + max(cancel_min_edge, 0.015)
    t_repost = t0 + 5 * NS_PER_SEC
    sm.on_order_acked("CID-BREACH", "Up", rich_ok_bid, 25.0, OrderIntent.BUILD, t_repost)
    breached = False
    px = 100_120.0
    for step in range(1, 30):
        px -= 15.0  # -1.5bp every 2s -> never trips 3.5bp/500ms or 5.0bp/1500ms velocity shock
        res = sm.on_spot_tick(px, t_repost + step * 2 * NS_PER_SEC)
        if res:
            assert isinstance(res[0], CancelOrder)
            assert res[0].reason == "fair_value_breach"
            breached = True
            break
    assert breached


def test_open_crosses_gated_to_post_min_open_and_deadband() -> None:
    sm = _make_sm(min_open_sec=8.0, cross_deadband_bps=5.0, max_open_crosses=4)
    sm.on_spot_tick(100_000.0, W_START)

    # Wild crossings BEFORE min_open_sec=8s must NOT increment open_crosses!
    sm.on_spot_tick(100_120.0, W_START + 2 * NS_PER_SEC)  # +12bp
    sm.on_spot_tick(99_880.0, W_START + 4 * NS_PER_SEC)  # -12bp
    sm.on_spot_tick(100_120.0, W_START + 6 * NS_PER_SEC)  # +12bp
    sm.on_spot_tick(99_880.0, W_START + 7 * NS_PER_SEC)  # -12bp
    assert sm.shock_monitor.open_crosses == 0

    # After min_open_sec=8s: moves inside ±5bp deadband do NOT increment open_crosses
    sm.on_spot_tick(100_040.0, W_START + 9 * NS_PER_SEC)  # +4bp
    sm.on_spot_tick(99_960.0, W_START + 11 * NS_PER_SEC)  # -4bp
    assert sm.shock_monitor.open_crosses == 0

    # Moves outside ±5bp deadband DO increment open_crosses
    sm.on_spot_tick(100_070.0, W_START + 13 * NS_PER_SEC)  # +7bp -> sign +1
    sm.on_spot_tick(99_930.0, W_START + 15 * NS_PER_SEC)  # -7bp -> cross #1
    sm.on_spot_tick(100_070.0, W_START + 17 * NS_PER_SEC)  # +7bp -> cross #2
    assert sm.shock_monitor.open_crosses == 2


def test_post_sl_single_reversal_requires_high_conviction_and_blocks_second_flip() -> None:
    sm = _make_sm(max_flips=1, post_flip_min_fair_prob=0.68, min_fair_prob=0.54)
    sm.on_spot_tick(100_000.0, W_START)
    t0 = W_START + 15 * NS_PER_SEC
    sm.on_fill("Up", 25.0, 0.65, is_taker=False, ts_ns=t0)

    # Trigger 1st SL exit -> flips == 1, sl_exits == 1
    t1 = W_START + 40 * NS_PER_SEC
    sm.on_fill("Down", 25.0, 0.65, is_taker=True, ts_ns=t1, intent=OrderIntent.HARD_SL)
    sm.on_merge_confirmed(25.0)
    assert sm.flips == 1
    assert sm.sl_exits == 1

    # Low-conviction move (0.54 <= p_fair < post_flip_min_fair_prob=0.68)
    t2 = W_START + 55 * NS_PER_SEC
    sm.on_spot_tick(99_935.0, t2)
    _, p_dn_low = sm._fair_probs(t2)
    assert 0.54 <= p_dn_low < 0.68
    blocked_low = sm.on_book_update(t2, BookTop(bid=0.39, ask=0.41), BookTop(bid=0.59, ask=0.61))
    assert blocked_low == []
    assert sm.blocked_by_reason.get("post_flip_fair_low", 0) >= 1

    # High-conviction move (p_fair >= 0.68) -> reversal entry #1 ALLOWED!
    t3 = W_START + 70 * NS_PER_SEC
    sm.on_spot_tick(99_750.0, t3)
    _, p_dn_hi = sm._fair_probs(t3)
    assert p_dn_hi >= 0.68
    rev_actions = sm.on_book_update(t3, BookTop(bid=0.22, ask=0.24), BookTop(bid=0.76, ask=0.78))
    assert len(rev_actions) == 1
    assert isinstance(rev_actions[0], PlaceMakerBid)
    assert rev_actions[0].outcome == "Down"

    # Fill reversal entry #1 and hit 2nd SL -> 2nd reversal BLOCKED by max_flips=1
    sm.on_fill("Down", 25.0, 0.76, is_taker=False, ts_ns=t3 + NS_PER_SEC)
    assert sm.reversals_entered == 1
    sm.on_fill(
        "Up", 25.0, 0.70, is_taker=True, ts_ns=t3 + 10 * NS_PER_SEC, intent=OrderIntent.HARD_SL
    )
    sm.on_merge_confirmed(25.0)
    assert sm.flips == 2

    t4 = t3 + 20 * NS_PER_SEC
    sm.on_spot_tick(100_350.0, t4)
    blocked_2nd = sm.on_book_update(t4, BookTop(bid=0.78, ask=0.80), BookTop(bid=0.20, ask=0.22))
    assert blocked_2nd == []
    assert sm.blocked_by_reason.get("max_flips", 0) >= 1


def test_post_tp_lockout_5m_and_15m_guards() -> None:
    # 1. 5m config (max_tp_cycles=1): blocks re-entry after 1st TP_LOCK
    sm_5m = _make_sm(max_tp_cycles=1)
    sm_5m.on_spot_tick(100_000.0, W_START)
    t0 = W_START + 20 * NS_PER_SEC
    sm_5m.on_spot_tick(100_500.0, t0)
    sm_5m.on_fill("Up", 25.0, 0.65, is_taker=False, ts_ns=t0)
    sm_5m.on_fill(
        "Down", 25.0, 0.08, is_taker=False, ts_ns=t0 + 10 * NS_PER_SEC, intent=OrderIntent.TP_LOCK
    )
    sm_5m.on_merge_confirmed(25.0)
    assert sm_5m.tp_cycles == 1

    blocked_5m = sm_5m.on_book_update(
        t0 + 20 * NS_PER_SEC, BookTop(bid=0.80, ask=0.82), BookTop(bid=0.18, ask=0.20)
    )
    assert blocked_5m == []
    assert sm_5m.blocked_by_reason.get("max_tp_cycles", 0) >= 1

    # 2. 15m config (max_tp_cycles=2, post_tp_min_tau_sec=240, post_tp_max_price=0.85)
    w15_end = W_START + 900 * NS_PER_SEC
    params_15m = StrategyParams(
        interval_mins=15,
        min_open_sec=15.0,
        entry_cutoff_sec=90.0,
        max_tp_cycles=2,
        post_tp_min_tau_sec=240.0,
        post_tp_max_price=0.85,
    )
    sm_15m = WindowStateMachine("cond-15m", W_START, w15_end, params_15m)
    sm_15m.on_spot_tick(100_000.0, W_START)
    sm_15m.on_fill("Up", 25.0, 0.65, is_taker=False, ts_ns=W_START + 30 * NS_PER_SEC)
    sm_15m.on_fill(
        "Down",
        25.0,
        0.08,
        is_taker=False,
        ts_ns=W_START + 120 * NS_PER_SEC,
        intent=OrderIntent.TP_LOCK,
    )
    sm_15m.on_merge_confirmed(25.0)
    assert sm_15m.tp_cycles == 1

    # tau = 600s >= 240s, but price 0.88 > post_tp_max_price (0.85) -> BLOCKED (post_tp_guard)
    t_mid = W_START + 300 * NS_PER_SEC
    sm_15m.on_spot_tick(100_600.0, t_mid)
    blocked_px = sm_15m.on_book_update(
        t_mid, BookTop(bid=0.88, ask=0.90), BookTop(bid=0.10, ask=0.12)
    )
    assert blocked_px == []
    assert sm_15m.blocked_by_reason.get("post_tp_guard", 0) >= 1

    # tau = 600s >= 240s AND price 0.82 <= 0.85 -> ALLOWED!
    allowed_15m = sm_15m.on_book_update(
        t_mid + NS_PER_SEC, BookTop(bid=0.82, ask=0.84), BookTop(bid=0.16, ask=0.18)
    )
    assert len(allowed_15m) == 1
    assert isinstance(allowed_15m[0], PlaceMakerBid)
    assert allowed_15m[0].price == 0.82

    # tau = 200s < 240s -> BLOCKED (post_tp_guard) even at price 0.80 <= 0.85
    t_late = w15_end - 200 * NS_PER_SEC
    blocked_tau = sm_15m.on_book_update(
        t_late, BookTop(bid=0.80, ask=0.82), BookTop(bid=0.18, ask=0.20)
    )
    assert blocked_tau == []
    assert sm_15m.blocked_by_reason.get("post_tp_guard", 0) >= 2


def test_strategy_60s_twap_open_anchor_and_telemetry_snapshot() -> None:
    spot_inst = _build_btc_spot_instrument()
    up_inst = _build_poly_binary_option("0xtwap", "up", "Up")
    dn_inst = _build_poly_binary_option("0xtwap", "dn", "Down")

    cfg = BuyOnlyMMConfig(
        spot_instrument_id=spot_inst.id,
        strategy_id=StrategyId("BUY-ONLY-TWAP-1"),
    )
    strat = BuyOnlyFavoriteMMStrategy(cfg)

    # Warm strategy-level 60s TWAP BEFORE window starts: 30s@100_000 + 30s@100_400 -> 100_200
    strat.on_quote(
        _quote(spot_inst.id, "100000.00", "100000.00", "1.0000", W_START - 60 * NS_PER_SEC)
    )
    strat.on_quote(
        _quote(spot_inst.id, "100400.00", "100400.00", "1.0000", W_START - 30 * NS_PER_SEC)
    )

    # Register window and tick across W_START with instantaneous spot = 100_500
    sm = WindowStateMachine(
        "0xtwap",
        W_START,
        W_END,
        strat.params,
        vol_estimator=strat._vol_estimator,
        twap_tracker=strat._spot_twap,
    )
    from poly_mm.strategy import _WindowContext

    strat._windows["0xtwap"] = _WindowContext("0xtwap", up_inst.id, dn_inst.id, sm)
    strat._inst_to_window[up_inst.id] = ("0xtwap", "Up")
    strat._inst_to_window[dn_inst.id] = ("0xtwap", "Down")

    # Crossing W_START anchors spot_open to 60s TWAP ending at W_START (100_200), not 100_500
    strat.on_quote(
        _quote(spot_inst.id, "100500.00", "100500.00", "1.0000", W_START + 50 * NS_PER_MS)
    )
    assert sm.spot_open == pytest.approx(100_200.0, abs=1.0)

    # Quote books during pre_open to populate blocked_by_reason and pricing telemetry
    strat.on_quote(_quote(up_inst.id, "0.68", "0.70", "100.00", W_START + 2 * NS_PER_SEC))
    strat.on_quote(_quote(dn_inst.id, "0.30", "0.32", "100.00", W_START + 2 * NS_PER_SEC))

    metrics = strat.get_metrics()
    assert metrics["blocked_by_reason"].get("pre_open", 0) >= 1
    assert metrics["sigma_1m_bps"] > 0.0
    win_m = metrics["windows"]["0xtwap"]
    assert win_m["spot_twap_open"] == pytest.approx(100_200.0, abs=1.0)
    assert win_m["sigma_1m_bps"] > 0.0
    assert win_m["tp_cycles"] == 0


def test_gradual_clip_soft_sl_twap_confirmation_and_cooldown() -> None:
    """SOFT_SL must require TWAP-BS confirmation, size 1 clip at a time, and respect cooldown."""
    sm = _make_sm(
        clip_shares=25.0,
        max_net_shares=100.0,
        soft_sl_opp_price=0.65,
        soft_sl_loss_cents=0.24,
        soft_sl_fair_prob=0.62,
        soft_sl_clip_multiple=1.0,
        soft_sl_cooldown_sec=5.0,
        hard_sl_opp_price=0.74,
        hard_sl_loss_cents=0.38,
        hard_sl_fair_prob=0.70,
    )
    sm.on_spot_tick(100_000.0, W_START)
    t0 = W_START + 15 * NS_PER_SEC
    # Hold 4 clips (100 shares) of Up at 0.62
    sm.on_fill("Up", 100.0, 0.62, is_taker=False, ts_ns=t0)

    # 1. Thin-book spoof: Down bid=0.66 (>= 0.65, loss=0.28 >= 0.24) while spot is still flat
    #    (fair(Down) ~ 0.50 < soft_sl_fair_prob=0.62) -> MUST NOT trigger SOFT_SL!
    t_spoof = t0 + 10 * NS_PER_SEC
    sm.on_spot_tick(100_000.0, t_spoof)
    spoof_actions = sm.on_book_update(
        t_spoof, BookTop(bid=0.33, ask=0.34), BookTop(bid=0.66, ask=0.67)
    )
    assert not any(
        isinstance(a, PlaceMakerBid) and a.intent == OrderIntent.SOFT_SL for a in spoof_actions
    )

    # 2. Genuine spot reversal: fair(Down) >= 0.62 & Down bid=0.66 -> SOFT_SL emits 1 clip (25 sh)
    t_rev = t0 + 20 * NS_PER_SEC
    sm.on_spot_tick(99_800.0, t_rev)
    _, p_dn = sm._fair_probs(t_rev)
    assert p_dn >= 0.62
    sl1 = sm.on_book_update(t_rev, BookTop(bid=0.33, ask=0.34), BookTop(bid=0.66, ask=0.67))
    assert len(sl1) == 1
    assert isinstance(sl1[0], PlaceMakerBid)
    assert sl1[0].outcome == "Down"
    assert sl1[0].intent == OrderIntent.SOFT_SL
    assert sl1[0].size == 25.0  # 1 clip out of 100 sh, NOT full 100 sh dump!

    # Fill 1st SOFT_SL clip -> net drops 100 -> 75, last_soft_sl_ns recorded
    sm.on_order_acked("CID-SL1", "Down", 0.66, 25.0, OrderIntent.SOFT_SL, t_rev)
    sm.on_fill(
        "Down",
        25.0,
        0.66,
        is_taker=False,
        ts_ns=t_rev + NS_PER_SEC,
        client_order_id="CID-SL1",
        intent=OrderIntent.SOFT_SL,
    )
    assert sm.abs_net == pytest.approx(75.0)
    assert sm.flips == 0  # Not flattened yet

    # 3. During soft_sl_cooldown_sec (2s later < 5s): blocks next SOFT_SL clip AND does not BUILD
    #    (while still allowing RequestMerge for the matched 25 shares!)
    t_cd = t_rev + 3 * NS_PER_SEC
    cd_actions = sm.on_book_update(t_cd, BookTop(bid=0.33, ask=0.34), BookTop(bid=0.66, ask=0.67))
    assert not any(isinstance(a, (PlaceMakerBid, PlaceTakerBuy)) for a in cd_actions)
    assert any(isinstance(a, RequestMerge) and a.matched_shares == 25.0 for a in cd_actions)
    assert sm.blocked_by_reason.get("soft_sl_cooldown", 0) >= 1
    sm.on_merge_confirmed(25.0)

    # 4. After soft_sl_cooldown_sec (6s later >= 5s): emits 2nd clip (25 sh)
    t_next = t_rev + 7 * NS_PER_SEC
    sl2 = sm.on_book_update(t_next, BookTop(bid=0.33, ask=0.34), BookTop(bid=0.66, ask=0.67))
    assert len(sl2) == 1
    assert isinstance(sl2[0], PlaceMakerBid)
    assert sl2[0].intent == OrderIntent.SOFT_SL
    assert sl2[0].size == 25.0

    # 5. Even during soft_sl_cooldown, HARD_SL (Taker IOC 1.00x remaining) overrides immediately!
    sm.on_order_acked("CID-SL2", "Down", 0.66, 25.0, OrderIntent.SOFT_SL, t_next)
    sm.on_fill(
        "Down",
        25.0,
        0.66,
        is_taker=False,
        ts_ns=t_next + NS_PER_SEC,
        client_order_id="CID-SL2",
        intent=OrderIntent.SOFT_SL,
    )
    assert sm.abs_net == pytest.approx(50.0)
    t_hard = t_next + 2 * NS_PER_SEC  # Still inside 5s soft_sl_cooldown!
    sm.on_spot_tick(99_550.0, t_hard)
    hard_actions = sm.on_book_update(
        t_hard, BookTop(bid=0.22, ask=0.24), BookTop(bid=0.75, ask=0.76)
    )
    assert any(
        isinstance(a, PlaceTakerBuy) and a.intent == OrderIntent.HARD_SL and a.shares == 50.0
        for a in hard_actions
    )


# ======================================================================
# 6. First-Principles Strategy Upgrade Tests (Upgrades 1-5)
# ======================================================================


def test_twap_binary_delta_cents_per_bp_and_delta_cap_guard() -> None:
    sigma_1s = (20.0 / 10_000.0) / math.sqrt(60.0)

    # Degenerate inputs return 0.0
    assert twap_binary_delta_cents_per_bp(100_000.0, 100_000.0, 0.0, sigma_1s) == 0.0
    assert twap_binary_delta_cents_per_bp(0.0, 100_000.0, 100.0, sigma_1s) == 0.0
    assert twap_binary_delta_cents_per_bp(100_000.0, 100_000.0, 100.0, 0.0) == 0.0

    # Numerical scale check at ATM (sigma_1m=20bp):
    # eff_tau = 240s (tau=280s with 60s TWAP) -> ~1.00 c/bp
    # eff_tau = 60s  (tau=100s with 60s TWAP) -> ~2.00 c/bp
    d_240 = twap_binary_delta_cents_per_bp(
        100_000.0, 100_000.0, 280.0, sigma_1s, twap_window_sec=60.0
    )
    d_60 = twap_binary_delta_cents_per_bp(
        100_000.0, 100_000.0, 100.0, sigma_1s, twap_window_sec=60.0
    )
    assert d_240 == pytest.approx(0.9974, abs=0.01)
    assert d_60 == pytest.approx(1.9947, abs=0.01)

    # Deep ITM has much lower Delta than ATM at identical tau
    d_itm = twap_binary_delta_cents_per_bp(
        100_500.0, 100_000.0, 100.0, sigma_1s, twap_window_sec=60.0
    )
    assert 0.0 < d_itm < 0.25

    # Continuity across tau = twap_window_sec boundary (60s)
    d_above = twap_binary_delta_cents_per_bp(
        100_050.0, 100_000.0, 60.0, sigma_1s, twap_window_sec=60.0
    )
    d_below = twap_binary_delta_cents_per_bp(
        100_050.0, 100_000.0, 59.999, sigma_1s, twap_window_sec=60.0
    )
    assert abs(d_above - d_below) < 0.01

    # State machine delta_cap blocks high-Delta near-ATM late-window BUILD & cancels active BUILD
    sm = _make_sm(max_delta_cents_per_bp=1.35, entry_cutoff_sec=60.0, entry_cutoff_pct=0.80)
    sm.on_spot_tick(100_000.0, W_START)
    t_early = W_START + 20 * NS_PER_SEC  # tau=280s, eff_tau=240s -> ATM delta ~1.12 <= 1.35
    sm.on_spot_tick(100_120.0, t_early)
    book_up = BookTop(bid=0.60, ask=0.62)
    book_dn = BookTop(bid=0.38, ask=0.40)
    early_actions = sm.on_book_update(t_early, book_up, book_dn)
    assert len(early_actions) == 1 and isinstance(early_actions[0], PlaceMakerBid)
    assert sm.pricing_snapshot()["delta_cents_per_bp"] is not None
    assert sm.pricing_snapshot()["delta_cents_per_bp"] <= 1.35
    sm.on_order_acked("CID-DELTA", "Up", 0.60, 25.0, OrderIntent.BUILD, t_early)

    # Move to tau=90s (t_rel=210s < 240s cutoff) near ATM (+4bp -> p_fair~0.58, delta ~2.5 > 1.35)
    t_pin = W_START + 210 * NS_PER_SEC
    sm.on_spot_tick(100_040.0, t_pin)
    pin_actions = sm.on_book_update(t_pin, BookTop(bid=0.55, ask=0.57), BookTop(bid=0.43, ask=0.45))
    assert len(pin_actions) == 1
    assert isinstance(pin_actions[0], CancelOrder)
    assert pin_actions[0].reason == "delta_cap"
    assert sm.blocked_by_reason.get("delta_cap", 0) >= 1
    assert sm.last_delta_cents_per_bp is not None and sm.last_delta_cents_per_bp > 1.35


def test_strict_fair_overpay_discipline_and_com_breach_hysteresis() -> None:
    # 1. 5m strict max_fair_overpay=0.00: blocks +1c overpay, allows <= p_fair without self-cancel
    sm_5m = _make_sm(max_fair_overpay=0.00, cancel_min_edge=0.005)
    t0 = W_START + 15 * NS_PER_SEC
    sm_5m.on_spot_tick(100_000.0, W_START)
    sm_5m.on_spot_tick(100_180.0, t0)
    p_up, _ = sm_5m._fair_probs(t0)
    fair_tick = round_down_tick(p_up, 0.01)

    overpay_bid = round(fair_tick + 0.01, 2)
    blocked = sm_5m.on_book_update(
        t0,
        BookTop(bid=overpay_bid, ask=round(overpay_bid + 0.02, 2)),
        BookTop(bid=round(1.0 - overpay_bid - 0.02, 2), ask=round(1.0 - overpay_bid, 2)),
    )
    assert blocked == []
    assert sm_5m.blocked_by_reason.get("overpriced_vs_fair", 0) == 1

    # Valid bid at round_down_tick(p_fair, tick) is accepted and NOT self-canceled by CoM
    ok_actions = sm_5m.on_book_update(
        t0,
        BookTop(bid=fair_tick, ask=round(fair_tick + 0.02, 2)),
        BookTop(bid=round(1.0 - fair_tick - 0.02, 2), ask=round(1.0 - fair_tick, 2)),
    )
    assert len(ok_actions) == 1 and isinstance(ok_actions[0], PlaceMakerBid)
    assert ok_actions[0].price == pytest.approx(fair_tick)
    sm_5m.on_order_acked("CID-5M", "Up", fair_tick, 25.0, OrderIntent.BUILD, t0)
    assert sm_5m.on_spot_tick(100_180.0, t0 + 200 * NS_PER_MS) == []
    assert sm_5m.cancels_by_reason.get("fair_value_breach", 0) == 0

    # 2. 15m strict max_fair_overpay=-0.01: requires >= +1c discount and does NOT self-cancel!
    w15_end = W_START + 900 * NS_PER_SEC
    params_15m = StrategyParams(
        interval_mins=15,
        min_open_sec=15.0,
        entry_cutoff_sec=90.0,
        entry_cutoff_pct=0.90,
        max_fair_overpay=-0.01,
        max_delta_cents_per_bp=0.78,
        cancel_min_edge=0.005,
        spot_shock_3000ms_bps=5.0,
    )
    sm_15m = WindowStateMachine("cond-15m-fv", W_START, w15_end, params_15m)
    t15 = W_START + 30 * NS_PER_SEC
    sm_15m.on_spot_tick(100_000.0, W_START)
    sm_15m.on_spot_tick(100_320.0, t15)
    p_up_15, _ = sm_15m._fair_probs(t15)
    fair_tick_15 = round_down_tick(p_up_15, 0.01)
    disc_bid_15 = round_down_tick(p_up_15 - 0.01, 0.01)

    # Bid right at fair_tick (0c discount) is blocked under max_fair_overpay=-0.01
    blocked_15 = sm_15m.on_book_update(
        t15,
        BookTop(bid=fair_tick_15, ask=round(fair_tick_15 + 0.02, 2)),
        BookTop(bid=round(1.0 - fair_tick_15 - 0.02, 2), ask=round(1.0 - fair_tick_15, 2)),
    )
    assert blocked_15 == []
    assert sm_15m.blocked_by_reason.get("overpriced_vs_fair", 0) == 1

    # Bid at p_fair - 0.01 is accepted
    ok_15 = sm_15m.on_book_update(
        t15,
        BookTop(bid=disc_bid_15, ask=round(disc_bid_15 + 0.02, 2)),
        BookTop(bid=round(1.0 - disc_bid_15 - 0.02, 2), ask=round(1.0 - disc_bid_15, 2)),
    )
    assert len(ok_15) == 1 and isinstance(ok_15[0], PlaceMakerBid)
    assert ok_15[0].price == pytest.approx(disc_bid_15)
    sm_15m.on_order_acked("CID-15M", "Up", disc_bid_15, 25.0, OrderIntent.BUILD, t15)

    # Calm tick immediately after: zero self-cancellation!
    assert sm_15m.on_spot_tick(100_320.0, t15 + 200 * NS_PER_MS) == []
    assert sm_15m.cancels_by_reason.get("fair_value_breach", 0) == 0

    # Slow adverse drift (>2c fair drop so order.price - p_fair > -0.01 + 0.02 = +0.01) triggers
    # fair_value_breach without tripping 500ms/1500ms/3000ms shock thresholds
    breached = False
    px = 100_320.0
    for step in range(1, 40):
        px -= 15.0  # -1.5bp every 4s -> never trips 3s shock
        res = sm_15m.on_spot_tick(px, t15 + step * 4 * NS_PER_SEC)
        if res:
            assert isinstance(res[0], CancelOrder)
            assert res[0].reason == "fair_value_breach"
            breached = True
            break
    assert breached


def test_sustained_3000ms_drift_and_activity_burst_com_guards() -> None:
    # 1. Sparse 1-tick/sec synthetic stream NEVER falsely triggers activity_burst_ratio
    mon_sparse = SpotShockMonitor()
    for sec in range(45):
        mon_sparse.update(100_000.0, sec * 1_000)
    assert mon_sparse.activity_burst_ratio == 0.0

    # 2. Sustained 3-second adverse drift (-3.5bp over 2.6s; <3.5bp/500ms & <5bp/1500ms)
    #    triggers cancel_on_move_3000ms!
    sm_3s = _make_sm(
        spot_shock_500ms_bps=3.5,
        spot_shock_1500ms_bps=5.0,
        spot_shock_3000ms_bps=3.0,
    )
    t0 = W_START + 20 * NS_PER_SEC
    sm_3s.on_spot_tick(100_000.0, W_START)
    sm_3s.on_spot_tick(100_300.0, t0)
    sm_3s.on_order_acked("CID-3S", "Up", 0.65, 25.0, OrderIntent.BUILD, t0)

    # Drip -1.2bp every 850ms: 500ms=0, 1500ms=-2.4bp (<5bp), 3000ms=-3.6bp (>=3.0bp)!
    assert sm_3s.on_spot_tick(100_288.0, t0 + 850 * NS_PER_MS) == []
    assert sm_3s.on_spot_tick(100_276.0, t0 + 1_700 * NS_PER_MS) == []
    res_3s = sm_3s.on_spot_tick(100_264.0, t0 + 2_550 * NS_PER_MS)
    assert len(res_3s) == 1
    assert isinstance(res_3s[0], CancelOrder)
    assert res_3s[0].reason == "cancel_on_move_3000ms"
    assert sm_3s.phase == WindowPhase.COOLDOWN

    # 3. Quote-activity burst (>=1.8x baseline) + >=1.0bp adverse drift triggers
    #    cancel_on_move_burst on resting order AND activity_burst block on fresh BUILD,
    #    while benign bursts in our favor do NOT falsely cancel!
    sm_b = _make_sm(
        spot_shock_500ms_bps=10.0,
        spot_shock_1500ms_bps=10.0,
        spot_shock_3000ms_bps=10.0,
        activity_burst_ratio_cap=1.8,
        activity_burst_min_adverse_bps=1.0,
    )
    sm_b.on_spot_tick(100_000.0, W_START)
    # Build 25-second calm baseline at 5 ticks/sec around 100_300
    for sec in range(1, 26):
        for k in range(5):
            ts = W_START + sec * NS_PER_SEC + k * 150 * NS_PER_MS
            sm_b.on_spot_tick(100_300.0, ts)
    assert sm_b.shock_monitor.activity_burst_ratio == pytest.approx(1.0, abs=0.05)

    t_rest = W_START + 26 * NS_PER_SEC
    sm_b.on_order_acked("CID-BURST", "Up", 0.65, 25.0, OrderIntent.BUILD, t_rest)

    # Benign burst in our FAVOR (+2bp upward move, 15 ticks/sec -> ratio > 1.8): MUST NOT cancel!
    for sec in (26, 27, 28):
        for k in range(15):
            ts = W_START + sec * NS_PER_SEC + k * 50 * NS_PER_MS
            px = 100_300.0 + (sec - 25) * 7.0
            res = sm_b.on_spot_tick(px, ts)
            assert res == [], f"Benign favorable burst falsely canceled: {res}"
    assert sm_b.shock_monitor.activity_burst_ratio >= 1.8

    # Now adverse -1.5bp drift during elevated burst -> triggers cancel_on_move_burst!
    t_adv = W_START + 29 * NS_PER_SEC
    burst_cancel: list[object] = []
    for k in range(15):
        ts = t_adv + k * 50 * NS_PER_MS
        px = 100_321.0 - (k + 1) * 1.2  # -1.8bp total adverse drift (< 10bp shock cap)
        res = sm_b.on_spot_tick(px, ts)
        if res:
            burst_cancel = list(res)
            break
    assert len(burst_cancel) == 1
    assert isinstance(burst_cancel[0], CancelOrder)
    assert burst_cancel[0].reason == "cancel_on_move_burst"
    sm_b.on_order_canceled("CID-BURST")

    # After cooldown expires, while burst + >=1bp adverse 3s drift persists -> _evaluate_build
    # blocks with "activity_burst"
    sm_b.cancel_cooldown_until_ns = 0
    sm_b.on_spot_tick(100_290.0, t_adv + 750 * NS_PER_MS)
    assert sm_b.shock_monitor.ret_3000ms_bps <= -1.0
    blocked_b = sm_b.on_book_update(
        t_adv + 800 * NS_PER_MS,
        BookTop(bid=0.65, ask=0.67),
        BookTop(bid=0.33, ask=0.35),
    )
    assert blocked_b == []
    assert sm_b.blocked_by_reason.get("activity_burst", 0) >= 1


def test_early_window_inventory_ramp_and_pullback_add_throttling() -> None:
    # 1. Early-window ramp: caps inventory at 25% (1 clip = 25sh) during t_rel < 60s
    #    when p_fair < 0.72, allows breakout override when p_fair >= 0.72, and full cap >= 60s.
    sm = _make_sm(
        clip_shares=25.0,
        max_net_shares=100.0,
        early_ramp_sec=60.0,
        early_ramp_max_inv_pct=0.25,
        early_ramp_override_fair_prob=0.72,
        pullback_throttle_30s_bps=0.0,  # isolate early ramp first
        max_delta_cents_per_bp=0.0,  # isolate early ramp from delta_cap
        add_cooldown_sec=0.0,
    )
    sm.on_spot_tick(100_000.0, W_START)
    t_early = W_START + 20 * NS_PER_SEC
    # +12bp -> p_fair ~ 0.63 (< 0.72 override)
    sm.on_spot_tick(100_120.0, t_early)
    p_up_mod, _ = sm._fair_probs(t_early)
    assert 0.54 <= p_up_mod < 0.72

    # First clip (0 -> 25sh) is ALLOWED
    first_act = sm.on_book_update(t_early, BookTop(bid=0.60, ask=0.62), BookTop(bid=0.38, ask=0.40))
    assert len(first_act) == 1 and isinstance(first_act[0], PlaceMakerBid)
    assert first_act[0].size == 25.0

    # After 25sh fills, 2nd clip during t_rel < 60s with p_fair < 0.72 is BLOCKED ("early_ramp_cap")
    sm.on_fill("Up", 25.0, 0.60, is_taker=False, ts_ns=t_early + NS_PER_SEC)
    capped = sm.on_book_update(
        t_early + 5 * NS_PER_SEC, BookTop(bid=0.60, ask=0.62), BookTop(bid=0.38, ask=0.40)
    )
    assert capped == []
    assert sm.blocked_by_reason.get("early_ramp_cap", 0) == 1

    # Breakout override (p_fair >= 0.72) at t_rel=30s unlocks full max_net_shares!
    t_break = W_START + 30 * NS_PER_SEC
    sm.on_spot_tick(100_350.0, t_break)
    p_up_brk, _ = sm._fair_probs(t_break)
    assert p_up_brk >= 0.72
    brk_act = sm.on_book_update(t_break, BookTop(bid=0.70, ask=0.72), BookTop(bid=0.28, ask=0.30))
    assert len(brk_act) == 1 and isinstance(brk_act[0], PlaceMakerBid)

    # After early_ramp_sec (t_rel=65s), moderate p_fair (< 0.72) also unlocks full max_net_shares!
    t_post_ramp = W_START + 65 * NS_PER_SEC
    sm.on_spot_tick(100_120.0, t_post_ramp)
    p_up_post, _ = sm._fair_probs(t_post_ramp)
    assert 0.54 <= p_up_post < 0.72
    post_act = sm.on_book_update(
        t_post_ramp, BookTop(bid=0.60, ask=0.62), BookTop(bid=0.38, ask=0.40)
    )
    assert len(post_act) == 1 and isinstance(post_act[0], PlaceMakerBid)

    # 2. Pullback add-throttling: when net_qty >= 25% of max_net_shares and 30s spot return
    #    pulls back >= 4bp against dom -> blocks BUILD with "pullback_throttle"!
    sm_pb = _make_sm(
        clip_shares=25.0,
        max_net_shares=100.0,
        early_ramp_sec=0.0,
        pullback_throttle_inv_pct=0.25,
        pullback_throttle_30s_bps=4.0,
        add_cooldown_sec=0.0,
    )
    sm_pb.on_spot_tick(100_000.0, W_START)
    # Build 35s of 1s spot history: rally to 100_400 then pull back -6bp to 100_340
    for sec in range(1, 31):
        sm_pb.on_spot_tick(100_400.0, W_START + sec * NS_PER_SEC)
    sm_pb.on_fill("Up", 25.0, 0.75, is_taker=False, ts_ns=W_START + 25 * NS_PER_SEC)
    for sec in range(31, 41):
        # Smooth -0.6bp/sec pullback -> total -6bp over 30s (still strongly ITM +34bp!)
        px = 100_400.0 - (sec - 30) * 6.0
        sm_pb.on_spot_tick(px, W_START + sec * NS_PER_SEC)
    assert sm_pb.shock_monitor.ret_30s_bps <= -4.0

    t_pb = W_START + 41 * NS_PER_SEC
    pb_blocked = sm_pb.on_book_update(
        t_pb, BookTop(bid=0.72, ask=0.74), BookTop(bid=0.26, ask=0.28)
    )
    assert pb_blocked == []
    assert sm_pb.blocked_by_reason.get("pullback_throttle", 0) == 1

    # 3. 15m config also checks 300s pullback (1.5x threshold = -9bp)
    w15_end = W_START + 900 * NS_PER_SEC
    params_15m = StrategyParams(
        interval_mins=15,
        clip_shares=100.0,
        max_net_shares=500.0,
        early_ramp_sec=0.0,
        pullback_throttle_inv_pct=0.25,
        pullback_throttle_30s_bps=6.0,
        add_cooldown_sec=0.0,
        max_delta_cents_per_bp=0.78,
    )
    sm_pb15 = WindowStateMachine("cond-15m-pb", W_START, w15_end, params_15m)
    sm_pb15.on_spot_tick(100_000.0, W_START)
    for sec in range(1, 200):
        sm_pb15.on_spot_tick(100_600.0, W_START + sec * NS_PER_SEC)
    # Slow -10bp drift from 100_600 -> 100_500 over 100s, then flat for last 35s
    # so ret_30s_bps == 0.0 while ret_300s_bps == -10.0 <= -9.0!
    for sec in range(200, 300):
        px = 100_600.0 - (sec - 199) * 1.0
        sm_pb15.on_spot_tick(px, W_START + sec * NS_PER_SEC)
    for sec in range(300, 340):
        sm_pb15.on_spot_tick(100_500.0, W_START + sec * NS_PER_SEC)
    sm_pb15.on_fill("Up", 150.0, 0.72, is_taker=False, ts_ns=W_START + 100 * NS_PER_SEC)
    assert abs(sm_pb15.shock_monitor.ret_30s_bps) < 1.0
    assert sm_pb15.shock_monitor.ret_300s_bps <= -9.0

    pb15_blocked = sm_pb15.on_book_update(
        W_START + 340 * NS_PER_SEC, BookTop(bid=0.72, ask=0.74), BookTop(bid=0.26, ask=0.28)
    )
    assert pb15_blocked == []
    assert sm_pb15.blocked_by_reason.get("pullback_throttle", 0) == 1


def test_late_window_tp_lock_time_floor_holds_winners_to_expiry() -> None:
    # 5m: tp_min_tau_sec=30.0 -> TP_LOCK triggers at tau=35s, holds to expiry at tau=25s
    sm = _make_sm(tp_min_tau_sec=30.0, tp_max_opp_price=0.06, tp_min_margin_cents=0.10)
    sm.on_spot_tick(100_000.0, W_START)
    sm.on_spot_tick(100_700.0, W_START + 20 * NS_PER_SEC)
    sm.on_fill("Up", 25.0, 0.60, is_taker=False, ts_ns=W_START + 20 * NS_PER_SEC)

    book_up = BookTop(bid=0.95, ask=0.96)
    book_dn = BookTop(bid=0.04, ask=0.05)

    # At tau=35s (>= 30s): TP_LOCK fires normally
    t_ok = W_END - 35 * NS_PER_SEC
    acts_ok = sm.on_book_update(t_ok, book_up, book_dn)
    assert len(acts_ok) == 1
    assert isinstance(acts_ok[0], PlaceMakerBid)
    assert acts_ok[0].intent == OrderIntent.TP_LOCK
    sm.on_order_acked("CID-TP-LATE", "Down", 0.04, 25.0, OrderIntent.TP_LOCK, t_ok)

    # At tau=25s (< 30s): cancels resting TP_LOCK and holds winner to $1.00 expiry
    t_hold = W_END - 25 * NS_PER_SEC
    acts_cancel = sm.on_book_update(t_hold, book_up, book_dn)
    assert len(acts_cancel) == 1
    assert isinstance(acts_cancel[0], CancelOrder)
    assert acts_cancel[0].reason == "hedge_condition_cleared"
    sm.on_order_canceled("CID-TP-LATE")

    # Subsequent tick at tau=20s emits NO TP_LOCK and NO BUILD
    acts_hold = sm.on_book_update(W_END - 20 * NS_PER_SEC, book_up, book_dn)
    assert acts_hold == []
    assert sm.phase == WindowPhase.IDLE

    # 15m: tp_min_tau_sec=90.0 -> holds inside final 90s
    w15_end = W_START + 900 * NS_PER_SEC
    params_15m = StrategyParams(
        interval_mins=15,
        tp_min_tau_sec=90.0,
        entry_cutoff_sec=90.0,
        entry_cutoff_pct=0.90,
    )
    sm_15m = WindowStateMachine("cond-15m-tp", W_START, w15_end, params_15m)
    sm_15m.on_spot_tick(100_000.0, W_START)
    sm_15m.on_spot_tick(100_800.0, W_START + 30 * NS_PER_SEC)
    sm_15m.on_fill("Up", 100.0, 0.62, is_taker=False, ts_ns=W_START + 30 * NS_PER_SEC)
    assert sm_15m.on_book_update(w15_end - 80 * NS_PER_SEC, book_up, book_dn) == []


# ======================================================================
# 6. Live Capital Circuit Breakers & Rejection Backoff Tests
# ======================================================================


class _RecordingNotifier:
    """In-memory TelegramNotifier stub recording throttled alert calls."""

    def __init__(self) -> None:
        self.sent: list[str] = []
        self.throttled: list[tuple[str, str, float]] = []

    def send(self, text: str) -> bool:
        self.sent.append(text)
        return True

    def send_throttled(self, key: str, text: str, *, min_interval_sec: float = 300.0) -> bool:
        self.throttled.append((key, text, min_interval_sec))
        return True


def _build_registered_live_strategy(
    monkeypatch: pytest.MonkeyPatch,
    params: StrategyParams,
    *,
    notifier: _RecordingNotifier | None = None,
    strategy_cls: type[BuyOnlyFavoriteMMStrategy] = BuyOnlyFavoriteMMStrategy,
    cond_id: str = "0xcb",
    strategy_id_str: str = "BUY-ONLY-CB-1",
):
    """Register a strategy inside a real BacktestEngine and capture outbound orders/cancels."""
    from poly_mm.strategy import _WindowContext

    usdc = Currency.from_str("USDC")
    usdt = Currency.from_str("USDT")
    spot_inst = _build_btc_spot_instrument()
    up_inst = _build_poly_binary_option(cond_id, "up", "Up")
    dn_inst = _build_poly_binary_option(cond_id, "dn", "Down")

    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("MM-CB-TEST"),
            logging=LoggerConfig(bypass_logging=True),
        )
    )
    engine.add_venue(
        venue=Venue("BINANCE"),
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
        fee_model=PolymarketFeeModel(),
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
        notifier=notifier,
        strategy_id=StrategyId(strategy_id_str),
    )
    strat = strategy_cls(cfg)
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

    submitted: list = []
    canceled: list[str] = []
    monkeypatch.setattr(strat, "submit_order", submitted.append)
    monkeypatch.setattr(strat, "cancel_order", lambda cid: canceled.append(cid.value))
    return engine, strat, ctx, up_inst, dn_inst, submitted, canceled


def test_live_circuit_breaker_min_free_balance_blocks_build_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """min_free_balance_usdc blocks BUILD while preserving TP_LOCK, SOFT_SL, HARD_SL & cancels."""
    notifier = _RecordingNotifier()
    params = StrategyParams(min_free_balance_usdc=20.0)
    engine, strat, ctx, _up, _dn, submitted, canceled = _build_registered_live_strategy(
        monkeypatch, params, notifier=notifier, strategy_id_str="BUY-ONLY-BAL-1"
    )
    try:
        t0 = W_START + 20 * NS_PER_SEC
        # Free balance ($18.50) covers notional ($3.30) but breaches hard floor ($20.00)
        monkeypatch.setattr(strat, "_free_collateral", lambda: 18.50)

        strat._execute_actions(
            ctx,
            [PlaceMakerBid("Up", 0.65, 5.0, OrderIntent.BUILD)],
            t0,
        )
        assert submitted == []
        assert ctx.sm.active_order is None
        assert ctx.sm.blocked_by_reason.get("circuit_breaker_balance", 0) == 1
        assert ctx.sm.blocked_by_reason.get("insufficient_balance", 0) == 0
        assert len(notifier.throttled) == 1
        alert_key, alert_text, interval = notifier.throttled[0]
        assert "circuit_breaker_balance" in alert_key
        assert interval == 1800.0
        assert "🛑 实盘风控熔断 · LIVE" in alert_text
        assert "$18.50" in alert_text
        assert "$20.00" in alert_text

        # Risk-reducing exits and cancels MUST still pass through while tripped
        strat._execute_actions(
            ctx,
            [
                CancelOrder("O-OPEN-1", "cancel_on_move_500ms"),
                PlaceMakerBid("Down", 0.04, 25.0, OrderIntent.TP_LOCK),
                PlaceMakerBid("Down", 0.66, 25.0, OrderIntent.SOFT_SL),
                PlaceTakerBuy("Down", 25.0, 0.72, OrderIntent.HARD_SL),
            ],
            t0 + NS_PER_SEC,
        )
        assert canceled == ["O-OPEN-1"]
        assert len(submitted) == 3
        assert all(order.side == OrderSide.BUY for order in submitted)

        # Once free balance recovers >= floor, BUILD resumes cleanly
        monkeypatch.setattr(strat, "_free_collateral", lambda: 25.00)
        strat._execute_actions(
            ctx,
            [PlaceMakerBid("Up", 0.65, 5.0, OrderIntent.BUILD)],
            t0 + 2 * NS_PER_SEC,
        )
        assert len(submitted) == 4
        assert submitted[-1].side == OrderSide.BUY
    finally:
        engine.dispose()

    # Subclass (paper mode) is unaffected by live balance circuit breaker
    class _PaperSubStrategy(BuyOnlyFavoriteMMStrategy):
        pass

    p_engine, p_strat, p_ctx, _pup, _pdn, p_submitted, _p_canceled = (
        _build_registered_live_strategy(
            monkeypatch,
            params,
            strategy_cls=_PaperSubStrategy,
            strategy_id_str="BUY-ONLY-BAL-PAPER",
        )
    )
    try:
        monkeypatch.setattr(p_strat, "_free_collateral", lambda: 18.50)
        p_strat._execute_actions(
            p_ctx,
            [PlaceMakerBid("Up", 0.65, 5.0, OrderIntent.BUILD)],
            W_START + 20 * NS_PER_SEC,
        )
        assert len(p_submitted) == 1
        assert p_ctx.sm.blocked_by_reason.get("circuit_breaker_balance", 0) == 0
    finally:
        p_engine.dispose()


def test_live_circuit_breaker_max_session_loss_blocks_build_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """max_session_loss_usdc blocks BUILD once _live_cumulative_pnl <= -limit."""
    notifier = _RecordingNotifier()
    params = StrategyParams(max_session_loss_usdc=10.0)
    engine, strat, ctx, _up, _dn, submitted, canceled = _build_registered_live_strategy(
        monkeypatch, params, notifier=notifier, strategy_id_str="BUY-ONLY-LOSS-1"
    )
    try:
        t0 = W_START + 20 * NS_PER_SEC
        monkeypatch.setattr(strat, "_free_collateral", lambda: 36.40)

        # Just above loss limit (-9.99 > -10.00): BUILD allowed
        strat._live_cumulative_pnl = -9.99
        strat._live_epoch_pnl = -9.99
        strat._execute_actions(
            ctx,
            [PlaceMakerBid("Up", 0.65, 5.0, OrderIntent.BUILD)],
            t0,
        )
        assert len(submitted) == 1
        assert ctx.sm.blocked_by_reason.get("circuit_breaker_loss", 0) == 0

        # At loss limit (-10.00 <= -10.00): BUILD blocked + throttled urgent TG alert
        strat._live_cumulative_pnl = -10.00
        strat._live_epoch_pnl = -10.00
        strat._execute_actions(
            ctx,
            [PlaceMakerBid("Up", 0.65, 5.0, OrderIntent.BUILD)],
            t0 + NS_PER_SEC,
        )
        assert len(submitted) == 1
        assert ctx.sm.blocked_by_reason.get("circuit_breaker_loss", 0) == 1
        assert len(notifier.throttled) == 1
        alert_key, alert_text, interval = notifier.throttled[0]
        assert "circuit_breaker_loss" in alert_key
        assert interval == 1800.0
        assert "🛑 实盘风控熔断 · LIVE" in alert_text
        assert "-10.00 USDC" in alert_text
        assert "$36.40" in alert_text

        # Risk-reducing TP_LOCK, SOFT_SL, HARD_SL & CancelOrder MUST still pass through
        strat._live_cumulative_pnl = -12.50
        strat._live_epoch_pnl = -12.50
        strat._execute_actions(
            ctx,
            [
                CancelOrder("O-OPEN-2", "cancel_on_move_500ms"),
                PlaceMakerBid("Down", 0.04, 25.0, OrderIntent.TP_LOCK),
                PlaceMakerBid("Down", 0.66, 25.0, OrderIntent.SOFT_SL),
                PlaceTakerBuy("Down", 25.0, 0.72, OrderIntent.HARD_SL),
            ],
            t0 + 2 * NS_PER_SEC,
        )
        assert canceled == ["O-OPEN-2"]
        assert len(submitted) == 4
        assert all(order.side == OrderSide.BUY for order in submitted)
    finally:
        engine.dispose()


def test_on_order_rejected_backoff_throttles_maker_without_blocking_cancel_or_hard_sl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """on_order_rejected applies tiered backoff for maker bids while never blocking cancel/taker."""
    params = StrategyParams()
    engine, strat, ctx, up_inst, _dn, submitted, canceled = _build_registered_live_strategy(
        monkeypatch, params, strategy_id_str="BUY-ONLY-REJ-1"
    )
    try:
        monkeypatch.setattr(strat, "_free_collateral", lambda: 100.0)

        def _make_reject(
            cid: str,
            reason: str,
            ts_ns: int,
            *,
            due_post_only: bool,
        ) -> OrderRejected:
            return OrderRejected(
                trader_id=TraderId("MM-CB-TEST"),
                strategy_id=StrategyId("BUY-ONLY-REJ-1"),
                instrument_id=up_inst.id,
                client_order_id=ClientOrderId(cid),
                account_id=AccountId("POLYMARKET-001"),
                reason=reason,
                event_id=UUID4(),
                ts_event=ts_ns,
                ts_init=ts_ns,
                reconciliation=False,
                due_post_only=due_post_only,
            )

        # 1. Post-only reject -> adaptive backoff (150ms on 1st reject)
        t0 = W_START + 20 * NS_PER_SEC
        strat.on_order_rejected(
            _make_reject("O-PO-1", "POST_ONLY_WOULD_MATCH", t0, due_post_only=True)
        )
        assert strat._rejected_post_only_count == 1
        assert ctx.reject_backoff_until_ns == t0 + 150_000_000

        # Immediate maker retries (BUILD and TP_LOCK) blocked; CancelOrder and HARD_SL pass through
        strat._execute_actions(
            ctx,
            [
                PlaceMakerBid("Up", 0.65, 10.0, OrderIntent.BUILD),
                PlaceMakerBid("Down", 0.04, 10.0, OrderIntent.TP_LOCK),
                CancelOrder("O-ACTIVE-1", "cancel_on_move_500ms"),
                PlaceTakerBuy("Down", 10.0, 0.72, OrderIntent.HARD_SL),
            ],
            t0 + 149 * NS_PER_MS,
        )
        assert ctx.sm.blocked_by_reason.get("reject_backoff", 0) == 2
        assert canceled == ["O-ACTIVE-1"]
        assert len(submitted) == 1  # Only HARD_SL PlaceTakerBuy submitted
        assert submitted[0].side == OrderSide.BUY

        # Once 150ms elapses, PlaceMakerBid resumes
        strat._execute_actions(
            ctx,
            [PlaceMakerBid("Up", 0.65, 10.0, OrderIntent.BUILD)],
            t0 + 150 * NS_PER_MS,
        )
        assert len(submitted) == 2

        # 2. Min-notional / invalid amount reject -> 5s backoff
        t1 = t0 + 1 * NS_PER_SEC
        strat.on_order_rejected(
            _make_reject(
                "O-MIN-1",
                "invalid amount for a marketable BUY order",
                t1,
                due_post_only=False,
            )
        )
        assert ctx.reject_backoff_until_ns == t1 + 5_000_000_000
        strat._execute_actions(
            ctx,
            [PlaceMakerBid("Up", 0.65, 10.0, OrderIntent.BUILD)],
            t1 + 4_900 * NS_PER_MS,
        )
        assert len(submitted) == 2
        assert ctx.sm.blocked_by_reason.get("reject_backoff", 0) == 3
        strat._execute_actions(
            ctx,
            [PlaceMakerBid("Up", 0.65, 10.0, OrderIntent.BUILD)],
            t1 + 5_000 * NS_PER_MS,
        )
        assert len(submitted) == 3

        # Case-insensitive "min size" also triggers 5s backoff
        t2 = t1 + 6 * NS_PER_SEC
        strat.on_order_rejected(
            _make_reject("O-MIN-2", "Order below MIN SIZE", t2, due_post_only=False)
        )
        assert ctx.reject_backoff_until_ns == t2 + 5_000_000_000

        # 3. Generic reject -> 2s backoff
        t3 = t2 + 6 * NS_PER_SEC
        strat.on_order_rejected(
            _make_reject("O-GEN-1", "EXCHANGE_RATE_LIMIT", t3, due_post_only=False)
        )
        assert ctx.reject_backoff_until_ns == t3 + 2_000_000_000
        strat._execute_actions(
            ctx,
            [PlaceMakerBid("Up", 0.65, 10.0, OrderIntent.BUILD)],
            t3 + 1_900 * NS_PER_MS,
        )
        assert len(submitted) == 3
        assert ctx.sm.blocked_by_reason.get("reject_backoff", 0) == 4
        strat._execute_actions(
            ctx,
            [PlaceMakerBid("Up", 0.65, 10.0, OrderIntent.BUILD)],
            t3 + 2_000 * NS_PER_MS,
        )
        assert len(submitted) == 4
        assert all(order.side == OrderSide.BUY for order in submitted)
    finally:
        engine.dispose()


def test_min_order_shares_guard_blocks_sub_minimum_orders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """min_order_shares=5.0 skips sub-5-share partial-fill remainders without submitting."""
    params = StrategyParams(min_order_shares=5.0)
    engine, strat, ctx, _up, _dn, submitted, _canceled = _build_registered_live_strategy(
        monkeypatch, params, strategy_id_str="BUY-ONLY-MINSH-1"
    )
    try:
        monkeypatch.setattr(strat, "_free_collateral", lambda: 50.0)
        t0 = W_START + 20 * NS_PER_SEC
        strat._execute_actions(
            ctx,
            [
                PlaceMakerBid("Up", 0.65, 4.45, OrderIntent.BUILD),
                PlaceMakerBid("Down", 0.04, 2.50, OrderIntent.TP_LOCK),
                PlaceTakerBuy("Down", 4.99, 0.78, OrderIntent.HARD_SL),
            ],
            t0,
        )
        assert len(submitted) == 0
        assert ctx.sm.blocked_by_reason.get("below_min_order_size", 0) == 3

        # Orders >= 5.0 shares still submit normally
        strat._execute_actions(
            ctx,
            [
                PlaceMakerBid("Up", 0.65, 5.0, OrderIntent.BUILD),
                PlaceTakerBuy("Down", 5.0, 0.78, OrderIntent.HARD_SL),
            ],
            t0 + NS_PER_SEC,
        )
        assert len(submitted) == 2
        assert all(order.side == OrderSide.BUY for order in submitted)
    finally:
        engine.dispose()


def test_far_future_pre_open_windows_skip_hot_path_eval_while_keeping_book_warm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Future rolling windows skip hot-path eval until open, cutting multi-window CPU."""
    params = StrategyParams(min_open_sec=10.0, twap_window_sec=0.0)
    engine, strat, ctx, up_inst, dn_inst, _submitted, _canceled = _build_registered_live_strategy(
        monkeypatch, params, strategy_id_str="BUY-ONLY-PREOPEN-1"
    )
    try:
        spot_inst_id = strat.config.spot_instrument_id
        # 60s before window start: spot tick updates shared tracker, skips far-future window SM
        t_far = W_START - 60 * NS_PER_SEC
        strat.on_quote(_quote(spot_inst_id, "100000.00", "100000.00", "1.0000", t_far))
        assert ctx.sm.last_spot is None

        # Pre-open Polymarket quotes keep book_up/book_dn warm without invoking on_book_update
        strat.on_quote(_quote(up_inst.id, "0.52", "0.54", "50.00", t_far + NS_PER_SEC))
        strat.on_quote(_quote(dn_inst.id, "0.46", "0.48", "50.00", t_far + NS_PER_SEC))
        assert ctx.book_up is not None and ctx.book_up.bid == pytest.approx(0.52)
        assert ctx.book_dn is not None and ctx.book_dn.bid == pytest.approx(0.46)
        assert ctx.sm.blocked_by_reason.get("pre_open", 0) == 0

        # Within 5s of window start: spot tick warms up window shock monitor normally
        t_near = W_START - 2 * NS_PER_SEC
        strat.on_quote(_quote(spot_inst_id, "100010.00", "100010.00", "1.0000", t_near))
        assert ctx.sm.last_spot == pytest.approx(100010.0)
        pre_after_near = ctx.sm.blocked_by_reason.get("pre_open", 0)

        # After window start: book update evaluates normally
        strat.on_quote(_quote(up_inst.id, "0.55", "0.57", "50.00", W_START + NS_PER_SEC))
        assert ctx.sm.blocked_by_reason.get("pre_open", 0) == pre_after_near + 1
    finally:
        engine.dispose()


def test_hard_sl_fak_rejection_applies_short_backoff_without_blocking_soft_sl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HARD_SL FAK rejects back off 150->300->500ms without triggering 2s SOFT_SL lockout."""
    params = StrategyParams(min_order_shares=5.0)
    engine, strat, ctx, up_inst, dn_inst, submitted, _canceled = _build_registered_live_strategy(
        monkeypatch, params, strategy_id_str="BUY-ONLY-FAK-1"
    )
    try:
        monkeypatch.setattr(strat, "_free_collateral", lambda: 100.0)
        t0 = W_START + 30 * NS_PER_SEC
        strat._execute_actions(ctx, [PlaceTakerBuy("Down", 5.0, 0.82, OrderIntent.HARD_SL)], t0)
        assert len(submitted) == 1
        cid1 = submitted[-1].client_order_id.value

        def _fak_reject(cid_str: str, ts_ns: int) -> OrderRejected:
            return OrderRejected(
                trader_id=strat.trader_id,
                strategy_id=strat.strategy_id,
                instrument_id=dn_inst.id,
                client_order_id=ClientOrderId(cid_str),
                account_id=AccountId("POLYMARKET-001"),
                reason="no orders found to match with FAK order.",
                event_id=UUID4(),
                ts_event=ts_ns,
                ts_init=ts_ns,
                reconciliation=False,
                due_post_only=False,
            )

        # 1st FAK reject -> 150ms backoff on taker SL only; reject_backoff_until_ns stays 0
        strat.on_order_rejected(_fak_reject(cid1, t0 + 10 * NS_PER_MS))
        assert ctx.taker_sl_backoff_until_ns == t0 + 160 * NS_PER_MS
        assert ctx.reject_backoff_until_ns == 0

        # Blocked within 150ms, while SOFT_SL maker bid is NOT blocked
        strat._execute_actions(
            ctx,
            [
                PlaceTakerBuy("Down", 5.0, 0.82, OrderIntent.HARD_SL),
                PlaceMakerBid("Down", 0.78, 5.0, OrderIntent.SOFT_SL),
            ],
            t0 + 100 * NS_PER_MS,
        )
        assert ctx.sm.blocked_by_reason.get("taker_sl_reject_backoff", 0) == 1
        assert len(submitted) == 2  # SOFT_SL went through!

        # After 150ms, 2nd HARD_SL submits; 2nd FAK reject -> 300ms; 3rd -> 500ms
        t1 = t0 + 170 * NS_PER_MS
        strat._execute_actions(ctx, [PlaceTakerBuy("Down", 5.0, 0.83, OrderIntent.HARD_SL)], t1)
        assert len(submitted) == 3
        cid2 = submitted[-1].client_order_id.value
        strat.on_order_rejected(_fak_reject(cid2, t1 + 10 * NS_PER_MS))
        assert ctx.taker_sl_backoff_until_ns == t1 + 310 * NS_PER_MS

        t2 = t1 + 320 * NS_PER_MS
        strat._execute_actions(ctx, [PlaceTakerBuy("Down", 5.0, 0.84, OrderIntent.HARD_SL)], t2)
        assert len(submitted) == 4
        cid3 = submitted[-1].client_order_id.value
        strat.on_order_rejected(_fak_reject(cid3, t2 + 10 * NS_PER_MS))
        assert ctx.taker_sl_backoff_until_ns == t2 + 510 * NS_PER_MS
    finally:
        engine.dispose()
