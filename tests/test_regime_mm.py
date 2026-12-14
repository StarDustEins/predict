"""Unit, protocol, shadow-paper, and NautilusTrader 2.0 BacktestEngine tests for regime_mm."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from nautilus_trader.model import InstrumentId, StrategyId

from poly_mm import state_machine as sm
from poly_mm.analytics.catalog_backtest import run_framework_backtest
from poly_mm.backtest import NS_PER_SEC, generate_multi_regime_windows
from poly_mm.config import BuyOnlyMMConfig, StrategyParams
from poly_mm.har_mr_1h import Closed1mBar, HarMr1hTracker
from poly_mm.intel import MarketIntelSnapshot
from poly_mm.paper import ShadowPaperBuyOnlyMMStrategy
from poly_mm.pricing import SpotTwapTracker
from poly_mm.regime_mm import (
    RegimeAdaptiveMMParams,
    RegimeAdaptiveMMStateMachine,
    seed_spot_open_from_har_tracker,
)
from poly_mm.strategies.protocols import STRATEGY_PROTOCOLS, PolyStrategyProtocol
from poly_mm.strategies.regime_mm import RegimeAdaptiveMMStrategy
from poly_mm.strategies.shadow import make_shadow_strategy_class

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG_5M = REPO_ROOT / "config" / "research" / "btc_5m_regime_mm_paper.json"
CFG_15M = REPO_ROOT / "config" / "research" / "btc_15m_regime_mm_paper.json"

BASE_START_SEC = 1_796_688_000  # 2026-12-08 00:00:00 UTC
BASE_START_NS = BASE_START_SEC * NS_PER_SEC


def _make_bars(
    *,
    end_sec: int,
    n_bars: int = 80,
    start_price: float = 47_500.0,
    step_bps: float = 12.0,
    alternating: bool = False,
) -> list[Closed1mBar]:
    """Generate deterministic strictly closed 1m bars ending at ``end_sec``."""
    bars: list[Closed1mBar] = []
    px = start_price
    start_ms = (end_sec - n_bars * 60) * 1_000
    for i in range(n_bars):
        if alternating:
            sign = 1.0 if i % 2 == 0 else -1.0
        else:
            # Persistent 8-bar directional runs -> positive lag autocorrelation (VR_5m > 1.2)
            sign = 1.0 if ((i // 8) % 2 == 0) else -1.0
        nxt = px * math.exp((sign * step_bps) / 1e4)
        hi = max(px, nxt) * 1.0004
        lo = min(px, nxt) * 0.9996
        bars.append(
            Closed1mBar(
                open_ms=start_ms + i * 60_000,
                open=px,
                high=hi,
                low=lo,
                close=nxt,
                volume=100.0,
                taker_buy_base=52.0 if sign > 0 else 48.0,
            )
        )
        px = nxt
    return bars


def _build_strategy_config(
    *,
    interval_mins: int = 5,
    strategy_id: str = "POLY-REGIME-TEST",
) -> BuyOnlyMMConfig:
    params = StrategyParams(
        symbol="BTC",
        interval_mins=interval_mins,
        strategy_type="btc_1h_har_mr",  # compatible placeholder before Stage 2 config.py wiring
        taker_fee_theta=0.05,
        clip_shares=8.0,
        max_net_shares=8.0,
        min_order_shares=5.0,
        entry_min_price=0.55,
        entry_max_price=0.82,
        entry_cutoff_sec=35.0 if interval_mins == 5 else 90.0,
        twap_window_sec=60.0,
        dynamic_sizing_enabled=False,
    )
    return BuyOnlyMMConfig(
        spot_instrument_id=InstrumentId.from_str("BTCUSDT.BINANCE"),
        up_instrument_id=InstrumentId.from_str("cond-up.POLYMARKET"),
        down_instrument_id=InstrumentId.from_str("cond-dn.POLYMARKET"),
        condition_id="cond-test",
        window_start_ns=BASE_START_NS,
        window_end_ns=BASE_START_NS + interval_mins * 60 * NS_PER_SEC,
        params=params,
        strategy_id=StrategyId(strategy_id),
    )


# ---------------------------------------------------------------------------
# 1. Config JSON & Pydantic Parameter Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("cfg_path", "exp_interval"), [(CFG_5M, 5), (CFG_15M, 15)])
def test_research_configs_validate_cleanly(cfg_path: Path, exp_interval: int) -> None:
    assert cfg_path.exists(), f"Missing config file: {cfg_path}"
    raw = json.loads(cfg_path.read_text())
    assert raw["strategy_type"] == "regime_mm"
    assert raw["interval_mins"] == exp_interval
    assert "regime_mm" in raw and isinstance(raw["regime_mm"], dict)

    params = RegimeAdaptiveMMParams.model_validate(raw["regime_mm"])
    assert params.interval_mins == exp_interval
    assert params.execution_mode == "taker_only"
    assert 0.50 <= params.entry_min_price < params.entry_max_price <= 0.85
    assert params.chop_max_price <= 0.70
    assert 5.0 <= params.min_order_shares <= params.order_size <= params.max_net_shares <= 8.0
    assert params.preopen_enabled is (exp_interval == 5)


def test_params_reject_invalid_bounds() -> None:
    with pytest.raises(ValueError, match="entry_min_price"):
        RegimeAdaptiveMMParams(entry_min_price=0.85, entry_max_price=0.60)
    with pytest.raises(ValueError, match="order_size"):
        RegimeAdaptiveMMParams(order_size=10.0, max_net_shares=8.0)
    with pytest.raises(ValueError, match="skip_utc_hours"):
        RegimeAdaptiveMMParams(skip_utc_hours=(25,))


# ---------------------------------------------------------------------------
# 2. Causal Regime Detection (Zero Lookahead) & Auto-Seed Spot Open
# ---------------------------------------------------------------------------


def test_causal_regime_detection_and_zero_lookahead() -> None:
    tracker = HarMr1hTracker()
    # Trending bars: step=14bp mostly same sign -> high RV, high VR_5m
    trend_bars = _make_bars(end_sec=BASE_START_SEC, n_bars=80, step_bps=14.0, alternating=False)
    tracker.seed_closed_1m_bars(trend_bars, now_ns=BASE_START_NS)

    params = RegimeAdaptiveMMParams(
        interval_mins=5,
        min_trend_rv_bps=9.5,
        min_trend_vr=0.85,
        preopen_enabled=True,
    )
    machine = RegimeAdaptiveMMStateMachine(
        condition_id="cid-trend",
        window_start_ns=BASE_START_NS,
        window_end_ns=BASE_START_NS + 300 * NS_PER_SEC,
        params=params,
        tracker=tracker,
    )

    # Inside [-15s, +15s] -> PREOPEN_TWAP
    snap_pre = machine.evaluate_regime(BASE_START_NS - 5 * NS_PER_SEC)
    assert snap_pre.regime == "PREOPEN_TWAP"

    # At +30s -> TREND_SYMMETRIC
    t30 = BASE_START_NS + 30 * NS_PER_SEC
    snap_trend = machine.evaluate_regime(t30)
    assert snap_trend.ready is True
    assert snap_trend.regime == "TREND_SYMMETRIC"
    assert snap_trend.rv_1m_bps is not None and snap_trend.rv_1m_bps >= 9.5
    assert snap_trend.vr_5m is not None and snap_trend.vr_5m >= 0.85

    # Inject future low-vol alternating bars AFTER t30 -> MUST NOT change evaluation at t30!
    future_bars = _make_bars(
        end_sec=BASE_START_SEC + 3600,
        n_bars=50,
        start_price=48_000.0,
        step_bps=2.0,
        alternating=True,
    )
    tracker.seed_closed_1m_bars(future_bars)
    snap_trend_after = machine.evaluate_regime(t30)
    assert snap_trend_after == snap_trend

    # Separate tracker with low-vol mean-reverting chop -> LOW_VOL_CHOP
    chop_tracker = HarMr1hTracker()
    chop_bars = _make_bars(end_sec=BASE_START_SEC, n_bars=80, step_bps=4.0, alternating=True)
    chop_tracker.seed_closed_1m_bars(chop_bars, now_ns=BASE_START_NS)
    chop_sm = RegimeAdaptiveMMStateMachine(
        condition_id="cid-chop",
        window_start_ns=BASE_START_NS,
        window_end_ns=BASE_START_NS + 300 * NS_PER_SEC,
        params=params,
        tracker=chop_tracker,
    )
    snap_chop = chop_sm.evaluate_regime(t30)
    assert snap_chop.ready is True
    assert snap_chop.regime == "LOW_VOL_CHOP"

    # Fresh Deribit IV/RV spike forces LOW_VOL_CHOP; stale intel fails open back to TREND
    machine.set_intel_snapshot(
        MarketIntelSnapshot(
            ts_ns=t30,
            dvol_ts_ns=t30,
            iv_rv60_ratio=2.1,
        )
    )
    assert machine.evaluate_regime(t30).regime == "LOW_VOL_CHOP"
    machine.set_intel_snapshot(
        MarketIntelSnapshot(
            ts_ns=t30 - 900 * NS_PER_SEC,
            dvol_ts_ns=t30 - 900 * NS_PER_SEC,
            iv_rv60_ratio=2.1,
        )
    )
    assert machine.evaluate_regime(t30).regime == "TREND_SYMMETRIC"


def test_auto_seed_spot_open_from_har_tracker_mid_flight() -> None:
    tracker = HarMr1hTracker()
    bars = _make_bars(end_sec=BASE_START_SEC, n_bars=40, start_price=47_000.0, step_bps=5.0)
    tracker.seed_closed_1m_bars(bars, now_ns=BASE_START_NS)

    seeded = seed_spot_open_from_har_tracker(tracker, BASE_START_NS, twap_window_sec=60.0)
    assert seeded is not None and seeded > 0.0
    last_bar = bars[-1]
    assert seeded == pytest.approx(
        0.25 * (last_bar.open + last_bar.high + last_bar.low + last_bar.close)
    )

    machine = RegimeAdaptiveMMStateMachine(
        condition_id="cid-restart",
        window_start_ns=BASE_START_NS,
        window_end_ns=BASE_START_NS + 300 * NS_PER_SEC,
        params=RegimeAdaptiveMMParams(interval_mins=5),
        tracker=tracker,
    )
    # Auto-seeded immediately without calling set_spot_open!
    assert machine.spot_open == pytest.approx(seeded)


# ---------------------------------------------------------------------------
# 3. 3-State Signal Execution, Buy-Only Invariant, Chop Gate, & FAK Backoff
# ---------------------------------------------------------------------------


def test_preopen_twap_and_trend_and_chop_gates() -> None:
    # A. PREOPEN_TWAP fires symmetric taker buy when spot diverges from running 60s TWAP
    tracker = HarMr1hTracker()
    bars = _make_bars(end_sec=BASE_START_SEC - 60, n_bars=70, start_price=47_500.0, step_bps=12.0)
    tracker.seed_closed_1m_bars(bars)
    twap = SpotTwapTracker(window_sec=90.0)
    for sec in range(-60, -10, 2):
        twap.update(47_500.0, (BASE_START_SEC + sec) * 1_000)

    params = RegimeAdaptiveMMParams(
        interval_mins=5,
        preopen_enabled=True,
        preopen_min_delta_bps=6.0,
        preopen_min_ev=0.03,
        preopen_min_price=0.48,
        preopen_max_price=0.65,
        order_size=8.0,
        max_net_shares=8.0,
        min_order_shares=5.0,
    )
    machine = RegimeAdaptiveMMStateMachine(
        condition_id="cid-preopen",
        window_start_ns=BASE_START_NS,
        window_end_ns=BASE_START_NS + 300 * NS_PER_SEC,
        params=params,
        tracker=tracker,
        twap_tracker=twap,
    )
    t_pre = BASE_START_NS - 5 * NS_PER_SEC
    # Spot surges +25 bp above running 60s TWAP while CLOB Up ask lags at 0.53
    assert machine.on_spot_tick(47_620.0, t_pre) == []
    acts = machine.on_book_update(
        t_pre,
        sm.BookTop(bid=0.51, ask=0.53, bid_size=50.0, ask_size=50.0),
        sm.BookTop(bid=0.47, ask=0.49, bid_size=50.0, ask_size=50.0),
    )
    assert len(acts) == 1
    assert isinstance(acts[0], sm.PlaceTakerBuy)
    assert acts[0].outcome == "Up"
    assert acts[0].intent == sm.OrderIntent.BUILD
    assert 5.0 <= acts[0].shares <= 8.0

    # B. LOW_VOL_CHOP hard-blocks negative-skew favorite chasing (ask=0.78)
    chop_tracker = HarMr1hTracker()
    chop_bars = _make_bars(
        end_sec=BASE_START_SEC, n_bars=80, start_price=47_500.0, step_bps=4.0, alternating=True
    )
    chop_tracker.seed_closed_1m_bars(chop_bars, now_ns=BASE_START_NS)
    chop_flat = RegimeAdaptiveMMStateMachine(
        condition_id="cid-chop-flat",
        window_start_ns=BASE_START_NS,
        window_end_ns=BASE_START_NS + 300 * NS_PER_SEC,
        params=RegimeAdaptiveMMParams(
            interval_mins=5,
            preopen_enabled=False,
            chop_allow_extreme_ev=False,
        ),
        tracker=chop_tracker,
    )
    t60 = BASE_START_NS + 60 * NS_PER_SEC
    chop_flat.on_spot_tick(47_750.0, t60)
    acts_flat = chop_flat.on_book_update(
        t60,
        sm.BookTop(bid=0.76, ask=0.78, bid_size=50.0, ask_size=50.0),
        sm.BookTop(bid=0.22, ask=0.24, bid_size=50.0, ask_size=50.0),
    )
    assert acts_flat == []
    assert chop_flat.blocked_by_reason.get("low_vol_chop_flat", 0) >= 1

    # C. LOW_VOL_CHOP with chop_allow_extreme_ev=True STILL blocks 0.78 favorite chasing,
    #    but allows extreme mispricing (>=5c EV) inside symmetric [0.45, 0.68]
    chop_ev = RegimeAdaptiveMMStateMachine(
        condition_id="cid-chop-ev",
        window_start_ns=BASE_START_NS,
        window_end_ns=BASE_START_NS + 300 * NS_PER_SEC,
        params=RegimeAdaptiveMMParams(
            interval_mins=5,
            preopen_enabled=False,
            chop_allow_extreme_ev=True,
            chop_min_ev=0.05,
            chop_min_price=0.45,
            chop_max_price=0.68,
        ),
        tracker=chop_tracker,
    )
    chop_ev.on_spot_tick(47_750.0, t60)
    # Ask 0.78 -> blocked (outside chop_max_price=0.68)
    assert (
        chop_ev.on_book_update(
            t60,
            sm.BookTop(bid=0.76, ask=0.78, bid_size=50.0, ask_size=50.0),
            sm.BookTop(bid=0.22, ask=0.24, bid_size=50.0, ask_size=50.0),
        )
        == []
    )
    # Ask 0.60 with huge fair prob -> allowed!
    acts_ev = chop_ev.on_book_update(
        t60 + 1_000_000_000,
        sm.BookTop(bid=0.58, ask=0.60, bid_size=50.0, ask_size=50.0),
        sm.BookTop(bid=0.40, ask=0.42, bid_size=50.0, ask_size=50.0),
    )
    assert len(acts_ev) == 1 and isinstance(acts_ev[0], sm.PlaceTakerBuy)
    assert acts_ev[0].outcome == "Up"


def test_exponential_fak_backoff_and_full_sm_contract() -> None:
    tracker = HarMr1hTracker()
    bars = _make_bars(
        end_sec=BASE_START_SEC, n_bars=80, start_price=47_500.0, step_bps=14.0, alternating=False
    )
    tracker.seed_closed_1m_bars(bars, now_ns=BASE_START_NS)

    machine = RegimeAdaptiveMMStateMachine(
        condition_id="cid-backoff",
        window_start_ns=BASE_START_NS,
        window_end_ns=BASE_START_NS + 300 * NS_PER_SEC,
        params=RegimeAdaptiveMMParams(interval_mins=5, preopen_enabled=False),
        tracker=tracker,
    )
    assert machine.set_dynamic_order_size(6.0, 8.0) is True
    assert machine.effective_order_size == 6.0
    assert machine.effective_max_net_shares == 8.0

    t40 = BASE_START_NS + 40 * NS_PER_SEC
    last_close = bars[-1].close
    spot_up = last_close * 1.0035  # strong move up
    machine.on_spot_tick(spot_up, t40)
    up_bk = sm.BookTop(bid=0.60, ask=0.62, bid_size=50.0, ask_size=50.0)
    dn_bk = sm.BookTop(bid=0.38, ask=0.40, bid_size=50.0, ask_size=50.0)

    # First signal fires
    acts = machine.on_book_update(t40, up_bk, dn_bk)
    assert len(acts) == 1 and isinstance(acts[0], sm.PlaceTakerBuy)
    machine.on_taker_submitted("O-1", t40, shares=acts[0].shares, intent=sm.OrderIntent.BUILD)

    # First FAK rejection -> 500ms backoff
    machine.on_order_rejected(
        client_order_id="O-1",
        reason="FAK no match",
        ts_ns=t40 + 100_000_000,
        intent=sm.OrderIntent.BUILD,
    )
    assert machine.on_book_update(t40 + 400_000_000, up_bk, dn_bk) == []
    assert machine.blocked_by_reason.get("fak_backoff", 0) >= 1

    # After 500ms backoff expires -> retry fires, second rejection -> 1000ms backoff
    t_retry = t40 + 700_000_000
    machine.on_spot_tick(spot_up, t_retry)
    acts2 = machine.on_book_update(t_retry, up_bk, dn_bk)
    assert len(acts2) == 1 and isinstance(acts2[0], sm.PlaceTakerBuy)
    machine.on_taker_submitted("O-2", t_retry, shares=acts2[0].shares, intent=sm.OrderIntent.BUILD)
    machine.on_order_rejected(
        client_order_id="O-2",
        reason="FAK killed",
        ts_ns=t_retry + 50_000_000,
        intent=sm.OrderIntent.BUILD,
    )
    # 700ms later is still inside 1000ms backoff
    assert machine.on_book_update(t_retry + 700_000_000, up_bk, dn_bk) == []

    # Fill succeeds -> resets backoff, freezes sizing, updates inventory & blocks further entries
    t_fill = t_retry + 1_200_000_000
    machine.on_fill(
        outcome="Up",
        qty=6.0,
        price=0.62,
        is_taker=True,
        ts_ns=t_fill,
        fee=0.07,
        client_order_id="O-3",
        intent=sm.OrderIntent.BUILD,
        order_closed=True,
    )
    assert machine.dominant_side == "Up"
    assert machine.opposite_side == "Down"
    assert machine.dominant_vwap == pytest.approx(0.62)
    assert machine.net_shares == pytest.approx(6.0)
    assert machine.abs_net == pytest.approx(6.0)
    assert machine.matched_shares == 0.0
    assert machine.taker_fills == 1
    assert machine.open_inventory_value_usdc() == pytest.approx(6.0 * 0.62)
    assert machine.set_dynamic_order_size(5.0) is False  # frozen after fill

    # Post-fill pure hold: zero TP_LOCK, zero HARD_SL, zero second entry
    assert machine.on_book_update(t_fill + 5 * NS_PER_SEC, up_bk, dn_bk) == []
    assert machine.blocked_by_reason.get("max_entries", 0) >= 1
    assert machine.tp_cycles == 0
    assert machine.flips == 0

    # Exercise remaining contract methods
    machine.on_order_acked("M-1", "Up", 0.60, 5.0, sm.OrderIntent.BUILD, t_fill)
    machine.on_order_venue_accepted("M-1", t_fill + 10_000_000)
    machine.clear_pending_cancel("M-1")
    machine.on_order_canceled("M-1")
    assert machine.active_order is None
    assert machine.check_merge(t_fill) is None
    machine.on_merge_confirmed(0.0)
    machine.freeze_sizing()
    snap = machine.pricing_snapshot()
    metrics = machine.get_metrics()
    assert snap["entries_count"] == 1
    assert metrics["taker_fills"] == 1

    # Timer at expiry transitions cleanly to EXPIRED
    machine.on_timer(BASE_START_NS + 301 * NS_PER_SEC)
    assert machine.phase == sm.WindowPhase.EXPIRED


def test_stale_frozen_book_guard_blocks_outage_quotes() -> None:
    tracker = HarMr1hTracker()
    bars = _make_bars(
        end_sec=BASE_START_SEC, n_bars=80, start_price=47_500.0, step_bps=14.0, alternating=False
    )
    tracker.seed_closed_1m_bars(bars, now_ns=BASE_START_NS)

    machine = RegimeAdaptiveMMStateMachine(
        condition_id="cid-frozen",
        window_start_ns=BASE_START_NS,
        window_end_ns=BASE_START_NS + 300 * NS_PER_SEC,
        params=RegimeAdaptiveMMParams(
            interval_mins=5,
            preopen_enabled=False,
            max_book_frozen_sec=20.0,
        ),
        tracker=tracker,
    )
    frozen_up = sm.BookTop(bid=0.50, ask=0.51, bid_size=100.0, ask_size=100.0)
    frozen_dn = sm.BookTop(bid=0.49, ask=0.50, bid_size=100.0, ask_size=100.0)
    t10 = BASE_START_NS + 10 * NS_PER_SEC
    machine.on_spot_tick(bars[-1].close, t10)
    machine.on_book_update(t10, frozen_up, frozen_dn)

    # 25 seconds later, spot moved sharply up while book stayed frozen at 0.50/0.51 -> blocked!
    t35 = BASE_START_NS + 35 * NS_PER_SEC
    machine.on_spot_tick(bars[-1].close * 1.003, t35)
    assert machine.on_book_update(t35, frozen_up, frozen_dn) == []
    assert machine.blocked_by_reason.get("stale_frozen_book", 0) >= 1


# ---------------------------------------------------------------------------
# 4. PolyStrategyProtocol (ALL 6 Protocols) + ShadowPaper Compliance
# ---------------------------------------------------------------------------


def test_strategy_satisfies_all_six_protocols_and_shadow_paper() -> None:
    cfg = _build_strategy_config(interval_mins=5)
    strat = RegimeAdaptiveMMStrategy(cfg)

    assert strat.STRATEGY_VERSION == "1.0.0"
    assert strat.STRATEGY_TYPE == "regime_mm"
    assert strat.REQUIRES_BINANCE_FEED is True
    assert strat.PREOPEN_QUOTE_LEAD_SEC == 30.0

    assert isinstance(strat, PolyStrategyProtocol)
    for proto_name, proto_cls in STRATEGY_PROTOCOLS:
        assert isinstance(strat, proto_cls), f"Missing protocol: {proto_name}"

    desc = strat.describe()
    assert desc["strategy_type"] == "regime_mm"
    assert desc["strategy_version"] == "1.0.0"
    assert desc["preopen_quote_lead_sec"] == 30.0
    assert len(desc["protocols"]) == 6

    # ShadowPaperBuyOnlyMMStrategy wrapper works seamlessly
    shadow_cls = make_shadow_strategy_class(RegimeAdaptiveMMStrategy)
    shadow = shadow_cls(cfg)
    assert isinstance(shadow, ShadowPaperBuyOnlyMMStrategy)
    assert isinstance(shadow, PolyStrategyProtocol)
    assert shadow.describe()["is_shadow_paper"] is True

    # State machine built by strategy has exact contract
    built_sm = strat._build_window_state_machine(
        condition_id="cid-proto",
        window_start_ns=BASE_START_NS,
        window_end_ns=BASE_START_NS + 300 * NS_PER_SEC,
    )
    assert isinstance(built_sm, RegimeAdaptiveMMStateMachine)


# ---------------------------------------------------------------------------
# 5. Real NautilusTrader 2.0 BacktestEngine Replay Test
# ---------------------------------------------------------------------------


def test_nautilus_backtest_engine_replay() -> None:
    raw = json.loads(CFG_5M.read_text())
    regime_params = RegimeAdaptiveMMParams.model_validate(raw["regime_mm"])

    class _TestRegimeStrategy(RegimeAdaptiveMMStrategy):
        def __init__(self, config: BuyOnlyMMConfig, **kwargs: Any) -> None:
            super().__init__(config, regime_params=regime_params, **kwargs)

    windows = generate_multi_regime_windows(
        n_windows=6,
        seed=42,
        interval_mins=5,
        symbol="BTC",
        default_sigma_1m_bps=12.0,
    )
    first_start_sec = windows[0].start_ns // NS_PER_SEC
    warmup_bars = _make_bars(
        end_sec=first_start_sec,
        n_bars=80,
        start_price=windows[0].spot_open,
        step_bps=12.0,
        alternating=False,
    )

    base_params = StrategyParams(
        symbol="BTC",
        interval_mins=5,
        strategy_type="btc_1h_har_mr",
        taker_fee_theta=0.05,
        clip_shares=8.0,
        max_net_shares=8.0,
        min_order_shares=5.0,
        entry_min_price=0.55,
        entry_max_price=0.82,
        entry_cutoff_sec=35.0,
        twap_window_sec=60.0,
        dynamic_sizing_enabled=False,
    )
    result = run_framework_backtest(
        base_params,
        windows=windows,
        strategy_cls=_TestRegimeStrategy,
        warmup_1m_bars=warmup_bars,
        har_mr_tracker=HarMr1hTracker(),
        initial_bankroll_usdc=200.0,
        name="regime-mm-e2e",
    )
    assert result.summary.n_windows == 6
    assert result.summary.sell_orders_submitted == 0
    assert result.summary.total_flips == 0
    assert result.metrics.run_info["Strategy class"] == "_TestRegimeStrategy"


def test_taker_inflight_guard_blocks_duplicate_submit_across_3s_stall() -> None:
    """In-flight FAK guard must hold across 3s+ CLOB latency stalls to avoid over-cap doubles."""
    bars = _make_bars(
        end_sec=BASE_START_SEC, n_bars=80, start_price=47_500.0, step_bps=14.0, alternating=False
    )
    tracker = HarMr1hTracker()
    tracker.seed_closed_1m_bars(bars, now_ns=BASE_START_NS)
    machine = RegimeAdaptiveMMStateMachine(
        condition_id="cid-inflight",
        window_start_ns=BASE_START_NS,
        window_end_ns=BASE_START_NS + 300 * NS_PER_SEC,
        params=RegimeAdaptiveMMParams(interval_mins=5, preopen_enabled=False),
        tracker=tracker,
    )
    t40 = BASE_START_NS + 40 * NS_PER_SEC
    spot_up = bars[-1].close * 1.0035
    machine.on_spot_tick(spot_up, t40)
    up_bk = sm.BookTop(bid=0.60, ask=0.62, bid_size=50.0, ask_size=50.0)
    dn_bk = sm.BookTop(bid=0.38, ask=0.40, bid_size=50.0, ask_size=50.0)

    acts = machine.on_book_update(t40, up_bk, dn_bk)
    assert len(acts) == 1 and isinstance(acts[0], sm.PlaceTakerBuy)
    machine.on_taker_submitted("O-STALL", t40, shares=acts[0].shares, intent=sm.OrderIntent.BUILD)

    # 3.0s later (order still in flight during CLOB stall) -> MUST NOT fire duplicate order
    t43 = t40 + 3 * NS_PER_SEC
    machine.on_spot_tick(spot_up, t43)
    assert machine.on_book_update(t43, up_bk, dn_bk) == []
    assert machine._pending_taker_id == "O-STALL"


def test_preregistered_future_window_never_locks_stale_twap_spot_open() -> None:
    """Future windows created 30m early must NEVER lock spot_open from stale shared TWAP."""
    from poly_mm.pricing import SpotTwapTracker

    shared_twap = SpotTwapTracker(window_sec=60.0)
    # Feed live spot ticks 30 minutes BEFORE window_start_ns
    t_early_sec = BASE_START_SEC - 1800
    for dt in range(0, 65, 5):
        shared_twap.update((t_early_sec + dt) * NS_PER_SEC, 47_200.0)

    machine = RegimeAdaptiveMMStateMachine(
        condition_id="cid-future-30m",
        window_start_ns=BASE_START_NS,
        window_end_ns=BASE_START_NS + 300 * NS_PER_SEC,
        params=RegimeAdaptiveMMParams(interval_mins=5, twap_window_sec=60.0),
        tracker=HarMr1hTracker(),
        twap_tracker=shared_twap,
    )
    # At registration time (30m before open), spot_open MUST stay None and unlocked
    assert machine.spot_open is None
    assert machine._spot_open_locked_from_twap is False

    # Now advance to actual [T0 - 60s, T0] with new live BTC price 47_510.0
    for dt in range(-60, 1, 5):
        ts_ns = (BASE_START_SEC + dt) * NS_PER_SEC
        shared_twap.update(ts_ns, 47_510.0)
        machine.on_spot_tick(47_510.0, ts_ns)
    assert machine._spot_open_locked_from_twap is True
    assert machine.spot_open == pytest.approx(47_510.0, abs=1.0)


def test_taker_slip_ev_floor_unlocks_slippage_headroom_on_marginal_ev() -> None:
    """When EV barely clears min_ev, taker_slip_ev_floor lets cap_px use taker_slip_cap."""
    w_start = BASE_START_NS
    w_end = w_start + 300 * NS_PER_SEC
    ts_eval = w_start + 60 * NS_PER_SEC

    def _run_with_floor(ev_floor: float | None) -> list[sm.Action]:
        tracker = HarMr1hTracker()
        # Low-vol chop bars so regime resolves to LOW_VOL_CHOP (chop_min_ev = 0.05)
        bars = _make_bars(
            end_sec=BASE_START_SEC, n_bars=80, start_price=50_000.0, step_bps=2.0, alternating=True
        )
        tracker.seed_closed_1m_bars(bars, now_ns=w_start)
        params = RegimeAdaptiveMMParams(
            interval_mins=5,
            twap_window_sec=60.0,
            preopen_enabled=False,
            chop_allow_extreme_ev=True,
            chop_min_ev=0.05,
            chop_min_price=0.45,
            chop_max_price=0.68,
            taker_fee_theta=0.05,
            taker_slip_cap=0.02,
            taker_slip_ev_floor=ev_floor,
            min_book_obi=-1.0,
            order_size=5.0,
            max_net_shares=5.0,
            min_order_shares=5.0,
        )
        machine = RegimeAdaptiveMMStateMachine(
            condition_id="cid-ev-floor",
            window_start_ns=w_start,
            window_end_ns=w_end,
            params=params,
            tracker=tracker,
        )
        machine.spot_open = 50_000.0
        spot_px = 50_010.0
        machine.on_spot_tick(spot_px, ts_eval)
        fv = machine._compute_fair_value(
            spot_px=spot_px,
            ts_ns=ts_eval,
            regime_snap=machine.evaluate_regime(ts_eval),
        )
        assert fv is not None
        assert fv.regime == "LOW_VOL_CHOP"
        # Pick ask so EV is strictly in (0.050, 0.059): triggers min_ev=0.05, +1c fails 0.05
        # but +2c still passes ev_floor=0.02.
        target_ask = round(fv.p_up - 0.054 - 0.0124, 2)
        target_ask = max(0.45, min(0.65, target_ask))
        book_up = sm.BookTop(
            bid=round(target_ask - 0.01, 2),
            ask=target_ask,
            bid_size=50.0,
            ask_size=50.0,
        )
        book_dn = sm.BookTop(
            bid=round(1.0 - target_ask - 0.01, 2),
            ask=round(1.0 - target_ask, 2),
            bid_size=50.0,
            ask_size=50.0,
        )
        return machine.on_book_update(ts_eval, book_up, book_dn)

    acts_default = _run_with_floor(None)
    acts_relaxed = _run_with_floor(0.02)

    assert len(acts_default) == 1 and isinstance(acts_default[0], sm.PlaceTakerBuy)
    assert len(acts_relaxed) == 1 and isinstance(acts_relaxed[0], sm.PlaceTakerBuy)
    # Without taker_slip_ev_floor, marginal EV locks cap_px at 0c slippage (best_ask).
    # With taker_slip_ev_floor=0.02, cap_px unlocks +2c slippage headroom.
    assert acts_relaxed[0].max_price == pytest.approx(acts_default[0].max_price + 0.02, abs=1e-6)
