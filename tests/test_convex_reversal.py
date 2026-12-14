"""Unit, protocol, shadow-paper, and NautilusTrader 2.0 tests for ConvexReversalStrategy."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from nautilus_trader.model import InstrumentId, Price, Quantity, QuoteTick

from poly_mm.analytics.catalog_backtest import run_framework_backtest
from poly_mm.backtest import MarketWindow, _make_binary_option, _make_spot_instrument
from poly_mm.config import BuyOnlyMMConfig, StrategyParams
from poly_mm.convex_reversal import (
    ConvexReversalParams,
    ConvexReversalStateMachine,
    compute_causal_regime_stats,
)
from poly_mm.har_mr_1h import MS_PER_MIN, NS_PER_MS, NS_PER_SEC, Closed1mBar, HarMr1hTracker
from poly_mm.intel import MarketIntelSnapshot
from poly_mm.paper import ShadowPaperBuyOnlyMMStrategy
from poly_mm.state_machine import (
    BookTop,
    OrderIntent,
    PlaceTakerBuy,
    RequestMerge,
    WindowPhase,
)
from poly_mm.strategies.convex_reversal import ConvexReversalStrategy
from poly_mm.strategies.protocols import STRATEGY_PROTOCOLS, PolyStrategyProtocol

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG_15M_PATH = REPO_ROOT / "config" / "research" / "btc_15m_convex_rev_paper.json"
CFG_5M_PATH = REPO_ROOT / "config" / "research" / "btc_5m_convex_rev_paper.json"


def _make_1m_bars(
    start_ms: int,
    count: int,
    *,
    base_px: float = 90_000.0,
    mode: str = "chop",
) -> list[Closed1mBar]:
    bars: list[Closed1mBar] = []
    px = base_px
    for i in range(count):
        if mode == "chop":
            # Oscillating ~8 bps/min mean-reverting chop (VR < 1, ER ~ 0)
            delta = (0.0008 if i % 2 == 0 else -0.0008) * px
        elif mode == "runaway":
            # Monotonic +15 bps/min straight-line trend (VR >> 1, ER == 1.0)
            delta = 0.0015 * px
        else:
            delta = 0.0
        nxt = max(100.0, px + delta)
        hi = max(px, nxt) * 1.0003
        lo = min(px, nxt) * 0.9997
        bars.append(
            Closed1mBar(
                open_ms=start_ms + i * MS_PER_MIN,
                open=px,
                high=hi,
                low=lo,
                close=nxt,
                volume=10.0,
                taker_buy_base=5.0,
            )
        )
        px = nxt
    return bars


@dataclass(frozen=True)
class _DummySizing:
    clip_shares: float
    max_net_shares: float
    reason: str = "test_dynamic"


# ---------------------------------------------------------------------------
# 1. Config JSON & Pydantic Schema Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cfg_path,expected_iv", [(CFG_15M_PATH, 15), (CFG_5M_PATH, 5)])
def test_research_paper_configs_validate_cleanly(cfg_path: Path, expected_iv: int) -> None:
    assert cfg_path.exists(), f"Missing config: {cfg_path}"
    raw = json.loads(cfg_path.read_text())
    assert raw["strategy_type"] == "convex_reversal"
    assert raw["symbol"] == "BTC"
    assert int(raw["interval_mins"]) == expected_iv
    assert "convex_reversal" in raw and isinstance(raw["convex_reversal"], dict)

    params = ConvexReversalParams.model_validate(raw["convex_reversal"])
    assert params.interval_mins == expected_iv
    assert 0.10 <= params.entry_min_price < params.entry_max_price <= 0.50
    assert params.min_impulse_bps > 0.0
    assert params.min_taker_ev > 0.0
    assert params.profit_lock_enabled is False


def test_params_validation_guards() -> None:
    with pytest.raises(ValueError):
        ConvexReversalParams(entry_min_price=0.45, entry_max_price=0.20)
    with pytest.raises(ValueError):
        ConvexReversalParams(interval_mins=5, entry_start_sec=200.0, entry_cutoff_sec=120.0)
    with pytest.raises(ValueError):
        ConvexReversalParams(order_size=15.0, max_net_shares=10.0)
    with pytest.raises(ValueError):
        ConvexReversalParams(skip_utc_hours=(25,))
    with pytest.raises(ValueError):
        ConvexReversalParams.model_validate({"unknown_extra_field": 123})


# ---------------------------------------------------------------------------
# 2. Causal Mechanics, Falling Knife Guard, Regime Filter & Auto-Anchor
# ---------------------------------------------------------------------------


def test_falling_knife_blocked_and_confirmed_snapback_enters() -> None:
    start_ms = 1_765_000_200_000  # aligned 5m boundary
    start_ns = start_ms * NS_PER_MS
    end_ns = start_ns + 300 * NS_PER_SEC

    tracker = HarMr1hTracker()
    tracker.seed_closed_1m_bars(_make_1m_bars(start_ms - 120 * MS_PER_MIN, 120, mode="chop"))

    params = ConvexReversalParams(
        interval_mins=5,
        entry_start_sec=45.0,
        entry_cutoff_sec=45.0,
        min_impulse_bps=4.0,
        impulse_lookback_sec=10.0,
        min_taker_ev=0.06,
        order_size=10.0,
        max_net_shares=10.0,
        vol_mode="rv_blend",
    )
    sm = ConvexReversalStateMachine("cid-snap", start_ns, end_ns, params, har_tracker=tracker)
    assert sm.spot_open is not None and sm.spot_open > 0.0
    spot_open = sm.spot_open

    # Spot drops -12 bps below open and keeps falling (-5 bps over 10s): FALLING KNIFE
    t1 = start_ns + 60 * NS_PER_SEC
    t2 = start_ns + 72 * NS_PER_SEC
    assert sm.on_spot_tick(spot_open * math.exp(-7e-4), t1) == []
    assert sm.on_spot_tick(spot_open * math.exp(-12e-4), t2) == []

    # Up is cheap at 0.25, Down is 0.75 (book spread 0.02)
    book_up = BookTop(bid=0.24, ask=0.26, bid_size=100.0, ask_size=100.0)
    book_dn = BookTop(bid=0.74, ask=0.76, bid_size=100.0, ask_size=100.0)
    acts_knife = sm.on_book_update(t2, book_up, book_dn)
    assert acts_knife == []
    assert sm.blocked_by_reason.get("no_snapback_impulse", 0) >= 1

    # Now Binance spot snaps back +8 bps toward spot_open (from -12bp -> -4bp) in 10s!
    t3 = start_ns + 82 * NS_PER_SEC
    assert sm.on_spot_tick(spot_open * math.exp(-4e-4), t3) == []
    # Polymarket ask lags at 0.28 while Student-t12 fair prob at -4bp with ~218s left is ~0.41!
    book_up_lag = BookTop(bid=0.26, ask=0.28, bid_size=100.0, ask_size=100.0)
    book_dn_lag = BookTop(bid=0.72, ask=0.74, bid_size=100.0, ask_size=100.0)
    acts_snap = sm.on_book_update(t3, book_up_lag, book_dn_lag)
    assert len(acts_snap) == 1
    act = acts_snap[0]
    assert isinstance(act, PlaceTakerBuy)
    assert act.outcome == "Up"
    assert act.intent == OrderIntent.BUILD
    assert act.shares == pytest.approx(10.0)
    assert 0.28 <= act.max_price <= 0.30
    assert sm.phase == WindowPhase.BUILDING

    # Verify boundary ask=0.44 with taker_slip_cap=0.04 is NOT starved at entry_max_price=0.45
    params_slip = ConvexReversalParams(
        interval_mins=5,
        entry_start_sec=45.0,
        entry_cutoff_sec=45.0,
        entry_min_price=0.18,
        entry_max_price=0.45,
        min_impulse_bps=4.0,
        min_taker_ev=0.06,
        taker_slip_cap=0.04,
        order_size=6.0,
        max_net_shares=6.0,
    )
    sm_slip = ConvexReversalStateMachine(
        "cid-slip", start_ns, end_ns, params_slip, har_tracker=tracker
    )
    sm_slip.set_spot_open(spot_open)
    sm_slip.on_spot_tick(spot_open * math.exp(-5e-4), t1)
    sm_slip.on_spot_tick(spot_open * math.exp(2e-4), t3)  # +7bp snapback above open (fair > 0.55)
    acts_slip = sm_slip.on_book_update(
        t3,
        BookTop(bid=0.42, ask=0.44, bid_size=100.0, ask_size=100.0),
        BookTop(bid=0.56, ask=0.58, bid_size=100.0, ask_size=100.0),
    )
    assert len(acts_slip) == 1
    assert isinstance(acts_slip[0], PlaceTakerBuy)
    assert acts_slip[0].max_price >= 0.47  # gets >= 3c slip buffer above 0.44 (not capped at 0.45)


def test_zero_lookahead_and_runaway_breakout_regime_veto() -> None:
    start_ms = 1_765_000_200_000
    start_ns = start_ms * NS_PER_MS
    end_ns = start_ns + 300 * NS_PER_SEC

    # First 120 bars are calm chop; inject a HUGE future bar after start_ns to verify zero lookahead
    tracker = HarMr1hTracker()
    past_bars = _make_1m_bars(start_ms - 120 * MS_PER_MIN, 120, mode="chop")
    future_bar = Closed1mBar(
        open_ms=start_ms + 10 * MS_PER_MIN,
        open=90_000.0,
        high=120_000.0,
        low=90_000.0,
        close=118_000.0,
    )
    tracker.seed_closed_1m_bars(past_bars + [future_bar])

    stats_now = compute_causal_regime_stats(tracker, start_ns, vol_mode="rv_blend")
    assert stats_now.rv_15m_bps is not None and stats_now.rv_15m_bps < 20.0
    assert stats_now.er_30m is not None and stats_now.er_30m < 0.20

    # Now seed a runaway straight-line trend (ER == 1.0, VR >> 1.5) and verify entry is blocked
    trend_tracker = HarMr1hTracker()
    trend_tracker.seed_closed_1m_bars(
        _make_1m_bars(start_ms - 120 * MS_PER_MIN, 120, mode="runaway")
    )
    params = ConvexReversalParams(
        interval_mins=5,
        entry_start_sec=45.0,
        entry_cutoff_sec=45.0,
        max_vr_5m=1.45,
        max_er_30m=0.45,
    )
    sm = ConvexReversalStateMachine(
        "cid-trend", start_ns, end_ns, params, har_tracker=trend_tracker
    )
    assert sm.spot_open is not None
    t1 = start_ns + 60 * NS_PER_SEC
    t2 = start_ns + 72 * NS_PER_SEC
    sm.on_spot_tick(sm.spot_open * 0.999, t1)
    sm.on_spot_tick(sm.spot_open * 0.9996, t2)
    acts = sm.on_book_update(
        t2,
        BookTop(bid=0.25, ask=0.27, bid_size=100.0, ask_size=100.0),
        BookTop(bid=0.73, ask=0.75, bid_size=100.0, ask_size=100.0),
    )
    assert acts == []
    assert (
        sm.blocked_by_reason.get("vr_breakout_regime", 0) >= 1
        or sm.blocked_by_reason.get("er_runaway_trend", 0) >= 1
    )


def test_auto_seed_spot_open_from_exact_closed_1m_bar_on_restart() -> None:
    # Mid-window restart scenario: 15m window started at start_ms, 1m bar at start_ms already closed
    start_ms = 1_765_000_500_000 - (1_765_000_500_000 % 900_000)
    start_ns = start_ms * NS_PER_MS
    end_ns = start_ns + 900 * NS_PER_SEC

    tracker = HarMr1hTracker()
    bars = _make_1m_bars(start_ms - 60 * MS_PER_MIN, 65, base_px=88_000.0, mode="chop")
    exact_bar = next(b for b in bars if b.open_ms == start_ms)
    tracker.seed_closed_1m_bars(bars)

    params = ConvexReversalParams(interval_mins=15)
    sm = ConvexReversalStateMachine("cid-restart", start_ns, end_ns, params, har_tracker=tracker)
    assert sm.spot_open == pytest.approx(exact_bar.open)
    # Dirty mid-window set_spot_open must NEVER overwrite it
    sm.set_spot_open(99_999.0, clean=False)
    assert sm.spot_open == pytest.approx(exact_bar.open)


# ---------------------------------------------------------------------------
# 3. Exponential FAK Backoff, Optional Merge Profit-Lock & Full Contract
# ---------------------------------------------------------------------------


def test_exponential_fak_backoff_and_reset_on_fill() -> None:
    start_ms = 1_765_000_200_000
    start_ns = start_ms * NS_PER_MS
    end_ns = start_ns + 300 * NS_PER_SEC
    tracker = HarMr1hTracker()
    tracker.seed_closed_1m_bars(_make_1m_bars(start_ms - 120 * MS_PER_MIN, 120, mode="chop"))

    params = ConvexReversalParams(
        interval_mins=5,
        entry_start_sec=45.0,
        entry_cutoff_sec=45.0,
        min_impulse_bps=3.0,
        min_taker_ev=0.05,
        vol_mode="rv_blend",
    )
    sm = ConvexReversalStateMachine("cid-bo", start_ns, end_ns, params, har_tracker=tracker)
    assert sm.spot_open is not None
    t0 = start_ns + 60 * NS_PER_SEC
    t1 = start_ns + 72 * NS_PER_SEC
    sm.on_spot_tick(sm.spot_open * math.exp(-10e-4), t0)
    sm.on_spot_tick(sm.spot_open * math.exp(-3e-4), t1)
    bu = BookTop(bid=0.25, ask=0.27, bid_size=100.0, ask_size=100.0)
    bd = BookTop(bid=0.73, ask=0.75, bid_size=100.0, ask_size=100.0)

    # First submit -> rejected -> 250ms backoff
    acts1 = sm.on_book_update(t1, bu, bd)
    assert len(acts1) == 1 and isinstance(acts1[0], PlaceTakerBuy)
    sm.on_taker_submitted("ORD-1", t1, shares=5.0, intent=OrderIntent.BUILD)
    sm.on_order_rejected(
        "ORD-1",
        reason="No orders found to match FAK",
        ts_ns=t1 + 50 * NS_PER_MS,
        intent=OrderIntent.BUILD,
    )

    # Inside 250ms backoff window -> blocked
    assert sm.on_book_update(t1 + 200 * NS_PER_MS, bu, bd) == []
    assert sm.blocked_by_reason.get("taker_build_backoff", 0) >= 1

    # After 250ms -> retries, second rejection -> 500ms backoff
    t2 = t1 + 350 * NS_PER_MS
    acts2 = sm.on_book_update(t2, bu, bd)
    assert len(acts2) == 1 and isinstance(acts2[0], PlaceTakerBuy)
    sm.on_taker_submitted("ORD-2", t2, shares=5.0, intent=OrderIntent.BUILD)
    sm.on_order_rejected(
        "ORD-2",
        reason="FAK no match",
        ts_ns=t2 + 50 * NS_PER_MS,
        intent=OrderIntent.BUILD,
    )
    assert sm.on_book_update(t2 + 400 * NS_PER_MS, bu, bd) == []

    # After 500ms -> fills and resets backoff counter cleanly
    t3 = t2 + 600 * NS_PER_MS
    acts3 = sm.on_book_update(t3, bu, bd)
    assert len(acts3) == 1
    sm.on_taker_submitted("ORD-3", t3, shares=5.0, intent=OrderIntent.BUILD)
    sm.on_fill(
        "Up",
        5.0,
        0.27,
        True,
        t3 + 20 * NS_PER_MS,
        fee=0.05,
        client_order_id="ORD-3",
        intent=OrderIntent.BUILD,
    )
    assert sm.up_shares == pytest.approx(5.0)
    assert sm.dominant_side == "Up"
    assert sm.opposite_side == "Down"
    assert sm.dominant_vwap == pytest.approx(0.27)
    assert sm.taker_fills == 1
    assert sm._build_rej_count == 0


def test_optional_profit_lock_merge_lifecycle_and_full_contract() -> None:
    start_ms = 1_765_000_200_000
    start_ns = start_ms * NS_PER_MS
    end_ns = start_ns + 300 * NS_PER_SEC
    tracker = HarMr1hTracker()
    tracker.seed_closed_1m_bars(_make_1m_bars(start_ms - 120 * MS_PER_MIN, 120, mode="chop"))

    params = ConvexReversalParams(
        interval_mins=5,
        entry_start_sec=45.0,
        entry_cutoff_sec=45.0,
        order_size=10.0,
        max_net_shares=10.0,
        profit_lock_enabled=True,
        profit_lock_mode="taker_fak",
        max_lock_pair_cost=0.58,
        profit_lock_min_tau_sec=30.0,
    )
    sm = ConvexReversalStateMachine("cid-mrg", start_ns, end_ns, params, har_tracker=tracker)

    # Dynamic sizing before freeze
    assert sm.set_dynamic_order_size(8.0, 8.0) is True
    assert sm.set_unfrozen_sizing(_DummySizing(10.0, 10.0)) is True
    assert sm.effective_order_size == pytest.approx(10.0)
    assert sm.effective_max_net_shares == pytest.approx(10.0)

    # Intel snapshot hook & maker lifecycle hooks
    sm.set_intel_snapshot(MarketIntelSnapshot(ts_ns=start_ns))
    sm.on_order_acked("MK-1", "Up", 0.25, 10.0, OrderIntent.BUILD, start_ns + 10 * NS_PER_SEC)
    sm.on_order_venue_accepted("MK-1", start_ns + 11 * NS_PER_SEC)
    sm.clear_pending_cancel("MK-1")
    sm.on_order_canceled("MK-1")
    assert sm.active_order is None

    # Fill 10 Up shares at 0.28
    t_fill = start_ns + 80 * NS_PER_SEC
    sm.on_fill(
        "Up",
        10.0,
        0.28,
        True,
        t_fill,
        fee=0.10,
        client_order_id="B-1",
        intent=OrderIntent.BUILD,
    )
    assert sm.open_inventory_value_usdc() == pytest.approx(2.80)
    sm.freeze_sizing()
    assert sm.set_dynamic_order_size(5.0, 5.0) is False

    # Underdog surges -> Down ask drops to 0.24 -> pair cost 0.529 <= 0.58 -> TP_LOCK!
    t_lock = start_ns + 150 * NS_PER_SEC
    acts = sm.on_book_update(
        t_lock,
        BookTop(bid=0.75, ask=0.77, bid_size=100.0, ask_size=100.0),
        BookTop(bid=0.22, ask=0.24, bid_size=100.0, ask_size=100.0),
    )
    assert len(acts) == 1
    assert isinstance(acts[0], PlaceTakerBuy)
    assert acts[0].outcome == "Down"
    assert acts[0].intent == OrderIntent.TP_LOCK
    assert acts[0].shares == pytest.approx(10.0)

    # Fill opposite leg -> check_merge emits RequestMerge -> on_merge_confirmed clears inventory
    sm.on_fill(
        "Down",
        10.0,
        0.24,
        True,
        t_lock + 100 * NS_PER_MS,
        fee=0.09,
        client_order_id="TP-1",
        intent=OrderIntent.TP_LOCK,
    )
    assert sm.matched_shares == pytest.approx(10.0)
    assert sm.net_shares == pytest.approx(0.0)
    assert sm.abs_net == pytest.approx(0.0)
    assert sm.tp_cycles == 1

    merge_act = sm.check_merge(t_lock + 200 * NS_PER_MS)
    assert isinstance(merge_act, RequestMerge)
    assert merge_act.matched_shares == pytest.approx(10.0)
    sm.on_merge_confirmed(10.0)
    assert sm.merged_shares == pytest.approx(10.0)
    assert sm.up_shares == pytest.approx(0.0)
    assert sm.dn_shares == pytest.approx(0.0)

    # Timer expiry & telemetry snapshots
    end_acts = sm.on_timer(end_ns + NS_PER_SEC)
    assert end_acts == []
    assert sm.phase == WindowPhase.EXPIRED
    snap = sm.pricing_snapshot()
    metrics = sm.get_metrics()
    assert "spot_twap_open" in snap
    assert metrics["merged_shares"] == pytest.approx(10.0)
    assert metrics["tp_cycles"] == 1


# ---------------------------------------------------------------------------
# 4. PolyStrategyProtocol (All 6 Checks) & ShadowPaperBuyOnlyMMStrategy
# ---------------------------------------------------------------------------


def test_strategy_satisfies_all_six_protocols_and_shadow_paper() -> None:
    start_ns = 1_765_000_200_000 * NS_PER_MS
    end_ns = start_ns + 300 * NS_PER_SEC
    spot_inst = _make_spot_instrument("BTC")
    up_inst = _make_binary_option(
        "cid-proto", "up", "Up", start_ns, end_ns, symbol="BTC", interval_mins=5
    )
    dn_inst = _make_binary_option(
        "cid-proto", "dn", "Down", start_ns, end_ns, symbol="BTC", interval_mins=5
    )

    params = StrategyParams(
        symbol="BTC",
        interval_mins=5,
        strategy_type="btc_1h_har_mr",
        strategy_label="ConvexRev-Test",
        clip_shares=5.0,
        max_net_shares=5.0,
        taker_fee_theta=0.05,
    )
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=spot_inst.id,
        up_instrument_id=up_inst.id,
        down_instrument_id=dn_inst.id,
        condition_id="cid-proto",
        window_start_ns=start_ns,
        window_end_ns=end_ns,
        params=params,
    )
    strat = ConvexReversalStrategy(cfg)

    assert strat.STRATEGY_VERSION == "1.0.0"
    assert strat.STRATEGY_TYPE == "convex_reversal"
    assert strat.REQUIRES_BINANCE_FEED is True
    assert isinstance(strat, PolyStrategyProtocol)
    for proto_name, proto_cls in STRATEGY_PROTOCOLS:
        assert isinstance(strat, proto_cls), f"Failed protocol: {proto_name}"

    desc = strat.describe()
    assert desc["strategy_type"] == "convex_reversal"
    assert desc["strategy_version"] == "1.0.0"
    assert desc["requires_binance_feed"] is True
    assert len(desc["protocols"]) == 6

    # ShadowPaperBuyOnlyMMStrategy compatibility using ConvexReversalStateMachine factory
    shadow = ShadowPaperBuyOnlyMMStrategy(
        cfg,
        use_binance_feed=True,
        state_machine_factory=lambda **kw: ConvexReversalStateMachine(
            condition_id=kw["condition_id"],
            window_start_ns=kw["window_start_ns"],
            window_end_ns=kw["window_end_ns"],
            params=ConvexReversalParams(interval_mins=5),
            har_tracker=HarMr1hTracker(),
        ),
    )
    assert getattr(shadow, "_is_paper_strategy", False) is True


# ---------------------------------------------------------------------------
# 5. End-to-End NautilusTrader 2.0 BacktestEngine Replay
# ---------------------------------------------------------------------------


def test_nautilus_backtest_engine_replay_buy_only_and_convex_fill() -> None:
    start_ms = 1_765_000_200_000
    start_ns = start_ms * NS_PER_MS
    end_ns = start_ns + 300 * NS_PER_SEC
    spot_open = 90_000.0

    spot_inst = _make_spot_instrument("BTC")
    up_inst = _make_binary_option(
        "cid-bt-rev",
        "up",
        "Up",
        start_ns,
        end_ns,
        symbol="BTC",
        interval_mins=5,
        extra_info={"winner": "Up", "spot_open": spot_open, "spot_close": spot_open * 1.0012},
    )
    dn_inst = _make_binary_option(
        "cid-bt-rev",
        "dn",
        "Down",
        start_ns,
        end_ns,
        symbol="BTC",
        interval_mins=5,
        extra_info={"winner": "Up", "spot_open": spot_open, "spot_close": spot_open * 1.0012},
    )

    def _q(
        inst_id: InstrumentId, bid: float, ask: float, ts_ns: int, sz: float = 100.0
    ) -> QuoteTick:
        return QuoteTick(
            instrument_id=inst_id,
            bid_price=Price.from_str(f"{bid:.2f}"),
            ask_price=Price.from_str(f"{ask:.2f}"),
            bid_size=Quantity.from_str(f"{sz:.2f}"),
            ask_size=Quantity.from_str(f"{sz:.2f}"),
            ts_event=ts_ns,
            ts_init=ts_ns,
        )

    ticks: list[QuoteTick] = []
    # Synthetic 5m snap-back reversal window:
    # t=0..70s: spot drops to -14bp (Up cheap at 0.25)
    # t=72..86s: spot snaps back +12bp to -2bp while Up ask lags at 0.28 -> ConvexRev buys Up
    # t=88..296s: spot rallies to +12bp -> Up wins ($1.00 settlement)
    for sec in range(0, 298, 2):
        ts = start_ns + sec * NS_PER_SEC
        if sec <= 70:
            bps = -14.0 * (sec / 70.0)
            up_ask = max(0.25, round(0.50 + bps * 0.018, 2))
        elif sec <= 86:
            bps = -14.0 + 12.0 * ((sec - 70) / 16.0)
            # Stale lagging CLOB ask at 0.28 while spot snaps back to -2bp (p_t12 ~ 0.45)
            up_ask = 0.28 if sec <= 84 else 0.44
        else:
            bps = -2.0 + 14.0 * ((sec - 86) / 212.0)
            up_ask = min(0.95, round(0.45 + (bps + 2.0) * 0.03, 2))
        spot_px = spot_open * math.exp(bps * 1e-4)
        up_bid = max(0.01, round(up_ask - 0.02, 2))
        dn_ask = min(0.99, round(1.0 - up_bid, 2))
        dn_bid = max(0.01, round(dn_ask - 0.02, 2))
        ticks.append(_q(spot_inst.id, spot_px, spot_px, ts, sz=1.0))
        ticks.append(_q(up_inst.id, up_bid, up_ask, ts + 10 * NS_PER_MS, sz=200.0))
        ticks.append(_q(dn_inst.id, dn_bid, dn_ask, ts + 20 * NS_PER_MS, sz=200.0))

    win = MarketWindow(
        window_idx=0,
        condition_id="cid-bt-rev",
        regime="synthetic_snapback",
        start_ns=start_ns,
        end_ns=end_ns,
        spot_open=spot_open,
        spot_close=spot_open * 1.0012,
        spot_instrument=spot_inst,
        up_instrument=up_inst,
        down_instrument=dn_inst,
        ticks=ticks,
        winner="Up",
    )

    warmup_bars = _make_1m_bars(start_ms - 120 * MS_PER_MIN, 120, base_px=spot_open, mode="chop")
    conv_params = ConvexReversalParams(
        interval_mins=5,
        entry_start_sec=45.0,
        entry_cutoff_sec=45.0,
        min_impulse_bps=3.5,
        min_taker_ev=0.05,
        order_size=10.0,
        max_net_shares=10.0,
        vol_mode="rv_blend",
    )

    class _ReplayConvexStrategy(ConvexReversalStrategy):
        def __init__(self, config: BuyOnlyMMConfig, **kwargs: Any) -> None:
            super().__init__(config, convex_params=conv_params, **kwargs)

    sp = StrategyParams(
        symbol="BTC",
        interval_mins=5,
        strategy_type="btc_1h_har_mr",
        strategy_label="ConvexRev-Replay",
        taker_fee_theta=0.05,
        clip_shares=10.0,
        max_net_shares=10.0,
        min_order_shares=5.0,
        dynamic_sizing_enabled=False,
    )
    res = run_framework_backtest(
        sp,
        windows=[win],
        strategy_cls=_ReplayConvexStrategy,
        har_mr_tracker=HarMr1hTracker(),
        warmup_1m_bars=warmup_bars,
        insert_latency_ms=240,
        update_latency_ms=100,
        cancel_latency_ms=100,
        liquidity_consumption=True,
    )
    assert len(res.summary.windows) == 1
    wres = res.summary.windows[0]
    assert wres.sell_orders_submitted == 0
    assert wres.up_bought_shares == pytest.approx(10.0)
    assert wres.dn_bought_shares == pytest.approx(0.0)
    assert wres.taker_fills >= 1
    # Bought 10 Up shares around 0.28 + ~5% theta fee -> settled at $10.00 -> net profit > $6.50
    assert wres.net_pnl > 6.50


def _v2_signal(
    monkeypatch: pytest.MonkeyPatch, sigma: float, *, warm: bool = True, v3: bool = False,
):
    config = "btc_15m_convex_rev_v3_live.json" if v3 else "btc_15m_convex_rev_v2_paper.json"
    params = ConvexReversalParams.model_validate(
        json.loads((CFG_15M_PATH.parent / config).read_text())["convex_reversal"]
    )
    start_ms = 1_765_000_200_000
    start = start_ms * NS_PER_MS
    tracker = HarMr1hTracker()
    if warm:
        tracker.seed_closed_1m_bars(_make_1m_bars(start_ms - 120 * MS_PER_MIN, 120))
    monkeypatch.setattr(HarMr1hTracker, "estimate_sigma_1m_bps", lambda *a, **kw: sigma)
    sm = ConvexReversalStateMachine("test-v2", start, start + 900 * NS_PER_SEC, params, tracker)
    sm.set_spot_open(90_000.0)
    assert sm.spot_open
    t = start + 160 * NS_PER_SEC
    up, dn = BookTop(0.26, 0.28, 10, 10), BookTop(0.72, 0.74, 10, 10)
    sm.on_spot_tick(sm.spot_open * math.exp(-12e-4), t - 10 * NS_PER_SEC)
    assert not sm.on_book_update(t - 2 * NS_PER_SEC, up, dn)
    sm.on_spot_tick(sm.spot_open * math.exp(-4e-4), t)
    return sm, t, up, dn


@pytest.mark.parametrize("case", ["miss", "timeout", "partial", "cancel", "wrong", "stale"])
def test_v3_only_retries_proven_zero_once(monkeypatch, case):
    sm, t, up, dn = _v2_signal(monkeypatch, 8, v3=True)
    up.ask_size += 1
    (order,) = sm.on_book_update(t, up, dn)
    assert order.shares == 5 and order.max_price == pytest.approx(0.34)
    sm.on_taker_submitted("first", t, 5, order.intent)
    miss = "no orders found to match with FAK order"
    if case == "partial":
        sm.on_fill("Up", 1, 0.30, True, t + 1, client_order_id="first", intent=order.intent)
    if case == "cancel":
        sm.on_order_canceled("first")
    else:
        sm.on_order_rejected(
            "wrong" if case == "wrong" else "first",
            "timeout" if case == "timeout" else miss, t + 2, order.intent,
        )
    assert not sm.on_book_update(t + 2 * NS_PER_SEC, up, dn)
    if case != "stale":
        up.ask_size += 1
    again = sm.on_book_update(t + 3 * NS_PER_SEC, up, dn)
    assert again == ([order] if case == "miss" else [])
    if again:
        sm.on_taker_submitted("again", t + 3 * NS_PER_SEC, 5, order.intent)
        sm.on_order_rejected("again", miss, t + 4 * NS_PER_SEC, order.intent)
        up.ask_size += 1
        sm.on_spot_tick(90_000, t + 6 * NS_PER_SEC)
        assert not sm.on_book_update(t + 6 * NS_PER_SEC, up, dn)


@pytest.mark.parametrize("sigma", [6.0, 8.0, 10.0])
def test_v2_single_attempt_even_after_fak_reject(monkeypatch, sigma):
    sm, t, up, dn = _v2_signal(monkeypatch, sigma)
    up.ask_size += 1  # size-only L1 change refreshes the clock
    (act,) = sm.on_book_update(t, up, dn)
    assert isinstance(act, PlaceTakerBuy)
    assert act.shares == 6 and act.outcome == "Up"
    assert act.max_price == pytest.approx(0.32)
    sm.on_taker_submitted("one", t, shares=6, intent=act.intent)
    sm.on_order_rejected("one", reason="fak_no_match", ts_ns=t, intent=act.intent)
    up.ask_size += 1
    assert not sm.on_book_update(t + NS_PER_SEC, up, dn)
    assert sm.entries_count == 0


@pytest.mark.parametrize(
    "sigma, warm, change, reason",
    [
        (5.99, True, True, "first_signal_sigma"),
        (10.01, True, True, "first_signal_sigma"),
        (8, True, False, "first_signal_stale_l1"),
        (8, False, True, "first_signal_har_unready"),
    ],
)
def test_v2_veto_consumes_first_signal(monkeypatch, sigma, warm, change, reason):
    sm, t, up, dn = _v2_signal(monkeypatch, sigma, warm=warm)
    if change:
        dn.bid_size += 1
    assert not sm.on_book_update(t, up, dn)
    assert sm.blocked_by_reason[reason] == 1
    up.ask_size += 1
    assert not sm.on_book_update(t + NS_PER_MS, up, dn)
    assert sm.blocked_by_reason[reason] == 1


@pytest.mark.parametrize("age_ms, eligible", [(1000, True), (1001, False), (-1, False)])
def test_v2_uses_original_l1_timestamp(monkeypatch, age_ms, eligible):
    sm, t, up, dn = _v2_signal(monkeypatch, 8)
    up.ask_size += 1
    sm.record_l1_change(t - age_ms * NS_PER_MS, up, dn)
    assert bool(sm.on_book_update(t, up, dn)) is eligible


@pytest.mark.parametrize("case", ["missing", "stall", "up", "down", "partial", "stale"])
def test_persistent_v4_motion_and_lock(monkeypatch, case):
    sm, t, up, dn = _v2_signal(monkeypatch, 8, v3=True)
    path = CFG_15M_PATH.parent / "btc_15m_convex_rev_v4_live.json"
    sm.params = ConvexReversalParams.model_validate(json.loads(path.read_text())["convex_reversal"])
    sm._spot_hist_max_ns = 76 * NS_PER_SEC
    sm._spot_hist.clear()
    sm.distance_anchor = None if case == "missing" else 90_000
    sign = -1 if case == "down" else 1
    if sign < 0:
        up, dn = dn, up
    for i in range(70, -1, -1):
        bps = 5 if i >= 60 else -12 if i >= 10 else -8 if i >= 5 else -4
        if case == "stall" and i < 10:
            bps = -4
        sm.on_spot_tick(90_000 * math.exp(sign * bps * 1e-4), t - i * NS_PER_SEC)
    up.ask_size += 1
    acts = sm.on_book_update(t, up, dn)
    if case in ("missing", "stall"):
        assert not acts and sm._first_signal_consumed
        return
    (build,) = acts
    assert build.intent == OrderIntent.BUILD and sm._v4_sigma == 8
    sm.on_fill(build.outcome, 4 if case == "partial" else 5, .28, True, t, intent=build.intent)
    for i in range(1, 12 if case != "stale" else 3):
        sm.on_spot_tick(90_000 * math.exp(-sign * 15e-4), t + i * NS_PER_SEC)
    a, b = BookTop(.50, .52, 10, 10), BookTop(.48, .50, 10, 10)
    if sign < 0:
        a, b = b, a
    now = t + 11 * NS_PER_SEC
    actions = sm.on_book_update(now, a, b)
    if case in ("partial", "stale"):
        assert not actions
        return
    (lock,) = actions
    assert lock.intent == OrderIntent.TP_LOCK and lock.outcome != build.outcome
    assert lock.shares == 5 and lock.max_price == .50
    assert not sm.on_book_update(now + NS_PER_SEC, a, b)
    sm.on_fill(lock.outcome, 5, .50, True, now + NS_PER_SEC, intent=lock.intent)
    assert sm.check_merge(now + 2 * NS_PER_SEC).matched_shares == 5


@pytest.mark.parametrize("qty,price,fee", [
    (5.581395, .43, .0684), (5.384615, .26, .0518), (6.388889, .18, .04715),
])
@pytest.mark.parametrize("hedge_qty", [2.0, 5.0, 6.5])
def test_v4_overnight_sizes(monkeypatch, qty, price, fee, hedge_qty):
    params = json.loads((CFG_15M_PATH.parent / "btc_15m_convex_rev_v4_live.json").read_text())
    sm = ConvexReversalStateMachine(
        "overnight", 0, 900 * NS_PER_SEC,
        ConvexReversalParams.model_validate(params["convex_reversal"]),
    )
    sm._first_signal_consumed = True
    sm._v4_sigma = 8
    monkeypatch.setattr(sm, "_v4_motion", lambda *args: (True, -1, -1, 0, .25))
    t = 300 * NS_PER_SEC
    sm.on_fill("Down", qty, price, True, t, fee=fee, intent=OrderIntent.BUILD)
    up, dn = BookTop(.49, .50, 10, 10), BookTop(.50, .51, 10, 10)
    t += 11 * NS_PER_SEC
    if price == .43:
        # Five pairs would not recover the entire cost at this quote.
        assert not sm.on_book_update(t, up, dn)
        t += NS_PER_SEC
        up, dn = BookTop(.39, .40, 10, 10), BookTop(.60, .61, 10, 10)
    (lock,) = sm.on_book_update(t, up, dn)
    assert lock.outcome == "Up" and lock.intent == OrderIntent.TP_LOCK
    assert lock.shares == 5 and lock.max_price * 5 <= up.ask * qty
    assert price * qty + fee + 5 * lock.max_price * 1.05 <= 4.75
    assert sm.v4_lock_allowed("Up", 5, lock.max_price)
    assert not sm.v4_lock_allowed("Down", 5, lock.max_price)
    assert not sm.v4_lock_allowed("Up", qty, lock.max_price)
    assert not sm.v4_lock_allowed("Up", 5, lock.max_price + .01)
    sm.on_taker_submitted("hedge", t, 5, lock.intent)
    fill_px = min(up.ask, lock.max_price * 5 / hedge_qty)
    sm.on_fill("Up", hedge_qty, fill_px, True, t, client_order_id="hedge", intent=lock.intent)
    merge = sm.check_merge(t)
    assert merge.matched_shares == min(qty, hedge_qty)
    sm.on_merge_complete(merge.matched_shares)
    assert sm.net_shares == pytest.approx(hedge_qty - qty)
    assert not sm.v4_lock_allowed("Up", 5, lock.max_price)
    assert not sm.on_book_update(t + NS_PER_SEC, up, dn)
