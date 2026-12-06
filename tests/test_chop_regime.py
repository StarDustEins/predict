"""Unit tests for causal ChopRegimeMonitor and dedicated chop-market strategy."""

from __future__ import annotations

import math

from nautilus_trader.model import InstrumentId

from poly_mm.chop_regime import ChopRegimeMonitor
from poly_mm.config import BuyOnlyMMConfig, StrategyParams
from poly_mm.cross_asset import CrossAssetConfirmMonitor
from poly_mm.ma_regime import NS_PER_SEC, OHLCBar
from poly_mm.state_machine import (
    BookTop,
    CancelOrder,
    OrderIntent,
    PlaceMakerBid,
    PlaceTakerBuy,
    WindowStateMachine,
)
from poly_mm.strategy import BuyOnlyFavoriteMMStrategy

_MIN_NS = 60 * NS_PER_SEC


def _make_bars(
    *,
    count: int = 30,
    start_min_idx: int = 1_000_000,
    base_px: float = 100_000.0,
    body_bps: float = 3.0,
    wick_mult: float = 1.2,
    alternating: bool = False,
) -> list[OHLCBar]:
    """Synthesize strictly closed 1m OHLC bars with controlled volatility & wick ratio."""
    bars: list[OHLCBar] = []
    px = base_px
    for i in range(count):
        sign = (1.0 if i % 2 == 0 else -1.0) if alternating else 1.0
        o = px
        body = o * (body_bps / 10_000.0)
        c = o + sign * body
        # Total range = wick_mult * body -> split extra wick symmetrically above/below body
        extra = max(0.0, (wick_mult - 1.0) * body) * 0.5
        hi = max(o, c) + extra
        lo = min(o, c) - extra
        open_ns = (start_min_idx + i) * _MIN_NS
        bars.append(
            OHLCBar(
                open_ns=open_ns,
                close_ns=open_ns + _MIN_NS,
                open=o,
                high=hi,
                low=lo,
                close=c,
            )
        )
        px = c
    return bars


def test_chop_monitor_strictly_causal_tick_promotion() -> None:
    mon = ChopRegimeMonitor(lookback_bars=30, min_bars=10)
    base_min = 1_000_000
    # Feed 9 closed minutes + 1 forming minute -> still unwarmed (9 < 10)
    for m in range(10):
        t0 = (base_min + m) * _MIN_NS
        mon.on_spot_tick(100_000.0, t0 + 1_000_000)
        mon.on_spot_tick(100_050.0, t0 + 30 * NS_PER_SEC)
        mon.on_spot_tick(99_980.0, t0 + 50 * NS_PER_SEC)
    assert mon.closed_bar_count == 9
    assert not mon.warm

    # Advancing into minute 10 promotes minute 9 -> 10 closed bars -> warm
    closed = mon.on_spot_tick(100_010.0, (base_min + 10) * _MIN_NS + 1_000_000)
    assert closed is True
    assert mon.closed_bar_count == 10
    assert mon.warm


def test_chop_monitor_classifies_four_regimes() -> None:
    params = StrategyParams(
        chop_regime_enabled=True,
        chop_wick_ratio_thresh=1.65,
        chop_dead_rv_max_bps=6.0,
        chop_calm_rv_max_bps=4.5,
        chop_dead_pause_build=True,
        chop_wide_risk_mult=0.75,
        chop_wide_overpay_adjust=-0.01,
        chop_wide_min_open_sec=45.0,
    )

    # 1. DEAD_CHOP: high wick (~2.2) + low close-to-close RV (~2 bp/m)
    m_dead = ChopRegimeMonitor(lookback_bars=30, min_bars=10)
    m_dead.seed_bars(_make_bars(count=30, body_bps=1.5, wick_mult=2.2, alternating=True))
    s_dead = m_dead.evaluate(params)
    assert s_dead.ready is True
    assert s_dead.regime == "DEAD_CHOP"
    assert s_dead.wick_ratio >= 2.0
    assert s_dead.rv_1m_bps < 6.0
    assert s_dead.pause_build is True
    assert s_dead.flip_rate_1m > 0.9
    assert "DEAD_CHOP(" in s_dead.format_heartbeat()

    # 2. WIDE_CHOP: high wick (~2.2) + high RV (>= 6 bp/m)
    m_wide = ChopRegimeMonitor(lookback_bars=30, min_bars=10)
    m_wide.seed_bars(_make_bars(count=30, body_bps=8.0, wick_mult=2.2, alternating=True))
    s_wide = m_wide.evaluate(params)
    assert s_wide.regime == "WIDE_CHOP"
    assert s_wide.rv_1m_bps >= 6.0
    assert s_wide.pause_build is False
    assert s_wide.risk_mult == 0.75
    assert s_wide.overpay_adjust == -0.01
    assert s_wide.min_open_sec == 45.0

    # 3. LOW_VOL_CALM: low wick (~1.2) + low RV (< 4.5 bp/m)
    m_calm = ChopRegimeMonitor(lookback_bars=30, min_bars=10)
    m_calm.seed_bars(_make_bars(count=30, body_bps=1.5, wick_mult=1.2, alternating=True))
    s_calm = m_calm.evaluate(params)
    assert s_calm.regime == "LOW_VOL_CALM"
    assert s_calm.pause_build is False

    # 4. TREND_CLEAN: low wick (~1.2) + higher RV (>= 4.5 bp/m)
    m_trend = ChopRegimeMonitor(lookback_bars=30, min_bars=10)
    bars_trend: list[OHLCBar] = []
    px = 100_000.0
    for i in range(30):
        # Mix positive and negative moves with high variance and clean small wicks
        step_bps = 12.0 if i % 3 != 0 else -4.0
        o = px
        c = o * math.exp(step_bps / 10_000.0)
        body = abs(c - o)
        hi = max(o, c) + 0.1 * body
        lo = min(o, c) - 0.1 * body
        open_ns = (1_000_000 + i) * _MIN_NS
        bars_trend.append(OHLCBar(open_ns, open_ns + _MIN_NS, o, hi, lo, c))
        px = c
    m_trend.seed_bars(bars_trend)
    s_trend = m_trend.evaluate(params)
    assert s_trend.regime == "TREND_CLEAN"
    assert s_trend.wick_ratio < 1.35
    assert s_trend.rv_1m_bps >= 4.5
    assert s_trend.pause_build is False


def test_window_rev_rate_computed_on_aligned_5m_windows() -> None:
    mon = ChopRegimeMonitor(lookback_bars=30, min_bars=10)
    # 2 aligned 5m windows starting at minute 1_000_000 (divisible by 5):
    # Window 0: minute 0 goes UP (+10), closes minute 4 DOWN (-20) -> REVERSAL
    # Window 1: minute 0 goes UP (+10), closes minute 4 UP (+30) -> CONTINUATION
    bars: list[OHLCBar] = []
    start_m = 1_000_000
    assert start_m % 5 == 0
    w0_seq = [(100.0, 110.0), (110.0, 105.0), (105.0, 98.0), (98.0, 95.0), (95.0, 90.0)]
    w1_seq = [(90.0, 100.0), (100.0, 105.0), (105.0, 110.0), (110.0, 115.0), (115.0, 120.0)]
    for i, (o, c) in enumerate(w0_seq + w1_seq):
        hi = max(o, c) + 2.0
        lo = min(o, c) - 2.0
        open_ns = (start_m + i) * _MIN_NS
        bars.append(OHLCBar(open_ns, open_ns + _MIN_NS, o, hi, lo, c))
    mon.seed_bars(bars)
    snap = mon.evaluate(StrategyParams(chop_regime_enabled=True))
    assert snap.ready is True
    assert snap.window_rev_rate == 0.5


def test_dead_chop_blocks_build_and_cancels_resting_but_never_blocks_sl() -> None:
    params = StrategyParams(
        clip_shares=5.0,
        max_net_shares=5.0,
        min_open_sec=10.0,
        max_fair_overpay=0.05,
        chop_regime_enabled=True,
        chop_wick_ratio_thresh=1.65,
        chop_dead_rv_max_bps=6.0,
        chop_dead_pause_build=True,
    )
    mon = ChopRegimeMonitor(lookback_bars=30, min_bars=10)
    mon.seed_bars(_make_bars(count=30, body_bps=1.5, wick_mult=2.2, alternating=True))

    start_ns = 1_700_000_000 * NS_PER_SEC
    end_ns = start_ns + 300 * NS_PER_SEC
    sm = WindowStateMachine(
        condition_id="cond-dead-chop",
        window_start_ns=start_ns,
        window_end_ns=end_ns,
        params=params,
        chop_monitor=mon,
    )
    sm.set_spot_open(100_000.0)
    ts = start_ns + 30 * NS_PER_SEC
    sm.on_spot_tick(100_120.0, ts)
    b_up = BookTop(bid=0.65, ask=0.67, bid_size=50.0, ask_size=50.0)
    b_dn = BookTop(bid=0.33, ask=0.35, bid_size=50.0, ask_size=50.0)

    # BUILD must be blocked in DEAD_CHOP
    acts = sm.on_book_update(ts + 1_000_000, b_up, b_dn)
    assert not any(isinstance(a, PlaceMakerBid) for a in acts)
    assert sm.blocked_by_reason.get("chop_dead_stand_down", 0) >= 1

    # Simulate an existing Up position that drops into SL -> SL MUST still fire in DEAD_CHOP!
    sm.on_fill(
        "Up",
        5.0,
        0.70,
        False,
        ts + 2_000_000,
        client_order_id="old-1",
        intent=OrderIntent.BUILD,
    )
    sm.on_spot_tick(99_700.0, ts + 10 * NS_PER_SEC)
    b_up_sl = BookTop(bid=0.25, ask=0.27, bid_size=50.0, ask_size=50.0)
    b_dn_sl = BookTop(bid=0.73, ask=0.75, bid_size=50.0, ask_size=50.0)
    sl_acts = sm.on_book_update(ts + 10 * NS_PER_SEC + 1_000_000, b_up_sl, b_dn_sl)
    assert any(
        isinstance(a, (PlaceMakerBid, PlaceTakerBuy))
        and a.intent in (OrderIntent.SOFT_SL, OrderIntent.HARD_SL)
        and a.outcome == "Down"
        for a in sl_acts
    )


def test_wide_chop_enforces_eth_opposite_and_min_open_delay() -> None:
    params = StrategyParams(
        clip_shares=5.0,
        max_net_shares=5.0,
        min_open_sec=10.0,
        max_fair_overpay=0.05,
        cross_asset_enabled=True,
        cross_asset_block_opposite=False,  # globally off, enabled specifically by WIDE_CHOP!
        chop_regime_enabled=True,
        chop_wick_ratio_thresh=1.65,
        chop_dead_rv_max_bps=6.0,
        chop_wide_min_open_sec=40.0,
        chop_wide_block_eth_opposite=True,
    )
    mon = ChopRegimeMonitor(lookback_bars=30, min_bars=10)
    mon.seed_bars(_make_bars(count=30, body_bps=8.0, wick_mult=2.2, alternating=True))

    ca = CrossAssetConfirmMonitor(lookback_sec=60.0, max_stale_ms=5000)
    start_ns = 1_700_000_000 * NS_PER_SEC
    end_ns = start_ns + 300 * NS_PER_SEC
    ca.update_primary(100_000.0, (start_ns // 1_000_000) - 5_000)
    ca.update_reference(3_000.0, (start_ns // 1_000_000) - 5_000)

    sm = WindowStateMachine(
        condition_id="cond-wide-chop",
        window_start_ns=start_ns,
        window_end_ns=end_ns,
        params=params,
        cross_asset_monitor=ca,
        chop_monitor=mon,
    )
    sm.set_spot_open(100_000.0)
    b_up = BookTop(bid=0.65, ask=0.67, bid_size=50.0, ask_size=50.0)
    b_dn = BookTop(bid=0.33, ask=0.35, bid_size=50.0, ask_size=50.0)

    # At t=25s (< wide_min_open_sec=40s) -> blocked by chop_wide_early_delay
    t25 = start_ns + 25 * NS_PER_SEC
    sm.on_spot_tick(100_120.0, t25)
    ca.update_primary(100_120.0, t25 // 1_000_000)
    ca.update_reference(3_010.0, t25 // 1_000_000)
    acts1 = sm.on_book_update(t25 + 1_000_000, b_up, b_dn)
    assert not any(isinstance(a, PlaceMakerBid) for a in acts1)
    assert sm.blocked_by_reason.get("chop_wide_early_delay", 0) >= 1

    # At t=50s (>= 40s), BTC UP but ETH DOWN -> blocked by eth_opposite via WIDE_CHOP!
    t50 = start_ns + 50 * NS_PER_SEC
    sm.on_spot_tick(100_150.0, t50)
    ca.update_primary(100_150.0, t50 // 1_000_000)
    ca.update_reference(2_990.0, t50 // 1_000_000)
    acts2 = sm.on_book_update(t50 + 1_000_000, b_up, b_dn)
    assert not any(isinstance(a, PlaceMakerBid) for a in acts2)
    assert sm.blocked_by_reason.get("eth_opposite", 0) >= 1

    # ETH flips UP to confirm BTC -> BUILD bid now placed!
    t55 = start_ns + 55 * NS_PER_SEC
    sm.on_spot_tick(100_150.0, t55)
    ca.update_primary(100_150.0, t55 // 1_000_000)
    ca.update_reference(3_020.0, t55 // 1_000_000)
    acts3 = sm.on_book_update(t55 + 1_000_000, b_up, b_dn)
    assert any(isinstance(a, PlaceMakerBid) and a.outcome == "Up" for a in acts3)

    # If chop later flips to DEAD_CHOP while order is resting -> resting BUILD canceled!
    bid_act = next(a for a in acts3 if isinstance(a, PlaceMakerBid))
    sm.on_order_acked(
        "cid-1", bid_act.outcome, bid_act.price, bid_act.size, OrderIntent.BUILD, t55
    )
    mon.seed_bars(
        _make_bars(count=30, start_min_idx=1_000_100, body_bps=1.5, wick_mult=2.2, alternating=True)
    )
    acts4 = sm.on_book_update(t55 + 2 * NS_PER_SEC, b_up, b_dn)
    assert any(isinstance(a, CancelOrder) and a.reason == "chop_dead_stand_down" for a in acts4)


def test_live_heartbeat_includes_chop_telemetry() -> None:
    params = StrategyParams(
        chop_regime_enabled=True,
        session_regime_enabled=True,
    )
    mon = ChopRegimeMonitor(lookback_bars=30, min_bars=10)
    mon.seed_bars(_make_bars(count=30, body_bps=1.5, wick_mult=2.2, alternating=True))
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=InstrumentId.from_str("BTCUSDT.BINANCE"),
        params=params,
        chop_monitor=mon,
    )
    strat = BuyOnlyFavoriteMMStrategy(cfg)
    line = strat.format_live_heartbeat_line(1_700_000_000 * NS_PER_SEC)
    assert "chop=DEAD_CHOP(" in line
    assert "sess=" in line
