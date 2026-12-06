"""Deterministic zero-network unit & integration tests for the causal MA regime system."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from poly_mm.backtest import build_causal_seed_bars_from_1s, run_backtest
from poly_mm.config import StrategyParams, load_params
from poly_mm.ma_regime import (
    NS_PER_MS,
    NS_PER_SEC,
    TF_DURATION_NS,
    MARegimeSnapshot,
    MASpec,
    MultiTimeframeMAEngine,
    OHLCBar,
    Timeframe,
    parse_ma_spec,
)
from poly_mm.ma_warmup import (
    parse_binance_klines,
    warmup_ma_engine_async,
    warmup_ma_engine_sync,
)
from poly_mm.state_machine import (
    BookTop,
    CancelOrder,
    OrderIntent,
    PlaceMakerBid,
    PlaceTakerBuy,
    RequestMerge,
    WindowStateMachine,
)

BASE_TS_SEC = 1_735_689_600  # 2025-01-01T00:00:00Z (aligned to 1h, 15m, 5m, 1m)
BASE_TS_NS = BASE_TS_SEC * NS_PER_SEC


class _StubMAEngine:
    """Deterministic stub returning a fixed MARegimeSnapshot for isolated state-machine tests."""

    def __init__(self, snap: MARegimeSnapshot) -> None:
        self.snap = snap
        self.ticks: list[tuple[float, int]] = []

    def on_spot_tick(self, price: float, ts_ns: int) -> bool:
        self.ticks.append((price, ts_ns))
        return False

    def snapshot(self, spot: float | None = None, ts_ns: int | None = None) -> MARegimeSnapshot:
        return self.snap


def _make_snapshot(
    *,
    spot: float = 95_000.0,
    ts_ns: int = BASE_TS_NS + 120 * NS_PER_SEC,
    warm: bool = True,
    atr_1m: float = 100.0,
    nearest_resistance_atr: float | None = None,
    nearest_resistance_label: str | None = None,
    resistance_confluence_count: int = 0,
    nearest_support_atr: float | None = None,
    nearest_support_label: str | None = None,
    support_confluence_count: int = 0,
    ma5_1m_stretch_atr: float | None = 0.0,
    ma5_5m_stretch_atr: float | None = 0.0,
    is_ma_chop: bool = False,
    ribbon_width_atr: float | None = 1.5,
    anchor_dist_atr: float | None = 1.0,
    cross_count_15m: int = 0,
    range_15m_ratio: float | None = 1.8,
) -> MARegimeSnapshot:
    res_px = (
        spot + nearest_resistance_atr * atr_1m if nearest_resistance_atr is not None else None
    )
    res_bps = (
        (nearest_resistance_atr * atr_1m / spot) * 10_000.0
        if nearest_resistance_atr is not None
        else None
    )
    sup_px = spot - nearest_support_atr * atr_1m if nearest_support_atr is not None else None
    sup_bps = (
        (nearest_support_atr * atr_1m / spot) * 10_000.0
        if nearest_support_atr is not None
        else None
    )
    return MARegimeSnapshot(
        spot=spot,
        ts_ns=ts_ns,
        warm=warm,
        atr_1m=atr_1m,
        atr_1m_bps=(atr_1m / spot) * 10_000.0,
        atr_ready=warm,
        nearest_resistance_atr=nearest_resistance_atr,
        nearest_resistance_bps=res_bps,
        nearest_resistance_label=nearest_resistance_label,
        nearest_resistance_price=res_px,
        resistance_confluence_count=resistance_confluence_count,
        nearest_support_atr=nearest_support_atr,
        nearest_support_bps=sup_bps,
        nearest_support_label=nearest_support_label,
        nearest_support_price=sup_px,
        support_confluence_count=support_confluence_count,
        ma5_1m_stretch_atr=ma5_1m_stretch_atr,
        ma5_5m_stretch_atr=ma5_5m_stretch_atr,
        is_ma_chop=is_ma_chop,
        ribbon_width_atr=ribbon_width_atr,
        anchor_dist_atr=anchor_dist_atr,
        cross_count_15m=cross_count_15m,
        range_15m_ratio=range_15m_ratio,
        bars_by_tf={"1m": 300 if warm else 5, "5m": 300, "15m": 300, "1h": 300},
        ready_wall_count=10 if warm else 0,
        total_wall_count=10,
    )


def _make_bar(tf: Timeframe, idx: int, o: float, h: float, lo: float, c: float) -> OHLCBar:
    tf_ns = TF_DURATION_NS[tf]
    open_ns = BASE_TS_NS + idx * tf_ns
    return OHLCBar(open_ns=open_ns, close_ns=open_ns + tf_ns, open=o, high=h, low=lo, close=c)


# ======================================================================
# Group A — Bar Builder & Strict Causality
# ======================================================================


def test_ohlc_bar_boundaries_and_closed_only_causality() -> None:
    engine = MultiTimeframeMAEngine(specs=[MASpec("1m", "sma", 5), MASpec("5m", "sma", 2)])

    # Stream 00:00..00:59.999 -> 1m bar [00:00, 01:00) must NOT be closed yet
    for sec in range(60):
        px = 100.0 + sec * 0.1
        closed = engine.on_spot_tick(px, BASE_TS_NS + sec * NS_PER_SEC)
        assert not closed
    assert not engine.on_spot_tick(106.0, BASE_TS_NS + 59 * NS_PER_SEC + 999 * NS_PER_MS)
    assert engine.snapshot().bars_by_tf["1m"] == 0
    assert engine.snapshot().bars_by_tf["5m"] == 0

    # Tick at exact 01:00.000 closes [00:00, 01:00) with close=106.0 and opens new bar at 200.0
    assert engine.on_spot_tick(200.0, BASE_TS_NS + 60 * NS_PER_SEC)
    bars_1m = engine.closed_bars_by_tf()["1m"]
    assert len(bars_1m) == 1
    assert bars_1m[0].open_ns == BASE_TS_NS
    assert bars_1m[0].close_ns == BASE_TS_NS + 60 * NS_PER_SEC
    assert bars_1m[0].open == pytest.approx(100.0)
    assert bars_1m[0].high == pytest.approx(106.0)
    assert bars_1m[0].low == pytest.approx(100.0)
    assert bars_1m[0].close == pytest.approx(106.0)
    assert engine._tf_states["1m"].live_bar is not None
    assert engine._tf_states["1m"].live_bar.open == pytest.approx(200.0)

    # Advance through 04:59.999 -> 5m bar [00:00, 05:00) must NOT be closed yet
    for minute in range(1, 5):
        engine.on_spot_tick(200.0 + minute, BASE_TS_NS + minute * 60 * NS_PER_SEC + 30 * NS_PER_SEC)
    engine.on_spot_tick(205.0, BASE_TS_NS + 299 * NS_PER_SEC + 999 * NS_PER_MS)
    assert engine.snapshot().bars_by_tf["5m"] == 0

    # Exact 05:00.000 closes [00:00, 05:00)
    assert engine.on_spot_tick(300.0, BASE_TS_NS + 300 * NS_PER_SEC)
    bars_5m = engine.closed_bars_by_tf()["5m"]
    assert len(bars_5m) == 1
    assert bars_5m[0].open_ns == BASE_TS_NS
    assert bars_5m[0].close_ns == BASE_TS_NS + 300 * NS_PER_SEC
    assert bars_5m[0].close == pytest.approx(205.0)


def test_seed_klines_rejects_open_future_and_out_of_order_bars() -> None:
    engine = MultiTimeframeMAEngine(specs=[MASpec("1m", "sma", 3)])
    b0 = _make_bar("1m", 0, 100.0, 102.0, 99.0, 101.0)
    b1 = _make_bar("1m", 1, 101.0, 103.0, 100.0, 102.0)
    b2 = _make_bar("1m", 2, 102.0, 104.0, 101.0, 103.0)
    # b3 closes at minute 4 -> future when now_ns is minute 3 + 30s
    b3_open = _make_bar("1m", 3, 103.0, 105.0, 102.0, 104.0)
    now_ns = BASE_TS_NS + 3 * 60 * NS_PER_SEC + 30 * NS_PER_SEC

    # Include duplicate b1 and out-of-order b0 after b2
    accepted = engine.seed_klines("1m", [b0, b1, b1, b2, b0, b3_open], now_ns=now_ns)
    assert accepted == 3
    assert engine.snapshot().bars_by_tf["1m"] == 3
    assert engine._tf_states["1m"].get_value("sma", 3) == pytest.approx(
        (101.0 + 102.0 + 103.0) / 3.0
    )

    # parse_binance_klines strictly drops Binance's open final candle (close_time_ms >= now_ms)
    base_ms = BASE_TS_SEC * 1000
    now_ms = base_ms + 2 * 60_000 + 15_000
    raw_rows = [
        [base_ms, "100", "102", "99", "101", "10", base_ms + 59_999],
        [base_ms + 60_000, "101", "103", "100", "102", "10", base_ms + 119_999],
        # Open forming bar: close_time_ms = base_ms + 179_999 > now_ms
        [base_ms + 120_000, "102", "105", "101", "104", "5", base_ms + 179_999],
    ]
    parsed = parse_binance_klines(raw_rows, "1m", now_ms=now_ms)
    assert len(parsed) == 2
    assert parsed[-1].close_ns <= now_ms * NS_PER_MS


def test_seeded_vs_live_tick_bit_for_bit_parity() -> None:
    specs = [
        MASpec("1m", "ema", 20),
        MASpec("5m", "ema", 20),
        MASpec("5m", "sma", 30),
        MASpec("15m", "ema", 10),
        MASpec("1h", "sma", 3),
    ]
    engine_live = MultiTimeframeMAEngine(specs=specs, max_bars=300)
    engine_seed = MultiTimeframeMAEngine(specs=specs, max_bars=300)

    # Generate 250 minutes of deterministic synthetic ticks (every 10s -> 1,500 ticks)
    ticks: list[tuple[int, float]] = []
    for sec in range(0, 250 * 60 + 10, 10):
        px = 95_000.0 + 120.0 * math.sin(sec / 180.0) + 0.08 * sec + 15.0 * math.cos(sec / 23.0)
        ticks.append((BASE_TS_SEC + sec, px))

    for ts_sec, px in ticks:
        engine_live.on_spot_tick(px, ts_sec * NS_PER_SEC)

    # Seed first 240 minutes via build_causal_seed_bars_from_1s, then stream final 10 mins live
    cutoff_sec = BASE_TS_SEC + 240 * 60
    cutoff_ns = cutoff_sec * NS_PER_SEC
    seed_bars = build_causal_seed_bars_from_1s(ticks, cutoff_ns)
    for tf in ("1m", "5m", "15m", "1h"):
        engine_seed.seed_klines(tf, seed_bars[tf], now_ns=cutoff_ns)
    engine_seed.seed_partial_htf_from_1m(cutoff_ns)

    for ts_sec, px in ticks:
        if ts_sec >= cutoff_sec:
            engine_seed.on_spot_tick(px, ts_sec * NS_PER_SEC)

    s_live = engine_live.snapshot()
    s_seed = engine_seed.snapshot()

    assert s_live.warm and s_seed.warm
    assert s_live.bars_by_tf == s_seed.bars_by_tf
    assert s_live.atr_1m == pytest.approx(s_seed.atr_1m, abs=1e-10)
    assert s_live.nearest_resistance_price == pytest.approx(
        s_seed.nearest_resistance_price, abs=1e-10
    )
    assert s_live.nearest_support_price == pytest.approx(s_seed.nearest_support_price, abs=1e-10)
    assert s_live.ma5_1m_stretch_atr == pytest.approx(s_seed.ma5_1m_stretch_atr, abs=1e-10)
    assert s_live.ma5_5m_stretch_atr == pytest.approx(s_seed.ma5_5m_stretch_atr, abs=1e-10)
    assert s_live.is_ma_chop == s_seed.is_ma_chop
    assert s_live.cross_count_15m == s_seed.cross_count_15m


def test_idempotent_duplicate_spot_tick_and_bounded_memory() -> None:
    engine = MultiTimeframeMAEngine(
        specs=[MASpec("1m", "sma", 50), MASpec("5m", "sma", 20)],
        max_bars=300,
    )

    # Stream 1,000 minutes, replaying every tick twice (simulating strategy + state machine)
    for minute in range(1_001):
        ts_ns = BASE_TS_NS + minute * 60 * NS_PER_SEC
        px = 90_000.0 + (minute % 37) * 5.25 + minute * 0.13
        engine.on_spot_tick(px, ts_ns)
        # Duplicate tick must be an O(1) idempotent no-op
        assert engine.on_spot_tick(px, ts_ns) is False
        # Out-of-order older tick must be ignored
        assert engine.on_spot_tick(px - 10.0, ts_ns - NS_PER_SEC) is False

    snap = engine.snapshot()
    for tf, count in snap.bars_by_tf.items():
        assert count <= 300, f"{tf} exceeded bounded max_bars=300: {count}"
    assert snap.bars_by_tf["1m"] == 300

    # Verify incremental SMA matches naive sum(last_50) / 50 within 1e-9 (zero float drift)
    bars_1m = engine.closed_bars_by_tf()["1m"]
    naive_sma50 = sum(b.close for b in bars_1m[-50:]) / 50.0
    inc_sma50 = engine._tf_states["1m"].get_value("sma", 50)
    assert inc_sma50 is not None
    assert inc_sma50 == pytest.approx(naive_sma50, abs=1e-9)


# ======================================================================
# Group B — Indicator Math, Walls, Stretch & Chop
# ======================================================================


def test_wilder_atr14_and_flat_price_floor() -> None:
    engine = MultiTimeframeMAEngine(specs=[MASpec("1m", "sma", 20)], atr_period=14)
    bars: list[OHLCBar] = []
    # Hand-calculated 15 bars: bar 0..13 have TR=10, bar 14 has gap up -> TR=24
    prev_c: float | None = None
    trs: list[float] = []
    for i in range(15):
        if i < 14:
            o = 1000.0 + i
            h = o + 6.0
            lo = o - 4.0
            c = o + 1.0
        else:
            # Gap up so |H - prev_c| = 24
            o = 1030.0
            h = 1038.0
            lo = 1028.0
            c = 1032.0
        bar = _make_bar("1m", i, o, h, lo, c)
        bars.append(bar)
        tr = (h - lo) if prev_c is None else max(h - lo, abs(h - prev_c), abs(lo - prev_c))
        trs.append(tr)
        prev_c = c

    engine.seed_klines("1m", bars[:14])
    seed_atr = sum(trs[:14]) / 14.0
    assert engine.snapshot(spot=1020.0).atr_ready
    assert engine.snapshot(spot=1020.0).atr_1m == pytest.approx(seed_atr, abs=1e-10)

    engine.seed_klines("1m", bars[14:])
    expected_atr15 = (13.0 * seed_atr + trs[14]) / 14.0
    assert engine.snapshot(spot=1032.0).atr_1m == pytest.approx(expected_atr15, abs=1e-10)

    # Flat constant price hits atr_floor = spot * 1e-4 with zero NaN/Inf/ZeroDivisionError
    flat_engine = MultiTimeframeMAEngine(specs=[MASpec("1m", "sma", 5)], min_warmup_1m_bars=15)
    flat_bars = [_make_bar("1m", i, 50_000.0, 50_000.0, 50_000.0, 50_000.0) for i in range(25)]
    flat_engine.seed_klines("1m", flat_bars)
    flat_snap = flat_engine.snapshot(spot=50_000.0)
    assert flat_snap.warm
    assert flat_snap.atr_1m == pytest.approx(5.0, abs=1e-9)
    assert math.isfinite(flat_snap.atr_1m_bps)
    assert flat_snap.ma5_1m_stretch_atr == pytest.approx(0.0)


def test_wall_detection_confluence_and_symmetric_up_down_mirror() -> None:
    specs = [
        MASpec("1m", "ema", 20, is_wall=True),
        MASpec("5m", "sma", 20, is_wall=True),
        MASpec("15m", "ema", 20, is_wall=True),
        MASpec("1m", "sma", 5, is_wall=False),  # Stretch gauge must NOT act as wall
    ]
    engine = MultiTimeframeMAEngine(specs=specs, confluence_band_atr=0.50, min_warmup_1m_bars=20)
    # Seed 1m, 5m, 15m bars around 100_000 with ATR14 = 100 (H-L = 100)
    bars_1m = [_make_bar("1m", i, 100_000.0, 100_050.0, 99_950.0, 100_000.0) for i in range(25)]
    bars_5m = [_make_bar("5m", i, 100_010.0, 100_060.0, 99_960.0, 100_010.0) for i in range(25)]
    bars_15m = [_make_bar("15m", i, 100_020.0, 100_070.0, 99_970.0, 100_020.0) for i in range(25)]
    engine.seed_klines("1m", bars_1m)
    engine.seed_klines("5m", bars_5m)
    engine.seed_klines("15m", bars_15m)

    # Spot at 99_970 -> 3 resistance walls at 100_000 (+0.30A), 100_010 (+0.40A), 100_020 (+0.50A)
    snap_below = engine.snapshot(spot=99_970.0)
    assert snap_below.warm
    assert snap_below.nearest_resistance_atr == pytest.approx(0.30, abs=1e-6)
    assert snap_below.resistance_confluence_count == 3
    assert snap_below.nearest_support_atr is None

    params = StrategyParams(
        ma_enabled=True,
        ma_wall_block_atr=0.45,
        ma_wall_confluence_min_count=2,
        ma_wall_confluence_block_atr=0.75,
        ma_wall_caution_atr=1.10,
        ma_open_air_atr=1.25,
        ma_tailwind_support_atr=0.40,
        ma_tailwind_overpay_bonus=0.01,
    )

    # Up favorite blocked by resistance wall; Down favorite sees open air + tailwind resistance
    dec_up = snap_below.evaluate_entry("Up", 99_970.0, False, params)
    assert not dec_up.allow
    assert dec_up.block_reason == "ma_wall_resistance"

    dec_dn = snap_below.evaluate_entry("Down", 99_970.0, False, params)
    assert dec_dn.allow
    assert dec_dn.overpay_adjust == pytest.approx(0.01)

    # Mirror: Spot at 100_050 -> 3 support walls below at 100_020 (-0.30A), 100_010, 100_000
    snap_above = engine.snapshot(spot=100_050.0)
    assert snap_above.nearest_support_atr == pytest.approx(0.30, abs=1e-6)
    assert snap_above.support_confluence_count == 3
    assert snap_above.nearest_resistance_atr is None

    dec_dn_blk = snap_above.evaluate_entry("Down", 100_050.0, False, params)
    assert not dec_dn_blk.allow
    assert dec_dn_blk.block_reason == "ma_wall_support"

    dec_up_tw = snap_above.evaluate_entry("Up", 100_050.0, False, params)
    assert dec_up_tw.allow
    assert dec_up_tw.overpay_adjust == pytest.approx(0.01)

    # Verify MA5 right next to spot does NOT act as wall when is_wall=False
    no_wall_engine = MultiTimeframeMAEngine(
        specs=[MASpec("1m", "sma", 5, is_wall=False)],
        min_warmup_1m_bars=20,
    )
    no_wall_engine.seed_klines("1m", bars_1m)
    no_wall_snap = no_wall_engine.snapshot(spot=99_999.0)
    assert no_wall_snap.warm
    assert no_wall_snap.nearest_resistance_atr is None
    assert no_wall_snap.evaluate_entry("Up", 99_999.0, False, params).allow


def test_wall_caution_zone_single_clip_and_cap_add() -> None:
    snap = _make_snapshot(
        nearest_resistance_atr=0.85,
        nearest_resistance_label="5m_MA99",
        resistance_confluence_count=1,
    )
    params_cap = StrategyParams(
        ma_enabled=True,
        ma_wall_block_atr=0.45,
        ma_wall_caution_atr=1.10,
        ma_caution_overpay_penalty=0.01,
        ma_wall_caution_cap_single_clip=True,
    )

    dec_flat = snap.evaluate_entry("Up", 95_000.0, False, params_cap)
    assert dec_flat.allow
    assert dec_flat.cap_single_clip is True
    assert dec_flat.overpay_adjust == pytest.approx(-0.01)

    dec_inv = snap.evaluate_entry("Up", 95_000.0, True, params_cap)
    assert not dec_inv.allow
    assert dec_inv.block_reason == "ma_wall_cap_add"
    assert dec_inv.cap_single_clip is True


def test_wall_soft_penalty_a1b_without_single_clip_cap() -> None:
    """Module 3 (A1b): soft penalty applies cleanly without blocking ADD when cap is False."""
    snap = _make_snapshot(
        nearest_resistance_atr=0.50,
        nearest_resistance_label="5m_EMA50",
        resistance_confluence_count=1,
    )
    params_tier2 = StrategyParams(
        ma_enabled=True,
        ma_wall_block_atr=0.0,
        ma_wall_caution_atr=0.60,
        ma_caution_overpay_penalty=0.04,
        ma_wall_caution_cap_single_clip=False,
    )

    dec_flat = snap.evaluate_entry("Up", 95_000.0, False, params_tier2)
    assert dec_flat.allow
    assert dec_flat.cap_single_clip is False
    assert dec_flat.overpay_adjust == pytest.approx(-0.04)

    dec_add = snap.evaluate_entry("Up", 95_000.0, True, params_tier2)
    assert dec_add.allow
    assert dec_add.cap_single_clip is False
    assert dec_add.overpay_adjust == pytest.approx(-0.04)


def test_ma5_stretch_guard_directional_and_vol_gated() -> None:
    params = StrategyParams(
        ma_enabled=True,
        ma5_1m_max_stretch_atr=1.80,
        ma5_5m_max_stretch_atr=2.50,
        ma5_stretch_min_sigma_1m_bps=15.0,
    )

    # Spot +2.1 ATR above 1m_MA5 -> Up blocked (chasing), Down allowed (pullback)
    snap_up_stretch = _make_snapshot(ma5_1m_stretch_atr=2.10, ma5_5m_stretch_atr=0.50)
    dec_up = snap_up_stretch.evaluate_entry("Up", 95_000.0, False, params, sigma_1m_bps=20.0)
    assert not dec_up.allow
    assert dec_up.block_reason == "ma5_overextended"

    dec_dn = snap_up_stretch.evaluate_entry("Down", 95_000.0, False, params, sigma_1m_bps=20.0)
    assert dec_dn.allow

    # Spot -2.6 ATR below 5m_MA5 -> Down blocked when sigma >= 15bp, bypassed when sigma < 15bp
    snap_dn_stretch = _make_snapshot(ma5_1m_stretch_atr=-0.80, ma5_5m_stretch_atr=-2.60)
    dec_high_vol = snap_dn_stretch.evaluate_entry(
        "Down", 95_000.0, False, params, sigma_1m_bps=15.0
    )
    assert not dec_high_vol.allow
    assert dec_high_vol.block_reason == "ma5_overextended"

    dec_calm_vol = snap_dn_stretch.evaluate_entry(
        "Down", 95_000.0, False, params, sigma_1m_bps=12.0
    )
    assert dec_calm_vol.allow


def test_ma_chop_filter_blocks_glued_whipsaw_allows_trend_pullback() -> None:
    params_chop = StrategyParams(ma_enabled=True, ma_chop_enabled=True)

    # 1. Glued sideways whipsaw crossing 1m_EMA20 repeatedly with tight ribbon & compressed range
    eng_chop = MultiTimeframeMAEngine(specs=[MASpec("1m", "ema", 20)], min_warmup_1m_bars=20)
    chop_bars: list[OHLCBar] = []
    for i in range(60):
        # Alternate slightly above/below 95_000 with ATR ~ 40
        offset = 12.0 if (i % 2 == 0) else -12.0
        c = 95_000.0 + offset
        chop_bars.append(_make_bar("1m", i, 95_000.0, c + 20.0, c - 20.0, c))
    eng_chop.seed_klines("1m", chop_bars)
    snap_chop = eng_chop.snapshot(spot=95_002.0)
    assert snap_chop.warm
    assert snap_chop.cross_count_15m >= 3
    assert snap_chop.is_ma_chop is True
    dec_chop = snap_chop.evaluate_entry("Up", 95_002.0, False, params_chop)
    assert not dec_chop.allow
    assert dec_chop.block_reason == "ma_chop_hugging"

    # 2. Strong uptrend with single pullback touching 1m_EMA20 (wide ribbon, 0 crosses)
    eng_trend = MultiTimeframeMAEngine(specs=[MASpec("1m", "ema", 20)], min_warmup_1m_bars=20)
    trend_bars: list[OHLCBar] = []
    for i in range(60):
        c = 90_000.0 + i * 100.0
        trend_bars.append(_make_bar("1m", i, c - 40.0, c + 30.0, c - 50.0, c))
    eng_trend.seed_klines("1m", trend_bars)
    ema20 = eng_trend._tf_states["1m"].get_value("ema", 20)
    assert ema20 is not None
    snap_pullback = eng_trend.snapshot(spot=ema20)
    assert snap_pullback.warm
    assert snap_pullback.cross_count_15m == 0
    assert snap_pullback.is_ma_chop is False
    assert snap_pullback.evaluate_entry("Up", ema20, False, params_chop).allow


# ======================================================================
# Group C — State Machine, A4b Wall-Touch SL, Warmup & Buy-Only Safety
# ======================================================================


def test_unwarmed_engine_degrades_to_baseline() -> None:
    base_params = StrategyParams(
        ma_enabled=False,
        max_fair_overpay=0.05,
        early_ramp_sec=0.0,
    )
    ma_params = base_params.model_copy(
        update={
            "ma_enabled": True,
            "ma_wall_block_atr": 0.50,
            "ma_chop_enabled": True,
        }
    )

    cold_engine = MultiTimeframeMAEngine.from_params(ma_params)
    # Seed only 5 bars (< min_warmup_1m_bars=20)
    cold_engine.seed_klines(
        "1m",
        [_make_bar("1m", i, 95_000.0, 95_020.0, 94_980.0, 95_000.0) for i in range(5)],
    )
    assert not cold_engine.snapshot(95_000.0).warm

    start_ns = BASE_TS_NS + 10 * 60 * NS_PER_SEC
    end_ns = start_ns + 300 * NS_PER_SEC
    eval_ns = start_ns + 30 * NS_PER_SEC

    sm_base = WindowStateMachine("0xbase", start_ns, end_ns, base_params)
    sm_cold = WindowStateMachine("0xcold", start_ns, end_ns, ma_params, ma_engine=cold_engine)

    sm_base.set_spot_open(95_000.0)
    sm_cold.set_spot_open(95_000.0)
    sm_base.on_spot_tick(95_120.0, eval_ns)
    sm_cold.on_spot_tick(95_120.0, eval_ns)

    book_up = BookTop(bid=0.64, ask=0.66)
    book_dn = BookTop(bid=0.34, ask=0.36)
    act_base = sm_base.on_book_update(eval_ns, book_up, book_dn)
    act_cold = sm_cold.on_book_update(eval_ns, book_up, book_dn)

    assert len(act_base) == 1 and isinstance(act_base[0], PlaceMakerBid)
    assert act_cold == act_base


def test_warmup_http_failure_never_raises(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def _failing_get(self: Any, url: str, *args: Any, **kwargs: Any) -> Any:
        if "api.binance.com" in url:
            return httpx.Response(451, request=httpx.Request("GET", url))
        raise httpx.ConnectTimeout("simulated timeout")

    async def _failing_async_get(self: Any, url: str, *args: Any, **kwargs: Any) -> Any:
        if "api.binance.com" in url:
            return httpx.Response(451, request=httpx.Request("GET", url))
        raise httpx.ConnectTimeout("simulated async timeout")

    monkeypatch.setattr(httpx.Client, "get", _failing_get)
    monkeypatch.setattr(httpx.AsyncClient, "get", _failing_async_get)

    logger = logging.getLogger("test_ma_warmup")

    engine_sync = MultiTimeframeMAEngine()
    with caplog.at_level(logging.WARNING, logger="test_ma_warmup"):
        report_sync = warmup_ma_engine_sync(engine_sync, "BTC", logger=logger)
    assert report_sync.warm is False
    assert not report_sync.ok
    assert len(report_sync.errors) == 4
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1

    caplog.clear()
    engine_async = MultiTimeframeMAEngine()
    import asyncio

    with caplog.at_level(logging.WARNING, logger="test_ma_warmup"):
        report_async = asyncio.run(warmup_ma_engine_async(engine_async, "BTC", logger=logger))
    assert report_async.warm is False
    assert not report_async.ok
    assert len(report_async.errors) == 4
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1


def test_ma_blocks_never_impede_tp_lock_soft_sl_hard_sl_or_merge() -> None:
    params = StrategyParams(
        ma_enabled=True,
        ma_chop_enabled=True,
        ma_wall_block_atr=0.80,
        ma_wall_caution_atr=1.10,
        min_merge_shares=5.0,
        clip_shares=5.0,
        max_net_shares=10.0,
    )
    blocking_snap = _make_snapshot(
        nearest_resistance_atr=0.20,
        nearest_resistance_label="5m_EMA50",
        resistance_confluence_count=2,
        is_ma_chop=True,
        cross_count_15m=5,
        ribbon_width_atr=0.30,
        range_15m_ratio=0.80,
    )
    assert not blocking_snap.evaluate_entry("Up", 95_000.0, True, params).allow

    start_ns = BASE_TS_NS
    end_ns = start_ns + 300 * NS_PER_SEC
    t1 = start_ns + 40 * NS_PER_SEC

    # 1. TP_LOCK still emits PlaceMakerBid(Down, TP_LOCK)
    sm_tp = WindowStateMachine(
        "0xtp", start_ns, end_ns, params, ma_engine=_StubMAEngine(blocking_snap)
    )
    sm_tp.set_spot_open(95_000.0)
    sm_tp.on_spot_tick(95_400.0, t1)
    sm_tp.on_fill("Up", 5.0, 0.70, False, t1)
    actions_tp = sm_tp.on_book_update(t1 + NS_PER_SEC, BookTop(0.94, 0.96), BookTop(0.04, 0.06))
    assert any(
        isinstance(a, PlaceMakerBid) and a.outcome == "Down" and a.intent == OrderIntent.TP_LOCK
        for a in actions_tp
    )

    # 2. SOFT_SL still emits PlaceMakerBid(Down, SOFT_SL)
    sm_ssl = WindowStateMachine(
        "0xssl", start_ns, end_ns, params, ma_engine=_StubMAEngine(blocking_snap)
    )
    sm_ssl.set_spot_open(95_000.0)
    sm_ssl.on_spot_tick(94_750.0, t1)
    sm_ssl.on_fill("Up", 5.0, 0.65, False, t1)
    actions_ssl = sm_ssl.on_book_update(t1 + NS_PER_SEC, BookTop(0.32, 0.34), BookTop(0.66, 0.68))
    assert any(
        isinstance(a, PlaceMakerBid) and a.outcome == "Down" and a.intent == OrderIntent.SOFT_SL
        for a in actions_ssl
    )

    # 3. HARD_SL still emits PlaceTakerBuy(Down, HARD_SL)
    sm_hsl = WindowStateMachine(
        "0xhsl", start_ns, end_ns, params, ma_engine=_StubMAEngine(blocking_snap)
    )
    sm_hsl.set_spot_open(95_000.0)
    sm_hsl.on_spot_tick(94_550.0, t1)
    sm_hsl.on_fill("Up", 5.0, 0.70, False, t1)
    actions_hsl = sm_hsl.on_book_update(t1 + NS_PER_SEC, BookTop(0.24, 0.26), BookTop(0.74, 0.76))
    assert any(
        isinstance(a, PlaceTakerBuy) and a.outcome == "Down" and a.intent == OrderIntent.HARD_SL
        for a in actions_hsl
    )

    # 4. RequestMerge still fires for matched shares
    sm_m = WindowStateMachine(
        "0xm", start_ns, end_ns, params, ma_engine=_StubMAEngine(blocking_snap)
    )
    sm_m.set_spot_open(95_000.0)
    sm_m.on_spot_tick(95_000.0, t1)
    sm_m.on_fill("Up", 5.0, 0.60, False, t1)
    sm_m.on_fill("Down", 5.0, 0.30, False, t1 + 100 * NS_PER_MS)
    actions_m = sm_m.on_book_update(t1 + NS_PER_SEC, BookTop(0.60, 0.62), BookTop(0.38, 0.40))
    assert any(isinstance(a, RequestMerge) for a in actions_m)

    # 5. Cancel-on-Move 500ms shock still emits CancelOrder
    sm_com = WindowStateMachine(
        "0xcom", start_ns, end_ns, params, ma_engine=_StubMAEngine(blocking_snap)
    )
    sm_com.set_spot_open(95_000.0)
    sm_com.on_spot_tick(95_100.0, t1)
    sm_com.on_order_acked("O-1", "Up", 0.60, 5.0, OrderIntent.BUILD, t1)
    # 500ms drop of ~10 bps (> 3.5 bps shock threshold)
    actions_com = sm_com.on_spot_tick(95_000.0, t1 + 300 * NS_PER_MS)
    assert any(
        isinstance(a, CancelOrder) and a.reason == "cancel_on_move_500ms" for a in actions_com
    )


def test_a4b_wall_touch_sl_tightening_and_reset() -> None:
    """Module 1 (A4b): opposing wall touch tightens Soft SL and Hard SL and resets cleanly."""
    params = load_params("config/btc_5m_36u_ma_tier1.json")
    assert params.soft_sl_opp_price == pytest.approx(0.74)
    assert params.soft_sl_loss_cents == pytest.approx(0.34)
    assert params.hard_sl_opp_price == pytest.approx(0.78)
    assert params.hard_sl_loss_cents == pytest.approx(0.42)
    assert params.ma_wall_sl_touch_atr == pytest.approx(0.60)
    assert params.ma_wall_sl_tighten == pytest.approx(0.06)

    start_ns = BASE_TS_NS
    end_ns = start_ns + 300 * NS_PER_SEC
    t1 = start_ns + 40 * NS_PER_SEC

    # Start with NO wall nearby -> normal SL thresholds (74/34 & 78/42)
    stub = _StubMAEngine(
        _make_snapshot(nearest_resistance_atr=2.0, nearest_resistance_label="5m_EMA50")
    )
    sm = WindowStateMachine("0xa4b", start_ns, end_ns, params, ma_engine=stub)
    sm.set_spot_open(95_000.0)
    sm.on_spot_tick(95_100.0, t1)
    sm.on_fill("Up", 5.0, 0.62, False, t1)
    assert sm.ma_wall_sl_activations == 0

    # Reverse spot strongly so Down fair >= 0.72; Down bid=0.69 (loss=0.31 < 0.34, bid < 0.74)
    # Without wall touch: neither Soft SL nor Hard SL should fire
    t2 = t1 + 20 * NS_PER_SEC
    sm.on_spot_tick(94_300.0, t2)
    act_no_touch = sm.on_book_update(t2, BookTop(0.29, 0.31), BookTop(0.69, 0.71))
    assert not any(
        isinstance(a, (PlaceMakerBid, PlaceTakerBuy))
        and a.intent in (OrderIntent.SOFT_SL, OrderIntent.HARD_SL)
        for a in act_no_touch
    )

    # Now price touches opposing resistance wall (0.50 ATR <= 0.60 ATR) while holding Up
    t3 = t2 + 5 * NS_PER_SEC
    stub.snap = _make_snapshot(nearest_resistance_atr=0.50, nearest_resistance_label="5m_EMA50")
    sm.on_spot_tick(94_300.0, t3)
    assert sm.ma_wall_sl_activations == 1
    assert sm.pricing_snapshot()["ma_wall_sl_active"] is True

    # Wall recedes, yet touch stays armed for this position -> Soft SL fires at 69/31 (>= 68/28)
    t4 = t3 + 2 * NS_PER_SEC
    stub.snap = _make_snapshot(nearest_resistance_atr=1.80, nearest_resistance_label="5m_EMA50")
    act_soft = sm.on_book_update(t4, BookTop(0.29, 0.31), BookTop(0.69, 0.71))
    assert any(
        isinstance(a, PlaceMakerBid) and a.outcome == "Down" and a.intent == OrderIntent.SOFT_SL
        for a in act_soft
    )

    # Hard SL tightens 78/42 -> 72/36: Down ask=0.74 (eff~0.7496, loss~0.3696 >= 0.36 & ask >= 0.72)
    t5 = t4 + 2 * NS_PER_SEC
    act_hard = sm.on_book_update(t5, BookTop(0.24, 0.26), BookTop(0.72, 0.74))
    assert any(
        isinstance(a, PlaceTakerBuy) and a.outcome == "Down" and a.intent == OrderIntent.HARD_SL
        for a in act_hard
    )

    # Filling opposite side flattens inventory -> _ma_wall_touched_side resets to None
    sm.on_fill("Down", 5.0, 0.74, True, t5 + NS_PER_SEC, intent=OrderIntent.HARD_SL)
    assert sm.dominant_side is None
    assert sm._ma_wall_touched_side is None
    assert sm.pricing_snapshot()["ma_wall_sl_active"] is False

    # Flipping directly to Down resets wall touch and only re-arms when Down touches SUPPORT
    sm.on_fill("Down", 5.0, 0.70, False, t5 + 2 * NS_PER_SEC)
    assert sm.dominant_side == "Down"
    assert sm._ma_wall_touched_side is None
    stub.snap = _make_snapshot(nearest_support_atr=0.45, nearest_support_label="15m_EMA20")
    sm.on_spot_tick(94_600.0, t5 + 3 * NS_PER_SEC)
    assert sm._ma_wall_touched_side == "Down"
    assert sm.ma_wall_sl_activations == 2


def test_state_machine_caution_cap_overpay_penalty_and_tailwind_no_self_cancel() -> None:
    start_ns = BASE_TS_NS
    end_ns = start_ns + 300 * NS_PER_SEC
    t1 = start_ns + 80 * NS_PER_SEC

    # 1. Caution single-clip cap + overpay penalty (-0.01)
    params_caut = StrategyParams(
        ma_enabled=True,
        ma_wall_block_atr=0.0,
        ma_wall_caution_atr=1.10,
        ma_caution_overpay_penalty=0.01,
        ma_wall_caution_cap_single_clip=True,
        clip_shares=5.0,
        max_net_shares=10.0,
        max_fair_overpay=0.0,
        early_ramp_sec=0.0,
    )
    caut_snap = _make_snapshot(nearest_resistance_atr=0.80, nearest_resistance_label="5m_MA99")
    sm_caut = WindowStateMachine(
        "0xcaut", start_ns, end_ns, params_caut, ma_engine=_StubMAEngine(caut_snap)
    )
    sm_caut.set_spot_open(95_000.0)
    sm_caut.on_spot_tick(95_120.0, t1)

    p_up, _ = sm_caut._fair_probs(t1)
    # Bid right at p_up would pass max_fair_overpay=0.0, but fails with -0.01 penalty
    bid_at_fair = math.floor(p_up * 100.0) / 100.0
    act_blocked = sm_caut.on_book_update(
        t1,
        BookTop(bid=bid_at_fair, ask=bid_at_fair + 0.02),
        BookTop(bid=0.20, ask=0.22),
    )
    assert not any(isinstance(a, PlaceMakerBid) for a in act_blocked)
    assert sm_caut.blocked_by_reason.get("overpriced_vs_fair", 0) >= 1

    # Bid 1 tick lower passes, finishes partial clip 1, then blocks clip 2 (ma_wall_cap_add)
    bid_penalized = round(bid_at_fair - 0.01, 2)
    act_ok = sm_caut.on_book_update(
        t1 + NS_PER_SEC,
        BookTop(bid=bid_penalized, ask=bid_penalized + 0.02),
        BookTop(bid=0.20, ask=0.22),
    )
    bids = [a for a in act_ok if isinstance(a, PlaceMakerBid)]
    assert len(bids) == 1
    assert bids[0].size == pytest.approx(5.0)

    # Partial fill of 2.0 shares -> remaining 3.0 shares on clip 1 still allowed
    sm_caut.on_order_acked("C-1", "Up", bid_penalized, 5.0, OrderIntent.BUILD, t1 + NS_PER_SEC)
    sm_caut.on_fill("Up", 2.0, bid_penalized, False, t1 + 2 * NS_PER_SEC, client_order_id="C-1")
    act_rem = sm_caut.on_book_update(
        t1 + 3 * NS_PER_SEC,
        BookTop(bid=bid_penalized, ask=bid_penalized + 0.02),
        BookTop(bid=0.20, ask=0.22),
    )
    assert sm_caut.blocked_by_reason.get("ma_wall_cap_add", 0) == 0
    assert not any(isinstance(a, CancelOrder) for a in act_rem)

    # Complete clip 1 (total 5.0 shares) -> clip 2 blocked with ma_wall_cap_add
    sm_caut.on_fill("Up", 3.0, bid_penalized, False, t1 + 4 * NS_PER_SEC, client_order_id="C-1")
    sm_caut.on_book_update(
        t1 + 15 * NS_PER_SEC,
        BookTop(bid=bid_penalized, ask=bid_penalized + 0.02),
        BookTop(bid=0.20, ask=0.22),
    )
    assert sm_caut.blocked_by_reason.get("ma_wall_cap_add", 0) >= 1

    # 2. A4a Tailwind bonus (+0.02) does NOT self-trigger fair_value_breach
    params_tw = StrategyParams(
        ma_enabled=True,
        ma_open_air_atr=1.25,
        ma_tailwind_support_atr=0.40,
        ma_tailwind_overpay_bonus=0.02,
        max_fair_overpay=-0.03,
        cancel_min_edge=0.005,
        early_ramp_sec=0.0,
    )
    tw_snap = _make_snapshot(
        nearest_resistance_atr=2.00,
        nearest_resistance_label="1h_MA200",
        nearest_support_atr=0.30,
        nearest_support_label="5m_EMA50",
    )
    sm_tw = WindowStateMachine(
        "0xtw", start_ns, end_ns, params_tw, ma_engine=_StubMAEngine(tw_snap)
    )
    sm_tw.set_spot_open(95_000.0)
    sm_tw.on_spot_tick(95_120.0, t1)
    p_up_tw, _ = sm_tw._fair_probs(t1)

    # Bid at p_fair - 0.01 (allowed because max_fair_overpay(-0.03) + tailwind(+0.02) = -0.01)
    bid_tw = round(math.floor((p_up_tw - 0.01) * 100.0) / 100.0, 2)
    act_tw = sm_tw.on_book_update(
        t1 + NS_PER_SEC,
        BookTop(bid=bid_tw, ask=bid_tw + 0.02),
        BookTop(bid=0.20, ask=0.22),
    )
    tw_bids = [a for a in act_tw if isinstance(a, PlaceMakerBid)]
    assert len(tw_bids) == 1
    assert sm_tw.last_ma_decision is not None
    assert sm_tw.last_ma_decision.overpay_adjust == pytest.approx(0.02)

    # Ack near top of breach_buffer with ma_pos_adj (+0.02):
    # Without ma_pos_adj: buffer = -0.03 + 0.02 = -0.01 -> +0.005 would self-cancel
    # With ma_pos_adj (+0.02): buffer = -0.03 + 0.02 + 0.02 = +0.01 -> +0.005 stays alive
    sm_tw.on_order_acked(
        "TW-1",
        "Up",
        round(p_up_tw + 0.005, 2),
        25.0,
        OrderIntent.BUILD,
        t1 + NS_PER_SEC,
    )
    act_tick = sm_tw.on_spot_tick(95_120.0, t1 + 2 * NS_PER_SEC)
    assert not any(
        isinstance(a, CancelOrder) and a.reason == "fair_value_breach" for a in act_tick
    )


def test_ma_spec_parsing_and_config_validation() -> None:
    sp = parse_ma_spec("15m_ema20")
    assert sp == MASpec(tf="15m", kind="ema", period=20, is_wall=True)
    assert sp.label == "15m_EMA20"

    sp2 = parse_ma_spec("1h_sma250")
    assert sp2 == MASpec(tf="1h", kind="sma", period=250, is_wall=True)
    assert sp2.label == "1h_MA250"

    with pytest.raises(ValueError):
        parse_ma_spec("4h_sma20")
    with pytest.raises(ValueError):
        parse_ma_spec("5m_wma20")
    with pytest.raises(ValueError):
        parse_ma_spec("5m_sma1")
    with pytest.raises(ValueError):
        parse_ma_spec("1h_sma400", max_period=300)

    # Pydantic StrategyParams rejects malformed specs or period > ma_max_bars
    with pytest.raises(ValidationError):
        StrategyParams(ma_wall_specs=("3m_sma20",))
    with pytest.raises(ValidationError):
        StrategyParams(ma_max_bars=100, ma_wall_specs=("1h_sma250",))
    with pytest.raises(ValidationError):
        StrategyParams(ma_wall_block_atr=0.80, ma_wall_caution_atr=0.50)

    # Validate all 7 existing configs remain ma_enabled=False
    existing_configs = [
        "config/btc_15m.json",
        "config/btc_1h.json",
        "config/btc_5m_36u.json",
        "config/btc_5m_full.json",
        "config/btc_5m_micro.json",
        "config/btc_5m_paper.json",
        "config/btc_5m_small.json",
    ]
    for path_str in existing_configs:
        p = load_params(Path(path_str))
        assert p.ma_enabled is False, f"Existing config {path_str} must keep ma_enabled=False"

    # Validate all 3 new opt-in MA configs
    t1 = load_params("config/btc_5m_36u_ma_tier1.json")
    assert t1.ma_enabled is True
    assert t1.ma_wall_sl_touch_atr == pytest.approx(0.60)
    assert t1.ma_wall_sl_tighten == pytest.approx(0.06)
    assert t1.ma_tailwind_support_atr == pytest.approx(0.40)
    assert t1.ma_open_air_atr == pytest.approx(1.25)
    assert t1.ma_tailwind_overpay_bonus == pytest.approx(0.01)
    assert t1.ma_caution_overpay_penalty == pytest.approx(0.0)
    assert t1.ma_wall_block_atr == pytest.approx(0.0)
    assert t1.ma_chop_enabled is False

    t2 = load_params("config/btc_5m_36u_ma_tier2.json")
    assert t2.ma_enabled is True
    assert t2.ma_wall_caution_atr == pytest.approx(0.60)
    assert t2.ma_caution_overpay_penalty == pytest.approx(0.04)
    assert t2.ma_wall_sl_tighten == pytest.approx(0.06)
    assert t2.ma_tailwind_overpay_bonus == pytest.approx(0.01)
    assert t2.ma_chop_enabled is False

    paper_ma = load_params("config/btc_5m_paper_ma.json")
    assert paper_ma.ma_enabled is True
    assert paper_ma.clip_shares == pytest.approx(25.0)
    assert paper_ma.max_net_shares == pytest.approx(100.0)
    assert paper_ma.ma_caution_overpay_penalty == pytest.approx(0.04)
    assert paper_ma.ma_wall_sl_tighten == pytest.approx(0.06)
    assert paper_ma.ma_chop_enabled is False


def test_backtest_e2e_ma_enabled_buy_only_and_zero_regression() -> None:
    base_params = StrategyParams(ma_enabled=False)
    ma_params = load_params("config/btc_5m_36u_ma_tier2.json")

    # 1. Zero regression / determinism when ma_enabled=False
    s_off_1 = run_backtest(base_params, n_windows=4, seed=42)
    s_off_2 = run_backtest(base_params, n_windows=4, seed=42)
    assert s_off_1.sell_orders_submitted == 0
    assert s_off_1.total_pnl == pytest.approx(s_off_2.total_pnl, abs=1e-12)
    assert s_off_1.orders_submitted == s_off_2.orders_submitted
    assert s_off_1.maker_fills == s_off_2.maker_fills

    # 2. MA-enabled 8-window backtest: strictly Buy-Only and deterministic
    s_ma_1 = run_backtest(ma_params, n_windows=8, seed=42)
    s_ma_2 = run_backtest(ma_params, n_windows=8, seed=42)
    assert s_ma_1.sell_orders_submitted == 0
    assert s_ma_1.total_pnl == pytest.approx(s_ma_2.total_pnl, abs=1e-12)
    assert s_ma_1.orders_submitted == s_ma_2.orders_submitted
    assert s_ma_1.blocked_by_reason == s_ma_2.blocked_by_reason


def test_ma_flip_require_open_air_gates_post_sl_reversal() -> None:
    """Post-SL flip is allowed only when the new favorite has open air (no close MA wall)."""
    params = StrategyParams(
        ma_enabled=True,
        ma_flip_require_open_air=True,
        ma_open_air_atr=1.25,
        max_flips=1,
        post_flip_min_fair_prob=0.70,
        clip_shares=5.0,
        max_net_shares=10.0,
        entry_min_price=0.53,
        entry_max_price=0.85,
        max_fair_overpay=-0.02,
    )
    start_ns = BASE_TS_NS
    end_ns = start_ns + 300 * NS_PER_SEC
    t1 = start_ns + 60 * NS_PER_SEC

    # Case 1: Opposing MA wall close for new favorite ("Down" -> support wall at 0.50 ATR) => BLOCK
    blocked_snap = _make_snapshot(
        nearest_support_atr=0.50,
        nearest_support_label="15m_EMA20",
        nearest_resistance_atr=3.0,
    )
    sm_blk = WindowStateMachine(
        "0xflip_blk", start_ns, end_ns, params, ma_engine=_StubMAEngine(blocked_snap)
    )
    sm_blk.set_spot_open(95_000.0)
    sm_blk.sl_exits = 1
    sm_blk.flips = 1
    sm_blk.on_spot_tick(94_750.0, t1)
    actions_blk = sm_blk.on_book_update(t1 + NS_PER_SEC, BookTop(0.18, 0.20), BookTop(0.76, 0.78))
    assert not any(isinstance(a, PlaceMakerBid) for a in actions_blk)
    assert sm_blk.blocked_by_reason.get("ma_flip_wall_blocked", 0) >= 1

    # Case 2: Open air clear for new favorite ("Down" -> support wall at 2.50 ATR) => ALLOW flip
    clear_snap = _make_snapshot(
        nearest_support_atr=2.50,
        nearest_support_label="15m_EMA20",
        nearest_resistance_atr=0.30,
    )
    sm_ok = WindowStateMachine(
        "0xflip_ok", start_ns, end_ns, params, ma_engine=_StubMAEngine(clear_snap)
    )
    sm_ok.set_spot_open(95_000.0)
    sm_ok.sl_exits = 1
    sm_ok.flips = 1
    sm_ok.on_spot_tick(94_750.0, t1)
    actions_ok = sm_ok.on_book_update(t1 + NS_PER_SEC, BookTop(0.18, 0.20), BookTop(0.76, 0.78))
    assert any(
        isinstance(a, PlaceMakerBid) and a.outcome == "Down" and a.intent == OrderIntent.BUILD
        for a in actions_ok
    )

    # Validate both new MA+Merge production configs
    c36 = load_params("config/btc_5m_36u_ma_merge.json")
    assert c36.ma_enabled is True
    assert c36.ma_flip_require_open_air is True
    assert c36.tp_min_margin_cents == pytest.approx(0.15)
    assert c36.max_flips == 1
    assert c36.ma_wall_sl_tighten == pytest.approx(0.10)
    assert c36.min_merge_shares == pytest.approx(1.0)

    c75 = load_params("config/btc_5m_75u_ma_merge.json")
    assert c75.ma_enabled is True
    assert c75.ma_flip_require_open_air is True
    assert c75.clip_shares == pytest.approx(10.0)
    assert c75.max_net_shares == pytest.approx(15.0)
    assert c75.min_free_balance_usdc == pytest.approx(30.0)


def test_ma5_5m_counter_trend_stretch_guard() -> None:
    """Block counter-trend entries during parabolic 5m stretch even when vol lags."""
    params = StrategyParams(
        ma_enabled=True,
        ma_wall_caution_atr=0.0,
        ma5_5m_max_stretch_atr=2.5,
        ma5_5m_max_counter_trend_atr=2.5,
        ma5_stretch_min_sigma_1m_bps=15.0,
    )
    # Parabolic bull breakout: st5 = +3.2A, while lagging 15m vol is still only 11 bp (< 15 bp)
    bull_snap = _make_snapshot(ma5_5m_stretch_atr=3.2)
    dec_dn = bull_snap.evaluate_entry("Down", 46_000.0, False, params, sigma_1m_bps=11.0)
    assert dec_dn.allow is False
    assert dec_dn.block_reason == "ma5_counter_trend"

    # Once vol >= 15 bp, BOTH Up (overextended) and Down (counter_trend) are blocked
    dec_up_hi_vol = bull_snap.evaluate_entry("Up", 46_000.0, False, params, sigma_1m_bps=20.0)
    assert dec_up_hi_vol.allow is False
    assert dec_up_hi_vol.block_reason == "ma5_overextended"

    # Parabolic bear crash: st5 = -3.1A blocks counter-trend Up even at low lagging vol
    bear_snap = _make_snapshot(ma5_5m_stretch_atr=-3.1)
    dec_up_bear = bear_snap.evaluate_entry("Up", 44_000.0, False, params, sigma_1m_bps=10.0)
    assert dec_up_bear.allow is False
    assert dec_up_bear.block_reason == "ma5_counter_trend"

    # Normal stretch (+1.5A) allows both directions
    mild_snap = _make_snapshot(ma5_5m_stretch_atr=1.5)
    assert mild_snap.evaluate_entry("Up", 45_000.0, False, params, sigma_1m_bps=20.0).allow
    assert mild_snap.evaluate_entry("Down", 45_000.0, False, params, sigma_1m_bps=20.0).allow

    # Disabled (0.0) preserves legacy behavior
    params_off = params.model_copy(update={"ma5_5m_max_counter_trend_atr": 0.0})
    assert bull_snap.evaluate_entry("Down", 46_000.0, False, params_off, sigma_1m_bps=11.0).allow
