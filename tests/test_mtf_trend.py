"""Deterministic zero-network unit tests for the causal MTF return, trend & timing engine."""

from __future__ import annotations

import json
import math
from unittest.mock import patch

import pytest

from poly_mm.ma_regime import (
    ALL_TIMEFRAMES,
    NS_PER_SEC,
    TF_DURATION_NS,
    MultiTimeframeMAEngine,
    OHLCBar,
    Timeframe,
)
from poly_mm.mtf_trend import (
    MultiTimeframeTrendEngine,
    MultiTimeframeTrendSnapshot,
    SettlementTiming,
    TimeframeMetrics,
    evaluate_settlement_timing,
    trend_adjusted_fair_prob_up,
)

BASE_TS_SEC = 1_735_689_600  # 2025-01-01T00:00:00Z (aligned to 1h, 15m, 5m, 1m)
BASE_TS_NS = BASE_TS_SEC * NS_PER_SEC


def _make_bars(
    tf: Timeframe,
    closes: list[float],
    *,
    end_ns: int = BASE_TS_NS,
    spread_bps: float = 4.0,
) -> list[OHLCBar]:
    """Build contiguous strictly closed OHLC bars ending at ``end_ns``."""
    tf_ns = TF_DURATION_NS[tf]
    n = len(closes)
    start_ns = end_ns - n * tf_ns
    bars: list[OHLCBar] = []
    prev_close = closes[0]
    for i, c in enumerate(closes):
        o = prev_close if i > 0 else c
        wick = max(o, c) * (spread_bps / 10_000.0)
        h = max(o, c) + wick
        lo = max(1e-6, min(o, c) - wick)
        open_ns = start_ns + i * tf_ns
        bars.append(
            OHLCBar(
                open_ns=open_ns,
                close_ns=open_ns + tf_ns,
                open=o,
                high=h,
                low=lo,
                close=c,
            )
        )
        prev_close = c
    return bars


def _trend_closes(base: float, count: int, step_bps: float) -> list[float]:
    """Generate geometric constant-bps-per-bar price path ending near ``base``."""
    factor = 1.0 + step_bps / 10_000.0
    # Start so final bar closes at ``base``
    start = base / (factor ** max(count - 1, 0))
    return [start * (factor**i) for i in range(count)]


def _ref_ema(values: list[float], period: int) -> list[float]:
    """Independent reference SMA-seeded EMA for exact verification."""
    if len(values) < period:
        return []
    alpha = 2.0 / (period + 1.0)
    ema = sum(values[:period]) / period
    out = [ema]
    for v in values[period:]:
        ema += alpha * (v - ema)
        out.append(ema)
    return out


# ----------------------------------------------------------------------
# 1. Additive Read-Only Helpers on MultiTimeframeMAEngine
# ----------------------------------------------------------------------


def test_ma_engine_additive_accessors() -> None:
    ma = MultiTimeframeMAEngine()
    for tf in ALL_TIMEFRAMES:
        assert ma.closed_bars(tf) == ()
        assert ma.closed_bar_count(tf) == 0
        assert ma.live_bar_ohlc(tf) is None

    atr_px, atr_bps, atr_ready = ma.atr_1m_metrics(100_000.0)
    snap_cold = ma.snapshot(spot=100_000.0, ts_ns=BASE_TS_NS)
    assert atr_ready is False
    assert math.isclose(atr_px, snap_cold.atr_1m, rel_tol=1e-12)
    assert math.isclose(atr_bps, snap_cold.atr_1m_bps, rel_tol=1e-12)

    bars_1m = _make_bars("1m", _trend_closes(95_000.0, 20, 5.0), end_ns=BASE_TS_NS, spread_bps=8.0)
    assert ma.seed_klines("1m", bars_1m, now_ns=BASE_TS_NS) == 20
    assert ma.closed_bar_count("1m") == 20
    closed = ma.closed_bars("1m")
    assert isinstance(closed, tuple)
    assert len(closed) == 20
    assert closed[-1] == bars_1m[-1]

    # Live ticks open and update live bar without altering closed bars
    ma.on_spot_tick(95_050.0, BASE_TS_NS + 5 * NS_PER_SEC)
    ma.on_spot_tick(95_120.0, BASE_TS_NS + 15 * NS_PER_SEC)
    ma.on_spot_tick(94_980.0, BASE_TS_NS + 25 * NS_PER_SEC)
    live = ma.live_bar_ohlc("1m")
    assert live == (
        BASE_TS_NS,
        BASE_TS_NS + 60 * NS_PER_SEC,
        95_050.0,
        95_120.0,
        94_980.0,
        94_980.0,
    )
    assert ma.closed_bar_count("1m") == 20

    # atr_1m_metrics matches snapshot() exactly after warmup
    atr_px2, atr_bps2, atr_ready2 = ma.atr_1m_metrics(94_980.0)
    snap_warm = ma.snapshot(spot=94_980.0, ts_ns=BASE_TS_NS + 25 * NS_PER_SEC)
    assert atr_ready2 is True
    assert math.isclose(atr_px2, snap_warm.atr_1m, rel_tol=1e-12)
    assert math.isclose(atr_bps2, snap_warm.atr_1m_bps, rel_tol=1e-12)

    with pytest.raises(ValueError, match="Unsupported timeframe"):
        ma.closed_bars("4h")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported timeframe"):
        ma.closed_bar_count("4h")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported timeframe"):
        ma.live_bar_ohlc("4h")  # type: ignore[arg-type]


# ----------------------------------------------------------------------
# 2. Strict Causality & Live vs Closed Separation
# ----------------------------------------------------------------------


def test_strict_causality_forming_bar_never_leaks_into_closed_emas() -> None:
    ma = MultiTimeframeMAEngine()
    now_ns = BASE_TS_NS

    # Seed 25 closed bars + 2 future bars that MUST be rejected by now_ns
    for tf, step in (("1m", 3.0), ("5m", 6.0), ("15m", 10.0), ("1h", 15.0)):
        tf_ns = TF_DURATION_NS[tf]
        closes = _trend_closes(95_000.0, 27, step)
        bars_with_future = _make_bars(tf, closes, end_ns=now_ns + 2 * tf_ns)
        accepted = ma.seed_klines(tf, bars_with_future, now_ns=now_ns)
        assert accepted == 25
        assert ma.closed_bars(tf)[-1].close_ns == now_ns

    engine = MultiTimeframeTrendEngine(ma)

    # Before live bar starts: live_return_bps falls back to last_closed.close
    last_1m_close = ma.closed_bars("1m")[-1].close
    probe_spot = last_1m_close * 1.002  # +20 bps
    snap_pre = engine.snapshot(spot=probe_spot, ts_ns=now_ns + 1 * NS_PER_SEC)
    assert snap_pre.by_tf["1m"].live_return_bps is not None
    assert math.isclose(snap_pre.by_tf["1m"].live_return_bps, 20.0, abs_tol=1e-6)

    # Verify exact EMA9, EMA21, EMA9 slope against independent reference
    closes_15m = [b.close for b in ma.closed_bars("15m")]
    ref_ema9 = _ref_ema(closes_15m, 9)
    ref_ema21 = _ref_ema(closes_15m, 21)
    m15 = snap_pre.by_tf["15m"]
    assert m15.ema_fast is not None and math.isclose(m15.ema_fast, ref_ema9[-1], rel_tol=1e-12)
    assert m15.ema_slow is not None and math.isclose(m15.ema_slow, ref_ema21[-1], rel_tol=1e-12)
    expected_slope_bps = ((ref_ema9[-1] - ref_ema9[-4]) / ref_ema9[-4]) * 10_000.0
    assert m15.ema_slope_bps is not None
    assert math.isclose(m15.ema_slope_bps, expected_slope_bps, rel_tol=1e-12)

    # Open forming live bar at 95_000, then spike violently (+500 bps, -600 bps) inside same 1m bar
    engine.on_spot_tick(95_000.0, now_ns + 2 * NS_PER_SEC)
    engine.on_spot_tick(99_750.0, now_ns + 20 * NS_PER_SEC)
    snap_spike_up = engine.snapshot(spot=99_750.0, ts_ns=now_ns + 20 * NS_PER_SEC)

    engine.on_spot_tick(89_300.0, now_ns + 40 * NS_PER_SEC)
    snap_spike_down = engine.snapshot(spot=89_300.0, ts_ns=now_ns + 40 * NS_PER_SEC)

    for tf in ALL_TIMEFRAMES:
        assert snap_spike_up.by_tf[tf].ema_fast == snap_pre.by_tf[tf].ema_fast
        assert snap_spike_up.by_tf[tf].ema_slow == snap_pre.by_tf[tf].ema_slow
        assert snap_spike_up.by_tf[tf].ema_slope_bps == snap_pre.by_tf[tf].ema_slope_bps
        assert (
            snap_spike_up.by_tf[tf].last_closed_return_bps
            == snap_pre.by_tf[tf].last_closed_return_bps
        )
        assert snap_spike_down.by_tf[tf].ema_fast == snap_pre.by_tf[tf].ema_fast
        assert snap_spike_down.by_tf[tf].ema_slow == snap_pre.by_tf[tf].ema_slow
        assert snap_spike_down.by_tf[tf].ema_slope_bps == snap_pre.by_tf[tf].ema_slope_bps

    # Forming bar live_return_bps tracks (spot - live_open) / live_open * 1e4 accurately
    assert snap_spike_up.by_tf["1m"].live_return_bps == pytest.approx(500.0, abs=1e-6)
    assert snap_spike_down.by_tf["1m"].live_return_bps == pytest.approx(-600.0, abs=1e-6)


# ----------------------------------------------------------------------
# 3. Uptrend, Downtrend, Flat Chop, HTF Conflict, and Bullish/Bearish Dips
# ----------------------------------------------------------------------


def test_clean_uptrend_and_symmetric_downtrend() -> None:
    ma_up = MultiTimeframeMAEngine()
    ma_dn = MultiTimeframeMAEngine()
    steps = {"1m": 4.0, "5m": 8.0, "15m": 15.0, "1h": 25.0}
    for tf, step in steps.items():
        ma_up.seed_klines(tf, _make_bars(tf, _trend_closes(95_000.0, 26, step)), now_ns=BASE_TS_NS)
        ma_dn.seed_klines(tf, _make_bars(tf, _trend_closes(95_000.0, 26, -step)), now_ns=BASE_TS_NS)

    eng_up = MultiTimeframeTrendEngine(ma_up)
    eng_dn = MultiTimeframeTrendEngine(ma_dn)
    eng_up.on_spot_tick(95_000.0, BASE_TS_NS + 5 * NS_PER_SEC)
    eng_up.on_spot_tick(95_095.0, BASE_TS_NS + 15 * NS_PER_SEC)  # +10 bps live
    eng_dn.on_spot_tick(95_000.0, BASE_TS_NS + 5 * NS_PER_SEC)
    eng_dn.on_spot_tick(94_905.0, BASE_TS_NS + 15 * NS_PER_SEC)  # -10 bps live

    snap_up = eng_up.snapshot(spot=95_095.0, ts_ns=BASE_TS_NS + 15 * NS_PER_SEC, sigma_1m_bps=10.0)
    snap_dn = eng_dn.snapshot(spot=94_905.0, ts_ns=BASE_TS_NS + 15 * NS_PER_SEC, sigma_1m_bps=10.0)

    assert snap_up.warm is True
    assert snap_up.macro_ready is True
    assert snap_up.macro_dir == 1
    assert snap_up.macro_score > 0.30
    assert snap_up.aligned_up_count == 4
    assert snap_up.aligned_down_count == 0
    assert snap_up.alignment_score > 0.30
    assert snap_up.is_chop is False
    assert snap_up.dip_side is None
    assert snap_up.dip_z_score == 0.0

    assert snap_dn.warm is True
    assert snap_dn.macro_ready is True
    assert snap_dn.macro_dir == -1
    assert snap_dn.macro_score < -0.30
    assert snap_dn.aligned_up_count == 0
    assert snap_dn.aligned_down_count == 4
    assert snap_dn.alignment_score < -0.30
    assert snap_dn.is_chop is False
    assert snap_dn.dip_side is None
    assert snap_dn.dip_z_score == 0.0

    # Trend scores bounded in [-1, 1] and nearly mirror-symmetric
    assert abs(snap_up.macro_score + snap_dn.macro_score) < 0.03
    for tf in ALL_TIMEFRAMES:
        assert -1.0 <= snap_up.by_tf[tf].trend_score <= 1.0
        assert snap_up.by_tf[tf].ema_ready is True
        assert snap_up.by_tf[tf].ready is True


def test_flat_chop_and_htf_disagreement_chop() -> None:
    # Case 1: flat oscillating chop across all timeframes
    ma_flat = MultiTimeframeMAEngine()
    osc = [95_000.0 + (20.0 if i % 2 == 0 else -20.0) for i in range(26)]
    for tf in ALL_TIMEFRAMES:
        ma_flat.seed_klines(tf, _make_bars(tf, osc, spread_bps=5.0), now_ns=BASE_TS_NS)

    eng_flat = MultiTimeframeTrendEngine(ma_flat)
    eng_flat.on_spot_tick(95_000.0, BASE_TS_NS + 5 * NS_PER_SEC)
    snap_flat = eng_flat.snapshot(spot=95_000.0, ts_ns=BASE_TS_NS + 5 * NS_PER_SEC)

    assert abs(snap_flat.macro_score) < 0.15
    assert snap_flat.macro_dir == 0
    assert snap_flat.is_chop is True
    assert snap_flat.dip_side is None
    assert snap_flat.dip_z_score == 0.0

    # Case 2: 15m strongly bullish, 1h strongly bearish -> HTF conflict triggers is_chop
    ma_conflict = MultiTimeframeMAEngine()
    for tf, step in (("1m", 3.0), ("5m", 10.0), ("15m", 25.0), ("1h", -35.0)):
        ma_conflict.seed_klines(
            tf, _make_bars(tf, _trend_closes(95_000.0, 26, step)), now_ns=BASE_TS_NS
        )

    eng_conflict = MultiTimeframeTrendEngine(ma_conflict)
    snap_conflict = eng_conflict.snapshot(
        spot=95_000.0, ts_ns=BASE_TS_NS + 5 * NS_PER_SEC, sigma_1m_bps=10.0
    )
    s15 = snap_conflict.by_tf["15m"].trend_score
    s1h = snap_conflict.by_tf["1h"].trend_score
    assert s15 > 0.40
    assert s1h < -0.40
    assert abs(s15 - s1h) > 0.70
    assert snap_conflict.is_chop is True


def test_bullish_macro_sharp_dip_and_symmetric_bearish_bounce() -> None:
    # Bullish macro (15m/1h/5m uptrend), then sharp live 1m/5m pullback of -30 bps
    ma_bull = MultiTimeframeMAEngine()
    for tf, step in (("1m", 2.0), ("5m", 10.0), ("15m", 20.0), ("1h", 30.0)):
        bars = _make_bars(tf, _trend_closes(100_000.0, 26, step), spread_bps=3.0)
        ma_bull.seed_klines(tf, bars, now_ns=BASE_TS_NS)

    eng_bull = MultiTimeframeTrendEngine(ma_bull)
    eng_bull.on_spot_tick(100_000.0, BASE_TS_NS + 1 * NS_PER_SEC)
    # Sharp -30 bps dip inside current 1m & 5m live bar
    dip_spot = 99_700.0
    eng_bull.on_spot_tick(dip_spot, BASE_TS_NS + 20 * NS_PER_SEC)
    snap_bull = eng_bull.snapshot(
        spot=dip_spot, ts_ns=BASE_TS_NS + 20 * NS_PER_SEC, sigma_1m_bps=12.0
    )

    assert snap_bull.macro_dir == 1
    assert snap_bull.micro_return_1m_bps == pytest.approx(-30.0, abs=1e-6)
    assert snap_bull.micro_return_5m_bps == pytest.approx(-30.0, abs=1e-6)
    assert snap_bull.dip_side == "Up"
    vol_1m = max(12.0, snap_bull.atr_1m_bps, 5.0)
    expected_z = max(30.0 / vol_1m, 30.0 / (vol_1m * math.sqrt(5.0)))
    assert snap_bull.dip_z_score == pytest.approx(expected_z, rel=1e-6)
    assert snap_bull.dip_z_score > 2.0

    # Symmetric bearish macro + sharp +30 bps live bounce
    ma_bear = MultiTimeframeMAEngine()
    for tf, step in (("1m", -2.0), ("5m", -10.0), ("15m", -20.0), ("1h", -30.0)):
        bars = _make_bars(tf, _trend_closes(100_000.0, 26, step), spread_bps=3.0)
        ma_bear.seed_klines(tf, bars, now_ns=BASE_TS_NS)

    eng_bear = MultiTimeframeTrendEngine(ma_bear)
    eng_bear.on_spot_tick(100_000.0, BASE_TS_NS + 1 * NS_PER_SEC)
    bounce_spot = 100_300.0
    eng_bear.on_spot_tick(bounce_spot, BASE_TS_NS + 20 * NS_PER_SEC)
    snap_bear = eng_bear.snapshot(
        spot=bounce_spot, ts_ns=BASE_TS_NS + 20 * NS_PER_SEC, sigma_1m_bps=12.0
    )

    assert snap_bear.macro_dir == -1
    assert snap_bear.micro_return_1m_bps == pytest.approx(30.0, abs=1e-6)
    assert snap_bear.micro_return_5m_bps == pytest.approx(30.0, abs=1e-6)
    assert snap_bear.dip_side == "Down"
    assert snap_bear.dip_z_score == pytest.approx(snap_bull.dip_z_score, rel=1e-3)


def test_rolling_return_and_custom_tf_weights() -> None:
    ma = MultiTimeframeMAEngine()
    # 2 closed 1m bars -> rolling_return_bps references earliest available (bars[0].close)
    ma.seed_klines("1m", _make_bars("1m", [100.0, 101.0]), now_ns=BASE_TS_NS)
    eng = MultiTimeframeTrendEngine(ma, tf_weights=(0.0, 0.0, 1.0, 0.0))
    snap2 = eng.snapshot(spot=102.0, ts_ns=BASE_TS_NS + 5 * NS_PER_SEC)
    assert snap2.by_tf["1m"].rolling_return_bps == pytest.approx(200.0, abs=1e-6)

    # 5 closed 1m bars -> rolling_return_bps references bars[-3].close (3 bars ago)
    ma2 = MultiTimeframeMAEngine()
    ma2.seed_klines("1m", _make_bars("1m", [100.0, 101.0, 102.0, 103.0, 104.0]), now_ns=BASE_TS_NS)
    ma2.seed_klines("15m", _make_bars("15m", _trend_closes(100.0, 24, 15.0)), now_ns=BASE_TS_NS)
    eng2 = MultiTimeframeTrendEngine(ma2, tf_weights=(0.0, 0.0, 1.0, 0.0))
    snap5 = eng2.snapshot(spot=105.0, ts_ns=BASE_TS_NS + 5 * NS_PER_SEC)
    # bars[-3].close is 102.0
    expected_roll = ((105.0 - 102.0) / 102.0) * 10_000.0
    assert snap5.by_tf["1m"].rolling_return_bps == pytest.approx(expected_roll, rel=1e-9)
    # Weight 100% on 15m -> alignment_score equals 15m trend_score
    assert snap5.alignment_score == pytest.approx(snap5.by_tf["15m"].trend_score, rel=1e-12)


# ----------------------------------------------------------------------
# 4. Settlement Timing & HTF Boundary Detection
# ----------------------------------------------------------------------


def test_evaluate_settlement_timing_lifecycle_and_boundaries() -> None:
    # 15m window ending on 00:15:00Z (aligns 15m, NOT 1h)
    w15_start = BASE_TS_NS
    w15_end = BASE_TS_NS + 900 * NS_PER_SEC

    # Pre-open (30s before start)
    t_pre = evaluate_settlement_timing(w15_start - 30 * NS_PER_SEC, w15_start, w15_end)
    assert isinstance(t_pre, SettlementTiming)
    assert t_pre.elapsed_sec == pytest.approx(-30.0)
    assert t_pre.tau_sec == pytest.approx(930.0)
    assert t_pre.duration_sec == pytest.approx(900.0)
    assert t_pre.progress == 0.0
    assert t_pre.twap_locked_frac == 0.0
    assert t_pre.in_twap_lock_zone is False
    assert t_pre.aligns_15m_close is True
    assert t_pre.aligns_1h_close is False
    assert t_pre.htf_boundary_label == "15m"

    # Mid-window (450s elapsed)
    t_mid = evaluate_settlement_timing(w15_start + 450 * NS_PER_SEC, w15_start, w15_end)
    assert t_mid.elapsed_sec == pytest.approx(450.0)
    assert t_mid.tau_sec == pytest.approx(450.0)
    assert t_mid.progress == pytest.approx(0.5)
    assert t_mid.twap_locked_frac == 0.0
    assert t_mid.in_twap_lock_zone is False

    # Exactly at TWAP lock-in boundary (tau = 60s)
    t_edge = evaluate_settlement_timing(w15_end - 60 * NS_PER_SEC, w15_start, w15_end)
    assert t_edge.tau_sec == pytest.approx(60.0)
    assert t_edge.twap_locked_frac == 0.0
    assert t_edge.in_twap_lock_zone is False

    # Entering 60s TWAP lock-in (tau = 45s -> 25% locked)
    t_lock = evaluate_settlement_timing(w15_end - 45 * NS_PER_SEC, w15_start, w15_end)
    assert t_lock.tau_sec == pytest.approx(45.0)
    assert t_lock.twap_locked_frac == pytest.approx(0.25)
    assert t_lock.in_twap_lock_zone is True

    # Final 5s (tau = 5s -> 55/60 locked)
    t_final5 = evaluate_settlement_timing(w15_end - 5 * NS_PER_SEC, w15_start, w15_end)
    assert t_final5.tau_sec == pytest.approx(5.0)
    assert t_final5.twap_locked_frac == pytest.approx(55.0 / 60.0)
    assert t_final5.in_twap_lock_zone is True

    # Post-expiry (tau clamped to 0, progress clamped to 1, fully locked, not in active lock zone)
    t_exp = evaluate_settlement_timing(w15_end + 10 * NS_PER_SEC, w15_start, w15_end)
    assert t_exp.tau_sec == 0.0
    assert t_exp.progress == 1.0
    assert t_exp.twap_locked_frac == 1.0
    assert t_exp.in_twap_lock_zone is False

    # Boundary labels: 1h, 5m, other
    t_1h = evaluate_settlement_timing(
        BASE_TS_NS + 1800 * NS_PER_SEC, BASE_TS_NS, BASE_TS_NS + 3600 * NS_PER_SEC
    )
    assert t_1h.aligns_1h_close is True
    assert t_1h.aligns_15m_close is True
    assert t_1h.htf_boundary_label == "1h"

    t_5m = evaluate_settlement_timing(
        BASE_TS_NS + 150 * NS_PER_SEC, BASE_TS_NS, BASE_TS_NS + 300 * NS_PER_SEC
    )
    assert t_5m.aligns_1h_close is False
    assert t_5m.aligns_15m_close is False
    assert t_5m.htf_boundary_label == "5m"

    t_other = evaluate_settlement_timing(
        BASE_TS_NS + 30 * NS_PER_SEC, BASE_TS_NS, BASE_TS_NS + 120 * NS_PER_SEC
    )
    assert t_other.htf_boundary_label == "other"

    # Disabled TWAP window
    t_no_twap = evaluate_settlement_timing(
        w15_end - 10 * NS_PER_SEC, w15_start, w15_end, twap_window_sec=0.0
    )
    assert t_no_twap.twap_locked_frac == 0.0
    assert t_no_twap.in_twap_lock_zone is False


# ----------------------------------------------------------------------
# 5. Trend-Adjusted Fair Probability Physics
# ----------------------------------------------------------------------


def test_trend_adjusted_fair_prob_up_monotonic_bounded_and_twap_decay() -> None:
    base = 0.52
    dur = 900.0

    # Monotonic in macro_score
    scores = [-1.0, -0.5, 0.0, 0.5, 1.0]
    probs = [trend_adjusted_fair_prob_up(base, s, 600.0, dur) for s in scores]
    for a, b in zip(probs[:-1], probs[1:], strict=True):
        assert a < b
    assert probs[2] == pytest.approx(base, abs=1e-12)

    # Symmetry around 0.5
    p_pos = trend_adjusted_fair_prob_up(0.5, 0.75, 450.0, dur)
    p_neg = trend_adjusted_fair_prob_up(0.5, -0.75, 450.0, dur)
    assert p_pos + p_neg == pytest.approx(1.0, abs=1e-12)

    # Strictly bounded by max_prob_shift even under extreme drift_z_scale
    p_cap_up = trend_adjusted_fair_prob_up(
        0.55, 1.0, 900.0, dur, drift_z_scale=5.0, max_prob_shift=0.04
    )
    p_cap_dn = trend_adjusted_fair_prob_up(
        0.55, -1.0, 900.0, dur, drift_z_scale=5.0, max_prob_shift=0.04
    )
    assert abs(p_cap_up - 0.55) <= 0.04 + 1e-12
    assert abs(p_cap_dn - 0.55) <= 0.04 + 1e-12
    assert p_cap_up == pytest.approx(0.59, abs=1e-12)
    assert p_cap_dn == pytest.approx(0.51, abs=1e-12)

    # Output strictly clamped to [0.001, 0.999] for tau > 0
    assert trend_adjusted_fair_prob_up(0.995, 1.0, 900.0, dur, drift_z_scale=2.0) <= 0.999
    assert trend_adjusted_fair_prob_up(0.005, -1.0, 900.0, dur, drift_z_scale=2.0) >= 0.001

    # Continuity across tau == 60s TWAP boundary
    p_above = trend_adjusted_fair_prob_up(0.5, 1.0, 60.0 + 1e-6, dur, twap_window_sec=60.0)
    p_below = trend_adjusted_fair_prob_up(0.5, 1.0, 60.0 - 1e-6, dur, twap_window_sec=60.0)
    assert abs(p_above - p_below) < 1e-6

    # Smooth decay to 0 shift inside 60s TWAP lock-in window as tau -> 0
    taus = [300.0, 60.0, 30.0, 10.0, 2.0, 0.1]
    shifts = [
        trend_adjusted_fair_prob_up(0.5, 1.0, t, dur, twap_window_sec=60.0) - 0.5 for t in taus
    ]
    for s_hi, s_lo in zip(shifts[:-1], shifts[1:], strict=True):
        assert s_hi > s_lo > 0.0
    assert shifts[-1] < 1e-5

    # Exact unmodified return at tau_sec <= 0
    assert trend_adjusted_fair_prob_up(0.63, 1.0, 0.0, dur) == 0.63
    assert trend_adjusted_fair_prob_up(1.0, -1.0, 0.0, dur) == 1.0
    assert trend_adjusted_fair_prob_up(0.0, 1.0, -5.0, dur) == 0.0


# ----------------------------------------------------------------------
# 6. Caching O(1) Idempotency, Saturation & Warmup Graceful Degradation
# ----------------------------------------------------------------------


def test_empty_and_partial_warmup_graceful_degradation() -> None:
    eng = MultiTimeframeTrendEngine()
    snap_empty = eng.snapshot(spot=95_000.0, ts_ns=BASE_TS_NS)
    assert isinstance(snap_empty, MultiTimeframeTrendSnapshot)
    assert snap_empty.warm is False
    assert snap_empty.macro_ready is False
    assert snap_empty.macro_score == 0.0
    assert snap_empty.macro_dir == 0
    assert snap_empty.alignment_score == 0.0
    assert snap_empty.aligned_up_count == 0
    assert snap_empty.aligned_down_count == 0
    assert snap_empty.dip_side is None
    assert snap_empty.dip_z_score == 0.0
    assert snap_empty.is_chop is True
    for tf in ALL_TIMEFRAMES:
        m = snap_empty.by_tf[tf]
        assert isinstance(m, TimeframeMetrics)
        assert m.closed_bar_count == 0
        assert m.ready is False
        assert m.ema_ready is False
        assert m.ema_fast is None
        assert m.ema_slow is None
        assert m.trend_score == 0.0
        assert m.trend_dir == 0

    # Partial warmup progression on 15m: 4 bars (not ready) -> 7 bars (fallback ready) ->
    # 12 bars (ema_fast + slope ready, ema_slow None) -> 21 bars (ema_ready=True)
    ma = MultiTimeframeMAEngine()
    eng2 = MultiTimeframeTrendEngine(ma)
    all_25 = _make_bars("15m", _trend_closes(95_000.0, 25, 18.0), end_ns=BASE_TS_NS)

    ma.seed_klines("15m", all_25[:4])
    s4 = eng2.snapshot(spot=all_25[3].close, ts_ns=all_25[3].close_ns, sigma_1m_bps=10.0)
    assert s4.by_tf["15m"].ready is False
    assert s4.by_tf["15m"].ema_ready is False
    assert s4.macro_ready is False

    ma.seed_klines("15m", all_25[4:7])
    s7 = eng2.snapshot(spot=all_25[6].close, ts_ns=all_25[6].close_ns, sigma_1m_bps=10.0)
    assert s7.by_tf["15m"].ready is True
    assert s7.by_tf["15m"].ema_ready is False
    assert s7.by_tf["15m"].ema_fast is None
    assert s7.by_tf["15m"].ema_slow is None
    assert s7.by_tf["15m"].trend_score > 0.15
    assert s7.by_tf["15m"].trend_dir == 1
    assert s7.macro_ready is True

    ma.seed_klines("15m", all_25[7:12])
    s12 = eng2.snapshot(spot=all_25[11].close, ts_ns=all_25[11].close_ns, sigma_1m_bps=10.0)
    assert s12.by_tf["15m"].ready is True
    assert s12.by_tf["15m"].ema_ready is False
    assert s12.by_tf["15m"].ema_fast is not None
    assert s12.by_tf["15m"].ema_slope_bps is not None
    assert s12.by_tf["15m"].ema_slow is None
    assert s12.by_tf["15m"].trend_dir == 1

    ma.seed_klines("15m", all_25[12:21])
    s21 = eng2.snapshot(spot=all_25[20].close, ts_ns=all_25[20].close_ns, sigma_1m_bps=10.0)
    assert s21.by_tf["15m"].ready is True
    assert s21.by_tf["15m"].ema_ready is True
    assert s21.by_tf["15m"].ema_fast is not None
    assert s21.by_tf["15m"].ema_slow is not None
    assert s21.by_tf["15m"].trend_dir == 1

    # Compact telemetry dict is JSON-serializable
    payload = s21.to_dict()
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["macro_ready"] is True
    assert decoded["by_tf"]["15m"]["bars"] == 21
    assert decoded["by_tf"]["15m"]["ema_ready"] is True


def test_o1_caching_zero_recompute_intrabars_and_full_buffer_roll() -> None:
    # Small max_bars=60 (specs=() avoids default 220-period walls) to test deque saturation too
    ma = MultiTimeframeMAEngine(specs=(), max_bars=60)
    for tf in ALL_TIMEFRAMES:
        ma.seed_klines(tf, _make_bars(tf, _trend_closes(95_000.0, 25, 6.0)), now_ns=BASE_TS_NS)

    eng = MultiTimeframeTrendEngine(ma)
    eng.on_spot_tick(95_000.0, BASE_TS_NS + 1 * NS_PER_SEC)

    # First snapshot populates cache (1 compute per TF)
    first = eng.snapshot(spot=95_000.0, ts_ns=BASE_TS_NS + 1 * NS_PER_SEC)
    assert all(eng._recompute_counts[tf] == 1 for tf in ALL_TIMEFRAMES)

    # 50 intra-bar ticks & snapshots must NOT call closed_bars() or recompute closed EMAs
    with patch.object(ma, "closed_bars", wraps=ma.closed_bars) as spy_closed_bars:
        for sec in range(2, 52):
            px = 95_000.0 + (sec - 25) * 2.0
            ts = BASE_TS_NS + sec * NS_PER_SEC
            assert eng.on_spot_tick(px, ts) is False
            snap = eng.snapshot(spot=px, ts_ns=ts)
            assert snap.by_tf["1m"].ema_fast == first.by_tf["1m"].ema_fast
        assert spy_closed_bars.call_count == 0
    assert all(eng._recompute_counts[tf] == 1 for tf in ALL_TIMEFRAMES)

    # Crossing a 1m boundary invalidates ONLY 1m cache (not 5m/15m/1h)
    assert eng.on_spot_tick(95_100.0, BASE_TS_NS + 60 * NS_PER_SEC) is True
    eng.snapshot(spot=95_100.0, ts_ns=BASE_TS_NS + 60 * NS_PER_SEC)
    assert eng._recompute_counts["1m"] == 2
    assert eng._recompute_counts["5m"] == 1
    assert eng._recompute_counts["15m"] == 1
    assert eng._recompute_counts["1h"] == 1

    # Saturate 1m closed_bars deque to max_bars, then roll one more bar -> cache MUST still update
    max_len = ma._max_bars
    t_ns = BASE_TS_NS + 60 * NS_PER_SEC
    for i in range(max_len + 5):
        t_ns += 60 * NS_PER_SEC
        eng.on_spot_tick(95_200.0 + i * 5.0, t_ns)
    snap_sat_1 = eng.snapshot(spot=96_000.0, ts_ns=t_ns + 5 * NS_PER_SEC)
    assert ma.closed_bar_count("1m") == max_len
    recomp_before = eng._recompute_counts["1m"]

    # Roll one more 1m bar while count stays equal to max_len
    t_ns += 60 * NS_PER_SEC
    eng.on_spot_tick(98_000.0, t_ns)
    snap_sat_2 = eng.snapshot(spot=98_000.0, ts_ns=t_ns + 5 * NS_PER_SEC)
    assert ma.closed_bar_count("1m") == max_len
    assert eng._recompute_counts["1m"] == recomp_before + 1
    assert snap_sat_2.by_tf["1m"].ema_fast != snap_sat_1.by_tf["1m"].ema_fast
