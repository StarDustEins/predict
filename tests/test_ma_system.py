"""Comprehensive unit tests for strictly causal multi-scale MA system core."""

from __future__ import annotations

import json
import math
import unittest

import numpy as np
import pandas as pd

from predict.strategies.reactive_inplay import (
    DEFAULT_5M_BOUNCE_ANCHORS,
    DEFAULT_15M_BOUNCE_ANCHORS,
    DEFAULT_HTF_MA_SPECS,
    MASnapshot,
    MASystemConfig,
    check_ma_exit_signal,
    compute_invalidation_breach_atr,
    compute_ma_series,
    compute_ma_snapshot,
    evaluate_ma_swing_exit,
)


def _make_bars(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    start: str = "2026-01-01 00:00:00",
) -> pd.DataFrame:
    idx = pd.date_range(start, periods=len(closes), freq="1min", tz="UTC")
    return pd.DataFrame(
        {
            "open": np.asarray(opens, dtype=np.float64),
            "high": np.asarray(highs, dtype=np.float64),
            "low": np.asarray(lows, dtype=np.float64),
            "close": np.asarray(closes, dtype=np.float64),
        },
        index=idx,
    )


def _synth_random_walk(n: int = 400, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0, 0.0012, size=n)
    close = 3000.0 * np.exp(np.cumsum(rets))
    open_ = np.r_[3000.0, close[:-1]]
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.0001, 0.0008, size=n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.0001, 0.0008, size=n))
    return _make_bars(open_, high, low, close)


def _synth_chop_bars(n: int = 240) -> pd.DataFrame:
    """Small-amplitude sinusoidal oscillation hugging the MA with frequent crosses."""
    t = np.arange(n, dtype=np.float64)
    # Period ~ 6 bars -> ~6 crosses in 20 bars, tiny amplitude relative to bar range
    close = 3000.0 + 1.2 * np.sin(2.0 * np.pi * t / 6.0)
    open_ = np.r_[3000.0, close[:-1]]
    high = np.maximum(open_, close) + 1.4
    low = np.minimum(open_, close) - 1.4
    return _make_bars(open_, high, low, close)


def _synth_uptrend_pullback_bars(deep_to_slow: bool = False) -> pd.DataFrame:
    """Clean uptrend followed by a pullback to MA support and a lower-wick rejection rebound."""
    n_trend = 180
    base = 2900.0 + np.arange(n_trend, dtype=np.float64) * 1.15
    # Add mild realistic wave so price stays cleanly above EMA21/EMA60
    close = list(base)
    open_ = [2899.5, *base[:-1]]
    high = [max(o, c) + 1.0 for o, c in zip(open_, close, strict=True)]
    low = [min(o, c) - 0.8 for o, c in zip(open_, close, strict=True)]

    # Compute causal EMA21 & EMA60 at end of trend to place a realistic pullback
    c_ser = pd.Series(close, dtype=np.float64)
    ema21_now = float(c_ser.ewm(span=21, adjust=False).mean().iloc[-1])
    ema60_now = float(c_ser.ewm(span=60, adjust=False).mean().iloc[-1])
    target_ma = ema60_now if deep_to_slow else ema21_now

    # Smooth 4-bar pullback from trend peak down toward target_ma
    peak = close[-1]
    steps = 5 if deep_to_slow else 4
    for k in range(1, steps):
        frac = k / float(steps)
        prev_c = close[-1]
        next_c = peak + (target_ma + 1.2 - peak) * frac
        open_.append(prev_c)
        close.append(next_c)
        high.append(max(prev_c, next_c) + 0.5)
        low.append(min(prev_c, next_c) - 0.5)

    # Recompute exact causal MA at the closed bar just before the rejection bar
    c_pre = pd.Series(close, dtype=np.float64)
    ma_span = 60 if deep_to_slow else 21
    exact_ma = float(c_pre.ewm(span=ma_span, adjust=False).mean().iloc[-1])

    # Rejection / rebound bar: opens above MA, wicks onto/below MA, reclaims strongly
    bar_o = exact_ma + 0.6
    bar_l = exact_ma - 0.5
    bar_c = exact_ma + 2.2
    bar_h = bar_c + 0.3
    open_.append(bar_o)
    high.append(bar_h)
    low.append(bar_l)
    close.append(bar_c)
    return _make_bars(np.array(open_), np.array(high), np.array(low), np.array(close))


def _synth_downtrend_rally_bars() -> pd.DataFrame:
    """Clean downtrend followed by a rally into MA resistance and upper-wick rejection rollover."""
    n_trend = 180
    base = 3150.0 - np.arange(n_trend, dtype=np.float64) * 1.15
    close = list(base)
    open_ = [3150.5, *base[:-1]]
    high = [max(o, c) + 0.8 for o, c in zip(open_, close, strict=True)]
    low = [min(o, c) - 1.0 for o, c in zip(open_, close, strict=True)]

    c_ser = pd.Series(close, dtype=np.float64)
    ema21_now = float(c_ser.ewm(span=21, adjust=False).mean().iloc[-1])

    trough = close[-1]
    steps = 4
    for k in range(1, steps):
        frac = k / float(steps)
        prev_c = close[-1]
        next_c = trough + (ema21_now - 1.2 - trough) * frac
        open_.append(prev_c)
        close.append(next_c)
        high.append(max(prev_c, next_c) + 0.5)
        low.append(min(prev_c, next_c) - 0.5)

    c_pre = pd.Series(close, dtype=np.float64)
    exact_ma = float(c_pre.ewm(span=21, adjust=False).mean().iloc[-1])

    # Bearish shooting-star / rollover bar: opens below MA, wicks above MA, closes below
    bar_o = exact_ma - 0.6
    bar_h = exact_ma + 0.5
    bar_c = exact_ma - 2.2
    bar_l = bar_c - 0.3
    open_.append(bar_o)
    high.append(bar_h)
    low.append(bar_l)
    close.append(bar_c)
    return _make_bars(np.array(open_), np.array(high), np.array(low), np.array(close))


class TestMASystemCore(unittest.TestCase):
    def test_zero_lookahead_bit_for_bit(self) -> None:
        """Mutating future bars after timestamp t must produce bit-for-bit identical output at t."""
        df = _synth_random_walk(n=420, seed=7)
        # Check across multiple timestamps including 5m and 15m boundary minutes
        for t_idx in (150, 299, 300, 314, 315):
            mutated = df.copy()
            mutated.iloc[t_idx + 1 :, :] = mutated.iloc[t_idx + 1 :, :] * 1.45

            for live_mode in (True, False):
                snap_orig = compute_ma_snapshot(
                    df.iloc[: t_idx + 1], horizon_min=15, last_row_is_live=live_mode
                )
                snap_from_mut_prefix = compute_ma_snapshot(
                    mutated.iloc[: t_idx + 1], horizon_min=15, last_row_is_live=live_mode
                )
                self.assertEqual(snap_orig, snap_from_mut_prefix)

                ser_orig = compute_ma_series(df, horizon_min=15, last_row_is_live=live_mode)
                ser_mut = compute_ma_series(mutated, horizon_min=15, last_row_is_live=live_mode)
                pd.testing.assert_frame_equal(
                    ser_orig.iloc[: t_idx + 1],
                    ser_mut.iloc[: t_idx + 1],
                    check_exact=True,
                )

    def test_higher_tf_strictly_closed_bars_only(self) -> None:
        """Incomplete higher-TF bars must never leak into MA values before close."""
        # 50 minutes: 00:00 .. 00:49 -> 10 complete 5m bars (00:00..00:05 up to 00:45..00:50)
        n = 50
        closes = np.arange(100.0, 100.0 + n, dtype=np.float64)
        df = _make_bars(closes, closes + 0.5, closes - 0.5, closes)
        cfg = MASystemConfig(
            horizon_min=5,
            htf_ma_specs=((5, 2, "sma"), (15, 2, "sma")),
        )

        # At index 14 (00:14) with last_row_is_live=True:
        # Closed bars are 00:00..00:13 -> only 00:00..00:05 (close=104) and 00:05..00:10 (close=109)
        # are completed 5m bars; 00:10..00:15 is NOT closed yet!
        snap_14_live = compute_ma_snapshot(df.iloc[:15], config=cfg, last_row_is_live=True)
        self.assertIn("ma2_5m", snap_14_live.ma_levels)
        self.assertAlmostEqual(snap_14_live.ma_levels["ma2_5m"], (104.0 + 109.0) / 2.0, places=9)
        self.assertNotIn("ma2_15m", snap_14_live.ma_levels)

        # At index 15 (00:15) with last_row_is_live=True:
        # Closed bars are 00:00..00:14 -> 00:10..00:15 (close=114) IS now closed!
        snap_15_live = compute_ma_snapshot(df.iloc[:16], config=cfg, last_row_is_live=True)
        self.assertAlmostEqual(snap_15_live.ma_levels["ma2_5m"], (109.0 + 114.0) / 2.0, places=9)
        # Only 1 closed 15m bar (00:00..00:15) -> ma2_15m still lacks warmup
        self.assertNotIn("ma2_15m", snap_15_live.ma_levels)

        # At index 30 (00:30) with last_row_is_live=True:
        # Two closed 15m bars exist: 00:00..00:15 (close=114) and 00:15..00:30 (close=129)
        snap_30_live = compute_ma_snapshot(df.iloc[:31], config=cfg, last_row_is_live=True)
        self.assertIn("ma2_15m", snap_30_live.ma_levels)
        self.assertAlmostEqual(snap_30_live.ma_levels["ma2_15m"], (114.0 + 129.0) / 2.0, places=9)

        # At index 29 (00:29) with last_row_is_live=True: 00:15..00:30 is NOT closed yet!
        snap_29_live = compute_ma_snapshot(df.iloc[:30], config=cfg, last_row_is_live=True)
        self.assertNotIn("ma2_15m", snap_29_live.ma_levels)

        # At index 29 (00:29) with last_row_is_live=False (00:29 just closed at 00:30):
        # 00:15..00:30 IS now closed!
        snap_29_closed = compute_ma_snapshot(df.iloc[:30], config=cfg, last_row_is_live=False)
        self.assertIn("ma2_15m", snap_29_closed.ma_levels)
        self.assertAlmostEqual(snap_29_closed.ma_levels["ma2_15m"], (114.0 + 129.0) / 2.0, places=9)

    def test_series_snapshot_exact_parity(self) -> None:
        """compute_ma_series matches compute_ma_snapshot bar-by-bar in live & closed modes."""
        # Combine trend, pullback, chop, and downtrend segments to exercise all code paths
        df = _synth_random_walk(n=360, seed=123)
        sample_indices = (0, 1, 10, 35, 75, 140, 210, 299, 300, 359)

        for horizon in (5, 15):
            cfg = MASystemConfig.for_horizon(horizon)
            for live_mode in (False, True):
                series = compute_ma_series(
                    df, horizon_min=horizon, config=cfg, last_row_is_live=live_mode
                )
                self.assertEqual(len(series), len(df))
                for idx in sample_indices:
                    snap = compute_ma_snapshot(
                        df.iloc[: idx + 1],
                        horizon_min=horizon,
                        config=cfg,
                        last_row_is_live=live_mode,
                    )
                    row = series.iloc[idx]

                    self.assertAlmostEqual(snap.spot, float(row["spot"]), places=12)
                    self.assertAlmostEqual(snap.atr_1m, float(row["atr_1m"]), places=12)
                    self.assertEqual(snap.trend_regime, row["trend_regime"])
                    self.assertAlmostEqual(
                        snap.ribbon_spread_atr, float(row["ribbon_spread_atr"]), places=12
                    )
                    self.assertEqual(snap.cross_count_recent, int(row["cross_count_recent"]))
                    self.assertEqual(snap.nearest_ma_name, row["nearest_ma_name"])
                    if snap.nearest_ma_value is None:
                        self.assertTrue(pd.isna(row["nearest_ma_value"]))
                    else:
                        self.assertAlmostEqual(
                            snap.nearest_ma_value, float(row["nearest_ma_value"]), places=12
                        )
                    self.assertAlmostEqual(
                        snap.nearest_ma_dist_atr, float(row["nearest_ma_dist_atr"]), places=12
                    )
                    self.assertEqual(snap.is_chop, bool(row["is_chop"]))
                    self.assertAlmostEqual(snap.chop_score, float(row["chop_score"]), places=12)
                    self.assertEqual(snap.chop_reasons, row["chop_reasons"])
                    self.assertEqual(snap.bounce_side, row["bounce_side"])
                    self.assertEqual(snap.bounce_kind, row["bounce_kind"])
                    self.assertAlmostEqual(
                        snap.bounce_strength, float(row["bounce_strength"]), places=12
                    )
                    self.assertEqual(snap.touched_ma_name, row["touched_ma_name"])
                    if snap.touched_ma_value is None:
                        self.assertTrue(pd.isna(row["touched_ma_value"]))
                    else:
                        self.assertAlmostEqual(
                            snap.touched_ma_value, float(row["touched_ma_value"]), places=12
                        )
                    self.assertAlmostEqual(
                        snap.prior_excursion_atr, float(row["prior_excursion_atr"]), places=12
                    )
                    self.assertAlmostEqual(
                        snap.rejection_score, float(row["rejection_score"]), places=12
                    )
                    self.assertEqual(snap.target_ma_name, row["target_ma_name"])
                    if snap.target_dist_atr is None:
                        self.assertTrue(pd.isna(row["target_dist_atr"]))
                    else:
                        self.assertAlmostEqual(
                            snap.target_dist_atr, float(row["target_dist_atr"]), places=12
                        )
                    self.assertAlmostEqual(
                        snap.invalidation_breach_atr,
                        float(row["invalidation_breach_atr"]),
                        places=12,
                    )

                    # Every configured MA column matches ma_levels presence and value
                    for ma_name in cfg.all_ma_names():
                        val = float(row[ma_name])
                        if math.isfinite(val):
                            self.assertIn(ma_name, snap.ma_levels)
                            self.assertAlmostEqual(snap.ma_levels[ma_name], val, places=12)
                        else:
                            self.assertNotIn(ma_name, snap.ma_levels)

    def test_scenario_chop_near_ma_skips_bounce(self) -> None:
        """Small-amplitude whipsaw oscillation near MA must trigger is_chop and block signals."""
        df = _synth_chop_bars(n=240)
        for horizon in (5, 15):
            snap = compute_ma_snapshot(df, horizon_min=horizon, last_row_is_live=True)
            self.assertTrue(snap.is_chop)
            self.assertGreaterEqual(snap.chop_score, 0.55)
            self.assertTrue(len(snap.chop_reasons) >= 2)
            self.assertIn("ma_whipsaw", snap.chop_reasons)
            self.assertIsNone(snap.bounce_side)
            self.assertIsNone(snap.bounce_kind)
            self.assertEqual(snap.bounce_strength, 0.0)

    def test_scenario_uptrend_pullback_support_bounce(self) -> None:
        """Clean uptrend + genuine pullback to MA support + rejection -> UP support_pullback."""
        df = _synth_uptrend_pullback_bars(deep_to_slow=False)
        # Default 15m config excludes noisy 1m fast/mid MAs from bounce triggers
        snap_default = compute_ma_snapshot(df, horizon_min=15, last_row_is_live=True)
        self.assertIsNone(snap_default.bounce_side)

        # When ema21_1m/ema60_1m are explicitly enabled as bounce_anchors, pullback triggers UP
        cfg_1m = MASystemConfig(horizon_min=15, bounce_anchors=("ema21_1m", "ema60_1m"))
        snap = compute_ma_snapshot(df, config=cfg_1m, last_row_is_live=True)
        self.assertFalse(snap.is_chop)
        self.assertEqual(snap.trend_regime, "up")
        self.assertEqual(snap.bounce_side, "UP")
        self.assertEqual(snap.bounce_kind, "support_pullback")
        self.assertEqual(snap.touched_ma_name, "ema21_1m")
        self.assertIsNotNone(snap.touched_ma_value)
        self.assertGreaterEqual(snap.prior_excursion_atr, 1.20)
        self.assertGreaterEqual(snap.rejection_score, 0.45)
        self.assertGreater(snap.bounce_strength, 0.55)
        self.assertEqual(snap.invalidation_breach_atr, 0.0)

        # Positive micro-slope & 3s return boosts bounce_strength vs falling-knife micro-slope
        snap_boost = compute_ma_snapshot(
            df, config=cfg_1m, slope_5s=1.2, ret3_bps=4.0, last_row_is_live=True
        )
        snap_knife = compute_ma_snapshot(
            df, config=cfg_1m, slope_5s=-2.0, ret3_bps=-10.0, last_row_is_live=True
        )
        self.assertEqual(snap_boost.bounce_side, "UP")
        self.assertGreaterEqual(snap_boost.rejection_score, snap_knife.rejection_score)

        # Deeper pullback to EMA60 while EMA21 sits overhead exposes EMA21 as opposing TP target
        df_deep = _synth_uptrend_pullback_bars(deep_to_slow=True)
        snap_deep = compute_ma_snapshot(df_deep, config=cfg_1m, last_row_is_live=True)
        self.assertFalse(snap_deep.is_chop)
        self.assertEqual(snap_deep.bounce_side, "UP")
        self.assertEqual(snap_deep.bounce_kind, "support_pullback")
        self.assertIsNotNone(snap_deep.target_ma_name)
        self.assertIsNotNone(snap_deep.target_dist_atr)
        assert snap_deep.target_dist_atr is not None
        self.assertGreater(snap_deep.target_dist_atr, 0.0)

    def test_scenario_downtrend_rally_resistance_bounce(self) -> None:
        """Clean downtrend + rally into MA resistance + rollover -> DOWN resistance_touch."""
        df = _synth_downtrend_rally_bars()
        cfg_1m = MASystemConfig(horizon_min=15, bounce_anchors=("ema21_1m", "ema60_1m"))
        snap = compute_ma_snapshot(df, config=cfg_1m, last_row_is_live=True)
        self.assertFalse(snap.is_chop)
        self.assertEqual(snap.trend_regime, "down")
        self.assertEqual(snap.bounce_side, "DOWN")
        self.assertEqual(snap.bounce_kind, "resistance_touch")
        self.assertEqual(snap.touched_ma_name, "ema21_1m")
        self.assertIsNotNone(snap.touched_ma_value)
        self.assertGreaterEqual(snap.prior_excursion_atr, 1.20)
        self.assertGreaterEqual(snap.rejection_score, 0.45)
        self.assertGreater(snap.bounce_strength, 0.55)
        self.assertEqual(snap.invalidation_breach_atr, 0.0)

    def test_edge_cases_short_nan_flat_and_json_cleanliness(self) -> None:
        """Empty, short history, NaN rows, flat prices, and open_time column handle gracefully."""
        # 1. Empty DataFrame
        empty_df = pd.DataFrame(columns=["open", "high", "low", "close"])
        snap_empty = compute_ma_snapshot(empty_df, spot_now=3000.0)
        self.assertEqual(snap_empty.spot, 3000.0)
        self.assertEqual(snap_empty.ma_levels, {})
        self.assertIsNone(snap_empty.bounce_side)
        json.dumps(snap_empty.to_extra_dict(), allow_nan=False)

        ser_empty = compute_ma_series(empty_df)
        self.assertTrue(ser_empty.empty)

        # 2. Single-row and short history (15 bars: only ema7_1m warmed up)
        for length in (1, 5, 15):
            short_df = _synth_random_walk(n=length, seed=9)
            snap = compute_ma_snapshot(short_df, horizon_min=5, last_row_is_live=True)
            self.assertGreater(snap.atr_1m, 0.0)
            self.assertTrue(math.isfinite(snap.chop_score))
            payload = snap.to_extra_dict()
            dumped = json.dumps(payload, allow_nan=False)
            self.assertNotIn("NaN", dumped)
            if length == 15:
                self.assertIn("ema7_1m", snap.ma_levels)
                self.assertNotIn("ema21_1m", snap.ma_levels)
                self.assertNotIn("ema7_5m", snap.ma_levels)

        # 3. Embedded NaN and invalid non-positive values
        noisy = _synth_random_walk(n=120, seed=11)
        noisy.iloc[40:43, :] = np.nan
        noisy.iloc[80, 3] = -5.0
        noisy.iloc[-1, :] = np.nan
        snap_noisy = compute_ma_snapshot(noisy, horizon_min=15, last_row_is_live=True)
        self.assertGreater(snap_noisy.spot, 0.0)
        self.assertGreater(snap_noisy.atr_1m, 0.0)
        json.dumps(snap_noisy.to_extra_dict(), allow_nan=False)

        # 4. Completely flat price series
        flat = np.full(200, 100.0, dtype=np.float64)
        flat_df = _make_bars(flat, flat, flat, flat)
        snap_flat = compute_ma_snapshot(flat_df, horizon_min=15, last_row_is_live=True)
        self.assertTrue(snap_flat.is_chop)
        self.assertIsNone(snap_flat.bounce_side)
        self.assertGreater(snap_flat.atr_1m, 0.0)
        json.dumps(snap_flat.to_extra_dict(), allow_nan=False)

        # 5. open_time column instead of DatetimeIndex
        df_ot = (
            _synth_random_walk(n=100, seed=5)
            .reset_index()
            .rename(columns={"index": "open_time"})
        )
        snap_ot = compute_ma_snapshot(df_ot, horizon_min=5, last_row_is_live=True)
        self.assertIn("ema7_5m", snap_ot.ma_levels)
        json.dumps(snap_ot.to_extra_dict(), allow_nan=False)

        # 6. Validation errors
        with self.assertRaises(ValueError):
            MASystemConfig(ema_fast=21, ema_mid=7, ema_slow=60)
        with self.assertRaises(ValueError):
            compute_ma_snapshot(pd.DataFrame({"close": [100.0]}))

    def test_swing_exit_tp_trailing_opposing_and_ma_break_sl(self) -> None:
        """Verify early TP, trailing profit lock, opposing MA / stall TP, and MA-break SL."""
        base_snap = MASnapshot(
            spot=3010.0,
            atr_1m=2.0,
            ma_levels={"ema7_1m": 3009.0, "ema21_1m": 3005.0, "ema60_1m": 3010.4},
            trend_regime="up",
            ribbon_spread_atr=2.5,
            cross_count_recent=0,
            nearest_ma_name="ema60_1m",
            nearest_ma_value=3010.4,
            nearest_ma_dist_atr=-0.2,
            is_chop=False,
            chop_score=0.1,
            chop_reasons=(),
            bounce_side=None,
            bounce_kind=None,
            bounce_strength=0.0,
            touched_ma_name=None,
            touched_ma_value=None,
            prior_excursion_atr=0.0,
            rejection_score=0.0,
            target_ma_name=None,
            target_dist_atr=None,
            invalidation_breach_atr=0.0,
        )

        # Hold timer blocks premature TP
        self.assertIsNone(
            evaluate_ma_swing_exit(
                base_snap,
                side="UP",
                horizon_min=15,
                held_s=10.0,
                secs_left=600.0,
                cost_px=0.45,
                net_bid=0.62,
                entry_ma_value=3005.0,
            )
        )

        # 1. Hard swing TP after min hold
        self.assertEqual(
            evaluate_ma_swing_exit(
                base_snap,
                side="UP",
                horizon_min=15,
                held_s=35.0,
                secs_left=600.0,
                cost_px=0.45,
                net_bid=0.58,
                entry_ma_value=3005.0,
            ),
            "ma_swing_tp",
        )

        # 2. Trailing profit pullback lock
        self.assertEqual(
            evaluate_ma_swing_exit(
                base_snap,
                side="UP",
                horizon_min=15,
                held_s=40.0,
                secs_left=600.0,
                cost_px=0.45,
                net_bid=0.50,
                peak_net_bid=0.54,
                entry_ma_value=3005.0,
            ),
            "ma_trailing_tp",
        )

        # 3a. Opposing overhead MA reached while in profit (+6c, ema60_1m at 3010.4 vs spot 3010.0)
        self.assertEqual(
            evaluate_ma_swing_exit(
                base_snap,
                side="UP",
                horizon_min=15,
                held_s=40.0,
                secs_left=600.0,
                cost_px=0.45,
                net_bid=0.51,
                entry_ma_value=3005.0,
            ),
            "ma_opposing_tp",
        )

        # 3b. Momentum stall while in profit (even with no opposing MA nearby)
        clear_sky_snap = MASnapshot(
            **{
                **{f: getattr(base_snap, f) for f in base_snap.__slots__},
                "ma_levels": {"ema7_1m": 3008.0, "ema21_1m": 3005.0},
            }
        )
        self.assertIsNone(
            evaluate_ma_swing_exit(
                clear_sky_snap,
                side="UP",
                horizon_min=15,
                held_s=40.0,
                secs_left=600.0,
                cost_px=0.45,
                net_bid=0.51,
                entry_ma_value=3005.0,
                side_d_slp=0.10,
            )
        )
        self.assertEqual(
            evaluate_ma_swing_exit(
                clear_sky_snap,
                side="UP",
                horizon_min=15,
                held_s=40.0,
                secs_left=600.0,
                cost_px=0.45,
                net_bid=0.51,
                entry_ma_value=3005.0,
                side_d_slp=-0.40,
            ),
            "ma_opposing_tp",
        )

        # 4. MA-break invalidation SL (UP breaks 1.0 ATR below entry_ma=3005.0 -> spot=3003.0)
        broken_up = MASnapshot(
            **{
                **{f: getattr(clear_sky_snap, f) for f in clear_sky_snap.__slots__},
                "spot": 3003.0,
            }
        )
        self.assertAlmostEqual(
            compute_invalidation_breach_atr(broken_up, "UP", 3005.0), 1.0, places=6
        )
        # Blocked when secs_left too low
        self.assertIsNone(
            check_ma_exit_signal(
                broken_up,
                side="UP",
                horizon_min=15,
                held_s=50.0,
                secs_left=40.0,
                cost_px=0.50,
                net_bid=0.40,
                entry_ma_value=3005.0,
            )
        )
        # Triggers when hold time, secs_left, and min_bid satisfied
        self.assertEqual(
            check_ma_exit_signal(
                broken_up,
                side="UP",
                horizon_min=15,
                held_s=50.0,
                secs_left=300.0,
                cost_px=0.50,
                net_bid=0.40,
                entry_ma_value=3005.0,
            ),
            "ma_break_sl",
        )

        # Symmetric DOWN MA-break invalidation SL:
        # 5m default disables ma_break_sl (invalidation_break_atr=None) to avoid wick stop-outs
        broken_dn = MASnapshot(
            **{
                **{f: getattr(clear_sky_snap, f) for f in clear_sky_snap.__slots__},
                "spot": 3007.0,
            }
        )
        self.assertAlmostEqual(
            compute_invalidation_breach_atr(broken_dn, "DOWN", 3005.0), 1.0, places=6
        )
        self.assertIsNone(
            evaluate_ma_swing_exit(
                broken_dn,
                side="DOWN",
                horizon_min=5,
                held_s=25.0,
                secs_left=120.0,
                cost_px=0.50,
                net_bid=0.42,
                entry_ma_value=3005.0,
            )
        )
        # Explicit invalidation_break_atr on 5m re-enables ma_break_sl
        cfg_5m_sl = MASystemConfig.from_extra(5, {"ma_break_atr": 0.75})
        self.assertEqual(
            evaluate_ma_swing_exit(
                broken_dn,
                side="DOWN",
                horizon_min=5,
                held_s=25.0,
                secs_left=120.0,
                cost_px=0.50,
                net_bid=0.42,
                entry_ma_value=3005.0,
                config=cfg_5m_sl,
            ),
            "ma_break_sl",
        )
        # Explicit invalidation_break_atr=None on 15m disables ma_break_sl (A/B hold mode)
        cfg_15m_no_sl = MASystemConfig.from_extra(15, {"ma_break_atr": None})
        self.assertIsNone(
            evaluate_ma_swing_exit(
                broken_up,
                side="UP",
                horizon_min=15,
                held_s=50.0,
                secs_left=300.0,
                cost_px=0.50,
                net_bid=0.40,
                entry_ma_value=3005.0,
                config=cfg_15m_no_sl,
            )
        )

        # Non-finite net_bid safely returns None
        self.assertIsNone(
            evaluate_ma_swing_exit(
                broken_up,
                side="UP",
                horizon_min=15,
                held_s=50.0,
                secs_left=300.0,
                cost_px=0.50,
                net_bid=float("nan"),
                entry_ma_value=3005.0,
            )
        )

    def test_series_snapshot_parity_on_active_bounce_and_chop_scenarios(self) -> None:
        """Parity holds on rows with active UP/DOWN bounces and chop flags."""
        cfg_1m = MASystemConfig(horizon_min=15, bounce_anchors=("ema21_1m", "ema60_1m"))
        for df, expected_side, expected_chop in (
            (_synth_uptrend_pullback_bars(deep_to_slow=False), "UP", False),
            (_synth_uptrend_pullback_bars(deep_to_slow=True), "UP", False),
            (_synth_downtrend_rally_bars(), "DOWN", False),
            (_synth_chop_bars(n=200), None, True),
        ):
            snap = compute_ma_snapshot(df, config=cfg_1m, last_row_is_live=True)
            ser = compute_ma_series(df, config=cfg_1m, last_row_is_live=True)
            row = ser.iloc[-1]
            self.assertEqual(snap.bounce_side, expected_side)
            self.assertEqual(row["bounce_side"], expected_side)
            self.assertEqual(snap.is_chop, expected_chop)
            self.assertEqual(bool(row["is_chop"]), expected_chop)
            self.assertEqual(snap.bounce_kind, row["bounce_kind"])
            self.assertAlmostEqual(snap.bounce_strength, float(row["bounce_strength"]), places=12)
            self.assertEqual(snap.touched_ma_name, row["touched_ma_name"])
            self.assertEqual(snap.target_ma_name, row["target_ma_name"])
            self.assertAlmostEqual(snap.chop_score, float(row["chop_score"]), places=12)

    def test_live_feed_frame_compatibility(self) -> None:
        """compute_ma_snapshot works directly on MarketFeedState.build_live_pair_frames output."""
        from scripts.reactive_paper_service import MarketFeedState

        feed = MarketFeedState()
        base_ms = 1_760_000_040_000  # Exact 60s boundary
        rows = [
            [
                base_ms + i * 60_000,
                f"{3000.0 + i * 0.2:.2f}",
                f"{3001.0 + i * 0.2:.2f}",
                f"{2999.0 + i * 0.2:.2f}",
                f"{3000.2 + i * 0.2:.2f}",
                "100",
                0,
                "0",
                0,
                "50",
            ]
            for i in range(420)
        ]
        for sym in ("BTCUSDT", "ETHUSDT"):
            feed.ingest_kline_rows(sym, False, rows)
            feed.ingest_kline_rows(sym, True, rows)
        now_sec = (base_ms // 1000) + 420 * 60 + 25
        for s in range(now_sec - 59, now_sec + 1):
            for sym in ("BTCUSDT", "ETHUSDT"):
                feed.ingest_trade(sym, False, s * 1000, 3084.5, 1.0, False)
                feed.ingest_trade(sym, True, s * 1000, 3084.5, 1.0, True)
        frames = feed.build_live_pair_frames(now_sec)
        self.assertIsNotNone(frames)
        assert frames is not None
        btc_df, _eth_df = frames
        snap = compute_ma_snapshot(btc_df, spot_now=3084.5, horizon_min=15, last_row_is_live=True)
        expected_mas = (
            "ema7_1m",
            "ema21_1m",
            "ema60_1m",
            "ema120_1m",
            "ema7_5m",
            "ema20_5m",
            "ema50_5m",
            "ema7_15m",
            "ema20_15m",
        )
        for expected_ma in expected_mas:
            self.assertIn(expected_ma, snap.ma_levels)
        json.dumps(snap.to_extra_dict(), allow_nan=False)

    def test_bounce_anchors_defaults_from_extra_and_snapshot_roundtrip(self) -> None:
        """Verify empirical OOS HTF EMA defaults, bounce_anchors filtering, and from_extra."""
        self.assertEqual(
            DEFAULT_HTF_MA_SPECS,
            ((5, 7, "ema"), (5, 20, "ema"), (5, 50, "ema"), (15, 7, "ema"), (15, 20, "ema")),
        )
        cfg5 = MASystemConfig.for_horizon(5)
        cfg15 = MASystemConfig.for_horizon(15)
        self.assertEqual(cfg5.candidate_ma_names(), DEFAULT_5M_BOUNCE_ANCHORS)
        self.assertEqual(cfg15.candidate_ma_names(), DEFAULT_15M_BOUNCE_ANCHORS)
        for cfg in (cfg5, cfg15):
            self.assertNotIn("ema7_1m", cfg.candidate_ma_names())
            self.assertNotIn("ema21_1m", cfg.candidate_ma_names())
        self.assertIsNone(cfg5.invalidation_break_atr)
        self.assertEqual(cfg5.exit_tp_min_hold_s, 10.0)
        self.assertEqual(cfg15.invalidation_break_atr, 0.75)
        self.assertEqual(cfg15.exit_tp_min_hold_s, 15.0)

        # Symbol-aware fee-adjusted defaults & overrides via from_extra
        eth_cfg = MASystemConfig.from_extra(5, {"min_hold_s": 12.0}, symbol="ETH")
        btc_cfg = MASystemConfig.from_extra(15, {"ma_break_atr": None}, symbol="BTC")
        self.assertAlmostEqual(eth_cfg.exit_tp_target_gain, 0.08, places=9)
        self.assertEqual(eth_cfg.exit_tp_min_hold_s, 12.0)
        self.assertAlmostEqual(btc_cfg.exit_tp_target_gain, 0.10, places=9)
        self.assertIsNone(btc_cfg.invalidation_break_atr)

        custom = MASystemConfig.from_extra(
            15,
            {
                "tp_net_cents": 9.0,
                "trailing_arm_cents": 6.5,
                "trailing_drawdown_cents": 2.5,
                "bounce_anchors": ["ema50_5m"],
                "unrelated_strategy_flag": True,
            },
            symbol="ETH",
        )
        self.assertAlmostEqual(custom.exit_tp_target_gain, 0.09, places=9)
        self.assertAlmostEqual(custom.exit_trailing_arm_gain, 0.065, places=9)
        self.assertAlmostEqual(custom.exit_trailing_drawdown, 0.025, places=9)
        self.assertEqual(custom.candidate_ma_names(), ("ema50_5m",))

        # Empty bounce_anchors cleanly disables bounces without error
        empty_cfg = MASystemConfig(horizon_min=15, bounce_anchors=())
        df = _synth_random_walk(n=120, seed=3)
        snap = compute_ma_snapshot(df, config=empty_cfg, last_row_is_live=True)
        self.assertIsNone(snap.bounce_side)
        # Round-trip MASnapshot <-> extra dict
        rebuilt = MASnapshot.from_extra_dict(snap.to_extra_dict())
        self.assertEqual(rebuilt, snap)

        # Unknown bounce anchor raises ValueError
        with self.assertRaises(ValueError):
            MASystemConfig.from_extra(15, {"bounce_anchors": ["nonexistent_ma"]})


if __name__ == "__main__":
    unittest.main()
