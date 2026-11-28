"""Unit tests for reactive cross-asset 15m/5m feature parity and execution helpers."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from predict.strategies.reactive_inplay import (
    compute_asset_feature_frame,
    fit_reactive_bundle,
    load_reactive_bundle,
    polymarket_fee,
    save_reactive_bundle,
)
from scripts.reactive_paper_service import (
    MarketFeedState,
    OrderbookLadder,
    _calibrate_live_prob,
    _evaluate_dyn_exit,
    _fmt_win_bjt,
    _init_db,
    _side_cn,
    walk_asks_usd,
    walk_bids_usd,
)


def _synth_ohlcv(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2026-01-01", periods=n, freq="1min", tz="UTC")
    rets = rng.normal(0.0, 0.001, size=n)
    close = 3000.0 * np.exp(np.cumsum(rets))
    open_ = np.r_[3000.0, close[:-1]]
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.0, 0.0005, size=n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.0, 0.0005, size=n))
    vol = rng.uniform(50.0, 300.0, size=n)
    tb = vol * rng.uniform(0.3, 0.7, size=n)
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
            "taker_buy_base": tb,
            "p_open": open_,
            "p_high": high,
            "p_low": low,
            "p_close": close,
            "p_volume": vol * 1.2,
            "p_taker_buy_base": tb * 1.2,
        },
        index=ts,
    )


class TestReactiveInplay(unittest.TestCase):
    def test_features_and_bundle_roundtrip(self) -> None:
        btc = _synth_ohlcv(3500, seed=1)
        eth = _synth_ohlcv(3500, seed=2)
        v_mat, a_mat = compute_asset_feature_frame(eth, btc)
        self.assertEqual(v_mat.shape, (3500, 10))
        self.assertEqual(a_mat.shape, (3500, 23))
        self.assertTrue(np.isfinite(v_mat).all())
        self.assertTrue(np.isfinite(a_mat).all())

        bundle = fit_reactive_bundle(eth, btc, symbol="ETH", horizon_min=15, train_days=0)
        with TemporaryDirectory() as tmp:
            save_reactive_bundle(bundle, Path(tmp))
            loaded = load_reactive_bundle(Path(tmp), "ETH", 15)
            p_bs, p_mm, p_mod = loaded.predict_point(
                v_mat[-1],
                a_mat[-1],
                spot_now=float(eth["close"].iloc[-1] * 1.002),
                spot_open=float(eth["close"].iloc[-1]),
                secs_to_end=420.0,
            )
            self.assertGreater(p_bs, 0.5)
            self.assertTrue(0.005 <= p_mm <= 0.995)
            self.assertTrue(0.005 <= p_mod <= 0.995)

    def test_orderbook_depth_and_feed_rolling(self) -> None:
        lad = OrderbookLadder()
        lad.set_full(
            [{"price": "0.49", "size": "40"}, {"price": "0.48", "size": "100"}],
            [{"price": "0.51", "size": "20"}, {"price": "0.53", "size": "50"}],
            ts=1.0,
        )
        vwap, sh, spent = walk_asks_usd(lad.asks, 10.0)
        self.assertIsNotNone(vwap)
        self.assertAlmostEqual(spent, 10.0, places=6)
        # First level 20 * 0.51 = $10.20 >= $10.0 -> fills cleanly at 0.51
        self.assertAlmostEqual(float(vwap), 0.51, places=6)
        b_vwap, proc = walk_bids_usd(lad.bids, sh)
        self.assertIsNotNone(b_vwap)
        self.assertGreater(proc, 0.0)
        self.assertAlmostEqual(float(polymarket_fee(0.50, 0.01)), 0.0025, places=6)

        lad.apply_delta("SELL", 0.50, 30.0, best_bid=0.49, best_ask=0.50, ts=2.0)
        self.assertEqual(lad.best_ask, 0.50)

        feed = MarketFeedState()
        base_ms = 1_760_000_040_000  # Exact 60s boundary
        rows = [
            [base_ms + i * 60_000, "3000", "3001", "2999", "3000.5", "100", 0, "0", 0, "50"]
            for i in range(400)
        ]
        feed.ingest_kline_rows("BTCUSDT", False, rows)
        feed.ingest_kline_rows("BTCUSDT", True, rows)
        feed.ingest_kline_rows("ETHUSDT", False, rows)
        feed.ingest_kline_rows("ETHUSDT", True, rows)
        now_sec = (base_ms // 1000) + 400 * 60 + 15
        for s in range(now_sec - 59, now_sec + 1):
            feed.ingest_trade("BTCUSDT", False, s * 1000, 3001.0, 1.5, False)
            feed.ingest_trade("BTCUSDT", True, s * 1000, 3001.0, 2.0, True)
            feed.ingest_trade("ETHUSDT", False, s * 1000, 3002.0, 1.5, False)
            feed.ingest_trade("ETHUSDT", True, s * 1000, 3002.0, 2.0, True)
        frames = feed.build_live_pair_frames(now_sec)
        self.assertIsNotNone(frames)
        assert frames is not None
        self.assertEqual(len(frames[0]), 401)
        self.assertEqual(len(frames[1]), 401)
        # Rolling 60s bar must aggregate all 60 seconds cleanly (60 * 1.5 = 90.0)
        self.assertAlmostEqual(float(frames[0]["volume"].iloc[-1]), 90.0, places=6)
        self.assertAlmostEqual(float(frames[1]["p_volume"].iloc[-1]), 120.0, places=6)

        # Chainlink + basis EMA tracking
        feed.ingest_chainlink("ETH", now_sec * 1000, 3000.0, float(now_sec))
        self.assertAlmostEqual(feed.basis_ema["ETH"], 2.0, places=6)
        # If Binance Spot jumps +1.0 while Chainlink lags, live oracle spot follows instantly
        feed.ingest_trade("ETHUSDT", False, (now_sec + 1) * 1000, 3003.0, 1.0, False)
        live_spot = feed.get_live_oracle_spot("ETH", float(now_sec + 1))
        self.assertAlmostEqual(live_spot, 3001.0, places=6)
        op, src = feed.get_oracle_open_price("ETH", now_sec)
        self.assertEqual(src, "chainlink_boundary")
        self.assertAlmostEqual(float(op or 0.0), 3000.0, places=6)

    def test_twap60_alignment_and_impulse_guard(self) -> None:
        feed = MarketFeedState()
        start_ep = 1_760_025_600
        # Populate 60s of Chainlink ticks [start_ep-59..start_ep]: first 30 at 3000, last 30 at 3004
        for s in range(start_ep - 59, start_ep + 1):
            px = 3000.0 if s <= start_ep - 30 else 3004.0
            feed.ingest_chainlink("ETH", s * 1000, px, float(s))
        op, src = feed.get_oracle_open_price("ETH", start_ep)
        self.assertEqual(src, "chainlink_twap60")
        self.assertAlmostEqual(float(op or 0.0), 3002.0, places=6)

        # Final 60s partial TWAP blend toward end_epoch
        end_ep = start_ep + 300
        for s in range(end_ep - 59, end_ep - 19):  # 40s already locked at 3010.0
            feed.ingest_chainlink("ETH", s * 1000, 3010.0, float(s))
        sp_far, sec_far = feed.get_twap_eval_state("ETH", end_ep, float(end_ep - 120), 3000.0)
        self.assertAlmostEqual(sp_far, 3000.0, places=6)
        self.assertAlmostEqual(sec_far, 80.0, places=6)

        sp_end, sec_end = feed.get_twap_eval_state("ETH", end_ep, float(end_ep - 20), 2995.0)
        # w_done = 40/60 = 2/3 at 3010, w_rem = 1/3 at 2995 -> 3005.0
        self.assertAlmostEqual(sp_end, 3005.0, places=6)
        self.assertLess(sec_end, 3.0)

        # 3s return bps & BJT formatting helpers
        feed.ingest_trade("ETHUSDT", False, (end_ep - 3) * 1000, 3000.0, 1.0, False)
        feed.ingest_trade("ETHUSDT", False, end_ep * 1000, 2998.5, 1.0, True)
        ret3 = feed.get_recent_return_bps("ETH", end_ep, 3)
        self.assertAlmostEqual(ret3, -5.0, places=2)
        self.assertEqual(_side_cn("UP"), "📈UP")
        self.assertEqual(_side_cn("DOWN"), "📉DOWN")
        self.assertTrue(_fmt_win_bjt("ETH", 5, 1795782600).startswith("ETH 5m "))

        # Independent per-symbol 5s slope inflection (BTC surging while ETH drops)
        for i in range(130):
            s = end_ep - 129 + i
            feed.ingest_trade("BTCUSDT", False, s * 1000, 60000.0 + (i**2) * 0.05, 1.0, False)
            feed.ingest_trade("ETHUSDT", False, s * 1000, 3000.0 - (i**2) * 0.02, 1.0, True)
        self.assertGreater(feed.get_asset_d_slope_5s("BTC", end_ep), 0.0)
        self.assertLess(feed.get_asset_d_slope_5s("ETH", end_ep), 0.0)

    def test_v32_calibration_dyn_exit_and_db_migration(self) -> None:
        # Calibration preserves 0.50 and shrinks tail overconfidence toward 0.50
        self.assertAlmostEqual(_calibrate_live_prob(0.50, 15), 0.50, places=6)
        self.assertLess(_calibrate_live_prob(0.80, 15), 0.80)
        self.assertGreater(_calibrate_live_prob(0.20, 15), 0.20)
        self.assertGreater(_calibrate_live_prob(0.80, 5), _calibrate_live_prob(0.80, 15))

        # Shared DynExit enforces hold timers, +10c TP buffer, and >=35c CL floor
        self.assertIsNone(
            _evaluate_dyn_exit(
                horizon_min=15,
                held_s=20.0,
                secs_left=600.0,
                cost_px=0.40,
                net_bid=0.55,
                p_side=0.50,
                side_d_slp=0.0,
            )
        )
        self.assertEqual(
            _evaluate_dyn_exit(
                horizon_min=15,
                held_s=50.0,
                secs_left=600.0,
                cost_px=0.40,
                net_bid=0.55,
                p_side=0.50,
                side_d_slp=0.0,
            ),
            "止盈",
        )
        # Deep OTM (<35c) preserves convexity instead of panic stop-loss
        self.assertIsNone(
            _evaluate_dyn_exit(
                horizon_min=15,
                held_s=90.0,
                secs_left=400.0,
                cost_px=0.45,
                net_bid=0.25,
                p_side=0.20,
                side_d_slp=-0.5,
            )
        )
        self.assertEqual(
            _evaluate_dyn_exit(
                horizon_min=15,
                held_s=90.0,
                secs_left=400.0,
                cost_px=0.55,
                net_bid=0.48,
                p_side=0.45,
                side_d_slp=0.0,
            ),
            "止损",
        )
        # 5m uses shorter 20s TP / 30s CL timers and v3.3 +3.0c TP edge
        self.assertIsNone(
            _evaluate_dyn_exit(
                horizon_min=5,
                held_s=25.0,
                secs_left=150.0,
                cost_px=0.45,
                net_bid=0.575,
                p_side=0.55,
                side_d_slp=0.0,
            )
        )
        self.assertEqual(
            _evaluate_dyn_exit(
                horizon_min=5,
                held_s=25.0,
                secs_left=150.0,
                cost_px=0.45,
                net_bid=0.59,
                p_side=0.55,
                side_d_slp=0.0,
            ),
            "止盈",
        )
        # v3.3 CL requires +2.5c edge and -6.5c model drop (rejects 1.5c noise)
        self.assertIsNone(
            _evaluate_dyn_exit(
                horizon_min=15,
                held_s=90.0,
                secs_left=400.0,
                cost_px=0.55,
                net_bid=0.48,
                p_side=0.462,
                side_d_slp=0.0,
            )
        )

        # DB schema initializes maker_orders DynExit + markout_10s_c columns cleanly
        with TemporaryDirectory() as tmp:
            con = _init_db(Path(tmp) / "test.sqlite3")
            cols = {r[1] for r in con.execute("PRAGMA table_info(maker_orders)").fetchall()}
            for col in (
                "exit_triggered",
                "exit_ts",
                "exit_px_1200ms",
                "exit_pnl_usd",
                "exit_reason",
                "markout_10s_c",
            ):
                self.assertIn(col, cols)
            con.close()


if __name__ == "__main__":
    unittest.main()
