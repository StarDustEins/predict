"""Unit, offline-online parity, latency, and PaperStore tests for In-Play Last-60s Engine."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from predict.core.notify import format_inplay_settlement_msg, format_inplay_trigger_msg
from predict.strategies.preopen_alpha.inplay import (
    DATA_DIR,
    INPLAY_CORE_FEATURES,
    BarWindowArrays,
    InPlayMakerShadowConfig,
    InPlayPreOpenPosition,
    InPlayTailConfig,
    InPlayTailEngine,
    PerpWindowArrays,
    brownian_twap_variance_factor,
    build_inplay_training_frame,
    compute_causal_twap_state,
    eth_optimized_inplay_config,
    evaluate_inplay_maker_bid,
    extract_inplay_features_fast,
    load_inplay_model,
    predict_inplay_prob,
    student_t_cdf,
)
from predict.strategies.preopen_alpha.inplay.mathops import norm_cdf as normal_cdf
from predict.strategies.preopen_alpha.paper import MarketMeta, PaperStore, PreOpenPaperRunner


def _make_synthetic_bars(
    *,
    base_px: float = 3000.0,
    drift_4m: float = 0.004,
    n: int = 66,
    noise: float = 0.0005,
    seed: int = 7,
) -> tuple[BarWindowArrays, PerpWindowArrays]:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0, noise, size=n)
    # Apply clean directional move over the last 4 bars [-4:]
    rets[-4:] = drift_4m / 4.0
    closes = base_px * np.exp(np.cumsum(rets))
    opens = np.concatenate([[closes[0]], closes[:-1]])
    highs = np.maximum(opens, closes) * (1.0 + 0.0004)
    lows = np.minimum(opens, closes) * (1.0 - 0.0004)
    qvol = np.full(n, 500_000.0, dtype=np.float64)
    tbuy = qvol * (0.62 if drift_4m >= 0 else 0.38)
    trades = np.full(n, 800.0, dtype=np.float64)
    spot = BarWindowArrays(
        open=opens,
        high=highs,
        low=lows,
        close=closes,
        quote_volume=qvol,
        taker_buy_quote=tbuy,
        trades=trades,
    )
    perp = PerpWindowArrays(
        close=closes * 1.0002,
        quote_volume=qvol * 1.5,
        taker_buy_quote=tbuy * 1.5,
    )
    return spot, perp


class TestInPlayTailEngine(unittest.TestCase):
    def test_offline_online_feature_parity_and_latency(self) -> None:
        """Offline vectorized frame vs online O(1) NumPy extractor must match < 1e-4 on all 48."""
        eth_s = pd.read_parquet(DATA_DIR / "eth_1m.parquet").tail(3500).reset_index(drop=True)
        eth_p = pd.read_parquet(DATA_DIR / "eth_perp_1m.parquet").tail(3500).reset_index(drop=True)
        btc_s = pd.read_parquet(DATA_DIR / "btc_1m.parquet").tail(3500).reset_index(drop=True)
        btc_p = pd.read_parquet(DATA_DIR / "btc_perp_1m.parquet").tail(3500).reset_index(drop=True)

        frame = build_inplay_training_frame(eth_s, eth_p, btc_s, btc_p)
        self.assertGreater(len(frame), 100)

        def _index_df(df: pd.DataFrame) -> pd.DataFrame:
            out = df.sort_values("open_time").drop_duplicates("open_time", keep="last").copy()
            out["ts"] = pd.to_datetime(out["open_time"], utc=True).astype("int64") // 10**9
            return out.set_index("ts")

        ks = _index_df(eth_s)
        kp = _index_df(eth_p)
        cs = _index_df(btc_s)
        cp = _index_df(btc_p)

        def _slice_bars(df: pd.DataFrame, end_ts: int) -> BarWindowArrays:
            ts_grid = np.arange(end_ts - 65 * 60, end_ts + 1, 60, dtype=np.int64)
            sub = df.reindex(ts_grid).ffill()
            return BarWindowArrays(
                open=sub["open"].to_numpy(dtype=np.float64),
                high=sub["high"].to_numpy(dtype=np.float64),
                low=sub["low"].to_numpy(dtype=np.float64),
                close=sub["close"].to_numpy(dtype=np.float64),
                quote_volume=sub["quote_volume"].to_numpy(dtype=np.float64),
                taker_buy_quote=sub["taker_buy_quote"].to_numpy(dtype=np.float64),
                trades=sub["trades"].to_numpy(dtype=np.float64),
            )

        def _slice_perp(df: pd.DataFrame, end_ts: int) -> PerpWindowArrays:
            ts_grid = np.arange(end_ts - 65 * 60, end_ts + 1, 60, dtype=np.int64)
            sub = df.reindex(ts_grid).ffill()
            return PerpWindowArrays(
                close=sub["close"].to_numpy(dtype=np.float64),
                quote_volume=sub["quote_volume"].to_numpy(dtype=np.float64),
                taker_buy_quote=sub["taker_buy_quote"].to_numpy(dtype=np.float64),
            )

        rng = np.random.default_rng(42)
        sample_idx = rng.choice(len(frame), size=50, replace=False)
        max_err = 0.0
        worst_col = ""
        model = load_inplay_model("ETH")
        buf = np.empty((1, len(INPLAY_CORE_FEATURES)), dtype=np.float32)
        # Warm up booster cache
        predict_inplay_prob(model, np.zeros_like(buf))

        total_us_samples: list[float] = []
        for idx in sample_idx:
            row = frame.iloc[int(idx)]
            wts = int(row["window_ts"])
            end_ts = wts + 180
            feat, _, _, feat_us = extract_inplay_features_fast(
                spot=_slice_bars(ks, end_ts),
                perp=_slice_perp(kp, end_ts),
                cross_spot=_slice_bars(cs, end_ts),
                cross_perp=_slice_perp(cp, end_ts),
                window_start_ts=wts,
                out_buf=buf,
            )
            prob, lgb_us = predict_inplay_prob(model, feat)
            self.assertTrue(0.001 <= prob <= 0.999)
            total_us_samples.append(feat_us + lgb_us)

            expected = row[list(INPLAY_CORE_FEATURES)].to_numpy(dtype=np.float64)
            diffs = np.abs(feat[0].astype(np.float64) - expected)
            row_max_idx = int(np.argmax(diffs))
            if float(diffs[row_max_idx]) > max_err:
                max_err = float(diffs[row_max_idx])
                worst_col = INPLAY_CORE_FEATURES[row_max_idx]

        p50_us = float(np.percentile(total_us_samples, 50))
        p95_us = float(np.percentile(total_us_samples, 95))
        self.assertLess(
            max_err,
            1e-4,
            f"Offline vs online feature mismatch on {worst_col}: {max_err:.6e}",
        )
        self.assertLess(
            p95_us, 500.0, f"Compute latency p95={p95_us:.1f}us >= 500us (p50={p50_us})"
        )

    def test_brownian_twap_variance_shrinks_monotonically(self) -> None:
        self.assertAlmostEqual(brownian_twap_variance_factor(60), 60 * 61 * 121 / (6 * 3600), 6)
        _, sig0, _, n0 = compute_causal_twap_state(
            open_ref=3000.0,
            live_eff_px=3010.0,
            known_twap_points=[],
            secs_left=60.0,
            sig_30m_1m=0.001,
        )
        _, sig30, _, n30 = compute_causal_twap_state(
            open_ref=3000.0,
            live_eff_px=3010.0,
            known_twap_points=[3008.0] * 30,
            secs_left=30.0,
            sig_30m_1m=0.001,
        )
        _, sig55, _, n55 = compute_causal_twap_state(
            open_ref=3000.0,
            live_eff_px=3010.0,
            known_twap_points=[3009.0] * 55,
            secs_left=5.0,
            sig_30m_1m=0.001,
        )
        self.assertEqual((n0, n30, n55), (0, 30, 55))
        self.assertGreater(sig0, sig30)
        self.assertGreater(sig30, sig55)

    def test_dual_switches_and_safety_gates(self) -> None:
        model = load_inplay_model("ETH")
        spot, perp = _make_synthetic_bars(base_px=3000.0, drift_4m=0.0045, noise=0.0004)
        cspot, cperp = _make_synthetic_bars(base_px=90000.0, drift_4m=0.0035, noise=0.0003, seed=9)
        open_ref = float(0.25 * (spot.open[-5] + spot.high[-5] + spot.low[-5] + spot.close[-5]))
        live_up = float(spot.close[-1])

        base_kwargs = dict(
            slug="eth-updown-5m-1770000000",
            window_start_ts=1770000000,
            secs_left=25.0,
            open_ref=open_ref,
            open_ref_reliable=True,
            live_eff_px=live_up,
            known_twap_points=[live_up] * 35,
            cl_lag_secs=0.35,
            spot=spot,
            perp=perp,
            cross_spot=cspot,
            cross_perp=cperp,
            up_asks=[(0.90, 200.0), (0.91, 200.0)],
            up_bids=[(0.88, 200.0)],
            down_asks=[(0.12, 200.0)],
            down_bids=[(0.08, 200.0), (0.07, 200.0)],
            fee_rate=0.01,
            min_shares=5.0,
            tick_size=0.01,
            available_cash=500.0,
        )
        losing_no = InPlayPreOpenPosition(side="NO", shares=20.0, stake_usdc=10.0, avg_price=0.50)
        winning_yes = InPlayPreOpenPosition(
            side="YES", shares=20.0, stake_usdc=10.0, avg_price=0.50
        )

        # 1) Module A only: losing NO -> MODULE_A; empty skips; winning YES skips
        eng_a = InPlayTailEngine(
            "ETH",
            model=model,
            config=InPlayTailConfig(enable_module_a=True, enable_module_b=False),
        )
        dec_a = eng_a.evaluate(preopen_pos=losing_no, **base_kwargs)
        self.assertEqual(dec_a.action, "MODULE_A")
        self.assertEqual(dec_a.lead_side, "YES")
        self.assertIsNotNone(dec_a.salvage)
        self.assertEqual(dec_a.salvage.side, "NO")
        self.assertIsNotNone(dec_a.snipe_fill)

        dec_a_empty = eng_a.evaluate(preopen_pos=None, **base_kwargs)
        self.assertEqual(dec_a_empty.action, "SKIP")
        self.assertIn("模块B已关闭", dec_a_empty.skip_reason or "")

        dec_a_win = eng_a.evaluate(preopen_pos=winning_yes, **base_kwargs)
        self.assertEqual(dec_a_win.action, "SKIP")
        self.assertIn("顺风", dec_a_win.skip_reason or "")

        # 2) Module B only: empty triggers MODULE_B (snipe only); losing NO skips
        eng_b = InPlayTailEngine(
            "ETH",
            model=model,
            config=InPlayTailConfig(enable_module_a=False, enable_module_b=True),
        )
        dec_b = eng_b.evaluate(preopen_pos=None, **base_kwargs)
        self.assertEqual(dec_b.action, "MODULE_B")
        self.assertIsNone(dec_b.salvage)
        self.assertIsNotNone(dec_b.snipe_fill)

        dec_b_pos = eng_b.evaluate(preopen_pos=losing_no, **base_kwargs)
        self.assertEqual(dec_b_pos.action, "SKIP")
        self.assertIn("模块A已关闭", dec_b_pos.skip_reason or "")

        # 3) Both off
        eng_off = InPlayTailEngine(
            "ETH",
            model=model,
            config=InPlayTailConfig(enable_module_a=False, enable_module_b=False),
        )
        self.assertEqual(eng_off.evaluate(preopen_pos=None, **base_kwargs).action, "SKIP")

        # 4) Unreliable open_ref skips
        eng_ab = InPlayTailEngine("ETH", model=model, config=InPlayTailConfig())
        dec_unrel = eng_ab.evaluate(preopen_pos=None, **{**base_kwargs, "open_ref_reliable": False})
        self.assertEqual(dec_unrel.action, "SKIP")
        self.assertIn("open_ref", dec_unrel.skip_reason or "")

        # 5) TWAP inertia trap: known TWAP is far above open_ref, but live spot flipped below
        dec_trap = eng_ab.evaluate(
            preopen_pos=None,
            **{
                **base_kwargs,
                "live_eff_px": open_ref * 0.999,
                "known_twap_points": [open_ref * 1.006] * 45,
            },
        )
        self.assertEqual(dec_trap.action, "SKIP")
        self.assertIn("背离", dec_trap.skip_reason or "")

        # 6) Anti-adverse-selection divergence guard: p_final - ask > 0.15 -> skip
        dec_div = eng_ab.evaluate(preopen_pos=None, **{**base_kwargs, "up_asks": [(0.75, 200.0)]})
        self.assertEqual(dec_div.action, "SKIP")
        self.assertIn("分歧过大", dec_div.skip_reason or "")

        # 7) Low bid < 0.04 keeps lottery ticket (salvage=None) while still flipping
        dec_lotto = eng_ab.evaluate(
            preopen_pos=losing_no,
            **{**base_kwargs, "down_bids": [(0.02, 200.0)]},
        )
        self.assertEqual(dec_lotto.action, "MODULE_A")
        self.assertIsNone(dec_lotto.salvage)
        self.assertIsNotNone(dec_lotto.snipe_fill)

        # 8) Max 1 trigger per slug idempotency
        eng_ab.mark_triggered(base_kwargs["slug"])
        dec_dup = eng_ab.evaluate(preopen_pos=None, **base_kwargs)
        self.assertEqual(dec_dup.action, "SKIP")
        self.assertIn("限1次", dec_dup.skip_reason or "")

        # 9) Time-consistent residual fusion: at secs_left=5s with 53/60 locked TWAP points,
        # modest z_30m (~0.4) must NOT erroneously crush locked p_cl_gauss=0.999 down to 0.88!
        spot_mod, perp_mod = _make_synthetic_bars(base_px=3000.0, drift_4m=0.0005, noise=0.0008)
        open_mod = float(
            0.25 * (spot_mod.open[-5] + spot_mod.high[-5] + spot_mod.low[-5] + spot_mod.close[-5])
        )
        live_mod = open_mod * 1.0006
        eng_late = InPlayTailEngine("ETH", model=model, config=InPlayTailConfig())
        dec_late = eng_late.evaluate(
            preopen_pos=None,
            **{
                **base_kwargs,
                "slug": "eth-updown-5m-1770000900",
                "secs_left": 5.2,
                "open_ref": open_mod,
                "live_eff_px": live_mod,
                "known_twap_points": [open_mod * 1.0012] * 53,
                "spot": spot_mod,
                "perp": perp_mod,
                "up_asks": [(0.94, 200.0)],
            },
        )
        self.assertGreater(dec_late.z_v3, 4.0)
        self.assertGreater(dec_late.p_final, 0.985)
        self.assertEqual(dec_late.action, "MODULE_B")

    def test_paper_store_inplay_accounting_and_default_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            store = PaperStore(tmp_dir / "paper.sqlite3")
            slug_a = "eth-updown-5m-1770000300"
            # Insert a PreOpen YES trade
            self.assertTrue(
                store.record_window(
                    {
                        "slug": slug_a,
                        "symbol": "ETH",
                        "start_epoch": 1770000300,
                        "end_epoch": 1770000600,
                        "evaluated_at": "2026-11-25T00:00:00Z",
                        "secs_before_open": 10.0,
                        "fee_rate": 0.01,
                        "action": "TRADE",
                        "side": "YES",
                        "shares": 20.0,
                        "stake_usdc": 10.0,
                        "avg_fill_price": 0.50,
                        "ask_price": 0.50,
                        "payload_json": "{}",
                    }
                )
            )
            pos = store.get_preopen_trade(slug_a)
            self.assertIsNotNone(pos)
            self.assertEqual(pos.side, "YES")
            self.assertAlmostEqual(pos.shares, 20.0)

            # Record Module A salvage + NO flip
            self.assertTrue(
                store.record_inplay_trade(
                    {
                        "slug": slug_a,
                        "symbol": "ETH",
                        "start_epoch": 1770000300,
                        "end_epoch": 1770000600,
                        "triggered_at": "2026-11-25T00:04:30Z",
                        "secs_left": 30.0,
                        "module": "MODULE_A",
                        "lead_side": "NO",
                        "z_v3": 2.4,
                        "z_30m": 1.6,
                        "p_cl_gauss": 0.99,
                        "p_lgbm": 0.97,
                        "p_final": 0.97,
                        "rev_ask": 0.91,
                        "hold_bid": 0.08,
                        "expected_ev": 0.054,
                        "salvage_side": "YES",
                        "salvage_shares": 20.0,
                        "salvage_avg_bid": 0.08,
                        "salvage_net_proceeds": 1.48,
                        "snipe_side": "NO",
                        "snipe_shares": 10.989,
                        "snipe_stake_usdc": 10.0,
                        "snipe_avg_price": 0.91,
                        "snipe_unit_cost": 0.9108,
                        "fee_rate": 0.01,
                        "feature_us": 35.0,
                        "lgbm_us": 25.0,
                        "total_compute_us": 60.0,
                        "clob_age_ms": 120,
                        "perp_age_ms": 200,
                        "chainlink_age_ms": 300,
                        "payload_json": "{}",
                    }
                )
            )
            # Idempotent duplicate insert ignored
            self.assertFalse(
                store.record_inplay_trade(
                    {
                        "slug": slug_a,
                        "symbol": "ETH",
                        "start_epoch": 1,
                        "end_epoch": 2,
                        "triggered_at": "",
                        "secs_left": 10.0,
                        "module": "MODULE_A",
                        "lead_side": "NO",
                    }
                )
            )

            unsettled = store.unsettled_inplay_trades(1770000700)
            self.assertEqual(len(unsettled), 1)

            # Settle: NO won (up_won=False) -> salvage saved +1.48u, flip won +0.98u
            store.settle_inplay_trade(
                slug_a,
                up_won=False,
                snipe_won=1,
                salvage_delta_pnl=1.48,
                snipe_pnl=0.98,
            )
            summ = store.inplay_summary()
            self.assertEqual(summ["total"], 1)
            self.assertEqual(summ["module_a"]["snipe_wins"], 1)
            self.assertAlmostEqual(summ["module_a"]["salvage_delta_pnl"], 1.48, 3)
            self.assertAlmostEqual(summ["module_a"]["total_pnl"], 2.46, 3)
            store.close()

            # Verify default PreOpenPaperRunner keeps inplay shadow disabled (live safety!)
            runner = PreOpenPaperRunner(symbols=["ETH"], data_dir=tmp_dir / "r1")
            self.assertFalse(runner.enable_inplay_shadow)
            self.assertEqual(runner.inplay_engines, {})
            cur_ep = (int(pd.Timestamp.now("UTC").timestamp()) // 300) * 300
            runner.markets[("ETH", cur_ep)] = MarketMeta(
                "ETH",
                f"eth-{cur_ep}",
                cur_ep,
                cur_ep + 300,
                "c1",
                "up_cur",
                "dn_cur",
                0.01,
                5.0,
                0.01,
            )
            runner.markets[("ETH", cur_ep + 300)] = MarketMeta(
                "ETH",
                f"eth-{cur_ep + 300}",
                cur_ep + 300,
                cur_ep + 600,
                "c2",
                "up_next",
                "dn_next",
                0.01,
                5.0,
                0.01,
            )
            self.assertEqual(runner._active_tokens(), {"up_next", "dn_next"})
            runner.store.close()

            runner_on = PreOpenPaperRunner(
                symbols=["ETH"], data_dir=tmp_dir / "r2", enable_inplay_shadow=True
            )
            self.assertTrue(runner_on.enable_inplay_shadow)
            self.assertIn("ETH", runner_on.inplay_engines)
            runner_on.markets = dict(runner.markets)
            self.assertEqual(runner_on._active_tokens(), {"up_cur", "dn_cur", "up_next", "dn_next"})
            runner_on.store.close()

    def test_student_t_cdf_and_eth_optimized_gates(self) -> None:
        # Symmetry & fat-tail conservatism vs Gaussian
        for df in (4, 6, 8):
            self.assertAlmostEqual(student_t_cdf(0.0, df), 0.5, places=12)
            self.assertAlmostEqual(student_t_cdf(2.0, df) + student_t_cdf(-2.0, df), 1.0, places=12)
            self.assertLess(student_t_cdf(2.0, df), normal_cdf(2.0))
        # Check exact closed-form monotonicity: df=4 < df=6 < df=8 < Gaussian for x=2.5
        self.assertLess(student_t_cdf(2.5, 4), student_t_cdf(2.5, 6))
        self.assertLess(student_t_cdf(2.5, 6), student_t_cdf(2.5, 8))
        self.assertLess(student_t_cdf(2.5, 8), normal_cdf(2.5))

        # Causal TWAP variance floor with basis_noise_bps & vol_5m_mult
        _, sig_plain, _, _ = compute_causal_twap_state(
            open_ref=3000.0,
            live_eff_px=3006.0,
            known_twap_points=[3006.0] * 30,
            secs_left=30.0,
            sig_30m_1m=0.0005,
        )
        _, sig_opt, _, _ = compute_causal_twap_state(
            open_ref=3000.0,
            live_eff_px=3006.0,
            known_twap_points=[3006.0] * 30,
            secs_left=30.0,
            sig_30m_1m=0.0005,
            sig_5m_1m=0.0015,
            vol_5m_mult=0.85,
            basis_noise_bps=0.85,
        )
        self.assertGreater(sig_opt, sig_plain)

        # ETH-optimized engine safety gates
        model = load_inplay_model("ETH")
        cfg = eth_optimized_inplay_config(enable_module_a=False, enable_module_b=True)
        eng = InPlayTailEngine("ETH", model=model, config=cfg)
        spot, perp = _make_synthetic_bars(base_px=3000.0, drift_4m=0.0045, noise=0.0004)
        cspot, cperp = _make_synthetic_bars(base_px=90000.0, drift_4m=0.0035, noise=0.0003, seed=9)
        open_ref = float(0.25 * (spot.open[-5] + spot.high[-5] + spot.low[-5] + spot.close[-5]))
        live_up = float(spot.close[-1])

        base_kw = dict(
            slug="eth-updown-5m-1770010000",
            window_start_ts=1770010000,
            secs_left=25.0,
            open_ref=open_ref,
            open_ref_reliable=True,
            live_eff_px=live_up,
            known_twap_points=[live_up] * 35,
            cl_lag_secs=0.35,
            spot=spot,
            perp=perp,
            cross_spot=cspot,
            cross_perp=cperp,
            up_asks=[(0.89, 200.0), (0.90, 200.0)],
            up_bids=[(0.86, 200.0)],
            down_asks=[(0.14, 200.0)],
            down_bids=[(0.10, 200.0)],
            fee_rate=0.01,
            min_shares=5.0,
            tick_size=0.01,
            available_cash=500.0,
        )

        # 1) Rejects secs_left > 50s (avoids t=240s adverse selection)
        dec_early = eng.evaluate(**{**base_kw, "secs_left": 58.0})
        self.assertEqual(dec_early.action, "SKIP")

        # 2) Rejects fee_rate > 2%
        dec_fee = eng.evaluate(**{**base_kw, "fee_rate": 0.05})
        self.assertEqual(dec_fee.action, "SKIP")
        self.assertIn("费率", dec_fee.skip_reason or "")

        # 3) Rejects wide spread > 8c
        dec_spread = eng.evaluate(
            **{**base_kw, "up_bids": [(0.75, 200.0)], "up_asks": [(0.89, 200.0)]}
        )
        self.assertEqual(dec_spread.action, "SKIP")
        self.assertIn("点差", dec_spread.skip_reason or "")

        # 4) Triggers cleanly in-window with LGBM veto-only (p_final <= p_cl_gauss)
        dec_ok = eng.evaluate(**base_kw)
        self.assertEqual(dec_ok.action, "MODULE_B")
        self.assertLessEqual(dec_ok.p_final, dec_ok.p_cl_gauss + 1e-12)

    def test_inplay_maker_shadow_quote_store_and_notify_regression(self) -> None:
        cfg = InPlayMakerShadowConfig(stake_usdc=10.0)
        q = evaluate_inplay_maker_bid(
            slug="eth-updown-5m-1770020000",
            symbol="ETH",
            secs_left=75.0,
            open_ref=3000.0,
            open_ref_reliable=True,
            live_eff_px=3012.0,
            known_twap_points=[],
            cl_lag_secs=0.3,
            sig_30m_1m=0.0007,
            sig_5m_1m=0.0007,
            up_best_bid=0.90,
            up_best_ask=0.93,
            down_best_bid=0.06,
            down_best_ask=0.09,
            fee_rate=0.01,
            tick_size=0.01,
            config=cfg,
        )
        self.assertIsNotNone(q)
        assert q is not None
        self.assertEqual(q.side, "YES")
        self.assertLessEqual(q.limit_price, 0.90)
        self.assertLessEqual(q.limit_price, 0.92)
        self.assertGreaterEqual(q.limit_price, cfg.min_limit_px)

        # Rejects high-fee regime (> 2%)
        q_high_fee = evaluate_inplay_maker_bid(
            slug="eth-updown-5m-1770020300",
            symbol="ETH",
            secs_left=75.0,
            open_ref=3000.0,
            open_ref_reliable=True,
            live_eff_px=3012.0,
            known_twap_points=[],
            cl_lag_secs=0.3,
            sig_30m_1m=0.0007,
            sig_5m_1m=0.0007,
            up_best_bid=0.90,
            up_best_ask=0.93,
            down_best_bid=0.06,
            down_best_ask=0.09,
            fee_rate=0.05,
            tick_size=0.01,
            config=cfg,
        )
        self.assertIsNone(q_high_fee)

        with tempfile.TemporaryDirectory() as tmp:
            store = PaperStore(Path(tmp) / "paper.sqlite3")
            self.assertTrue(
                store.record_inplay_maker(
                    {
                        "slug": q.slug,
                        "symbol": "ETH",
                        "start_epoch": 1770020000,
                        "end_epoch": 1770020300,
                        "placed_at": "2026-11-26T00:00:00Z",
                        "secs_left": q.secs_left,
                        "side": q.side,
                        "z_v3": q.z_v3,
                        "p_fair": q.p_fair,
                        "best_bid": q.best_bid,
                        "best_ask": q.best_ask,
                        "limit_price": q.limit_price,
                        "shares": q.shares,
                        "stake_usdc": q.stake_usdc,
                        "fee_rate": 0.01,
                        "min_seen_ask": q.best_ask,
                        "payload_json": "{}",
                    }
                )
            )
            store.update_inplay_maker_fill(
                q.slug,
                touched=True,
                strict_filled=True,
                min_seen_ask=q.limit_price - 0.01,
                fill_secs_left=42.0,
            )
            unsettled = store.unsettled_inplay_makers(1770020400)
            self.assertEqual(len(unsettled), 1)
            self.assertEqual(unsettled[0]["strict_filled"], 1)
            pnl_win = q.shares - q.stake_usdc
            store.settle_inplay_maker(
                q.slug,
                up_won=True,
                won=1,
                pnl_strict_usdc=pnl_win,
                pnl_touch_usdc=pnl_win,
            )
            mk_sum = store.inplay_maker_summary()
            self.assertEqual(mk_sum["strict_fills"], 1)
            self.assertEqual(mk_sum["strict_wins"], 1)
            self.assertGreater(mk_sum["strict_roi"], 0.0)
            store.close()

        # Regression test: format_inplay_trigger_msg must accept snipe_stake_usdc (no KeyError!)
        trig_msg = format_inplay_trigger_msg(
            row={
                "symbol": "ETH",
                "slug": "eth-updown-5m-1770020000",
                "module": "MODULE_B",
                "lead_side": "YES",
                "secs_left": 25.0,
                "z_v3": 2.4,
                "p_cl_gauss": 0.98,
                "p_lgbm": 0.96,
                "p_final": 0.96,
                "expected_ev": 0.04,
                "snipe_side": "YES",
                "snipe_shares": 11.1,
                "snipe_stake_usdc": 10.0,
                "snipe_avg_price": 0.90,
            }
        )
        self.assertIn("[SHADOW]", trig_msg)
        self.assertIn("10.00u", trig_msg)

        settle_msg = format_inplay_settlement_msg(
            ip={
                "symbol": "ETH",
                "slug": "eth-updown-5m-1770020000",
                "start_epoch": 1770020000,
                "end_epoch": 1770020300,
                "module": "MODULE_B",
                "snipe_side": "YES",
                "snipe_shares": 11.1,
                "snipe_avg_price": 0.90,
            },
            up_won=True,
            snipe_won=1,
            salvage_delta=0.0,
            snipe_pnl=1.05,
        )
        self.assertIn("[SHADOW]", settle_msg)

    def test_runner_inplay_only_eth_opt_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = PreOpenPaperRunner(
                symbols=["ETH", "BTC"],
                data_dir=Path(tmp) / "eth_shadow",
                enable_inplay_shadow=True,
                enable_inplay_module_a=False,
                enable_inplay_module_b=True,
                inplay_only=True,
                inplay_profile="eth-opt",
                inplay_symbols=["ETH"],
                enable_inplay_maker_shadow=True,
            )
            self.assertEqual(runner.symbols, ["ETH", "BTC"])
            self.assertEqual(runner.inplay_symbols, ["ETH"])
            self.assertEqual(list(runner.inplay_engines.keys()), ["ETH"])
            self.assertEqual(runner.inplay_engines["ETH"].config.tail_df, 6)
            self.assertEqual(runner.inplay_engines["ETH"].config.max_secs_left, 50.0)
            self.assertEqual(runner.inplay_engines["ETH"].config.max_lgbm_upgrade, 0.0)
            self.assertTrue(runner.enable_inplay_maker_shadow)

            cur_ep = (int(pd.Timestamp.now("UTC").timestamp()) // 300) * 300
            for sym in ("ETH", "BTC"):
                for ep in (cur_ep, cur_ep + 300):
                    runner.markets[(sym, ep)] = MarketMeta(
                        sym,
                        f"{sym.lower()}-{ep}",
                        ep,
                        ep + 300,
                        f"c-{sym}-{ep}",
                        f"up-{sym}-{ep}",
                        f"dn-{sym}-{ep}",
                        0.01,
                        5.0,
                        0.01,
                    )
            # Only ETH tokens subscribed on CLOB WS when inplay_only + inplay_symbols=["ETH"]
            self.assertEqual(
                runner._active_tokens(),
                {
                    f"up-ETH-{cur_ep}",
                    f"dn-ETH-{cur_ep}",
                    f"up-ETH-{cur_ep + 300}",
                    f"dn-ETH-{cur_ep + 300}",
                },
            )
            snap = runner.build_status_snapshot()
            self.assertEqual(snap["inplay_shadow"]["profile"], "eth-opt")
            self.assertTrue(snap["inplay_shadow"]["inplay_only"])
            self.assertTrue(snap["inplay_shadow"]["maker_shadow_enabled"])
            self.assertEqual(snap["inplay_shadow"]["symbols"], ["ETH"])
            runner.store.close()


if __name__ == "__main__":
    unittest.main()
