"""Unit, offline-online parity, latency, and PaperStore tests for In-Play Last-60s Engine."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from predict.core.notify import (
    format_inplay_circuit_breaker_msg,
    format_inplay_maker_fill_msg,
    format_inplay_maker_salvage_msg,
    format_inplay_maker_settlement_msg,
    format_inplay_settlement_msg,
    format_inplay_shadow_digest_msg,
    format_inplay_trigger_msg,
)
from predict.ops import deploy_inplay_shadow
from predict.strategies.preopen_alpha.inplay import (
    DATA_DIR,
    INPLAY_CORE_FEATURES,
    BarWindowArrays,
    InPlayMakerShadowConfig,
    InPlayPreOpenPosition,
    InPlayTailConfig,
    InPlayTailEngine,
    PerpWindowArrays,
    blend_prob_with_clob_mid,
    brownian_twap_variance_factor,
    build_inplay_training_frame,
    compare_configs_report,
    compute_causal_1m_vol_frame,
    compute_causal_twap_state,
    compute_ewma_vol_1m,
    compute_inplay_side_win_prob,
    default_inplay_maker_tiers,
    eth_legacy_inplay_config,
    eth_optimized_inplay_config,
    evaluate_inplay_maker_bid,
    extract_inplay_features_fast,
    load_inplay_model,
    maker_tiers_for_symbol,
    predict_inplay_prob,
    replay_inplay_config,
    run_chronological_oos_split,
    student_t_cdf,
    universal_inplay_config,
)
from predict.strategies.preopen_alpha.inplay.mathops import norm_cdf as normal_cdf
from predict.strategies.preopen_alpha.paper import MarketMeta, PaperStore, PreOpenPaperRunner
from predict.strategies.preopen_alpha.paper.constants import ALL_INPLAY_SYMBOLS
from predict.strategies.preopen_alpha.paper.market import (
    LiveBook,
    PricePoint,
    books_are_consistent,
)
from tests.model_stubs import patch_preopen_model_load

INPLAY_MODEL_AVAILABLE = (DATA_DIR / "inplay_tail_eth_model.json").exists()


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


_PARITY_DATA = [
    DATA_DIR / f"{sym}{suffix}_1m.parquet" for sym in ("eth", "btc") for suffix in ("", "_perp")
]


class TestInPlayTailEngine(unittest.TestCase):
    @unittest.skipUnless(
        all(p.exists() for p in _PARITY_DATA),
        "需要本地 ETH/BTC 1m parquet 数据（CI 无数据时跳过）",
    )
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

    @unittest.skipUnless(INPLAY_MODEL_AVAILABLE, "requires local in-play ETH model")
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
            with patch_preopen_model_load():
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

            with patch_preopen_model_load():
                runner_on = PreOpenPaperRunner(
                    symbols=["ETH"], data_dir=tmp_dir / "r2", enable_inplay_shadow=True
                )
            self.assertTrue(runner_on.enable_inplay_shadow)
            self.assertIn("ETH", runner_on.inplay_engines)
            runner_on.markets = dict(runner.markets)
            self.assertEqual(runner_on._active_tokens(), {"up_cur", "dn_cur", "up_next", "dn_next"})
            runner_on.store.close()

    @unittest.skipUnless(INPLAY_MODEL_AVAILABLE, "requires local in-play ETH model")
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
            up_asks=[(0.84, 200.0), (0.85, 200.0)],
            up_bids=[(0.82, 200.0)],
            down_asks=[(0.18, 200.0)],
            down_bids=[(0.15, 200.0)],
            fee_rate=0.01,
            min_shares=5.0,
            tick_size=0.01,
            available_cash=500.0,
        )

        # 1) Rejects secs_left > 180s (outside v2 mid-tail [20s, 180s] window)
        dec_early = eng.evaluate(**{**base_kw, "secs_left": 195.0})
        self.assertEqual(dec_early.action, "SKIP")

        # 1b) Mid-tail secs_left=120s skips t=60s LGBM cleanly (lgbm_us == 0.0)
        dec_mid = eng.evaluate(
            **{
                **base_kw,
                "secs_left": 120.0,
                "known_twap_points": [],
                "up_asks": [(0.75, 200.0)],
                "up_bids": [(0.73, 200.0)],
            }
        )
        self.assertEqual(dec_mid.lgbm_us, 0.0)

        # 2) Rejects extreme high ask > 0.88 (negative-EV wick trap)
        dec_high_ask = eng.evaluate(
            **{**base_kw, "up_asks": [(0.91, 200.0)], "up_bids": [(0.89, 200.0)]}
        )
        self.assertEqual(dec_high_ask.action, "SKIP")
        self.assertIn("超出安全区间", dec_high_ask.skip_reason or "")

        # 3) Rejects fee_rate > 2%
        dec_fee = eng.evaluate(**{**base_kw, "fee_rate": 0.05})
        self.assertEqual(dec_fee.action, "SKIP")
        self.assertIn("费率", dec_fee.skip_reason or "")

        # 4) Rejects wide spread > 5c
        dec_spread = eng.evaluate(
            **{**base_kw, "up_bids": [(0.75, 200.0)], "up_asks": [(0.84, 200.0)]}
        )
        self.assertEqual(dec_spread.action, "SKIP")
        self.assertIn("点差", dec_spread.skip_reason or "")

        # 5) Rejects 10s falling-knife spot pullback & adverse cross-asset BTC OFI
        dec_pullback = eng.evaluate(**{**base_kw, "spot_ret_10s_bps": -3.5})
        self.assertEqual(dec_pullback.action, "SKIP")
        self.assertIn("10s现货动量", dec_pullback.skip_reason or "")

        dec_btc_ofi = eng.evaluate(**{**base_kw, "btc_ofi_10s": -0.45})
        self.assertEqual(dec_btc_ofi.action, "SKIP")
        self.assertIn("订单流", dec_btc_ofi.skip_reason or "")

        # 6) Triggers cleanly in-window with LGBM veto-only + CLOB logit shrinkage
        dec_ok = eng.evaluate(**{**base_kw, "spot_ret_10s_bps": 1.2, "btc_ofi_10s": 0.15})
        self.assertEqual(dec_ok.action, "MODULE_B")
        self.assertLessEqual(dec_ok.p_final, dec_ok.p_cl_gauss + 1e-12)

    def test_inplay_maker_shadow_quote_store_and_notify_regression(self) -> None:
        cfg = InPlayMakerShadowConfig(stake_usdc=10.0)
        q = evaluate_inplay_maker_bid(
            slug="eth-updown-5m-1770020000",
            symbol="ETH",
            secs_left=48.0,
            open_ref=3000.0,
            open_ref_reliable=True,
            live_eff_px=3012.0,
            known_twap_points=[3012.0] * 12,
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
            secs_left=48.0,
            open_ref=3000.0,
            open_ref_reliable=True,
            live_eff_px=3012.0,
            known_twap_points=[3012.0] * 12,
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
        self.assertIn("👻⚡ ETH 捡漏", trig_msg)
        self.assertIn("10u @0.900", trig_msg)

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
        self.assertIn("👻✅ ETH 捡漏 +1.05u", settle_msg)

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
            self.assertEqual(runner.inplay_engines["ETH"].config.tail_df, 8)
            self.assertEqual(runner.inplay_engines["ETH"].config.max_secs_left, 180.0)
            self.assertEqual(runner.inplay_engines["ETH"].config.vol_mode, "ewma_blend")
            self.assertAlmostEqual(runner.inplay_engines["ETH"].config.clob_blend_weight, 0.80)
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
            # Subscribe cur_epoch ETH tokens only in inplay_only mode (prevents 1013 slow consumer)
            self.assertTrue(runner.telegram_quiet_shadow)
            self.assertEqual(
                runner._active_tokens(),
                {
                    f"up-ETH-{cur_ep}",
                    f"dn-ETH-{cur_ep}",
                },
            )
            snap = runner.build_status_snapshot()
            self.assertEqual(snap["inplay_shadow"]["profile"], "eth-opt")
            self.assertTrue(snap["inplay_shadow"]["inplay_only"])
            self.assertTrue(snap["inplay_shadow"]["maker_shadow_enabled"])
            self.assertEqual(snap["inplay_shadow"]["symbols"], ["ETH"])
            self.assertEqual(
                [c.tier for c in runner.inplay_maker_configs],
                ["d5c", "d3c", "mid"],
            )
            runner.store.close()

    def test_inplay_maker_multitier_migration_and_tg_alerts(self) -> None:
        tiers = default_inplay_maker_tiers(stake_usdc=10.0)
        self.assertEqual([t.tier for t in tiers], ["d5c", "d3c"])
        self.assertAlmostEqual(tiers[0].discount, 0.05)
        self.assertAlmostEqual(tiers[1].discount, 0.03)

        # 1) Legacy v1 DB (PK=slug, no tier column) migrates cleanly preserving all rows as d5c
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy.sqlite3"
            conn = sqlite3.connect(str(db_path))
            conn.executescript(
                """
                CREATE TABLE inplay_maker_shadow (
                    slug TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    start_epoch INTEGER NOT NULL,
                    end_epoch INTEGER NOT NULL,
                    placed_at TEXT NOT NULL,
                    secs_left REAL NOT NULL,
                    side TEXT NOT NULL,
                    z_v3 REAL NOT NULL,
                    p_fair REAL NOT NULL,
                    best_bid REAL NOT NULL,
                    best_ask REAL NOT NULL,
                    limit_price REAL NOT NULL,
                    shares REAL NOT NULL,
                    stake_usdc REAL NOT NULL,
                    fee_rate REAL NOT NULL,
                    touched INTEGER NOT NULL DEFAULT 0,
                    strict_filled INTEGER NOT NULL DEFAULT 0,
                    filled_at TEXT,
                    fill_secs_left REAL,
                    min_seen_ask REAL,
                    up_won INTEGER,
                    won INTEGER,
                    pnl_strict_usdc REAL,
                    pnl_touch_usdc REAL,
                    settled_at TEXT,
                    payload_json TEXT NOT NULL
                );
                INSERT INTO inplay_maker_shadow (
                    slug, symbol, start_epoch, end_epoch, placed_at, secs_left, side,
                    z_v3, p_fair, best_bid, best_ask, limit_price, shares, stake_usdc, fee_rate,
                    touched, strict_filled, min_seen_ask, up_won, won,
                    pnl_strict_usdc, pnl_touch_usdc, settled_at, payload_json
                ) VALUES (
                    'eth-updown-5m-1770030000', 'ETH', 1770030000, 1770030300,
                    '2026-11-26T00:00:00Z', 75.0, 'YES',
                    2.5, 0.94, 0.89, 0.91, 0.89, 11.236, 10.0, 0.01,
                    1, 1, 0.84, 1, 1, 1.236, 1.236, '2026-11-26T00:06:00Z', '{}'
                );
                """
            )
            conn.commit()
            conn.close()

            store = PaperStore(db_path)
            self.assertTrue(store.has_inplay_maker("eth-updown-5m-1770030000", tier="d5c"))
            self.assertFalse(store.has_inplay_maker("eth-updown-5m-1770030000", tier="d3c"))

            # Insert parallel d5c + d3c orders for a new window
            slug2 = "eth-updown-5m-1770030300"
            for tier, lim, sh in (("d5c", 0.89, 11.236), ("d3c", 0.91, 10.989)):
                self.assertTrue(
                    store.record_inplay_maker(
                        {
                            "slug": slug2,
                            "tier": tier,
                            "symbol": "ETH",
                            "start_epoch": 1770030300,
                            "end_epoch": 1770030600,
                            "placed_at": "2026-11-26T00:08:00Z",
                            "secs_left": 70.0,
                            "side": "YES",
                            "z_v3": 2.4,
                            "p_fair": 0.94,
                            "best_bid": 0.91,
                            "best_ask": 0.93,
                            "limit_price": lim,
                            "shares": sh,
                            "stake_usdc": 10.0,
                            "fee_rate": 0.01,
                            "min_seen_ask": 0.93,
                            "payload_json": "{}",
                        }
                    )
                )
            # Only d3c fills when ask dips to 0.90
            store.update_inplay_maker_fill(
                slug2,
                tier="d3c",
                touched=True,
                strict_filled=True,
                min_seen_ask=0.90,
                fill_secs_left=40.0,
            )
            store.settle_inplay_maker(
                slug2, tier="d5c", up_won=True, won=1, pnl_strict_usdc=0.0, pnl_touch_usdc=0.0
            )
            store.settle_inplay_maker(
                slug2, tier="d3c", up_won=True, won=1, pnl_strict_usdc=0.989, pnl_touch_usdc=0.989
            )
            summ = store.inplay_maker_summary()
            self.assertEqual(summ["primary_tier"], "d5c")
            self.assertEqual(summ["placed"], 2)
            self.assertEqual(summ["strict_fills"], 1)
            self.assertEqual(summ["by_tier"]["d3c"]["placed"], 1)
            self.assertEqual(summ["by_tier"]["d3c"]["strict_fills"], 1)
            self.assertAlmostEqual(summ["by_tier"]["d3c"]["strict_pnl_usdc"], 0.989, places=3)
            store.close()

        # 2) Maker strict fill & settlement Telegram formatting
        fill_msg = format_inplay_maker_fill_msg(
            row={
                "symbol": "ETH",
                "tier": "d3c",
                "side": "YES",
                "stake_usdc": 10.0,
                "limit_price": 0.91,
                "p_fair": 0.942,
            },
            cur_ask=0.89,
            fill_secs_left=40.0,
        )
        self.assertIn("👻🎯 ETH", fill_msg)
        self.assertIn("[-3c]", fill_msg)
        self.assertIn("@0.91", fill_msg)

        mk_settle = format_inplay_maker_settlement_msg(
            mk={
                "symbol": "ETH",
                "tier": "d5c",
                "start_epoch": 1770030000,
                "end_epoch": 1770030300,
                "side": "YES",
                "stake_usdc": 10.0,
                "limit_price": 0.85,
                "min_seen_ask": 0.82,
            },
            up_won=True,
            won=True,
            pnl_strict=1.7647,
        )
        self.assertIn("👻✅ ETH", mk_settle)
        self.assertIn("[-5c]", mk_settle)
        self.assertIn("+1.76u", mk_settle)

    def test_universal_all_coin_inplay_shadow_and_doge_precision(self) -> None:
        # 1) All 7 coins init cleanly in inplay_only + universal without PreOpen models
        with tempfile.TemporaryDirectory() as tmp:
            runner = PreOpenPaperRunner(
                symbols=list(ALL_INPLAY_SYMBOLS),
                data_dir=Path(tmp) / "all_shadow",
                enable_inplay_shadow=True,
                enable_inplay_module_a=False,
                enable_inplay_module_b=True,
                inplay_only=True,
                inplay_profile="universal",
                inplay_symbols=list(ALL_INPLAY_SYMBOLS),
                enable_inplay_maker_shadow=True,
            )
            self.assertEqual(runner.symbols, list(ALL_INPLAY_SYMBOLS))
            self.assertEqual(runner.strategies, {})
            self.assertEqual(runner.models, {})
            self.assertEqual(set(runner.inplay_engines.keys()), set(ALL_INPLAY_SYMBOLS))

            # Majors (ETH/BTC): ewma_blend, df=8, basis=0.50; alts: df=6, basis=1.20
            for sym in ("ETH", "BTC"):
                eng = runner.inplay_engines[sym]
                self.assertEqual(eng.config.vol_mode, "ewma_blend")
                self.assertEqual(eng.config.tail_df, 8)
                self.assertAlmostEqual(eng.config.basis_noise_bps, 0.50)
                self.assertAlmostEqual(eng.config.clob_blend_weight, 0.80)
                self.assertAlmostEqual(eng.config.min_ev, 0.035)
            for sym in ("SOL", "XRP", "BNB", "HYPE", "DOGE"):
                eng = runner.inplay_engines[sym]
                self.assertTrue(eng.physics_only)
                self.assertIsNone(eng.model)
                self.assertEqual(eng.config.vol_mode, "ewma_blend")
                self.assertEqual(eng.config.tail_df, 6)
                self.assertAlmostEqual(eng.config.basis_noise_bps, 1.20)
                self.assertAlmostEqual(eng.config.clob_blend_weight, 0.75)
                self.assertAlmostEqual(eng.config.min_ev, 0.040)

            # BTC Maker tiers allow fee_rate=0.05 (0% Maker on takerOnly), while Taker blocks it
            btc_tiers = runner.inplay_maker_configs_by_sym["BTC"]
            self.assertEqual([t.tier for t in btc_tiers], ["d5c", "d3c", "mid"])
            self.assertGreaterEqual(btc_tiers[0].max_fee_rate, 0.05)
            doge_tiers = runner.inplay_maker_configs_by_sym["DOGE"]
            self.assertEqual(doge_tiers[0].tail_df, 4)
            self.assertAlmostEqual(doge_tiers[0].p_min, 0.91)

            # Status snapshot & runtime config capture work with empty self.strategies
            snap = runner.build_status_snapshot()
            self.assertEqual(snap["inplay_shadow"]["profile"], "universal")
            self.assertEqual(snap["inplay_shadow"]["symbols"], list(ALL_INPLAY_SYMBOLS))
            rt = runner._capture_current_runtime_values()
            self.assertIn("min_ev", rt)
            runner.store.close()

        # 2) DOGE physics_only engine handles 6-decimal sub-$0.10 prices cleanly
        doge_cfg = universal_inplay_config("DOGE", enable_module_a=False, enable_module_b=True)
        doge_eng = InPlayTailEngine("DOGE", model=None, config=doge_cfg, physics_only=True)
        spot_arr, perp_arr = _make_synthetic_bars(base_px=0.05685, drift_4m=0.008, noise=0.0007)
        cross_spot, cross_perp = _make_synthetic_bars(base_px=95000.0, drift_4m=0.002, noise=0.0005)
        open_ref = float(spot_arr.close[-5])
        cur_cl = float(spot_arr.close[-1])
        dec = doge_eng.evaluate(
            slug="doge-updown-5m-1770040000",
            window_start_ts=1770040000,
            secs_left=20.0,
            open_ref=open_ref,
            open_ref_reliable=True,
            live_eff_px=cur_cl,
            known_twap_points=[cur_cl] * 40,
            cl_lag_secs=0.5,
            spot=spot_arr,
            perp=perp_arr,
            cross_spot=cross_spot,
            cross_perp=cross_perp,
            up_bids=[(0.86, 120.0)],
            up_asks=[(0.88, 120.0)],
            down_bids=[(0.11, 120.0)],
            down_asks=[(0.13, 120.0)],
            fee_rate=0.01,
        )
        self.assertEqual(dec.symbol, "DOGE")
        self.assertEqual(dec.action, "MODULE_B")
        self.assertEqual(dec.lead_side, "YES")
        self.assertAlmostEqual(dec.p_lgbm, dec.p_cl_gauss, places=5)
        self.assertEqual(dec.lgbm_us, 0.0)
        self.assertGreater(dec.open_ref, 0.05)
        self.assertGreater(dec.live_eff_px, dec.open_ref)

        # 3) BTC 0%-fee Maker passes fee_rate=0.05 while BTC Taker blocks fee_rate=0.05
        btc_tiers = maker_tiers_for_symbol("BTC", stake_usdc=10.0)
        btc_open = float(cross_spot.close[-5])
        btc_cur = btc_open * 1.004
        q_btc = evaluate_inplay_maker_bid(
            symbol="BTC",
            slug="btc-updown-5m-1770040000",
            secs_left=48.0,
            open_ref=btc_open,
            open_ref_reliable=True,
            live_eff_px=btc_cur,
            known_twap_points=[btc_cur] * 20,
            cl_lag_secs=0.5,
            sig_30m_1m=0.0005,
            sig_5m_1m=0.0005,
            up_best_bid=0.90,
            up_best_ask=0.92,
            down_best_bid=0.07,
            down_best_ask=0.09,
            fee_rate=0.05,
            config=btc_tiers[0],
        )
        self.assertIsNotNone(q_btc)
        assert q_btc is not None
        self.assertEqual(q_btc.side, "YES")
        self.assertGreater(q_btc.p_fair, 0.90)
        self.assertLess(q_btc.limit_price, 0.92)
        self.assertGreater(q_btc.shares, 10.0)

    def test_multicoin_store_by_symbol_and_deploy_args(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = PaperStore(Path(tmp) / "multi.sqlite3")
            for sym, slug, pnl in (
                ("ETH", "eth-updown-5m-1770050000", 1.50),
                ("SOL", "sol-updown-5m-1770050000", 1.25),
                ("DOGE", "doge-updown-5m-1770050000", -10.0),
            ):
                store.record_inplay_maker(
                    {
                        "slug": slug,
                        "tier": "d5c",
                        "symbol": sym,
                        "start_epoch": 1770050000,
                        "end_epoch": 1770050300,
                        "placed_at": "2026-11-26T00:00:00Z",
                        "secs_left": 70.0,
                        "side": "YES",
                        "z_v3": 2.4,
                        "p_fair": 0.94,
                        "best_bid": 0.89,
                        "best_ask": 0.91,
                        "limit_price": 0.88,
                        "shares": 11.36,
                        "stake_usdc": 10.0,
                        "fee_rate": 0.01,
                        "min_seen_ask": 0.86,
                        "payload_json": "{}",
                    }
                )
                store.update_inplay_maker_fill(
                    slug,
                    tier="d5c",
                    touched=True,
                    strict_filled=True,
                    min_seen_ask=0.86,
                    fill_secs_left=40.0,
                )
                store.settle_inplay_maker(
                    slug,
                    tier="d5c",
                    up_won=(pnl > 0),
                    won=1 if pnl > 0 else 0,
                    pnl_strict_usdc=pnl,
                    pnl_touch_usdc=pnl,
                )
            mk_sum = store.inplay_maker_summary()
            self.assertEqual(set(mk_sum["by_symbol"].keys()), {"ETH", "SOL", "DOGE"})
            self.assertAlmostEqual(
                mk_sum["by_symbol"]["SOL"]["d5c"]["strict_pnl_usdc"], 1.25, places=3
            )
            self.assertEqual(mk_sum["by_symbol"]["DOGE"]["d5c"]["strict_losses"], 1)
            store.close()

        # Deploy args default to all 7 symbols + universal profile, never touching --execute
        args = deploy_inplay_shadow._shadow_program_args()
        self.assertIn("--inplay-only", args)
        self.assertIn("universal", args)
        self.assertIn(",".join(ALL_INPLAY_SYMBOLS), args)
        self.assertNotIn("--execute", args)
        # Single altcoin symbol automatically appends BTC to --symbols for cross-asset feed
        sol_args = deploy_inplay_shadow._shadow_program_args(symbols="sol,doge")
        sym_idx = sol_args.index("--symbols") + 1
        ip_idx = sol_args.index("--inplay-symbols") + 1
        self.assertEqual(sol_args[sym_idx], "SOL,DOGE,BTC")
        self.assertEqual(sol_args[ip_idx], "SOL,DOGE")

    def test_extreme_volatility_intrabar_vol_and_four_gates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = PreOpenPaperRunner(
                symbols=["ETH", "BTC", "SOL"],
                inplay_symbols=["ETH", "BTC", "SOL"],
                data_dir=Path(tmp) / "risk",
                enable_inplay_shadow=True,
                inplay_only=True,
                inplay_profile="universal",
                enable_inplay_maker_shadow=True,
            )
            spot_arr, perp_arr = _make_synthetic_bars(base_px=3000.0, drift_4m=0.004, noise=0.0004)
            # Calm intrabar vs sudden flash-crash wick inside forming 1m bar
            sig30_calm, live_calm, rng_calm, spike_calm = runner._live_intrabar_vol_state(
                "ETH", spot_arr, [3010.0] * 10
            )
            runner.partial_bars["ETH"] = {
                "open": 3010.0,
                "high": 3015.0,
                "low": 2985.0,  # ~1.0% intrabar range
                "close": 2990.0,
            }
            sig30_hot, live_hot, rng_hot, spike_hot = runner._live_intrabar_vol_state(
                "ETH", spot_arr, [3010.0, 3005.0, 2998.0, 2991.0, 2987.0, 2992.0]
            )
            self.assertAlmostEqual(sig30_calm, sig30_hot, places=8)
            self.assertGreater(live_hot, live_calm * 3.0)
            self.assertGreater(rng_hot, 0.009)
            self.assertGreater(spike_hot, 3.5)

            # Live intrabar vol inflation reduces Taker p_cl_gauss
            eng = runner.inplay_engines["ETH"]
            open_ref = float(spot_arr.close[-5])
            cur_px = float(spot_arr.close[-1])
            common_kw = dict(
                slug="eth-updown-5m-1770060000",
                window_start_ts=1770060000,
                secs_left=25.0,
                open_ref=open_ref,
                open_ref_reliable=True,
                live_eff_px=cur_px,
                known_twap_points=[cur_px] * 25,
                cl_lag_secs=0.3,
                spot=spot_arr,
                perp=perp_arr,
                cross_spot=spot_arr,
                cross_perp=perp_arr,
                up_asks=[(0.88, 200.0)],
                up_bids=[(0.86, 200.0)],
                down_asks=[(0.14, 200.0)],
                down_bids=[(0.12, 200.0)],
                fee_rate=0.01,
            )
            dec_calm = eng.evaluate(**common_kw, live_sig_1m=live_calm)
            dec_hot = eng.evaluate(**common_kw, live_sig_1m=live_hot)
            self.assertLess(dec_hot.p_cl_gauss, dec_calm.p_cl_gauss)

            # 4-gate extreme market guard checks (use quiet timestamp away from macro events)
            quiet_ts = 1770060000.0
            quiet_ms = int(quiet_ts * 1000)
            self.assertIsNone(
                runner._check_extreme_market_guard(
                    "ETH",
                    now=quiet_ts,
                    now_ms=quiet_ms,
                    sig_30m=0.0006,
                    live_sig_1m=0.0008,
                    bar_range_pct=0.0020,
                    vol_spike_ratio=1.3,
                )
            )
            # Gate 1: intrabar_range
            self.assertEqual(
                runner._check_extreme_market_guard(
                    "ETH",
                    now=quiet_ts,
                    now_ms=quiet_ms,
                    sig_30m=0.0006,
                    live_sig_1m=0.0010,
                    bar_range_pct=0.0070,
                    vol_spike_ratio=1.6,
                ),
                "intrabar_range",
            )
            # Gate 2: vol_spike
            self.assertEqual(
                runner._check_extreme_market_guard(
                    "ETH",
                    now=quiet_ts,
                    now_ms=quiet_ms,
                    sig_30m=0.0005,
                    live_sig_1m=0.0020,
                    bar_range_pct=0.0030,
                    vol_spike_ratio=4.0,
                ),
                "vol_spike",
            )
            # Gate 3: basis_blowout (>20bps for major)
            runner.spot_book_mid["ETH"] = PricePoint(3012.0, quiet_ms, quiet_ms)
            runner.chainlink_spot["ETH"] = PricePoint(3000.0, quiet_ms, quiet_ms)
            runner.spot_cl_basis_ema["ETH"] = 0.0
            self.assertEqual(
                runner._check_extreme_market_guard(
                    "ETH",
                    now=quiet_ts,
                    now_ms=quiet_ms,
                    sig_30m=0.0006,
                    live_sig_1m=0.0008,
                    bar_range_pct=0.0020,
                    vol_spike_ratio=1.3,
                ),
                "basis_blowout",
            )
            runner.spot_book_mid["ETH"] = PricePoint(3000.5, quiet_ms, quiet_ms)
            # Gate 4: btc_shock blocks non-BTC coins
            runner.partial_bars["BTC"] = {
                "open": 90000.0,
                "high": 90650.0,
                "low": 90000.0,
                "close": 90600.0,
            }
            self.assertEqual(
                runner._check_extreme_market_guard(
                    "SOL",
                    now=quiet_ts,
                    now_ms=quiet_ms,
                    sig_30m=0.0006,
                    live_sig_1m=0.0008,
                    bar_range_pct=0.0020,
                    vol_spike_ratio=1.3,
                ),
                "btc_shock",
            )
            runner.partial_bars.pop("BTC", None)

            # Portfolio cooldown & global circuit breaker:
            # 2 losses on SAME symbol (e.g. d5c + d3c) => symbol_cooldown only, NOT global_circuit
            runner._record_inplay_loss_event("ETH", reason="maker_loss", now=quiet_ts)
            runner._record_inplay_loss_event("ETH", reason="maker_loss", now=quiet_ts + 1.0)
            self.assertEqual(
                runner._check_extreme_market_guard(
                    "ETH",
                    now=quiet_ts + 10.0,
                    now_ms=quiet_ms + 10_000,
                    sig_30m=0.0006,
                    live_sig_1m=0.0008,
                    bar_range_pct=0.0010,
                    vol_spike_ratio=1.2,
                ),
                "symbol_cooldown",
            )
            self.assertIsNone(
                runner._check_extreme_market_guard(
                    "SOL",
                    now=quiet_ts + 10.0,
                    now_ms=quiet_ms + 10_000,
                    sig_30m=0.0006,
                    live_sig_1m=0.0008,
                    bar_range_pct=0.0010,
                    vol_spike_ratio=1.2,
                )
            )
            # Second DISTINCT symbol loss within 15m => 30m global_circuit across all coins
            runner._record_inplay_loss_event("SOL", reason="maker_salvage", now=quiet_ts + 20.0)
            self.assertEqual(
                runner._check_extreme_market_guard(
                    "BTC",
                    now=quiet_ts + 30.0,
                    now_ms=quiet_ms + 30_000,
                    sig_30m=0.0006,
                    live_sig_1m=0.0008,
                    bar_range_pct=0.0010,
                    vol_spike_ratio=1.2,
                ),
                "global_circuit",
            )
            cb_msg = format_inplay_circuit_breaker_msg(
                symbols=["ETH", "SOL"], pause_mins=30, reason="maker_salvage"
            )
            self.assertIn("👻🚨 熔断 30m", cb_msg)
            self.assertIn("ETH,SOL", cb_msg)
            snap = runner.build_status_snapshot(now=quiet_ts + 30.0)
            self.assertGreater(snap["inplay_shadow"]["risk_guard"]["global_cooldown_secs"], 1700.0)
            runner.store.close()

    def test_maker_dynamic_cancel_no_lookahead_and_dodged_loss(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = PreOpenPaperRunner(
                symbols=["ETH"],
                inplay_symbols=["ETH"],
                data_dir=Path(tmp) / "cancel",
                enable_inplay_shadow=True,
                inplay_only=True,
                inplay_profile="universal",
                enable_inplay_maker_shadow=True,
            )
            runner.inplay_maker_configs_by_sym["ETH"] = (
                InPlayMakerShadowConfig(tier="d5c", stake_usdc=10.0),
            )
            meta1 = MarketMeta(
                "ETH",
                "eth-updown-5m-1770070000",
                1770070000,
                1770070300,
                "c1",
                "u1",
                "d1",
                0.01,
                5.0,
                0.01,
            )
            up_book = LiveBook(bids={0.90: 100.0}, asks={0.93: 100.0}, updated_ms=1)
            dn_book = LiveBook(bids={0.06: 100.0}, asks={0.09: 100.0}, updated_ms=1)

            # Case A: Place bid cleanly while ETH is strongly up
            runner._update_maker_shadow_tick(
                sym="ETH",
                slug=meta1.slug,
                cur_epoch=meta1.start_epoch,
                secs_left=50.0,
                meta=meta1,
                up_book=up_book,
                dn_book=dn_book,
                open_ref=3000.0,
                open_ref_reliable=True,
                live_eff_px=3012.0,
                known_twap_points=[3012.0] * 10,
                cl_lag_secs=0.3,
                sig_30m=0.0006,
                live_sig_1m=0.0006,
                extreme_reason=None,
                now_mono=100.0,
            )
            row_a = runner.store.get_inplay_maker(meta1.slug, tier="d5c")
            self.assertIsNotNone(row_a)
            assert row_a is not None
            lim_a = float(row_a["limit_price"])
            self.assertGreaterEqual(lim_a, 0.85)

            # Spot flips below open_ref BEFORE ask crosses lim_a -> cancels cleanly!
            runner._update_maker_shadow_tick(
                sym="ETH",
                slug=meta1.slug,
                cur_epoch=meta1.start_epoch,
                secs_left=40.0,
                meta=meta1,
                up_book=LiveBook(bids={0.89: 100.0}, asks={0.92: 100.0}, updated_ms=2),
                dn_book=dn_book,
                open_ref=3000.0,
                open_ref_reliable=True,
                live_eff_px=2998.0,
                known_twap_points=[3012.0] * 10 + [2998.0],
                cl_lag_secs=0.3,
                sig_30m=0.0006,
                live_sig_1m=0.0006,
                extreme_reason=None,
                now_mono=130.0,
            )
            # Then ask crashes to 0.25 after cancel -> silently recorded in min_seen_ask, NOT filled
            runner._update_maker_shadow_tick(
                sym="ETH",
                slug=meta1.slug,
                cur_epoch=meta1.start_epoch,
                secs_left=20.0,
                meta=meta1,
                up_book=LiveBook(bids={0.22: 100.0}, asks={0.25: 100.0}, updated_ms=3),
                dn_book=dn_book,
                open_ref=3000.0,
                open_ref_reliable=True,
                live_eff_px=2985.0,
                known_twap_points=[2985.0] * 20,
                cl_lag_secs=0.3,
                sig_30m=0.0006,
                live_sig_1m=0.0006,
                extreme_reason=None,
                now_mono=150.0,
            )
            row_a2 = runner.store.get_inplay_maker(meta1.slug, tier="d5c")
            assert row_a2 is not None
            self.assertEqual(int(row_a2["cancelled"]), 1)
            self.assertEqual(row_a2["cancel_reason"], "spot_flip")
            self.assertEqual(int(row_a2["strict_filled"]), 0)
            self.assertAlmostEqual(float(row_a2["min_seen_ask"]), 0.25, places=3)
            runner.store.settle_inplay_maker(
                meta1.slug,
                tier="d5c",
                up_won=False,
                won=0,
                pnl_strict_usdc=0.0,
                pnl_touch_usdc=0.0,
                pnl_rescued_usdc=0.0,
            )
            summ = runner.store.inplay_maker_summary()
            self.assertEqual(summ["cancelled"], 1)
            self.assertEqual(summ["cancel_dodged_losses"], 1)
            self.assertEqual(summ["cancel_missed_wins"], 0)
            self.assertEqual(summ["strict_fills"], 0)

            # Case B (No look-ahead cheating): if ask already smashed < lim before tick evaluates,
            # fill detection runs FIRST and records strict_filled=1 (NOT cancelled).
            meta2 = MarketMeta(
                "ETH",
                "eth-updown-5m-1770070300",
                1770070300,
                1770070600,
                "c2",
                "u2",
                "d2",
                0.01,
                5.0,
                0.01,
            )
            runner._update_maker_shadow_tick(
                sym="ETH",
                slug=meta2.slug,
                cur_epoch=meta2.start_epoch,
                secs_left=50.0,
                meta=meta2,
                up_book=up_book,
                dn_book=dn_book,
                open_ref=3000.0,
                open_ref_reliable=True,
                live_eff_px=3012.0,
                known_twap_points=[3012.0] * 10,
                cl_lag_secs=0.3,
                sig_30m=0.0006,
                live_sig_1m=0.0006,
                extreme_reason=None,
                now_mono=200.0,
            )
            runner._update_maker_shadow_tick(
                sym="ETH",
                slug=meta2.slug,
                cur_epoch=meta2.start_epoch,
                secs_left=40.0,
                meta=meta2,
                up_book=LiveBook(bids={0.68: 100.0}, asks={0.70: 100.0}, updated_ms=4),
                dn_book=dn_book,
                open_ref=3000.0,
                open_ref_reliable=True,
                live_eff_px=2996.0,
                known_twap_points=[2996.0] * 15,
                cl_lag_secs=0.3,
                sig_30m=0.0006,
                live_sig_1m=0.0006,
                extreme_reason="intrabar_range",
                now_mono=215.0,
            )
            row_b = runner.store.get_inplay_maker(meta2.slug, tier="d5c")
            assert row_b is not None
            self.assertEqual(int(row_b["strict_filled"]), 1)
            self.assertEqual(int(row_b["cancelled"]), 0)
            runner.store.close()

    def test_maker_post_fill_salvage_exit_and_v2_to_v3_migration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Post-fill salvage exit rescues a filled losing position
            runner = PreOpenPaperRunner(
                symbols=["ETH"],
                inplay_symbols=["ETH"],
                data_dir=Path(tmp) / "salvage",
                enable_inplay_shadow=True,
                inplay_only=True,
                inplay_profile="universal",
                enable_inplay_maker_shadow=True,
            )
            cfg = InPlayMakerShadowConfig(tier="d5c", stake_usdc=10.0)
            runner.inplay_maker_configs_by_sym["ETH"] = (cfg,)
            meta = MarketMeta(
                "ETH",
                "eth-updown-5m-1770080000",
                1770080000,
                1770080300,
                "c1",
                "u1",
                "d1",
                0.01,
                5.0,
                0.01,
            )
            dn_book = LiveBook(bids={0.06: 100.0}, asks={0.09: 100.0}, updated_ms=1)

            # Place at t=50s
            runner._update_maker_shadow_tick(
                sym="ETH",
                slug=meta.slug,
                cur_epoch=meta.start_epoch,
                secs_left=50.0,
                meta=meta,
                up_book=LiveBook(bids={0.90: 100.0}, asks={0.93: 100.0}, updated_ms=1),
                dn_book=dn_book,
                open_ref=3000.0,
                open_ref_reliable=True,
                live_eff_px=3012.0,
                known_twap_points=[3012.0] * 10,
                cl_lag_secs=0.3,
                sig_30m=0.0006,
                live_sig_1m=0.0006,
                extreme_reason=None,
                now_mono=100.0,
            )
            # Fill at t=40s (ask crosses strictly below lim)
            runner._update_maker_shadow_tick(
                sym="ETH",
                slug=meta.slug,
                cur_epoch=meta.start_epoch,
                secs_left=40.0,
                meta=meta,
                up_book=LiveBook(bids={0.85: 100.0}, asks={0.87: 100.0}, updated_ms=2),
                dn_book=dn_book,
                open_ref=3000.0,
                open_ref_reliable=True,
                live_eff_px=3007.0,
                known_twap_points=[3010.0] * 15,
                cl_lag_secs=0.3,
                sig_30m=0.0006,
                live_sig_1m=0.0006,
                extreme_reason=None,
                now_mono=110.0,
            )
            # Sharp reversal at t=25s (>2s after fill): p_hold crashes while CLOB bid lags at 0.62
            p_now, _, _ = compute_inplay_side_win_prob(
                side="YES",
                secs_left=25.0,
                open_ref=3000.0,
                live_eff_px=2993.0,
                known_twap_points=[3002.0] * 5 + [2993.0] * 30,
                cl_lag_secs=0.3,
                sig_30m_1m=0.0006,
                sig_5m_1m=0.0006,
                config=cfg,
            )
            self.assertLess(p_now, 0.20)
            runner._update_maker_shadow_tick(
                sym="ETH",
                slug=meta.slug,
                cur_epoch=meta.start_epoch,
                secs_left=25.0,
                meta=meta,
                up_book=LiveBook(bids={0.62: 50.0, 0.60: 50.0}, asks={0.66: 50.0}, updated_ms=3),
                dn_book=dn_book,
                open_ref=3000.0,
                open_ref_reliable=True,
                live_eff_px=2993.0,
                known_twap_points=[3002.0] * 5 + [2993.0] * 30,
                cl_lag_secs=0.3,
                sig_30m=0.0006,
                live_sig_1m=0.0006,
                extreme_reason=None,
                now_mono=145.0,
            )
            row = runner.store.get_inplay_maker(meta.slug, tier="d5c")
            assert row is not None
            self.assertEqual(int(row["strict_filled"]), 1)
            self.assertEqual(int(row["salvaged"]), 1)
            salv_net = float(row["salvage_net_usdc"])
            self.assertGreater(salv_net, 6.5)
            # Salvage also triggered ETH symbol cooldown
            self.assertIn("ETH", runner._inplay_symbol_cooldown_until)

            salv_msg = format_inplay_maker_salvage_msg(
                row=row,
                p_hold=p_now,
                salvage_px=float(row["salvage_px"]),
                salvage_net_usdc=salv_net,
                secs_left=25.0,
            )
            self.assertIn("👻🛟 ETH", salv_msg)

            # Settle as LOSS: hold-to-expiry is -10.0u, rescued is salv_net - 10.0u
            pnl_rescued = salv_net - float(row["stake_usdc"])
            runner.store.settle_inplay_maker(
                meta.slug,
                tier="d5c",
                up_won=False,
                won=0,
                pnl_strict_usdc=-10.0,
                pnl_touch_usdc=-10.0,
                pnl_rescued_usdc=pnl_rescued,
            )
            summ = runner.store.inplay_maker_summary()
            self.assertEqual(summ["salvaged"], 1)
            self.assertAlmostEqual(summ["strict_pnl_usdc"], -10.0, places=3)
            self.assertGreater(summ["rescued_pnl_usdc"], -3.5)
            self.assertGreater(summ["salvage_saved_usdc"], 6.5)
            settle_msg = format_inplay_maker_settlement_msg(
                mk=row, up_won=False, won=False, pnl_strict=-10.0, pnl_rescued=pnl_rescued
            )
            self.assertIn("👻🛟 ETH", settle_msg)
            self.assertIn("省+", settle_msg)
            runner.store.close()

            # 2) Lossless v2 -> v3 SQLite schema migration preserves existing rows
            v2_db = Path(tmp) / "legacy_v2.sqlite3"
            conn = sqlite3.connect(v2_db)
            conn.executescript(
                """
                CREATE TABLE inplay_maker_shadow (
                    slug TEXT NOT NULL,
                    tier TEXT NOT NULL DEFAULT 'd5c',
                    symbol TEXT NOT NULL,
                    start_epoch INTEGER NOT NULL,
                    end_epoch INTEGER NOT NULL,
                    placed_at TEXT NOT NULL,
                    secs_left REAL NOT NULL,
                    side TEXT NOT NULL,
                    z_v3 REAL NOT NULL,
                    p_fair REAL NOT NULL,
                    best_bid REAL NOT NULL,
                    best_ask REAL NOT NULL,
                    limit_price REAL NOT NULL,
                    shares REAL NOT NULL,
                    stake_usdc REAL NOT NULL,
                    fee_rate REAL NOT NULL,
                    touched INTEGER NOT NULL DEFAULT 0,
                    strict_filled INTEGER NOT NULL DEFAULT 0,
                    filled_at TEXT,
                    fill_secs_left REAL,
                    min_seen_ask REAL,
                    up_won INTEGER,
                    won INTEGER,
                    pnl_strict_usdc REAL,
                    pnl_touch_usdc REAL,
                    settled_at TEXT,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (slug, tier)
                );
                INSERT INTO inplay_maker_shadow (
                    slug, tier, symbol, start_epoch, end_epoch, placed_at, secs_left, side,
                    z_v3, p_fair, best_bid, best_ask, limit_price, shares, stake_usdc, fee_rate,
                    touched, strict_filled, min_seen_ask, up_won, won, pnl_strict_usdc,
                    pnl_touch_usdc, settled_at, payload_json
                ) VALUES (
                    'eth-updown-5m-1770090000', 'd5c', 'ETH', 1770090000, 1770090300,
                    '2026-11-26T00:00:00Z', 70.0, 'YES', 2.5, 0.95, 0.89, 0.91, 0.88,
                    11.36, 10.0, 0.01, 1, 1, 0.86, 1, 1, 1.36, 1.36, '2026-11-26T00:05:15Z', '{}'
                );
                """
            )
            conn.commit()
            conn.close()

            migrated = PaperStore(v2_db)
            old_row = migrated.get_inplay_maker("eth-updown-5m-1770090000", tier="d5c")
            assert old_row is not None
            self.assertEqual(int(old_row["cancelled"]), 0)
            self.assertEqual(int(old_row["salvaged"]), 0)
            self.assertAlmostEqual(float(old_row["pnl_strict_usdc"]), 1.36, places=3)
            m_sum = migrated.inplay_maker_summary()
            self.assertAlmostEqual(m_sum["strict_pnl_usdc"], 1.36, places=3)
            self.assertAlmostEqual(m_sum["rescued_pnl_usdc"], 1.36, places=3)
            migrated.close()

    def test_postmortem_1795704300_filters_and_quiet_shadow_digest(self) -> None:
        # 1) Pre-TWAP60 (>55s) and <5 known TWAP seconds are strictly blocked
        eth_cfg = maker_tiers_for_symbol("ETH", stake_usdc=10.0)[0]
        self.assertEqual(eth_cfg.max_secs_left, 55.0)
        self.assertEqual(eth_cfg.min_known_twap_secs, 5)
        self.assertAlmostEqual(eth_cfg.min_sig_1m, 0.0007)

        q_pre_twap = evaluate_inplay_maker_bid(
            slug="eth-updown-5m-1795704300",
            symbol="ETH",
            secs_left=75.0,
            open_ref=1697.715,
            open_ref_reliable=True,
            live_eff_px=1690.0,
            known_twap_points=[1690.0] * 10,
            cl_lag_secs=0.3,
            sig_30m_1m=0.0007,
            sig_5m_1m=0.0007,
            up_best_bid=0.06,
            up_best_ask=0.09,
            down_best_bid=0.90,
            down_best_ask=0.92,
            fee_rate=0.01,
            config=eth_cfg,
        )
        self.assertIsNone(q_pre_twap)

        q_few_twap = evaluate_inplay_maker_bid(
            slug="eth-updown-5m-1795704300",
            symbol="ETH",
            secs_left=52.0,
            open_ref=1697.715,
            open_ref_reliable=True,
            live_eff_px=1690.0,
            known_twap_points=[1690.0] * 3,
            cl_lag_secs=0.3,
            sig_30m_1m=0.0007,
            sig_5m_1m=0.0007,
            up_best_bid=0.06,
            up_best_ask=0.09,
            down_best_bid=0.90,
            down_best_ask=0.92,
            fee_rate=0.01,
            config=eth_cfg,
        )
        self.assertIsNone(q_few_twap)

        # 2) Quiet-chop tiny move (BNB 1795704300: -6.9 bps with sig=0.0004) blocked by min_sig_1m
        bnb_cfg = maker_tiers_for_symbol("BNB", stake_usdc=10.0)[1]
        self.assertAlmostEqual(bnb_cfg.min_sig_1m, 0.0010)
        q_bnb_chop = evaluate_inplay_maker_bid(
            slug="bnb-updown-5m-1795704300",
            symbol="BNB",
            secs_left=48.0,
            open_ref=551.561,
            open_ref_reliable=True,
            live_eff_px=551.181,
            known_twap_points=[551.181] * 12,
            cl_lag_secs=0.3,
            sig_30m_1m=0.0004,
            sig_5m_1m=0.0004,
            up_best_bid=0.08,
            up_best_ask=0.10,
            down_best_bid=0.89,
            down_best_ask=0.91,
            fee_rate=0.01,
            config=bnb_cfg,
        )
        self.assertIsNone(q_bnb_chop)

        # 3) BTC cross-asset lead-lag conflict blocks ETH NO entry & cancels resting ETH NO bid
        q_eth_blocked = evaluate_inplay_maker_bid(
            slug="eth-updown-5m-1795704600",
            symbol="ETH",
            secs_left=48.0,
            open_ref=1700.0,
            open_ref_reliable=True,
            live_eff_px=1693.0,
            known_twap_points=[1693.0] * 12,
            cl_lag_secs=0.3,
            sig_30m_1m=0.0007,
            sig_5m_1m=0.0007,
            up_best_bid=0.06,
            up_best_ask=0.09,
            down_best_bid=0.90,
            down_best_ask=0.92,
            fee_rate=0.01,
            config=eth_cfg,
            btc_lead_bps=+5.0,
        )
        self.assertIsNone(q_eth_blocked)

        q_eth_aligned = evaluate_inplay_maker_bid(
            slug="eth-updown-5m-1795704600",
            symbol="ETH",
            secs_left=48.0,
            open_ref=1700.0,
            open_ref_reliable=True,
            live_eff_px=1693.0,
            known_twap_points=[1693.0] * 12,
            cl_lag_secs=0.3,
            sig_30m_1m=0.0007,
            sig_5m_1m=0.0007,
            up_best_bid=0.06,
            up_best_ask=0.09,
            down_best_bid=0.90,
            down_best_ask=0.92,
            fee_rate=0.01,
            config=eth_cfg,
            btc_lead_bps=-5.0,
        )
        self.assertIsNotNone(q_eth_aligned)

        with tempfile.TemporaryDirectory() as tmp:
            runner = PreOpenPaperRunner(
                symbols=["ETH", "BTC"],
                inplay_symbols=["ETH", "BTC"],
                data_dir=Path(tmp) / "btc_div",
                enable_inplay_shadow=True,
                inplay_only=True,
                inplay_profile="universal",
                enable_inplay_maker_shadow=True,
            )
            runner.inplay_maker_configs_by_sym["ETH"] = (eth_cfg,)
            meta = MarketMeta(
                "ETH",
                "eth-updown-5m-1795704900",
                1795704900,
                1795705200,
                "c1",
                "u1",
                "d1",
                0.01,
                5.0,
                0.01,
            )
            up_book = LiveBook(bids={0.06: 100.0}, asks={0.09: 100.0}, updated_ms=1)
            dn_book = LiveBook(bids={0.90: 100.0}, asks={0.92: 100.0}, updated_ms=1)

            # Place ETH NO bid while BTC also down (-5 bps)
            runner._update_maker_shadow_tick(
                sym="ETH",
                slug=meta.slug,
                cur_epoch=meta.start_epoch,
                secs_left=48.0,
                meta=meta,
                up_book=up_book,
                dn_book=dn_book,
                open_ref=1700.0,
                open_ref_reliable=True,
                live_eff_px=1693.0,
                known_twap_points=[1693.0] * 12,
                cl_lag_secs=0.3,
                sig_30m=0.0007,
                live_sig_1m=0.0007,
                extreme_reason=None,
                now_mono=100.0,
                btc_lead_bps=-5.0,
            )
            placed = runner.store.get_inplay_maker(meta.slug, tier="d5c")
            self.assertIsNotNone(placed)

            # BTC suddenly rips UP +9.5 bps before ETH ask crosses lim -> btc_divergence cancel!
            runner._update_maker_shadow_tick(
                sym="ETH",
                slug=meta.slug,
                cur_epoch=meta.start_epoch,
                secs_left=35.0,
                meta=meta,
                up_book=up_book,
                dn_book=LiveBook(bids={0.89: 100.0}, asks={0.91: 100.0}, updated_ms=2),
                open_ref=1700.0,
                open_ref_reliable=True,
                live_eff_px=1694.0,
                known_twap_points=[1693.0] * 12 + [1694.0],
                cl_lag_secs=0.3,
                sig_30m=0.0007,
                live_sig_1m=0.0007,
                extreme_reason=None,
                now_mono=113.0,
                btc_lead_bps=+9.5,
            )
            cancelled = runner.store.get_inplay_maker(meta.slug, tier="d5c")
            assert cancelled is not None
            self.assertEqual(int(cancelled["cancelled"]), 1)
            self.assertEqual(cancelled["cancel_reason"], "btc_divergence")
            self.assertEqual(int(cancelled["strict_filled"]), 0)

            # 4) Quiet shadow 2h digest formatter renders compact summary cleanly
            snap = runner.build_status_snapshot()
            digest = format_inplay_shadow_digest_msg(snap)
            self.assertIn("👻📊 影子简报", digest)
            self.assertIn("🎯 -5c", digest)
            runner.store.close()

    def test_five_low_payout_edge_case_defenses(self) -> None:
        # 1) CLOB book consistency (crossed & complementary ask/bid desync detection)
        ok_up = LiveBook(bids={0.89: 100.0}, asks={0.91: 100.0}, updated_ms=1)
        ok_dn = LiveBook(bids={0.09: 100.0}, asks={0.11: 100.0}, updated_ms=1)
        self.assertTrue(books_are_consistent(ok_up, ok_dn))
        crossed_up = LiveBook(bids={0.92: 100.0}, asks={0.91: 100.0}, updated_ms=1)
        self.assertTrue(crossed_up.is_crossed())
        self.assertFalse(books_are_consistent(crossed_up, ok_dn))
        ghost_ask_up = LiveBook(bids={0.78: 100.0}, asks={0.80: 100.0}, updated_ms=1)
        self.assertFalse(books_are_consistent(ghost_ask_up, ok_dn))
        ghost_bid_up = LiveBook(bids={0.95: 100.0}, asks={0.97: 100.0}, updated_ms=1)
        self.assertFalse(books_are_consistent(ghost_bid_up, ok_dn))

        # 2) Maker anti-falling-knife gates: divergence, spread, min_gap_bps, retrace, OFI
        eth_cfg = maker_tiers_for_symbol("ETH", stake_usdc=10.0)[0]
        base_kw = dict(
            slug="eth-updown-5m-1795710000",
            symbol="ETH",
            secs_left=40.0,
            open_ref=3000.0,
            open_ref_reliable=True,
            live_eff_px=3012.0,
            known_twap_points=[3012.0] * 15,
            cl_lag_secs=0.3,
            sig_30m_1m=0.0007,
            sig_5m_1m=0.0007,
            up_best_bid=0.90,
            up_best_ask=0.92,
            down_best_bid=0.08,
            down_best_ask=0.10,
            fee_rate=0.01,
            config=eth_cfg,
        )
        # Baseline clean setup passes
        self.assertIsNotNone(evaluate_inplay_maker_bid(**base_kw))
        # 2a. CLOB Smart Money veto: p_fair (~0.97) - best_ask (0.82) = 0.15 > 0.08
        self.assertIsNone(
            evaluate_inplay_maker_bid(**{**base_kw, "up_best_bid": 0.80, "up_best_ask": 0.82})
        )
        # 2b. Wide spread (>0.05) blocked
        self.assertIsNone(
            evaluate_inplay_maker_bid(**{**base_kw, "up_best_bid": 0.86, "up_best_ask": 0.93})
        )
        # 2c. Razor-thin gap (+4 bps < 6 bps major floor) blocked even at secs_left=12s
        self.assertIsNone(
            evaluate_inplay_maker_bid(
                **{
                    **base_kw,
                    "secs_left": 12.0,
                    "live_eff_px": 3001.2,
                    "known_twap_points": [3001.2] * 45,
                }
            )
        )
        # 2d. Spike exhaustion pullback (>45% retrace from final-60s peak +40bps -> +18bps)
        self.assertIsNone(
            evaluate_inplay_maker_bid(
                **{
                    **base_kw,
                    "live_eff_px": 3005.4,
                    "known_twap_points": [3012.0] * 10 + [3008.0] * 5,
                }
            )
        )
        # 2e. Adverse Binance 10s Spot/Perp OFI blocks passive YES bid
        self.assertIsNone(evaluate_inplay_maker_bid(**base_kw, spot_ofi_10s=-0.60))
        self.assertIsNone(evaluate_inplay_maker_bid(**base_kw, perp_ofi_10s=-0.55))
        self.assertIsNotNone(evaluate_inplay_maker_bid(**base_kw, spot_ofi_10s=+0.30))

        # 3) Time-weighted forward-filled TWAP60, Chainlink freshness, rollover guard, window_cap
        with tempfile.TemporaryDirectory() as tmp:
            runner = PreOpenPaperRunner(
                symbols=["ETH", "BTC", "SOL"],
                inplay_symbols=["ETH", "BTC", "SOL"],
                data_dir=Path(tmp) / "edge_def",
                enable_inplay_shadow=True,
                inplay_only=True,
                inplay_profile="universal",
                enable_inplay_maker_shadow=True,
            )
            cur_ep = 1795710000
            # 3a. Time-weighted forward-fill weights flat 10s period accurately (10/12, not 1/3)
            sparse_map = {cur_ep + 240: 3000.0, cur_ep + 250: 3015.0, cur_ep + 251: 3015.0}
            tw_pts = runner._build_time_weighted_twap_points(sparse_map, cur_ep, cur_ep + 251.5)
            self.assertEqual(len(tw_pts), 12)
            self.assertAlmostEqual(sum(tw_pts) / len(tw_pts), 3002.5, places=3)
            # Fewer than 3 raw packets must NOT be forward-filled
            too_few = {cur_ep + 240: 3000.0, cur_ep + 255: 3015.0}
            self.assertEqual(
                len(runner._build_time_weighted_twap_points(too_few, cur_ep, cur_ep + 256.0)),
                2,
            )

            # 3b. Stale Chainlink (>4.5s) blocks _live_eff_price even when Binance Spot is fresh
            now_ms = 1_795_710_260_000
            runner.spot_book_mid["ETH"] = PricePoint(3010.0, now_ms, now_ms)
            runner.spot_cl_basis_ema["ETH"] = 1.0
            runner.chainlink_spot["ETH"] = PricePoint(3009.0, now_ms - 8000, now_ms - 8000)
            px_stale, _ = runner._live_eff_price("ETH", now_ms)
            self.assertIsNone(px_stale)
            runner.chainlink_spot["ETH"] = PricePoint(3009.0, now_ms - 500, now_ms - 500)
            px_fresh, _ = runner._live_eff_price("ETH", now_ms)
            self.assertAlmostEqual(px_fresh or 0.0, 3009.0, places=3)

            # 3c. Minute-rollover guard: violent previous closed 1m bar still trips intrabar_range
            # even right after partial_bars resets at T-60s!
            spot_arr, _ = _make_synthetic_bars(base_px=3000.0, drift_4m=0.002, noise=0.0003)
            spot_arr.open[-1] = 3000.0
            spot_arr.high[-1] = 3015.0
            spot_arr.low[-1] = 2988.0  # 0.90% range on just-closed [T-120s, T-60s) bar
            runner.partial_bars["ETH"] = {
                "open": 3002.0,
                "high": 3002.5,
                "low": 3001.8,  # Calm brand-new 1m bar at T-55s
                "close": 3002.2,
            }
            _, _, rng_rollover, _ = runner._live_intrabar_vol_state("ETH", spot_arr, [3002.0] * 10)
            self.assertGreater(rng_rollover, 0.0085)

            # BTC previous closed 1m shock also trips btc_shock for SOL after minute rollover
            runner.partial_bars["BTC"] = {
                "open": 90000.0,
                "high": 90020.0,
                "low": 89990.0,
                "close": 90010.0,
            }
            runner.bars["BTC"] = pd.DataFrame(
                [{"open": 90000.0, "high": 90700.0, "low": 90000.0, "close": 90600.0}]
            )
            self.assertEqual(
                runner._check_extreme_market_guard(
                    "SOL",
                    now=1770060000.0,
                    now_ms=1770060000_000,
                    sig_30m=0.0006,
                    live_sig_1m=0.0008,
                    bar_range_pct=0.0010,
                    vol_spike_ratio=1.2,
                ),
                "btc_shock",
            )

            # 3d. Per-window concurrent symbol cap (window_cap) blocks 3rd coin
            runner._inplay_maker_active[(f"eth-updown-5m-{cur_ep}", "d5c")] = {
                "symbol": "ETH",
                "cancelled": False,
            }
            runner._inplay_maker_active[(f"btc-updown-5m-{cur_ep}", "d5c")] = {
                "symbol": "BTC",
                "cancelled": False,
            }
            runner._inplay_maker_active[(f"xrp-updown-5m-{cur_ep}", "d5c")] = {
                "symbol": "XRP",
                "cancelled": True,  # Cancelled bid frees its slot
            }
            self.assertEqual(runner._active_inplay_window_symbols(cur_ep), {"ETH", "BTC"})

            sol_meta = MarketMeta(
                "SOL",
                f"sol-updown-5m-{cur_ep}",
                cur_ep,
                cur_ep + 300,
                "c-sol",
                "u-sol",
                "d-sol",
                0.01,
                5.0,
                0.01,
            )
            runner._update_maker_shadow_tick(
                sym="SOL",
                slug=sol_meta.slug,
                cur_epoch=cur_ep,
                secs_left=40.0,
                meta=sol_meta,
                up_book=ok_up,
                dn_book=ok_dn,
                open_ref=100.0,
                open_ref_reliable=True,
                live_eff_px=100.6,
                known_twap_points=[100.6] * 15,
                cl_lag_secs=0.3,
                sig_30m=0.0010,
                live_sig_1m=0.0010,
                extreme_reason=None,
                now_mono=100.0,
                allow_new_placement=False,
            )
            self.assertIsNone(runner.store.get_inplay_maker(sol_meta.slug, tier="d5c"))
            self.assertEqual(runner._inplay_guard_counts.get("window_cap"), 1)
            self.assertEqual(runner._inplay_max_secs_left(), 180.0)
            runner.store.close()

    def test_maker_anti_adverse_caps_and_mid_tier(self) -> None:
        """Verify dead-book cap, behind-bid cap, and early-tail balanced-odds mid tier."""
        eth_tiers = maker_tiers_for_symbol("ETH", stake_usdc=10.0)
        self.assertEqual([c.tier for c in eth_tiers], ["d5c", "d3c", "mid"])
        d5c_cfg, _d3c_cfg, mid_cfg = eth_tiers

        # 1) Dead 0.99 / 0.999 book is blocked by max_ask_for_maker=0.96 (no crash-catcher bid)
        q_dead = evaluate_inplay_maker_bid(
            slug="hype-updown-5m-1795800000",
            symbol="HYPE",
            secs_left=40.0,
            open_ref=40.0,
            open_ref_reliable=True,
            live_eff_px=40.40,
            known_twap_points=[40.40] * 15,
            cl_lag_secs=0.3,
            sig_30m_1m=0.0010,
            sig_5m_1m=0.0010,
            up_best_bid=0.98,
            up_best_ask=0.99,
            down_best_bid=0.01,
            down_best_ask=0.02,
            fee_rate=0.01,
            config=d5c_cfg,
        )
        self.assertIsNone(q_dead)

        # 2) Bid sitting >2c behind best_bid is blocked by max_behind_best_bid=0.02
        q_far_behind = evaluate_inplay_maker_bid(
            slug="eth-updown-5m-1795800000",
            symbol="ETH",
            secs_left=40.0,
            open_ref=3000.0,
            open_ref_reliable=True,
            live_eff_px=3003.6,
            known_twap_points=[3003.6] * 15,
            cl_lag_secs=0.3,
            sig_30m_1m=0.0018,
            sig_5m_1m=0.0018,
            up_best_bid=0.94,
            up_best_ask=0.95,
            down_best_bid=0.05,
            down_best_ask=0.06,
            fee_rate=0.01,
            config=d5c_cfg,  # p_fair ~0.94, discount 0.05 -> lim=0.89 (5c behind best_bid=0.94)
        )
        self.assertIsNone(q_far_behind)

        # 3) Balanced-odds mid tier triggers cleanly at secs_left=90s with empty final-60s TWAP
        q_mid = evaluate_inplay_maker_bid(
            slug="eth-updown-5m-1795800300",
            symbol="ETH",
            secs_left=90.0,
            open_ref=3000.0,
            open_ref_reliable=True,
            live_eff_px=3002.4,
            known_twap_points=[],
            cl_lag_secs=0.3,
            sig_30m_1m=0.0007,
            sig_5m_1m=0.0007,
            up_best_bid=0.79,
            up_best_ask=0.81,
            down_best_bid=0.19,
            down_best_ask=0.21,
            fee_rate=0.01,
            config=mid_cfg,
        )
        self.assertIsNotNone(q_mid)
        assert q_mid is not None
        self.assertEqual(q_mid.side, "YES")
        self.assertGreaterEqual(q_mid.limit_price, 0.77)
        self.assertLessEqual(q_mid.limit_price, 0.79)
        self.assertLessEqual(q_mid.best_bid - q_mid.limit_price, 0.02 + 1e-9)

        # Mid tier rejects overextended 0.92 ask (> max_ask_for_maker=0.90)
        q_mid_too_high = evaluate_inplay_maker_bid(
            slug="eth-updown-5m-1795800300",
            symbol="ETH",
            secs_left=90.0,
            open_ref=3000.0,
            open_ref_reliable=True,
            live_eff_px=3010.0,
            known_twap_points=[],
            cl_lag_secs=0.3,
            sig_30m_1m=0.0007,
            sig_5m_1m=0.0007,
            up_best_bid=0.90,
            up_best_ask=0.92,
            down_best_bid=0.08,
            down_best_ask=0.10,
            fee_rate=0.01,
            config=mid_cfg,
        )
        self.assertIsNone(q_mid_too_high)

    def test_v2_ewma_vol_clob_shrinkage_and_clob_drop_guard(self) -> None:
        """Verify causal EWMA vol, CLOB logit shrinkage bounds, and 10s CLOB drop guard."""
        # 1) EWMA vol respects min_sig_1m floor on flat series
        flat = np.full(66, 3000.0, dtype=np.float64)
        self.assertAlmostEqual(compute_ewma_vol_1m(flat, min_sig_1m=0.0002), 0.0002, places=8)

        # 2) After an old spike 25 bars ago subsides into calm 3bps returns, EWMA < sig_30m
        rng = np.random.default_rng(42)
        rets = rng.normal(0.0, 0.0003, size=65)
        rets[40] = 0.012  # old 1.2% spike 25m ago
        closes = 3000.0 * np.exp(np.concatenate([[0.0], np.cumsum(rets)]))
        sig_30m = float(np.std(rets[-30:], ddof=1))
        sig_ewma = compute_ewma_vol_1m(closes, min_sig_1m=0.0002)
        self.assertLess(sig_ewma, sig_30m * 0.70)
        self.assertGreater(sig_ewma, 0.0002)

        # 3) CLOB logit shrinkage properties
        self.assertAlmostEqual(blend_prob_with_clob_mid(0.85, 0.70, 1.0), 0.85, places=6)
        self.assertAlmostEqual(blend_prob_with_clob_mid(0.85, 0.70, 0.0), 0.70, places=6)
        self.assertAlmostEqual(blend_prob_with_clob_mid(0.85, None, 0.80), 0.85, places=6)
        shrunk = blend_prob_with_clob_mid(0.85, 0.70, 0.80)
        self.assertGreater(shrunk, 0.70)
        self.assertLess(shrunk, 0.85)

        # 4) Legacy v1 vs optimized v2 config differentiation & max_clob_drop_10s guard
        v1 = eth_legacy_inplay_config()
        v2 = eth_optimized_inplay_config()
        self.assertEqual(v1.vol_mode, "legacy_max")
        self.assertEqual(v1.max_secs_left, 50.0)
        self.assertEqual(v2.vol_mode, "ewma_blend")
        self.assertEqual(v2.max_secs_left, 180.0)

        cfg_drop = InPlayTailConfig(
            enable_module_a=False,
            enable_module_b=True,
            min_secs_left=20.0,
            max_secs_left=180.0,
            vol_mode="ewma_blend",
            tail_df=8,
            min_sig_1m=0.0002,
            min_ask=0.55,
            max_ask=0.88,
            min_ev=0.02,
            min_net=0.01,
            max_clob_drop_10s=0.04,
        )
        eng = InPlayTailEngine("ETH", model=None, config=cfg_drop, physics_only=True)
        spot, perp = _make_synthetic_bars(base_px=3000.0, drift_4m=0.004, noise=0.0004)
        open_ref = float(spot.close[-5])
        live_up = float(spot.close[-1])
        dec_drop = eng.evaluate(
            slug="eth-updown-5m-1770099000",
            window_start_ts=1770099000,
            secs_left=90.0,
            open_ref=open_ref,
            open_ref_reliable=True,
            live_eff_px=live_up,
            known_twap_points=[],
            cl_lag_secs=0.3,
            spot=spot,
            perp=perp,
            cross_spot=spot,
            cross_perp=perp,
            up_asks=[(0.74, 200.0)],
            up_bids=[(0.72, 200.0)],
            down_asks=[(0.28, 200.0)],
            down_bids=[(0.26, 200.0)],
            fee_rate=0.01,
            clob_mid_chg_10s=-0.06,
        )
        self.assertEqual(dec_drop.action, "SKIP")
        self.assertIn("盘口近10s逆向急跌", dec_drop.skip_reason or "")

    def test_v2_inplay_loop_mid_tail_arrays_and_10s_lookback(self) -> None:
        """Verify mid-tail secs_left > 120s builds causal arrays without T+180 and 10s lookback."""
        with tempfile.TemporaryDirectory() as tmp:
            runner = PreOpenPaperRunner(
                symbols=["ETH", "BTC"],
                data_dir=Path(tmp) / "v2_mid_loop",
                enable_inplay_shadow=True,
                enable_inplay_module_a=False,
                enable_inplay_module_b=True,
                inplay_only=True,
                inplay_profile="eth-opt",
                inplay_symbols=["ETH"],
            )
            self.assertEqual(runner._inplay_max_secs_left(), 180.0)

            cur_ep = 1770100200
            # Build 70 closed 1m bars ending at cur_ep + 60 (T+180 does NOT exist yet!)
            ts_list = [
                pd.to_datetime(cur_ep + 60 - 60 * i, unit="s", utc=True)
                for i in range(69, -1, -1)
            ]
            prices = np.linspace(2990.0, 3010.0, 70)
            df = pd.DataFrame(
                {
                    "open_time": ts_list,
                    "open": prices,
                    "high": prices + 1.0,
                    "low": prices - 1.0,
                    "close": prices,
                    "quote_volume": np.full(70, 5e5),
                    "taker_buy_quote": np.full(70, 2.5e5),
                    "trades": np.full(70, 100.0),
                }
            )
            runner.bars["ETH"] = df

            # Strict T+180 mode (secs_left=None or secs_left=40s) must return None
            self.assertIsNone(runner._build_inplay_arrays("ETH", cur_ep))
            self.assertIsNone(runner._build_inplay_arrays("ETH", cur_ep, secs_left=40.0))

            # Mid-tail mode (secs_left=150s) succeeds and does NOT poison _inplay_bar_cache
            arrs = runner._build_inplay_arrays("ETH", cur_ep, secs_left=150.0)
            self.assertIsNotNone(arrs)
            assert arrs is not None
            self.assertEqual(len(arrs[0].close), 66)
            self.assertNotIn(("ETH", cur_ep), runner._inplay_bar_cache)

            # Causal 10s rolling spot return & CLOB mid change helpers
            t0 = 1000.0
            self.assertIsNone(runner._record_and_get_10s_spot_ret_bps("ETH", t0, 3000.0))
            self.assertIsNone(runner._record_and_get_10s_spot_ret_bps("ETH", t0 + 5.0, 3001.5))
            ret_10s = runner._record_and_get_10s_spot_ret_bps("ETH", t0 + 10.0, 3003.0)
            self.assertIsNotNone(ret_10s)
            assert ret_10s is not None
            self.assertAlmostEqual(ret_10s, 10.0, places=3)

            self.assertIsNone(runner._record_and_get_10s_clob_mid_chg("eth-1", t0, 0.70))
            mid_chg = runner._record_and_get_10s_clob_mid_chg("eth-1", t0 + 10.0, 0.76)
            self.assertIsNotNone(mid_chg)
            assert mid_chg is not None
            self.assertAlmostEqual(mid_chg, 0.06, places=6)
            runner.store.close()

    def test_inplay_backtest_engine_causal_replay_and_oos(self) -> None:
        """Verify inplay.backtest causal 1m vol frame, replay, OOS split, and slippage impact."""
        # 1) Causal 1m vol frame: available_epoch == open_epoch + 60
        base_ep = 1770200000
        n_bars = 90
        rng = np.random.default_rng(123)
        closes = 3000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.0004, size=n_bars)))
        df_1m = pd.DataFrame(
            {
                "open_time": [
                    pd.to_datetime(base_ep + 60 * i, unit="s", utc=True) for i in range(n_bars)
                ],
                "close": closes,
            }
        )
        vol_df = compute_causal_1m_vol_frame(df_1m)
        self.assertEqual(len(vol_df), n_bars)
        self.assertEqual(int(vol_df["avail_ts"].iloc[0]), base_ep + 60)
        self.assertTrue((vol_df["sig_ewma_blend"] >= 0.0001).all())

        # 2) Deterministic synthetic CLOB dataset: 12 windows with +8bps spot lead at 90s left
        #    while CLOB ask lags at 0.72 (underpriced vs calibrated EWMA p_phys ~ 0.87).
        rows = []
        for i in range(12):
            ep = base_ep + 300 * i
            slug = f"eth-updown-5m-{ep}"
            won_up = 1 if i < 10 else 0  # 10/12 = 83.33% actual win rate
            for secs in (150.0, 90.0, 35.0):
                rows.append(
                    {
                        "slug": slug,
                        "symbol": "ETH",
                        "horizon_min": 5,
                        "start_epoch": ep,
                        "end_epoch": ep + 300,
                        "ts": ep + 300 - secs,
                        "secs_to_end": secs,
                        "spot_open": 3000.0,
                        "spot_now": 3002.4,  # +8 bps above open_ref
                        "yes_bid": 0.70,
                        "yes_ask": 0.72,
                        "no_bid": 0.26,
                        "no_ask": 0.28,
                        "mid_yes": 0.71,
                        "taker_fee_rate": 0.01,
                        "up_won": won_up,
                        "spot_ret_10s_bps": 1.5,
                        "clob_mid_chg_10s": 0.02,
                        "btc_tbi_15s": 0.10,
                        "known_twap_points": [3002.4] * 10 if secs <= 60.0 else [],
                        "sig_30m": 0.00045,
                        "sig_5m": 0.00045,
                        "sig_ewma_blend": 0.00045,
                    }
                )
        clob_df = pd.DataFrame(rows)

        v1_cfg = eth_legacy_inplay_config()
        v2_cfg = eth_optimized_inplay_config()

        s_v1, _ = replay_inplay_config(clob_df, v1_cfg, slippage_penalty=0.005)
        s_v2, t_v2 = replay_inplay_config(clob_df, v2_cfg, slippage_penalty=0.005)
        s_v2_stress, _ = replay_inplay_config(clob_df, v2_cfg, slippage_penalty=0.015)

        # v1 (ask >= 0.75 & vol floor 7bps) misses all 12 mid-tail opportunities; v2 captures them
        self.assertEqual(s_v1.n_trades, 0)
        self.assertEqual(s_v2.n_trades, 12)
        self.assertAlmostEqual(s_v2.win_rate, 83.33, places=2)
        self.assertGreater(s_v2.total_pnl, 0.0)
        # Higher slippage strictly reduces PnL
        self.assertLess(s_v2_stress.total_pnl, s_v2.total_pnl)
        # Single-entry-per-window invariant
        self.assertEqual(len({t.slug for t in t_v2}), len(t_v2))

        # Chronological OOS split & comparison report
        s_h1, s_h2 = run_chronological_oos_split(clob_df, v2_cfg, slippage_penalty=0.005)
        self.assertEqual(s_h1.n_windows + s_h2.n_windows, 12)
        self.assertEqual(s_h1.n_trades + s_h2.n_trades, 12)

        report = compare_configs_report(
            clob_df, [("v1", v1_cfg), ("v2", v2_cfg)], slippage_penalty=0.005
        )
        self.assertEqual([r["name"] for r in report], ["v1", "v2"])


if __name__ == "__main__":
    unittest.main()
