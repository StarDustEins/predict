"""Unit tests for v7.2-Split strategy profiles, centered linear features, and shadow signals."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from predict.core.notify import (
    format_preopen_decision_msg,
    format_preopen_settlement_msg,
    format_status_card,
)
from predict.ops.deploy_live import _program_args_for_service, _service_profiles
from predict.ops.live_archive import export_live_datasets
from predict.strategies.preopen_alpha.execution import (
    DepthLevel,
    walk_ask_depth,
)
from predict.strategies.preopen_alpha.live import (
    LiveOrderExecutor,
    LiveOrderStore,
    PreOpenLiveRunner,
    _classify_reject_reason,
)
from predict.strategies.preopen_alpha.model import (
    BTC_FEATURES,
    ETH_FEATURES,
    FEATURES,
    fit_fixed_offset_logistic,
    latest_preopen_features,
    load_model,
    model_spec_for,
    predict_tilt,
    predict_tilt_dict,
    preopen_features,
)
from predict.strategies.preopen_alpha.paper import PaperStore, PreOpenPaperRunner
from predict.strategies.preopen_alpha.profiles import (
    BTC_PROFILE,
    ETH_PROFILE,
    SERVICE_VARIANT,
    STRATEGY_REGISTRY,
    get_profile,
    resolve_strategies,
    resolve_targets,
)
from predict.strategies.preopen_alpha.strategy import (
    PreOpenAlpha5mStrategy,
    PreOpenOrderbookSnapshot,
)
from tests.model_stubs import patch_preopen_model_load


class SplitAndShadowTests(unittest.TestCase):
    def test_linear_centering_eliminates_positive_feature_intercept_bias(self) -> None:
        """Non-zero-mean positive features (like pin_lw_3m) must not create net bias at mean."""
        rng = np.random.default_rng(42)
        n = 4000
        x0 = rng.exponential(scale=1.0, size=n) + 1.0
        x1 = rng.normal(0.0, 1.0, size=n)
        x = np.column_stack([x0, x1])
        offset = np.zeros(n, dtype=float)
        true_logit = 0.25 * (x0 - float(np.mean(x0))) - 0.15 * x1
        p = 1.0 / (1.0 + np.exp(-true_logit))
        y = (rng.uniform(0.0, 1.0, size=n) < p).astype(float)

        coef, scale, mean, n_eff = fit_fixed_offset_logistic(x, y, offset, l2=10.0)
        self.assertGreater(n_eff, 3000.0)
        self.assertAlmostEqual(float(mean[0]), float(np.mean(x0)), places=4)
        self.assertGreater(float(coef[0]), 0.10)

        model_centered = {
            "features": ["pin_lw_3m", "tz_1m"],
            "coef": {"pin_lw_3m": float(coef[0]), "tz_1m": float(coef[1])},
            "scale": {"pin_lw_3m": float(scale[0]), "tz_1m": float(scale[1])},
            "mean": {"pin_lw_3m": float(mean[0]), "tz_1m": float(mean[1])},
            "feature_centered": True,
        }
        tilt_at_mean = predict_tilt_dict(
            {"pin_lw_3m": float(mean[0]), "tz_1m": float(mean[1])},
            model_centered,
        )
        self.assertAlmostEqual(tilt_at_mean, 0.0, places=6)

        model_legacy = {
            "features": ["pin_lw_3m", "tz_1m"],
            "coef": {"pin_lw_3m": 0.1, "tz_1m": -0.2},
            "scale": {"pin_lw_3m": 1.0, "tz_1m": 1.0},
        }
        tilt_legacy = predict_tilt_dict({"pin_lw_3m": 2.0, "tz_1m": 0.5}, model_legacy)
        self.assertAlmostEqual(tilt_legacy, 0.1, places=6)

    def test_strategy_profiles_and_target_resolution(self) -> None:
        eth = get_profile("eth")
        btc = get_profile("btc")
        self.assertEqual(eth, ETH_PROFILE)
        self.assertEqual(btc, BTC_PROFILE)
        self.assertEqual(get_profile("eth-5min"), ETH_PROFILE)
        self.assertEqual(get_profile("btc-5min"), BTC_PROFILE)
        self.assertEqual(list(STRATEGY_REGISTRY), ["eth-5min", "btc-5min"])
        self.assertEqual(eth.strategy_id, "eth-5min")
        self.assertEqual(btc.strategy_id, "btc-5min")
        self.assertEqual(eth.symbol, "ETH")
        self.assertEqual(btc.symbol, "BTC")
        self.assertEqual(eth.trigger_secs, 6.0)
        self.assertEqual(btc.trigger_secs, 6.0)
        self.assertEqual(eth.early_confirm_cutoff_secs, 4.0)
        self.assertEqual(btc.early_confirm_cutoff_secs, 4.0)
        self.assertEqual(eth.tick_buffer, 0.01)
        self.assertEqual(btc.tick_buffer, 0.01)
        self.assertEqual(eth.tilt_weight, 1.0)
        self.assertEqual(btc.tilt_weight, 1.0)
        self.assertEqual(eth.min_ev, 0.025)
        self.assertEqual(btc.min_ev, 0.025)
        self.assertEqual(eth.min_ask, 0.35)
        self.assertEqual(btc.min_ask, 0.35)
        self.assertFalse(eth.allow_contrarian)
        self.assertFalse(btc.allow_contrarian)
        self.assertGreater(btc.instant_ev, eth.instant_ev)
        for prof in (eth, btc):
            self.assertEqual(prof.sizing_mode, "fixed")
            self.assertEqual(prof.stake_usdc, 10.0)
            self.assertEqual(prof.max_order_usdc, 10.0)
            self.assertEqual(prof.min_stake_mult, 1.0)
            self.assertEqual(prof.max_stake_mult, 1.0)
            self.assertEqual(prof.max_equity_pct, 1.0)
        self.assertEqual(eth.launchd_label, btc.launchd_label)
        self.assertEqual(eth.remote_data_subpath, btc.remote_data_subpath)
        self.assertEqual(eth.remote_log_rel, btc.remote_log_rel)

        all_targets = resolve_targets("all")
        self.assertEqual([p.strategy_id for p in all_targets], ["eth-5min", "btc-5min"])
        self.assertEqual(
            [p.strategy_id for p in resolve_strategies("eth-5min,btc-5min")],
            ["eth-5min", "btc-5min"],
        )
        self.assertEqual([p.name for p in resolve_targets("ETH")], ["eth"])
        with self.assertRaises(ValueError):
            resolve_targets("sol")

    def test_live_executor_fixed_stake_and_low_balance_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = LiveOrderStore(Path(tmp) / "live.sqlite3")
            try:
                ex = LiveOrderExecutor(
                    trader=object(),  # type: ignore[arg-type]
                    ledger=ledger,
                    max_order_usdc=10.0,
                    sizing_mode="fixed",
                    fixed_stake_usdc=10.0,
                    max_equity_pct=1.0,
                    min_cash_reserve_usdc=2.0,
                )
                # 1) 余额充足时只能返回完整定额 10u
                stake, reason = ex.compute_effective_stake(
                    requested_usdc=10.0, ask_price=0.50, min_shares=5.0, balance_usdc=102.0
                )
                self.assertIsNone(reason)
                self.assertEqual(stake, 10.0)

                # 2) 余额 42u 仍然完整下注，不按余额比例降额
                stake, reason = ex.compute_effective_stake(
                    requested_usdc=10.0, ask_price=0.50, min_shares=5.0, balance_usdc=42.0
                )
                self.assertIsNone(reason)
                self.assertEqual(stake, 10.0)

                # 3) 余额 12u 不足以覆盖 10u + 手续费，必须阻断
                stake, reason = ex.compute_effective_stake(
                    requested_usdc=10.0, ask_price=0.50, min_shares=5.0, balance_usdc=12.0
                )
                self.assertIsNone(stake)
                self.assertIsNotNone(reason)
                self.assertIn("定额下单要求10.00u", reason)

                # 4) 低余额也必须阻断，不能返回任何降额金额
                stake, reason = ex.compute_effective_stake(
                    requested_usdc=10.0, ask_price=0.50, min_shares=5.0, balance_usdc=1.90
                )
                self.assertIsNone(stake)
                self.assertIsNotNone(reason)
                self.assertIn("定额下单要求10.00u", reason)
                stake, reason = ex.compute_effective_stake(
                    requested_usdc=8.0, ask_price=0.50, min_shares=5.0, balance_usdc=102.0
                )
                self.assertIsNone(stake)
                self.assertIn("定额下单要求10.00u", reason or "")
            finally:
                ledger.close()

    def test_shared_wallet_drawdown_rolling_loss_and_loss_streak_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eth = LiveOrderStore(root / "eth" / "live.sqlite3")
            btc = LiveOrderStore(root / "btc" / "live.sqlite3")
            try:
                cases = [
                    (eth, "ETH", "eth-updown-5m-1", 20.0, True),
                    (btc, "BTC", "btc-updown-5m-1", -15.0, False),
                    (btc, "BTC", "btc-updown-5m-2", -15.0, False),
                ]
                for store, symbol, slug, pnl, won in cases:
                    store.begin_order(
                        slug=slug,
                        symbol=symbol,
                        condition_id="condition",
                        token_id="token",
                        side="YES",
                        start_epoch=1,
                        end_epoch=301,
                        requested_usdc=10.0,
                        max_price=0.5,
                        fee_rate=0.01,
                    )
                    store.finish_order(
                        slug=slug,
                        status="filled",
                        filled_usdc=10.0,
                        filled_shares=20.0,
                        avg_fill_price=0.5,
                    )
                    store.settle_order(
                        slug, up_won=won, is_win=won, realized_pnl_usdc=pnl
                    )

                ex = LiveOrderExecutor(
                    trader=object(),  # type: ignore[arg-type]
                    ledger=eth,
                    daily_loss_limit_usdc=0.0,
                    session_drawdown_limit_usdc=0.0,
                    rolling_24h_loss_limit_usdc=0.0,
                    max_consecutive_losses=0,
                )
                metrics = ex.risk_metrics()
                self.assertEqual(metrics["orders_total"], 3)
                self.assertEqual(metrics["daily_pnl_usdc"], -10.0)
                self.assertEqual(metrics["session_drawdown_usdc"], 30.0)
                self.assertEqual(metrics["consecutive_losses"], 2)

                ex.session_drawdown_limit_usdc = 25.0
                ok, reason = ex.risk_check()
                self.assertFalse(ok)
                self.assertIn("回撤", reason or "")

                ex.session_drawdown_limit_usdc = 0.0
                ex.rolling_24h_loss_limit_usdc = 5.0
                ok, reason = ex.risk_check()
                self.assertFalse(ok)
                self.assertIn("滚动24h", reason or "")

                ex.rolling_24h_loss_limit_usdc = 0.0
                ex.max_consecutive_losses = 2
                ok, reason = ex.risk_check()
                self.assertFalse(ok)
                self.assertIn("连续2笔", reason or "")

                now = time.time()
                with patch(
                    "predict.strategies.preopen_alpha.live.time.time",
                    return_value=now + 1801.0,
                ):
                    self.assertEqual(ex.risk_check(), (True, None))
            finally:
                eth.close()
                btc.close()

    def test_status_separates_risk_cash_and_trade_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = LiveOrderStore(Path(tmp) / "live.sqlite3")
            try:
                executor = LiveOrderExecutor(
                    trader=object(),  # type: ignore[arg-type]
                    ledger=ledger,
                    min_cash_reserve_usdc=2.0,
                )
                executor.collateral_usdc = 1.90
                executor.collateral_updated_ms = int(time.time() * 1000)
                runner = PreOpenLiveRunner.__new__(PreOpenLiveRunner)
                runner.live_mode = True
                runner.executor = executor
                runner.auto_redeem = True
                runner.accepting_new = True
                runner.symbols = ["ETH"]
                runner.enabled_symbols = {"ETH"}
                status = runner._extra_status_fields()
                self.assertTrue(status["risk_allowed"])
                self.assertFalse(status["cash_allowed"])
                self.assertFalse(status["trade_allowed"])
                card = format_status_card(
                    {
                        **status,
                        "accepting_new": True,
                        "symbols": ["ETH"],
                        "feeds": {},
                    }
                )
                self.assertIn("💰 实盘 · ⚪ 待命", card)
                self.assertIn("余额不足", card)
            finally:
                ledger.close()

    def test_paper_store_shadow_accounting_and_block_reasons(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            store = PaperStore(data_dir / "paper.sqlite3")
            try:
                store.record_window(
                    {
                        "slug": "eth-updown-5m-1000",
                        "symbol": "ETH",
                        "start_epoch": 1000,
                        "end_epoch": 1300,
                        "evaluated_at": "2026-11-26T00:00:00Z",
                        "secs_before_open": 5.0,
                        "fee_rate": 0.01,
                        "action": "TRADE",
                        "side": "YES",
                        "stake_usdc": 6.0,
                        "shares": 12.0,
                        "ask_price": 0.49,
                        "avg_fill_price": 0.49,
                        "expected_ev": 0.04,
                        "p_model": 0.56,
                        "p_prior": 0.50,
                        "payload_json": "{}",
                    }
                )
                store.record_window(
                    {
                        "slug": "eth-updown-5m-1300",
                        "symbol": "ETH",
                        "start_epoch": 1300,
                        "end_epoch": 1600,
                        "evaluated_at": "2026-11-26T00:05:00Z",
                        "secs_before_open": 4.0,
                        "fee_rate": 0.01,
                        "action": "SHADOW",
                        "side": "NO",
                        "skip_reason": "余额不足(余额=1.90u)",
                        "stake_usdc": 6.0,
                        "shares": 12.0,
                        "ask_price": 0.48,
                        "avg_fill_price": 0.48,
                        "expected_ev": 0.045,
                        "p_model": 0.43,
                        "p_prior": 0.50,
                        "payload_json": "{}",
                    }
                )
                store.record_window(
                    {
                        "slug": "eth-updown-5m-1600",
                        "symbol": "ETH",
                        "start_epoch": 1600,
                        "end_epoch": 1900,
                        "evaluated_at": "2026-11-26T00:10:00Z",
                        "secs_before_open": 2.0,
                        "fee_rate": 0.01,
                        "action": "SKIP",
                        "skip_reason": "EV不足",
                        "payload_json": "{}",
                    }
                )
                store.settle_window("eth-updown-5m-1000", up_won=True, won=1, pnl_usdc=6.0)
                store.settle_window("eth-updown-5m-1300", up_won=False, won=1, pnl_usdc=6.12)
                store.settle_window("eth-updown-5m-1600", up_won=True, won=None, pnl_usdc=0.0)

                s = store.summary()["by_symbol"]["ETH"]
                self.assertEqual(s["trades_total"], 1)
                self.assertEqual(s["trades_settled"], 1)
                self.assertEqual(s["wins"], 1)
                self.assertAlmostEqual(s["total_pnl_usdc"], 6.0, places=4)
                self.assertEqual(s["shadow_total"], 1)
                self.assertEqual(s["shadow_settled"], 1)
                self.assertEqual(s["shadow_wins"], 1)
                self.assertEqual(s["shadow_losses"], 0)
                self.assertAlmostEqual(s["shadow_pnl_usdc"], 6.12, places=4)
                self.assertIn("余额不足(余额=1.90u)", s["shadow_reasons"])
            finally:
                store.close()

            with patch_preopen_model_load():
                runner = PreOpenPaperRunner(
                    symbols=["ETH"],
                    data_dir=data_dir / "runner",
                    enable_telegram=False,
                )
            try:
                dummy = object()
                self.assertIsNone(
                    runner._shadow_block_reason("ETH", dummy, dummy)  # type: ignore[arg-type]
                )
                # 暂停开仓仅限实盘，纯影子/模拟盘不受 accepting_new=False 影响
                runner.accepting_new = False
                self.assertIsNone(
                    runner._shadow_block_reason("ETH", dummy, dummy)  # type: ignore[arg-type]
                )
                runner.live_mode = True  # type: ignore[attr-defined]
                self.assertIn(
                    "暂停实盘新开仓",
                    runner._shadow_block_reason("ETH", dummy, dummy) or "",  # type: ignore[arg-type]
                )
                runner.live_mode = False  # type: ignore[attr-defined]
                runner.accepting_new = True
                runner.enabled_symbols = set()
                self.assertIn(
                    "已禁用",
                    runner._shadow_block_reason("ETH", dummy, dummy) or "",  # type: ignore[arg-type]
                )
            finally:
                runner.store.close()

    def test_archive_export_merges_split_dbs_and_backfills_legacy_shadow_signals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "backup"
            dst = Path(tmp) / "datasets"
            (src / "legacy").mkdir(parents=True)
            (src / "eth").mkdir(parents=True)

            schema_sql = """
                CREATE TABLE paper_windows (
                    slug TEXT PRIMARY KEY, symbol TEXT, start_epoch INTEGER, end_epoch INTEGER,
                    evaluated_at TEXT, secs_before_open REAL, fee_rate REAL,
                    up_ask REAL, down_ask REAL,
                    p_prior REAL, p_model REAL, ask_price REAL,
                    avg_fill_price REAL, stake_usdc REAL, shares REAL, expected_ev REAL,
                    action TEXT, side TEXT, skip_reason TEXT, up_won INTEGER,
                    won INTEGER, pnl_usdc REAL, payload_json TEXT
                )
            """
            low_bal_payload = json.dumps(
                {
                    "model_version": "7.0",
                    "p_mm": 0.50,
                    "up_asks_top5": [[0.50, 200.0]],
                    "down_asks_top5": [[0.48, 200.0]],
                }
            )

            # 1) Legacy DB with mislabeled low-balance SKIP + FAK-rejected SKIP
            leg = sqlite3.connect(src / "legacy" / "paper.sqlite3")
            leg.execute(schema_sql)
            leg.execute(
                "INSERT INTO paper_windows VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    "eth-updown-5m-1000",
                    "ETH",
                    1000,
                    1300,
                    "2026-11-25T20:00:00Z",
                    5.0,
                    0.01,
                    0.50,
                    0.48,
                    0.50,
                    0.40,
                    None,
                    None,
                    0.0,
                    0.0,
                    None,
                    "SKIP",
                    None,
                    "盘口深度不足或滑点后净利不合格",
                    0,  # down won -> NO wins
                    None,
                    0.0,
                    low_bal_payload,
                ),
            )
            leg.execute(
                "INSERT INTO paper_windows VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    "btc-updown-5m-1300",
                    "BTC",
                    1300,
                    1600,
                    "2026-11-25T20:05:00Z",
                    4.0,
                    0.05,
                    0.49,
                    0.51,
                    0.50,
                    0.58,
                    0.49,
                    0.49,
                    6.0,
                    12.0,
                    0.04,
                    "SKIP",
                    "YES",
                    "实盘未成交: FAK订单被拒(余额不足或滑点超限)",
                    1,  # up won -> YES wins
                    None,
                    0.0,
                    low_bal_payload,
                ),
            )
            leg.commit()
            leg.close()

            # 2) New split ETH DB with native SHADOW signal
            eth_db = sqlite3.connect(src / "eth" / "paper.sqlite3")
            eth_db.execute(schema_sql)
            eth_db.execute(
                "INSERT INTO paper_windows VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    "eth-updown-5m-1900",
                    "ETH",
                    1900,
                    2200,
                    "2026-11-26T00:10:00Z",
                    3.0,
                    0.01,
                    0.50,
                    0.50,
                    0.50,
                    0.57,
                    0.50,
                    0.50,
                    6.0,
                    11.88,
                    0.04,
                    "SHADOW",
                    "YES",
                    "余额不足(余额=1.90u)",
                    1,
                    1,
                    5.88,
                    low_bal_payload,
                ),
            )
            eth_db.commit()
            eth_db.close()

            res = export_live_datasets(source_dir=src, datasets_dir=dst)
            self.assertEqual(res["windows_rows"], 3)
            self.assertEqual(res["shadow_rows"], 3)
            sh_df = pd.read_parquet(dst / "live_shadow_signals.parquet")
            sources = set(sh_df["shadow_source"].astype(str))
            self.assertEqual(
                sources,
                {"native", "backfill_low_balance", "backfill_live_reject"},
            )
            self.assertEqual(int(sh_df["won"].sum()), 3)
            self.assertTrue((sh_df["hypo_pnl_usdc"] > 0).all())
            cal_sh = res["calibration"]["shadow_signals"]
            self.assertEqual(cal_sh["captured"], 3)
            self.assertEqual(cal_sh["wins"], 3)

    def test_shared_reservations_fee_headroom_and_reject_classification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res_path = Path(tmp) / "shared_res.json"
            led_eth = LiveOrderStore(Path(tmp) / "eth" / "live.sqlite3")
            led_btc = LiveOrderStore(Path(tmp) / "btc" / "live.sqlite3")
            try:
                ex_eth = LiveOrderExecutor(
                    trader=object(),  # type: ignore[arg-type]
                    ledger=led_eth,
                    wallet_address="0xABC",
                    sizing_mode="dynamic",
                    max_order_usdc=12.0,
                    max_equity_pct=0.50,
                    min_cash_reserve_usdc=2.0,
                    reservation_path=res_path,
                )
                ex_btc = LiveOrderExecutor(
                    trader=object(),  # type: ignore[arg-type]
                    ledger=led_btc,
                    wallet_address="0xabc",
                    sizing_mode="dynamic",
                    max_order_usdc=10.0,
                    max_equity_pct=0.50,
                    min_cash_reserve_usdc=2.0,
                    reservation_path=res_path,
                )
                # ETH reserves 12u out of 16u wallet balance -> BTC only sees 2u usable -> blocked
                ex_eth._reservations.reserve("0xABC", "eth-updown-5m-1000", 12.0, ttl_secs=45.0)
                stake, reason = ex_btc.compute_effective_stake(
                    requested_usdc=5.0,
                    ask_price=0.50,
                    min_shares=5.0,
                    fee_rate=0.05,
                    balance_usdc=16.0,
                )
                self.assertIsNone(stake)
                self.assertIn("余额不足", reason or "")
                self.assertIn("在途=12.00u", reason or "")

                # Releasing reservation immediately restores BTC available budget
                ex_eth._reservations.release("eth-updown-5m-1000")
                stake2, reason2 = ex_btc.compute_effective_stake(
                    requested_usdc=5.0,
                    ask_price=0.50,
                    min_shares=5.0,
                    fee_rate=0.05,
                    balance_usdc=16.0,
                )
                self.assertIsNone(reason2)
                self.assertEqual(stake2, 5.0)

                # Reject classification distinguishes balance/allowance vs FAK liquidity
                st_bal, rsn_bal = _classify_reject_reason(
                    "not enough balance / allowance: balance: 16032342, sum of matched orders: 1228"
                )
                self.assertEqual(st_bal, "insufficient_balance")
                self.assertIn("额度/余额不足", rsn_bal)

                st_fak, rsn_fak = _classify_reject_reason(
                    "no orders found to match with FAK order."
                )
                self.assertEqual(st_fak, "fak_no_fill")
                self.assertIn("FAK", rsn_fak)
            finally:
                led_eth.close()
                led_btc.close()

    def test_shadow_decision_settlement_and_low_balance_card_notifications(self) -> None:
        # 1) Decision push for SHADOW clearly marks unexecuted reason
        dec_msg = format_preopen_decision_msg(
            row={
                "symbol": "ETH",
                "start_epoch": 1795653600,
                "end_epoch": 1795653900,
                "action": "SHADOW",
                "side": "YES",
                "stake_usdc": 6.0,
                "avg_fill_price": 0.49,
                "p_model": 0.57,
                "expected_ev": 0.045,
                "skip_reason": "余额不足(余额=1.90u,可用=0.00u)",
            },
            mode_tag="LIVE",
        )
        for kw in ("👻 影子 · ETH 📈 6u @0.490", "余额不足"):
            self.assertIn(kw, dec_msg)

        # 2) Settlement push for SHADOW distinguishes simulated PnL from real TRADE PnL
        sh_settle = format_preopen_settlement_msg(
            item={
                "symbol": "ETH",
                "start_epoch": 1795653600,
                "end_epoch": 1795653900,
                "side": "YES",
                "stake_usdc": 6.0,
                "avg_fill_price": 0.49,
                "skip_reason": "余额不足(余额=1.90u)",
            },
            up_won=True,
            is_win=True,
            pnl_usdc=6.12,
            mode_tag="LIVE",
            cum_pnl_usdc=6.12,
            cum_wins=1,
            cum_losses=0,
            collateral_usdc=1.90,
            is_shadow=True,
        )
        for kw in ("👻 影子✅ ETH 📈 +6.12u",):
            self.assertIn(kw, sh_settle)

        # 3) PaperStore.unsettled_windows includes skip_reason for settlement notification
        with tempfile.TemporaryDirectory() as tmp:
            store = PaperStore(Path(tmp) / "paper.sqlite3")
            try:
                store.record_window(
                    {
                        "slug": "eth-updown-5m-1000",
                        "symbol": "ETH",
                        "start_epoch": 1000,
                        "end_epoch": 1300,
                        "evaluated_at": "2026-11-26T00:00:00Z",
                        "secs_before_open": 4.0,
                        "fee_rate": 0.01,
                        "action": "SHADOW",
                        "side": "YES",
                        "stake_usdc": 6.0,
                        "shares": 12.0,
                        "ask_price": 0.49,
                        "avg_fill_price": 0.49,
                        "skip_reason": "余额不足(余额=1.90u)",
                        "payload_json": "{}",
                    }
                )
                pending = store.unsettled_windows(now_epoch=1400)
                self.assertEqual(len(pending), 1)
                self.assertEqual(pending[0]["skip_reason"], "余额不足(余额=1.90u)")
            finally:
                store.close()

        # 4) Status card reflects standby shadow mode when balance < reserve + 2u
        card = format_status_card(
            {
                "mode": "real_live",
                "strategy_variant": "v7.2-Split",
                "symbols": ["ETH"],
                "pid": 52952,
                "elapsed_hours": 0.5,
                "ts": 1795653600,
                "collateral_usdc": 1.9037,
                "min_cash_reserve_usdc": 2.0,
                "max_equity_pct": 0.15,
                "accepting_new": True,
                "risk_allowed": True,
                "hard_halted": False,
                "live_summary": {},
                "summary": {"by_symbol": {}},
                "feeds": {"clob_age_ms": 40, "ETH": {"perp_age_ms": 60, "chainlink_age_ms": 800}},
                "telegram": {"sent": 1, "failed": 0},
            }
        )
        self.assertIn("💰 实盘 · ⚪ 待命(余额不足)", card)
        self.assertIn("💳 1.90u", card)

    def test_walk_ask_depth_level1_no_phantom_tax_and_negative_ev_cap(self) -> None:
        levels = (DepthLevel(price=0.50, size=100.0),)
        # 1) Level-1 ample liquidity evaluates true avg_price=0.50 without phantom +tick_buffer tax
        fill = walk_ask_depth(
            levels,
            target_usdc=6.0,
            min_shares=5.0,
            available_cash=50.0,
            p_lead=0.55,
            fee_rate=0.01,
            min_ev=0.02,
            max_ask=0.66,
            max_depth_fraction=0.60,
            tick_buffer=0.02,
            execution_buffer=0.0,
        )
        self.assertIsNotNone(fill)
        assert fill is not None
        self.assertAlmostEqual(fill.avg_price, 0.50, places=6)
        # polymarket_fee(0.50, 0.01) = 0.50 * 0.01 * 0.50 = 0.0025 -> EV = 0.55 - 0.5025 = 0.0475
        self.assertAlmostEqual(fill.expected_ev, 0.0475, places=5)
        self.assertAlmostEqual(fill.limit_price, 0.52, places=6)

        # 2) Limit price steps back if worst_px + tick_buffer would fill at negative EV (> p_lead)
        tight_fill = walk_ask_depth(
            levels,
            target_usdc=6.0,
            min_shares=5.0,
            available_cash=50.0,
            p_lead=0.535,
            fee_rate=0.01,
            min_ev=0.02,
            max_ask=0.66,
            max_depth_fraction=0.60,
            tick_buffer=0.05,
            execution_buffer=0.0,
        )
        self.assertIsNotNone(tight_fill)
        assert tight_fill is not None
        # 0.53 + fee(0.53)=0.532491 <= 0.535, whereas 0.54 + fee(0.54)=0.542484 > 0.535
        self.assertAlmostEqual(tight_fill.limit_price, 0.53, places=6)

    def test_lgbm_tree_centering_eliminates_intercept_drift(self) -> None:
        import lightgbm as lgb

        rng = np.random.default_rng(7)
        n = 400
        x = rng.normal(size=(n, 3)).astype(np.float32)
        y = (rng.uniform(size=n) < (0.65 + 0.15 * np.tanh(x[:, 0]))).astype(np.float32)
        cols = ["f0", "f1", "f2"]
        ds = lgb.Dataset(x, label=y, feature_name=cols, free_raw_data=True)
        bst = lgb.train(
            {
                "objective": "binary",
                "boosting_type": "gbdt",
                "boost_from_average": False,
                "num_leaves": 4,
                "learning_rate": 0.1,
                "verbosity": -1,
                "seed": 7,
            },
            ds,
            num_boost_round=4,
        )
        ind_mean = float(np.mean(bst.predict(x, raw_score=True)))
        self.assertGreater(abs(ind_mean), 0.05)

        model = {
            "features": ["f0", "f1"],
            "mean": {"f0": 0.0, "f1": 0.0},
            "scale": {"f0": 1.0, "f1": 1.0},
            "coef": {"f0": 0.05, "f1": -0.03},
            "feature_centered": True,
            "lgbm_fusion": {
                "arch": "F5_ind_fusion_v7",
                "tree_centered": True,
                "ind_mean": ind_mean,
                "res_mean": 0.0,
                "tree_features": cols,
                "lin_weight": 0.85,
                "ind_weight": 0.15,
                "res_weight": 0.0,
                "ind_models": [bst.model_to_string()],
                "res_models": [],
            },
        }
        row_dict = {"f0": 0.25, "f1": -0.4, "f2": 0.1}
        row_df = pd.DataFrame([row_dict])
        t_dict = predict_tilt_dict(row_dict, model, apply_damping=False)
        t_vec = float(predict_tilt(row_df, model, apply_damping=False)[0])
        self.assertAlmostEqual(t_dict, t_vec, places=6)

        uncentered = {
            **model,
            "lgbm_fusion": {**model["lgbm_fusion"], "ind_mean": 0.0},
        }
        t_uncent = predict_tilt_dict(row_dict, uncentered, apply_damping=False)
        self.assertAlmostEqual(t_dict - t_uncent, -0.15 * ind_mean, places=6)

    def test_per_symbol_model_specs_and_feature_isolation(self) -> None:
        from predict.strategies.preopen_alpha.model import (
            WAVE_STREAK_FEATURES,
            calibrated_alpha_tilt,
        )

        eth_spec = model_spec_for("ETH")
        btc_spec = model_spec_for("BTC")
        self.assertEqual(len(ETH_FEATURES), 41)
        self.assertEqual(len(BTC_FEATURES), 31)
        self.assertEqual(eth_spec.features, ETH_FEATURES)
        self.assertEqual(btc_spec.features, BTC_FEATURES)
        self.assertNotEqual(set(eth_spec.features), set(btc_spec.features))
        self.assertFalse(eth_spec.enable_lgbm)
        self.assertFalse(btc_spec.enable_lgbm)
        self.assertTrue(eth_spec.pure_future_target)
        self.assertTrue(btc_spec.pure_future_target)
        self.assertEqual(eth_spec.train_days, 730)
        self.assertEqual(btc_spec.train_days, 730)
        self.assertEqual(eth_spec.half_life_days, 180.0)
        self.assertEqual(btc_spec.half_life_days, 240.0)
        self.assertEqual(eth_spec.l2, 5000.0)
        self.assertEqual(btc_spec.l2, 4000.0)

        # Neither coin uses headstart-collinear or perp-spot latency-illusion features
        for bad_prefix in ("v3_", "perp_basis", "x_perp_basis", "rel_basis"):
            self.assertFalse(any(f.startswith(bad_prefix) for f in eth_spec.features))
            self.assertFalse(any(f.startswith(bad_prefix) for f in btc_spec.features))
        self.assertNotIn("m1_clv_1m", eth_spec.features)
        self.assertNotIn("m1_clv_1m", btc_spec.features)

        # Both coins include all 18 Wave & Consecutive-Streak features + oscillators + clock/shock
        for feat in (*WAVE_STREAK_FEATURES, "crsi_14", "crsi_60", "toh_x_crsi60", "vs7d_x_crsi60"):
            self.assertIn(feat, eth_spec.features)
            self.assertIn(feat, btc_spec.features)

        # ETH retains MA/BOLL family; BTC prunes it
        self.assertIn("ma_dev_20", eth_spec.features)
        self.assertIn("boll_b_1m_20", eth_spec.features)
        self.assertNotIn("ma_dev_20", btc_spec.features)
        self.assertNotIn("boll_b_1m_20", btc_spec.features)

        for sym, expected in (("ETH", eth_spec), ("BTC", btc_spec)):
            try:
                model = load_model(sym)
            except FileNotFoundError as exc:
                self.skipTest(f"requires local training assets: {exc}")
            self.assertEqual(tuple(model["features"]), expected.features)
            self.assertTrue(model.get("pure_future_target"))
            self.assertIsNone(model.get("lgbm_fusion"))
            self.assertEqual(float(model.get("l2", 0.0)), expected.l2)
            tbl = model.get("streak_prob_table")
            self.assertIsInstance(tbl, dict)
            assert isinstance(tbl, dict)
            for k in range(-7, 8):
                self.assertIn(str(k), tbl)
            # Zero-centered at mean (omit streak_5m_raw so streak_emp_logit uses mean directly)
            row_dict = {f: float(model["mean"][f]) for f in model["features"]}
            self.assertAlmostEqual(
                predict_tilt_dict(row_dict, model, apply_damping=False), 0.0, places=9
            )

        # Verify tilt_only calibration never distorts prior_logit when raw_tilt == 0
        cal_model = {
            "probability_calibrator": {
                "enabled": True,
                "method": "platt_zero_intercept_regularized",
                "mode": "tilt_only",
                "a": 0.85,
                "b": 0.0,
            }
        }
        eff_t, raw_p, cal_p = calibrated_alpha_tilt(0.62, 0.0, cal_model)
        self.assertAlmostEqual(eff_t, 0.0, places=9)
        self.assertAlmostEqual(raw_p, 0.62, places=6)
        self.assertAlmostEqual(cal_p, 0.62, places=6)
        eff_t2, _, _ = calibrated_alpha_tilt(0.62, 0.20, cal_model)
        self.assertAlmostEqual(eff_t2, 0.17, places=6)

    def test_directional_same_side_consecutive_loss_cooldown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = LiveOrderStore(Path(tmp) / "eth" / "live.sqlite3")
            try:
                for idx in range(3):
                    slug = f"eth-updown-5m-{1000 + idx * 300}"
                    ledger.begin_order(
                        slug=slug,
                        symbol="ETH",
                        condition_id="cond",
                        token_id="tok",
                        side="NO",
                        start_epoch=1000 + idx * 300,
                        end_epoch=1300 + idx * 300,
                        requested_usdc=6.0,
                        max_price=0.50,
                        fee_rate=0.01,
                    )
                    ledger.finish_order(
                        slug=slug,
                        status="filled",
                        filled_usdc=6.0,
                        filled_shares=12.0,
                        avg_fill_price=0.50,
                    )
                    ledger.settle_order(
                        slug,
                        up_won=True,
                        is_win=False,
                        realized_pnl_usdc=-6.0,
                    )

                ex = LiveOrderExecutor(
                    trader=object(),  # type: ignore[arg-type]
                    ledger=ledger,
                    daily_loss_limit_usdc=50.0,
                    session_drawdown_limit_usdc=50.0,
                    rolling_24h_loss_limit_usdc=50.0,
                    max_consecutive_losses=4,
                    max_same_side_losses=3,
                    consecutive_loss_cooldown_secs=1800.0,
                )
                ex.collateral_usdc = 50.0
                ex.collateral_updated_ms = int(time.time() * 1000)

                # Global consecutive losses = 3 < 4 -> global check passes & YES stays allowed
                self.assertEqual(ex.risk_check(), (True, None))
                self.assertEqual(ex.risk_check(side="YES"), (True, None))
                ok_no, rsn_no = ex.risk_check(side="NO")
                self.assertFalse(ok_no)
                self.assertIn("同向NO连续3笔亏损冷却", rsn_no or "")

                runner = PreOpenLiveRunner.__new__(PreOpenLiveRunner)
                runner.live_mode = True
                runner.executor = ex
                runner.auto_redeem = True
                runner.accepting_new = True
                runner.symbols = ["ETH"]
                runner.enabled_symbols = {"ETH"}
                status = runner._extra_status_fields()
                self.assertTrue(status["risk_allowed"])
                self.assertEqual(status["cooldown_sides"], ["NO"])

                class _DummyDecision:
                    def __init__(self, side: str) -> None:
                        self.side = side

                with patch.object(runner, "_cash_block_reason", return_value=None):
                    self.assertIsNone(
                        runner._shadow_block_reason("ETH", object(), _DummyDecision("YES"))  # type: ignore[arg-type]
                    )
                    sh_no = runner._shadow_block_reason(
                        "ETH",
                        object(),  # type: ignore[arg-type]
                        _DummyDecision("NO"),  # type: ignore[arg-type]
                    )
                    self.assertIn("同向NO连续3笔亏损冷却", sh_no or "")
            finally:
                ledger.close()

    def test_unified_fixed_10u_multi_strategy_service(self) -> None:
        # 1) Fixed 10u strategy rejects shallow book that cannot fill full 10u
        strat = PreOpenAlpha5mStrategy(
            symbol="ETH", model={"features": [], "coef": {}, "scale": {}}
        )
        self.assertEqual(strat.sizing_mode, "fixed")
        self.assertEqual(strat.fixed_stake_usdc, 10.0)
        self.assertEqual(strat.max_order_usdc, 10.0)

        shallow_snap = PreOpenOrderbookSnapshot(
            slug="eth-updown-5m-2000",
            secs_before_open=5.0,
            up_bid=0.49,
            up_ask=0.50,
            down_bid=0.49,
            down_ask=0.50,
            up_depth=(DepthLevel(price=0.50, size=10.0),),  # 5u max fill at 0.5 depth limit
            down_depth=(DepthLevel(price=0.50, size=10.0),),
            available_cash=50.0,
            fee_rate=0.01,
        )
        self.assertIsNone(strat.evaluate_orderbook(shallow_snap, alpha_tilt=0.40))

        deep_snap = PreOpenOrderbookSnapshot(
            slug="eth-updown-5m-2000",
            secs_before_open=5.0,
            up_bid=0.49,
            up_ask=0.50,
            down_bid=0.49,
            down_ask=0.50,
            up_depth=(DepthLevel(price=0.50, size=100.0),),
            down_depth=(DepthLevel(price=0.50, size=100.0),),
            available_cash=50.0,
            fee_rate=0.01,
        )
        dec = strat.evaluate_orderbook(deep_snap, alpha_tilt=0.40)
        self.assertIsNotNone(dec)
        assert dec is not None
        self.assertEqual(dec.fill.amount_usdc, 10.0)
        self.assertEqual(dec.stake_mult, 1.0)

        # Prior-opposite (>=1c skew against YES) is blocked when allow_contrarian=False
        prior_opp_snap = PreOpenOrderbookSnapshot(
            slug="eth-updown-5m-2001",
            secs_before_open=5.0,
            up_bid=0.48,
            up_ask=0.49,
            down_bid=0.51,
            down_ask=0.52,
            up_depth=(DepthLevel(price=0.49, size=100.0),),
            down_depth=(DepthLevel(price=0.52, size=100.0),),
            available_cash=50.0,
            fee_rate=0.01,
        )
        self.assertIsNone(strat.evaluate_orderbook(prior_opp_snap, alpha_tilt=0.40))

        # 2) Unified paper runner loads eth-5min & btc-5min with separate thresholds
        with tempfile.TemporaryDirectory() as tmp:
            with patch_preopen_model_load():
                runner = PreOpenPaperRunner(
                    symbols=["ETH", "BTC"],
                    data_dir=Path(tmp) / "paper",
                    strategy_profiles=[ETH_PROFILE, BTC_PROFILE],
                    enable_telegram=False,
                )
            try:
                self.assertEqual(runner.strategy_ids, ["eth-5min", "btc-5min"])
                self.assertEqual(runner.strategies["ETH"].min_ev, 0.025)
                self.assertEqual(runner.strategies["BTC"].min_ev, 0.025)
                self.assertEqual(runner.strategies["ETH"].min_ask, 0.35)
                self.assertEqual(runner.strategies["BTC"].min_ask, 0.35)
                self.assertEqual(runner.strategies["ETH"].tilt_weight, 1.0)
                self.assertEqual(runner.strategies["BTC"].tilt_weight, 1.0)
                self.assertFalse(runner.strategies["ETH"].allow_contrarian)
                self.assertFalse(runner.strategies["BTC"].allow_contrarian)
                snap = runner.build_status_snapshot(now=time.time())
                self.assertEqual(snap["strategy_variant"], SERVICE_VARIANT)
                self.assertEqual(snap["strategies"], ["eth-5min", "btc-5min"])
                self.assertEqual(snap["sizing_mode"], "fixed")
                self.assertEqual(snap["base_stake_usdc"], 10.0)
                self.assertEqual(len(snap["strategy_configs"]), 2)
            finally:
                runner.store.close()

        # 3) LiveOrderStore.summary() computes per-symbol stats for multi-strategy cards/status
        with tempfile.TemporaryDirectory() as tmp:
            ledger = LiveOrderStore(Path(tmp) / "live.sqlite3")
            try:
                for sym, slug, pnl, win in (
                    ("ETH", "eth-updown-5m-10", 9.8, True),
                    ("BTC", "btc-updown-5m-10", -10.0, False),
                ):
                    ledger.begin_order(
                        slug=slug,
                        symbol=sym,
                        condition_id="c",
                        token_id="t",
                        side="YES",
                        start_epoch=10,
                        end_epoch=310,
                        requested_usdc=10.0,
                        max_price=0.50,
                        fee_rate=0.01,
                    )
                    ledger.finish_order(
                        slug=slug,
                        status="filled",
                        filled_usdc=10.0,
                        filled_shares=20.0,
                        avg_fill_price=0.50,
                    )
                    ledger.settle_order(slug, up_won=win, is_win=win, realized_pnl_usdc=pnl)
                ls = ledger.summary()
                self.assertEqual(ls["by_symbol"]["ETH"]["wins"], 1)
                self.assertEqual(ls["by_symbol"]["BTC"]["losses"], 1)
            finally:
                ledger.close()

        # 4) deploy_live builds unified multi-strategy fixed 10u launch arguments
        profs, syms = _service_profiles("all")
        self.assertEqual([p.strategy_id for p in profs], ["eth-5min", "btc-5min"])
        self.assertEqual(syms, ["ETH", "BTC"])
        prog_args = _program_args_for_service(profs, telegram=True, telegram_include_skips=False)
        self.assertIn("eth-5min,btc-5min", prog_args)
        self.assertIn("--sizing-mode", prog_args)
        self.assertIn("--no-telegram-card", prog_args)
        self.assertEqual(prog_args[prog_args.index("--sizing-mode") + 1], "fixed")
        self.assertEqual(prog_args[prog_args.index("--stake") + 1], "10")
        self.assertNotIn("--min-ev", prog_args)

    def test_live_vs_offline_feature_parity_with_perp_and_cross(self) -> None:
        """All 123 features (incl. Wave/Streak, perp & cross-asset) match live vs offline."""
        rng = np.random.default_rng(2026)
        n = 1500  # 25h ending at a 5m boundary (T - 1m closes at T = 5m mark)
        times = pd.date_range("2026-01-01 00:00:00+00:00", periods=n, freq="min")

        def _make_1m(base_px: float, drift_noise: float) -> pd.DataFrame:
            rets = rng.normal(0.0, drift_noise, size=n)
            close = base_px * np.exp(np.cumsum(rets))
            open_ = np.concatenate([[base_px], close[:-1]])
            high = np.maximum(open_, close) * (1.0 + rng.uniform(0.0001, 0.0012, size=n))
            low = np.minimum(open_, close) * (1.0 - rng.uniform(0.0001, 0.0012, size=n))
            vol = rng.uniform(20.0, 200.0, size=n)
            qvol = vol * close
            tb_ratio = rng.uniform(0.25, 0.75, size=n)
            return pd.DataFrame(
                {
                    "open_time": times,
                    "open": open_,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": vol,
                    "quote_volume": qvol,
                    "taker_buy_quote": qvol * tb_ratio,
                    "trades": rng.integers(50, 500, size=n).astype(float),
                }
            )

        spot = _make_1m(3000.0, 0.0012)
        perp = spot.copy()
        perp["close"] = spot["close"] * (1.0 + rng.normal(0.0002, 0.0003, size=n))
        perp["quote_volume"] = spot["quote_volume"] * rng.uniform(1.5, 3.0, size=n)
        perp["taker_buy_quote"] = perp["quote_volume"] * rng.uniform(0.2, 0.8, size=n)

        cross_spot = _make_1m(90000.0, 0.0009)
        cross_perp = cross_spot.copy()
        cross_perp["close"] = cross_spot["close"] * (1.0 + rng.normal(0.0001, 0.00025, size=n))
        cross_perp["quote_volume"] = cross_spot["quote_volume"] * rng.uniform(1.5, 3.0, size=n)
        cross_perp["taker_buy_quote"] = cross_perp["quote_volume"] * rng.uniform(0.2, 0.8, size=n)

        offline = preopen_features(
            spot,
            raw_perp=perp,
            raw_cross=cross_spot,
            raw_cross_perp=cross_perp,
        )
        self.assertGreater(len(offline), 0)
        off_last = offline.iloc[-1]

        live = latest_preopen_features(
            spot.iloc[:-1],
            partial_bar=spot.iloc[-1].to_dict(),
            partial_elapsed_secs=59.0,
            raw_perp_1m=perp.iloc[:-1],
            partial_perp_bar=perp.iloc[-1].to_dict(),
            raw_cross_1m=cross_spot.iloc[:-1],
            partial_cross_bar=cross_spot.iloc[-1].to_dict(),
            raw_cross_perp_1m=cross_perp.iloc[:-1],
            partial_cross_perp_bar=cross_perp.iloc[-1].to_dict(),
        )

        self.assertEqual(len(FEATURES), 123)
        for feat in (*FEATURES, "streak_5m_raw"):
            self.assertIn(feat, live)
            self.assertAlmostEqual(
                float(live[feat]),
                float(off_last[feat]),
                places=6,
                msg=f"Parity mismatch on feature {feat}",
            )

        # Ensure Wave & Streak + perp/cross features are genuinely active (not zero-filled fallback)
        active_feats = (
            "perp_basis_chg_3m_v",
            "perp_basis_z_60m",
            "perp_basis_z_360m",
            "perp_tbi_1m",
            "perp_tbi_5m",
            "perp_tbi_15m",
            "perp_spot_tbi_diff_1m",
            "perp_spot_tbi_diff_5m",
            "x_perp_basis_z_60m",
            "x_basis_chg_1m_v",
            "x_basis_chg_5m_v",
            "x_basis_chg_15m_v",
            "rel_basis_chg_1m_v",
            "rel_basis_chg_5m_v",
            "wave_ret_15m_z",
            "wave_ret_30m_z",
            "wave_ret_1h_z",
            "wave_ret_4h_z",
            "wave_pos_x_amp_1h",
            "wave_excursion_1h",
            "up_density_1h",
        )
        self.assertTrue(all(abs(float(live[f])) > 1e-9 for f in active_feats))

        # Verify scalar predict_tilt_dict == vectorized predict_tilt with dynamic streak_prob_table
        dummy_table = {
            str(k): {"p_up": 0.5 - 0.01 * k, "logit": -0.04 * k, "w_eff": 1000.0}
            for k in range(-7, 8)
        }
        test_model = {
            "features": ["streak_emp_logit", "wave_ret_15m_z", "wave_pos_x_amp_1h"],
            "mean": {"streak_emp_logit": 0.0, "wave_ret_15m_z": 0.0, "wave_pos_x_amp_1h": 0.0},
            "scale": {"streak_emp_logit": 1.0, "wave_ret_15m_z": 1.0, "wave_pos_x_amp_1h": 1.0},
            "coef": {"streak_emp_logit": 0.5, "wave_ret_15m_z": -0.2, "wave_pos_x_amp_1h": -0.15},
            "streak_prob_table": dummy_table,
        }
        t_live = predict_tilt_dict(live, test_model, apply_damping=False)
        t_off = float(predict_tilt(offline.iloc[[-1]], test_model, apply_damping=False).iloc[0])
        self.assertAlmostEqual(t_live, t_off, places=9)

    def test_pause_live_only_and_low_balance_notice_dedup(self) -> None:
        from predict.core.notify import format_low_balance_notice_msg
        from predict.strategies.preopen_alpha.paper.constants import is_low_balance_reason

        # 1) Low-balance keyword classifier matches all insufficient-fund reasons
        for txt in (
            "定额下单要求10.00u，可用额度不足(余额=1.90u,在途=0.00u)",
            "余额不足(余额=1.90u,可用=0.00u,最小需=3.26u+保留2.0u)",
            "额度含费不足(可用=2.00u)",
            "净值比例上限不足最小下单额",
            "额度/余额不足(CLOB可用余额不足含在途占资)",
            "实盘未成交:insufficient_balance",
        ):
            self.assertTrue(is_low_balance_reason(txt), txt)
        self.assertFalse(is_low_balance_reason("滚动24h亏损熔断(PnL=-69.51u <= -50.00u)"))
        self.assertFalse(is_low_balance_reason("动态配置暂停实盘新开仓(accepting_new=false)"))

        # 2) One-time low-balance notice formatting is concise and clear
        notice = format_low_balance_notice_msg(
            symbol="ETH",
            reason="定额下单要求10.00u，可用额度不足(余额=1.90u)",
            collateral_usdc=1.90,
            mode_tag="LIVE",
        )
        for kw in ("💰 实盘 · 💸 余额不足", "1.90u", "纸盘继续运行"):
            self.assertIn(kw, notice)
        self.assertNotIn("\n", notice)

        # 3) Status card shows compact pause and risk states
        card_pause = format_status_card(
            {
                "mode": "real_live",
                "strategy_variant": "v7.4-Unified",
                "symbols": ["ETH"],
                "elapsed_hours": 0.5,
                "ts": 1795653600,
                "collateral_usdc": 25.0,
                "accepting_new": False,
                "risk_allowed": True,
                "hard_halted": False,
                "live_summary": {},
                "summary": {"by_symbol": {}},
                "feeds": {"clob_age_ms": 40, "ETH": {"perp_age_ms": 60, "chainlink_age_ms": 800}},
                "telegram": {"sent": 1, "failed": 0},
            }
        )
        self.assertIn("⏸ 暂停", card_pause)
        self.assertIn("💳 25.00u", card_pause)

        card_risk = format_status_card(
            {
                "mode": "real_live",
                "strategy_variant": "v7.4-Unified",
                "symbols": ["ETH"],
                "elapsed_hours": 0.5,
                "ts": 1795653600,
                "collateral_usdc": 25.0,
                "accepting_new": True,
                "risk_allowed": False,
                "risk_block_reason": "滚动24h亏损熔断(PnL=-69.51u <= -50.00u)",
                "hard_halted": False,
                "live_summary": {},
                "summary": {"by_symbol": {}},
                "feeds": {"clob_age_ms": 40, "ETH": {"perp_age_ms": 60, "chainlink_age_ms": 800}},
                "telegram": {"sent": 1, "failed": 0},
            }
        )
        self.assertIn("⏸ 风控", card_risk)
        self.assertIn("滚动24h亏损熔断", card_risk)


if __name__ == "__main__":
    unittest.main()
