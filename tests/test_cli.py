"""Unit and smoke tests for the Typer CLI and refactored package layout."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

import predict
from predict.cli import app
from predict.core.notify import (
    format_live_halt_msg,
    format_live_redeem_msg,
    format_preopen_decision_msg,
)


class TyperCliAndLayoutTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = CliRunner()

    def test_root_and_subcommand_help(self) -> None:
        for args in (
            ["--help"],
            ["preopen", "--help"],
            ["preopen", "paper", "--help"],
            ["preopen", "live", "--help"],
            ["train", "evaluate", "--help"],
            ["train", "calibrate", "--help"],
            ["deploy", "--help"],
            ["deploy", "sync", "--help"],
            ["deploy", "cutover", "--help"],
            ["notify", "--help"],
            ["market", "--help"],
        ):
            res = self.runner.invoke(app, args)
            self.assertEqual(res.exit_code, 0, f"failed for {args}: {res.output}")

    def test_deploy_sync_forwards_selected_target(self) -> None:
        result = {
            "stamp": "20261126T000000Z",
            "synced_targets": ["eth"],
            "snapshot_dir": "data/live_archive/snapshots/20261126T000000Z",
            "bundle_kb": 1.0,
            "files": {},
        }
        with patch(
            "predict.ops.live_archive.backup_remote_live_data", return_value=result
        ) as backup:
            res = self.runner.invoke(
                app, ["deploy", "sync", "--target", "eth", "--no-export"]
            )
        self.assertEqual(res.exit_code, 0, res.output)
        self.assertEqual(backup.call_args.kwargs["target"], "eth")

    def test_deploy_status_renders_dict_strategy_configs(self) -> None:
        fake_status = {
            "procs": "74274 predict preopen live",
            "services": {
                "live": {
                    "name": "live",
                    "label": "com.elysioneins.preopen-live",
                    "alive": True,
                    "status": {
                        "mode": "real_live",
                        "pid": 74274,
                        "elapsed_hours": 0.1,
                        "strategy_variant": "v7.3-Unified",
                        "strategies": ["eth-5min", "btc-5min"],
                        "symbols": ["ETH", "BTC"],
                        "sizing_mode": "fixed",
                        "base_stake_usdc": 10.0,
                        "max_order_usdc": 10.0,
                        "collateral_usdc": 50.0,
                        "wallet": "0x1234...abcd",
                        "cash_allowed": True,
                        "accepting_new": True,
                        "risk_allowed": True,
                        "hard_halted": False,
                        "strategy_configs": {
                            "eth-5min": {
                                "strategy_id": "eth-5min",
                                "symbol": "ETH",
                                "min_ev": 0.02,
                                "instant_ev": 0.045,
                            },
                            "btc-5min": {
                                "strategy_id": "btc-5min",
                                "symbol": "BTC",
                                "min_ev": 0.03,
                                "instant_ev": 0.055,
                            },
                        },
                        "feeds": {
                            "clob_age_ms": 100,
                            "ETH": {"perp_age_ms": 50, "chainlink_age_ms": 200},
                            "BTC": {"perp_age_ms": 60, "chainlink_age_ms": 210},
                        },
                        "summary": {"by_symbol": {}},
                        "live_summary": {
                            "wins": 1,
                            "losses": 0,
                            "realized_pnl_usdc": 5.0,
                            "roi": 0.5,
                        },
                    },
                    "log_tail": ["ok"],
                }
            },
        }
        with patch("predict.ops.deploy_live.fetch_status", return_value=fake_status):
            res = self.runner.invoke(app, ["deploy", "status", "--logs"])
        self.assertEqual(res.exit_code, 0, res.output)
        self.assertIn("eth-5min", res.output)
        self.assertIn("btc-5min", res.output)
        self.assertIn("0.02/0.045", res.output)
        self.assertIn("0.03/0.055", res.output)

    def test_notify_check_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "TELEGRAM_BOT_TOKEN=999999999:ABCDEF1234567890\nTELEGRAM_CHAT_ID=123456\n",
                encoding="utf-8",
            )
            res = self.runner.invoke(app, ["notify", "check", "--env-file", str(env_file)])
            self.assertEqual(res.exit_code, 0, res.output)
            self.assertIn("123456", res.output)

    def test_top_level_exports_and_live_formatters(self) -> None:
        self.assertTrue(hasattr(predict, "Trader"))
        self.assertTrue(hasattr(predict, "AsyncTelegramNotifier"))
        self.assertTrue(hasattr(predict, "load_settings"))

        rej_msg = format_preopen_decision_msg(
            row={
                "symbol": "BTC",
                "slug": "btc-updown-5m-1795621800",
                "start_epoch": 1795621800,
                "end_epoch": 1795622100,
                "action": "SKIP",
                "skip_reason": "实盘未成交:rejected(RequestRejectedError)",
            },
            mode_tag="LIVE",
        )
        for kw in ("💰 实盘 · ⚠️ BTC 拒单", "实盘未成交"):
            self.assertIn(kw, rej_msg)

        redeem_msg = format_live_redeem_msg(
            slug="eth-updown-5m-1795621800",
            symbol="ETH",
            tx_hash="0x1234567890abcdef1234567890abcdef",
            collateral_usdc=54.29,
        )
        for kw in ("💰 实盘赎回 · ETH", "💳 54.29u"):
            self.assertIn(kw, redeem_msg)
        self.assertNotIn("\n", redeem_msg)

        halt_msg = format_live_halt_msg(reason="日亏损超限", collateral_usdc=12.0)
        for kw in ("💰🚨 实盘熔断", "日亏损超限", "💳 12.00u"):
            self.assertIn(kw, halt_msg)
        self.assertNotIn("\n", halt_msg)


if __name__ == "__main__":
    unittest.main()
