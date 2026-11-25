"""Unit and smoke tests for the Typer CLI and refactored package layout."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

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
            ["deploy", "--help"],
            ["deploy", "cutover", "--help"],
            ["notify", "--help"],
            ["market", "--help"],
        ):
            res = self.runner.invoke(app, args)
            self.assertEqual(res.exit_code, 0, f"failed for {args}: {res.output}")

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
        for kw in ("时间：", "标的：", "决策：", "结果：", "拒单"):
            self.assertIn(kw, rej_msg)

        redeem_msg = format_live_redeem_msg(
            slug="eth-updown-5m-1795621800",
            symbol="ETH",
            tx_hash="0x1234567890abcdef1234567890abcdef",
            collateral_usdc=54.29,
        )
        for kw in ("时间：", "标的：", "决策：", "结果：", "54.29u"):
            self.assertIn(kw, redeem_msg)

        halt_msg = format_live_halt_msg(reason="日亏损超限", collateral_usdc=12.0)
        for kw in ("时间：", "标的：", "决策：", "结果：", "日亏损超限"):
            self.assertIn(kw, halt_msg)


if __name__ == "__main__":
    unittest.main()
