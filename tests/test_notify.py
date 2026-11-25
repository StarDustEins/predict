"""Unit tests for async Telegram notifier formatting and queue behavior."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from predict.core.notify import (
    AsyncTelegramNotifier,
    format_inplay_settlement_msg,
    format_inplay_trigger_msg,
    format_preopen_decision_msg,
    format_preopen_settlement_msg,
    resolve_telegram_credentials,
)


class TelegramNotifyTests(unittest.TestCase):
    def test_resolve_from_dotenv_and_nonblocking_queue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "TELEGRAM_BOT_TOKEN=123:abc\nTELEGRAM_CHAT_ID=99999\n",
                encoding="utf-8",
            )
            tok, cid = resolve_telegram_credentials(env_path=env_file)
            self.assertEqual(tok, "123:abc")
            self.assertEqual(cid, "99999")

            notifier = AsyncTelegramNotifier(
                token="123:abc", chat_id="99999", enabled=True, max_queue=2
            )
            self.assertTrue(notifier.enabled)
            self.assertTrue(notifier.enqueue("m1"))
            self.assertTrue(notifier.enqueue("m2"))
            self.assertTrue(notifier.enqueue("m3"))
            self.assertEqual(notifier.dropped_count, 1)

            disabled = AsyncTelegramNotifier(token=None, chat_id=None, enabled=False)
            self.assertFalse(disabled.enabled)
            self.assertFalse(disabled.enqueue("ignored"))

    def test_message_format_contains_time_symbol_decision_result(self) -> None:
        preopen_row = {
            "symbol": "ETH",
            "slug": "eth-updown-5m-1795621800",
            "start_epoch": 1795621800,
            "end_epoch": 1795622100,
            "action": "TRADE",
            "side": "YES",
            "stake_usdc": 10.0,
            "avg_fill_price": 0.48,
            "p_model": 0.535,
            "expected_ev": 0.041,
        }
        msg1 = format_preopen_decision_msg(row=preopen_row)
        for kw in ("时间：", "标的：", "决策：", "结果：", "ETH", "UP"):
            self.assertIn(kw, msg1)

        msg2 = format_preopen_settlement_msg(
            item=preopen_row,
            up_won=True,
            is_win=True,
            pnl_usdc=10.2,
            cum_pnl_usdc=10.2,
            cum_wins=1,
            cum_losses=0,
        )
        for kw in ("时间：", "标的：", "决策：", "结果：", "WIN", "+10.20u", "1W/0L"):
            self.assertIn(kw, msg2)

        ip_row = {
            "module": "MODULE_A",
            "symbol": "BTC",
            "slug": "btc-updown-5m-1795621800",
            "start_epoch": 1795621800,
            "end_epoch": 1795622100,
            "secs_left": 28.5,
            "salvage_side": "YES",
            "salvage_shares": 20.0,
            "salvage_avg_bid": 0.09,
            "salvage_net_proceeds": 1.78,
            "snipe_side": "NO",
            "snipe_shares": 10.8,
            "snipe_avg_price": 0.91,
            "snipe_usdc": 9.83,
            "expected_ev": 0.042,
            "p_final": 0.962,
            "z_v3": 2.41,
            "total_compute_us": 265.0,
        }
        msg3 = format_inplay_trigger_msg(row=ip_row)
        for kw in ("时间：", "标的：", "决策：", "结果：", "BTC", "平 UP", "买 DOWN"):
            self.assertIn(kw, msg3)

        msg4 = format_inplay_settlement_msg(
            ip=ip_row,
            up_won=False,
            snipe_won=1,
            salvage_delta=1.78,
            snipe_pnl=0.82,
        )
        for kw in ("时间：", "标的：", "决策：", "结果：", "WIN", "+2.60u"):
            self.assertIn(kw, msg4)


if __name__ == "__main__":
    unittest.main()
