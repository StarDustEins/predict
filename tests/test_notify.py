"""Unit tests for async Telegram notifier formatting and queue behavior."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from predict.core.notify import (
    AsyncTelegramNotifier,
    format_inplay_settlement_msg,
    format_inplay_trigger_msg,
    format_preopen_decision_msg,
    format_preopen_settlement_msg,
    format_status_card,
    resolve_telegram_credentials,
)


class _FakeResp:
    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self) -> dict[str, Any]:
        return self._payload


class _FakeHttp:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._next_id = 100

    async def post(
        self, url: str, *, data: dict[str, Any], timeout: float = 8.0
    ) -> _FakeResp:
        _ = timeout
        method = url.rsplit("/", 1)[-1]
        self.calls.append((method, dict(data)))
        if method == "sendMessage":
            self._next_id += 1
            return _FakeResp(200, {"ok": True, "result": {"message_id": self._next_id}})
        if method in ("editMessageText", "deleteMessage"):
            return _FakeResp(200, {"ok": True, "result": True})
        return _FakeResp(404, {"ok": False})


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
        for kw in ("🟢 PAPER 开仓", "ETH", "买 UP 10.00u@0.480", "p=53.5%", "EV+4.1%"):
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
        for kw in ("✅ PAPER 结算", "ETH", "UP WIN", "+10.20u", "买 UP 10.00u@0.480"):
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
        for kw in ("⚡ 模块A 跳车+反手", "BTC", "剩28s", "平 UP", "买 DOWN", "EV+4.2%"):
            self.assertIn(kw, msg3)

        msg4 = format_inplay_settlement_msg(
            ip=ip_row,
            up_won=False,
            snipe_won=1,
            salvage_delta=1.78,
            snipe_pnl=0.82,
        )
        for kw in ("✅ 模块A 结算", "BTC", "DOWN WIN", "合+2.60u", "跳车+1.78u", "捡漏+0.82u"):
            self.assertIn(kw, msg4)

    def test_status_card_formatting_live_and_paper(self) -> None:
        live_st = {
            "mode": "real_live",
            "strategy_variant": "v7.1-Clean",
            "pid": 34313,
            "elapsed_hours": 1.25,
            "ts": 1795627200,
            "collateral_usdc": 37.7031,
            "daily_loss_limit_usdc": 50.0,
            "risk_allowed": True,
            "hard_halted": False,
            "consecutive_errors": 0,
            "feeds": {
                "clob_age_ms": 38,
                "ETH": {"perp_age_ms": 192, "chainlink_age_ms": 872},
                "BTC": {"perp_age_ms": 193, "chainlink_age_ms": 1038},
            },
            "telegram": {"sent": 12, "failed": 0},
            "live_summary": {
                "wins": 6,
                "losses": 2,
                "realized_pnl_usdc": 30.85,
                "roi": 0.422,
                "utc_daily_pnl_usdc": 30.85,
                "filled_open": 3,
                "open_exposure_usdc": 19.57,
                "redeemed_count": 6,
                "redeem_pending_count": 0,
                "status_counts": {"filled": 11, "rejected": 6},
            },
        }
        card = format_status_card(live_st)
        for kw in (
            "📊 LIVE · v7.1-Clean",
            "🟢 运行中",
            "PID 34313",
            "37.70u",
            "持仓 3笔/19.57u",
            "<pre>",
            "6/2",
            "75.0",
            "+30.85",
            "CLOB 38ms",
            "ETH p192ms/c872ms",
        ):
            self.assertIn(kw, card)

        paper_st = {
            "mode": "paper_readonly",
            "strategy_variant": "v7.1-Clean",
            "pid": 16338,
            "elapsed_hours": 0.5,
            "ts": 1795627200,
            "feeds": {
                "clob_age_ms": 45,
                "ETH": {"perp_age_ms": 180, "chainlink_age_ms": 820},
                "BTC": {"perp_age_ms": 170, "chainlink_age_ms": 900},
            },
            "inplay_shadow": {"enabled": True},
            "telegram": {"sent": 5, "failed": 0},
            "summary": {
                "total_windows": 20,
                "by_symbol": {"ETH": {"wins": 3, "trades_settled": 4, "total_pnl_usdc": 8.5}},
                "inplay_shadow": {
                    "module_a": {"triggered": 1, "total_pnl": 1.2},
                    "module_b": {"triggered": 2, "total_pnl": 0.8},
                },
            },
        }
        p_card = format_status_card(paper_st)
        for kw in (
            "📊 PAPER · v7.1-Clean",
            "30m",
            "3/1",
            "75.0",
            "+8.50",
            "MOD-A",
            "+1.20",
            "MOD-B",
            "+0.80",
        ):
            self.assertIn(kw, p_card)

    def test_sticky_bottom_card_edit_repost_and_restart_persistence(self) -> None:
        async def _scenario() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                state_file = Path(tmp) / "telegram_card.json"
                http = _FakeHttp()
                notifier = AsyncTelegramNotifier(
                    token="123:abc",
                    chat_id="99999",
                    enabled=True,
                    enable_status_card=True,
                    card_state_path=state_file,
                    card_refresh_secs=5.0,
                    card_repost_debounce_secs=0.0,
                )

                # 1) Initial card posts silently at bottom and saves message_id
                notifier.update_status_card("CARD v1")
                self.assertTrue(await notifier.sync_status_card(http))
                self.assertEqual(notifier.card_message_id, 101)
                self.assertEqual(http.calls[-1][0], "sendMessage")
                self.assertEqual(http.calls[-1][1]["disable_notification"], "true")
                self.assertTrue(state_file.exists())

                # 2) Idle update edits in place (no delete/send)
                notifier.update_status_card("CARD v2")
                self.assertTrue(await notifier.sync_status_card(http, force=True))
                self.assertEqual(http.calls[-1][0], "editMessageText")
                self.assertEqual(http.calls[-1][1]["message_id"], "101")
                self.assertEqual(notifier.card_message_id, 101)

                # 3) Normal message marks card dirty -> deletes 101 & reposts at bottom (103)
                self.assertTrue(await notifier.send_once(http, "TRADE OPEN"))
                notifier.update_status_card("CARD v3")
                self.assertTrue(await notifier.sync_status_card(http))
                self.assertEqual(http.calls[-2][0], "deleteMessage")
                self.assertEqual(http.calls[-2][1]["message_id"], "101")
                self.assertEqual(http.calls[-1][0], "sendMessage")
                self.assertEqual(http.calls[-1][1]["disable_notification"], "true")
                self.assertEqual(notifier.card_message_id, 103)

                # 4) Restarted notifier restores message_id=103 and cleans it up cleanly
                restarted = AsyncTelegramNotifier(
                    token="123:abc",
                    chat_id="99999",
                    enabled=True,
                    enable_status_card=True,
                    card_state_path=state_file,
                    card_repost_debounce_secs=0.0,
                )
                self.assertEqual(restarted.card_message_id, 103)
                restarted.update_status_card("CARD v4")
                self.assertTrue(await restarted.sync_status_card(http))
                self.assertEqual(http.calls[-2][0], "deleteMessage")
                self.assertEqual(http.calls[-2][1]["message_id"], "103")
                self.assertEqual(http.calls[-1][0], "sendMessage")
                self.assertEqual(restarted.card_message_id, 104)

        asyncio.run(_scenario())


if __name__ == "__main__":
    unittest.main()
