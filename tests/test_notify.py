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
    format_inplay_shadow_digest_msg,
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
        for kw in ("🧪 纸盘 · ETH 📈 10u @0.480", "(+4.1%)"):
            self.assertIn(kw, msg1)
        self.assertNotIn("\n", msg1)

        msg2 = format_preopen_settlement_msg(
            item=preopen_row,
            up_won=True,
            is_win=True,
            pnl_usdc=10.2,
            cum_pnl_usdc=10.2,
            cum_wins=1,
            cum_losses=0,
        )
        self.assertEqual(msg2, "✅ 🧪 纸盘 · ETH 📈 +10.20u")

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
        for kw in ("👻⚡ BTC 反手", "🔄 +1.78u", "📉 9.83u @0.910"):
            self.assertIn(kw, msg3)
        self.assertNotIn("\n", msg3)

        msg4 = format_inplay_settlement_msg(
            ip=ip_row,
            up_won=False,
            snipe_won=1,
            salvage_delta=1.78,
            snipe_pnl=0.82,
        )
        self.assertEqual(msg4, "👻✅ BTC 反手 +2.60u")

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
            "💰 实盘 · 🟢 运行",
            "💳 37.70u",
            "📅 +30.85u",
            "6/2 +30.85u",
            "📦 3笔/19.6u",
        ):
            self.assertIn(kw, card)
        self.assertLessEqual(len(card.splitlines()), 4)
        self.assertNotIn("PID", card)
        self.assertNotIn("CLOB", card)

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
        for kw in ("🧪 纸盘 · ⏱ 30m", "ETH 3/1 +8.50u", "⚡ 2笔 +0.80u"):
            self.assertIn(kw, p_card)
        self.assertLessEqual(len(p_card.splitlines()), 3)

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

    def test_telegram_command_bot_queries_pause_resume_and_security(self) -> None:
        import json
        import time

        from predict.core.tg_bot import TelegramCommandBot

        now = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            live_dir = Path(tmp) / "live"
            shadow_dir = Path(tmp) / "shadow"
            live_dir.mkdir()
            shadow_dir.mkdir()
            (live_dir / "status.json").write_text(
                json.dumps(
                    {
                        "mode": "real_live",
                        "symbols": ["ETH", "BTC"],
                        "ts": now,
                        "elapsed_hours": 2.5,
                        "collateral_usdc": 42.5,
                        "accepting_new": True,
                        "risk_allowed": True,
                        "hard_halted": False,
                        "feeds": {"clob_age_ms": 9},
                        "runtime_config": {
                            "effective": {
                                "stake_usdc": 10.0,
                                "min_ev": 0.02,
                                "min_ask": 0.25,
                                "max_ask": 0.66,
                                "daily_loss_limit_usdc": 20.0,
                            }
                        },
                        "live_summary": {
                            "wins": 5,
                            "losses": 2,
                            "realized_pnl_usdc": 18.2,
                            "utc_daily_pnl_usdc": 6.9,
                            "filled_open": 1,
                            "open_exposure_usdc": 10.0,
                            "redeemed_count": 4,
                            "redeem_pending_count": 1,
                            "by_symbol": {
                                "ETH": {"wins": 3, "losses": 1, "realized_pnl_usdc": 12.1},
                                "BTC": {"wins": 2, "losses": 1, "realized_pnl_usdc": 6.1},
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            (shadow_dir / "status.json").write_text(
                json.dumps(
                    {
                        "mode": "paper_readonly",
                        "symbols": ["ETH", "BTC", "SOL"],
                        "ts": now,
                        "elapsed_hours": 3.0,
                        "feeds": {"clob_age_ms": 8, "books_cached": 6},
                        "inplay_shadow": {
                            "enabled": True,
                            "inplay_only": True,
                            "symbols": ["ETH", "BTC", "SOL"],
                            "risk_guard": {"guard_blocks": {"vol": 4, "spread": 2}},
                        },
                        "summary": {
                            "inplay_shadow": {
                                "module_b": {
                                    "triggered": 3,
                                    "snipe_wins": 2,
                                    "snipe_losses": 1,
                                    "snipe_pnl": 1.2,
                                    "total_pnl": 2.1,
                                }
                            },
                            "inplay_maker_shadow": {
                                "by_tier": {
                                    "d5c": {
                                        "placed": 6,
                                        "strict_fills": 4,
                                        "strict_wins": 4,
                                        "strict_losses": 0,
                                        "rescued_pnl_usdc": 3.4,
                                        "cancelled": 2,
                                        "salvaged": 1,
                                        "salvage_saved_usdc": 4.2,
                                    }
                                }
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )

            lock_path = Path(tmp) / "bot.lock"
            bot = TelegramCommandBot(
                token="123:abc",
                chat_id="99999",
                data_dir=shadow_dir,
                extra_dirs=[live_dir],
                auto_discover=False,
                lock_path=lock_path,
            )

            # Query commands
            s_out = bot.handle_command("/s@mybot") or ""
            self.assertIn("💰 🟢 运行 LIVE", s_out)
            self.assertIn("💳 42.50u", s_out)
            self.assertIn("👻 影子(3币)", s_out)

            pnl_out = bot.handle_command("/pnl") or ""
            self.assertIn("ETH 3W/1L +12.10u", pnl_out)
            self.assertIn("⚡ 3笔 2W/1L +2.10u", pnl_out)
            self.assertIn("🎯 -5c 4/6 4W/0L +3.40u", pnl_out)

            sh_out = bot.handle_command("/sh") or ""
            self.assertIn("⚡ Taker 3笔 · 2W/1L · +2.10u", sh_out)
            self.assertIn("🛡️ 拦截 6", sh_out)
            digest = format_inplay_shadow_digest_msg(
                json.loads((shadow_dir / "status.json").read_text(encoding="utf-8"))
            )
            self.assertIn("⚡ 3笔 2W/1L +2.10u", digest)

            pos_out = bot.handle_command("/pos") or ""
            self.assertIn("在途 1笔/10.0u", pos_out)
            self.assertIn("⏳1", pos_out)

            risk_out = bot.handle_command("/risk") or ""
            self.assertIn("LIVE · 💳 42.50u", risk_out)

            health_out = bot.handle_command("/health") or ""
            self.assertIn("CLOB 9ms", health_out)
            self.assertIn("盘口6", health_out)

            cfg_out = bot.handle_command("/cfg") or ""
            self.assertIn("10u", cfg_out)
            self.assertIn("EV≥2.0%", cfg_out)

            help_out = bot.handle_command("/help") or ""
            self.assertIn("/pause", help_out)
            self.assertIn("/resume", help_out)

            # /pause & /resume write runtime_config.json safely
            p_out = bot.handle_command("/pause") or ""
            self.assertIn("已暂停实盘", p_out)
            cfg_data = json.loads((live_dir / "runtime_config.json").read_text(encoding="utf-8"))
            self.assertIs(cfg_data["overrides"]["accepting_new"], False)

            r_out = bot.handle_command("/resume") or ""
            self.assertIn("已恢复实盘", r_out)
            cfg_data2 = json.loads((live_dir / "runtime_config.json").read_text(encoding="utf-8"))
            self.assertIs(cfg_data2["overrides"]["accepting_new"], True)

            # Leader lock prevents multi-process 409 conflicts
            bot2 = TelegramCommandBot(
                token="123:abc",
                chat_id="99999",
                data_dir=live_dir,
                auto_discover=False,
                lock_path=lock_path,
            )
            self.assertTrue(bot._try_acquire_leader())
            self.assertFalse(bot2._try_acquire_leader())
            bot._release_leader()
            self.assertTrue(bot2._try_acquire_leader())
            bot2._release_leader()

            # poll_once enforces chat_id allowlist and skips stale updates > 120s
            class _FakePollHttp:
                def __init__(self) -> None:
                    self.sent: list[dict[str, str]] = []

                async def get(self, url: str, params: dict | None = None, timeout: float = 0):
                    _ = (url, params, timeout)
                    return _FakeResp(
                        200,
                        {
                            "ok": True,
                            "result": [
                                {
                                    "update_id": 10,
                                    "message": {
                                        "date": now - 500.0,
                                        "chat": {"id": 99999},
                                        "text": "/s",
                                    },
                                },
                                {
                                    "update_id": 11,
                                    "message": {
                                        "date": now,
                                        "chat": {"id": 11111},
                                        "text": "/pause",
                                    },
                                },
                                {
                                    "update_id": 12,
                                    "message": {
                                        "date": now,
                                        "chat": {"id": 99999},
                                        "text": "/s",
                                    },
                                },
                            ],
                        },
                    )

                async def post(self, url: str, data: dict | None = None, timeout: float = 0):
                    _ = (url, timeout)
                    self.sent.append(dict(data or {}))
                    return _FakeResp(200, {"ok": True})

            fake_http = _FakePollHttp()
            handled = asyncio.run(bot.poll_once(fake_http, poll_timeout=1))  # type: ignore[arg-type]
            self.assertEqual(handled, 1)
            self.assertEqual(len(fake_http.sent), 1)
            self.assertIn("📊 总览", fake_http.sent[0]["text"])
            self.assertEqual(bot._offset, 13)


if __name__ == "__main__":
    unittest.main()
