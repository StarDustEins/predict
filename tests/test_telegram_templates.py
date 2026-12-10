"""Unit tests for the unified Telegram alert template system."""

from __future__ import annotations

from pathlib import Path

import pytest

import poly_mm.telegram as tg
from poly_mm.telegram import (
    TelegramCommandPoller,
    _fmt_signed_usdc,
    _render_alert_card,
    format_circuit_breaker_alert,
    format_fill_alert,
    format_paper_monitors_card,
    format_service_lifecycle_alert,
    format_service_status_card,
    format_target_header,
    format_tg_help_card,
    format_window_alert,
    resolve_strategy_label,
)


def test_public_exports_include_all_template_functions() -> None:
    expected = {
        "TelegramCommandPoller",
        "TelegramNotifier",
        "format_target_header",
        "resolve_strategy_label",
        "format_fill_alert",
        "format_window_alert",
        "format_circuit_breaker_alert",
        "format_service_lifecycle_alert",
        "format_paper_monitors_card",
        "format_service_status_card",
        "format_tg_help_card",
    }
    assert expected.issubset(set(tg.__all__))
    for name in expected:
        assert hasattr(tg, name)


def test_render_alert_card_structure_and_empty_row_handling() -> None:
    card = _render_alert_card("  ⚡ 实盘开仓  ", ["🕐 10:00:00", "", "   ", "🎯 BTC 5m"])
    assert card == "⚡ 实盘开仓\n\n🕐 10:00:00\n🎯 BTC 5m"

    header_only = _render_alert_card("🚀 实盘服务启动", ["", "   "])
    assert header_only == "🚀 实盘服务启动"


def test_fmt_signed_usdc_handles_signs_and_negative_zero() -> None:
    assert _fmt_signed_usdc(1.2) == "+$1.20"
    assert _fmt_signed_usdc(-3.5) == "-$3.50"
    assert _fmt_signed_usdc(0.0) == "+$0.00"
    assert _fmt_signed_usdc(-0.0) == "+$0.00"
    assert _fmt_signed_usdc(-0.001) == "+$0.00"
    assert _fmt_signed_usdc(-0.01) == "-$0.01"


def test_resolve_strategy_label_precedence() -> None:
    assert resolve_strategy_label() is None
    assert resolve_strategy_label(strategy_type="favorite_mm", explicit_default=True) == (
        "Favorite-MM"
    )
    assert resolve_strategy_label(strategy_type="mtf_sniper") == "Sniper"
    assert resolve_strategy_label(strategy_type="MTF_SNIPER") == "Sniper"
    assert (
        resolve_strategy_label(
            strategy_type="mtf_sniper",
            custom_label="  Alpha-15m  ",
            explicit_default=True,
        )
        == "Alpha-15m"
    )
    # Whitespace-only custom label falls back to strategy_type / explicit_default
    assert resolve_strategy_label(strategy_type="mtf_sniper", custom_label="   ") == "Sniper"
    assert (
        resolve_strategy_label(
            strategy_type="favorite_mm",
            custom_label="   ",
            explicit_default=True,
        )
        == "Favorite-MM"
    )
    assert resolve_strategy_label(strategy_type="favorite_mm", custom_label="") is None


def test_format_target_header_backward_compatibility() -> None:
    assert format_target_header("btc", 5) == "BTC 5m"
    assert format_target_header("BTC", 5, strategy_label=None) == "BTC 5m"
    assert format_target_header("BTC", 5, strategy_label="") == "BTC 5m"
    assert format_target_header("BTC", 5, strategy_label="   ") == "BTC 5m"
    assert format_target_header("btc", 15, strategy_label="Sniper") == "BTC 15m"
    assert (
        format_target_header(
            "ETH",
            60,
            strategy_label="  Sniper  ",
            strategy_id="POLY-SNIPER-ETH60M",
        )
        == "ETH 60m"
    )
    assert (
        format_target_header("BTC", 5, strategy_label=None, strategy_id="POLY-MM-BTC5M") == "BTC 5m"
    )


def test_format_fill_alert_backward_compat_and_strategy_identity() -> None:
    # Exact backward compatibility without strategy_label / strategy_id
    legacy = format_fill_alert(
        mode="LIVE",
        time_bj="2026-12-06 10:45:00",
        symbol="BTC",
        interval_mins=5,
        outcome="Up",
        amount_usdc=2.90,
        price=0.58,
        qty=5.0,
        intent="BUILD",
        book_up_bid=0.58,
        book_up_ask=0.60,
        book_dn_bid=0.40,
        book_dn_ask=0.42,
    )
    assert legacy == (
        "⚡ 实盘开仓\n\n"
        "🕐 10:45:00 BJ\n"
        "━━━━━━━━━━━━━━━━━━\n"
        "🎯 BTC 5m · 买Up\n"
        "💵 $2.90 (5股)\n"
        "📈 58¢ · 1.72x"
    )

    # Strategy renders cleanly on its own dedicated line
    sniper_with_id = format_fill_alert(
        mode="LIVE",
        time_bj="2026-12-06 23:00:00",
        symbol="BTC",
        interval_mins=60,
        outcome="Up",
        amount_usdc=3.10,
        price=0.62,
        qty=5.0,
        intent="BUILD",
        strategy_label="Sniper-1h",
        strategy_id="POLY-SNIPER-BTC60M",
    )
    assert sniper_with_id == (
        "⚡ 实盘开仓\n\n"
        "🕐 23:00:00 BJ\n"
        "━━━━━━━━━━━━━━━━━━\n"
        "🧩 Sniper-1h\n"
        "🎯 BTC 60m · 买Up\n"
        "💵 $3.10 (5股)\n"
        "📈 62¢ · 1.61x"
    )

    # Paper TP_LOCK with strategy_label on its own line
    dedup = format_fill_alert(
        mode="PAPER",
        time_bj="10:00:00",
        symbol="BTC",
        interval_mins=15,
        outcome="Down",
        amount_usdc=5.0,
        intent="TP_LOCK",
        strategy_label="Sniper",
        strategy_id="sniper",
    )
    assert dedup.startswith("📝 模拟锁利\n\n")
    assert "\n🧩 Sniper\n🎯 BTC 15m · 买Down\n" in dedup

    # When strategy_label is None but strategy_id is provided, fallback to strategy_id
    id_only = format_fill_alert(
        mode="LIVE",
        time_bj="10:00:00",
        symbol="BTC",
        interval_mins=5,
        outcome="Up",
        amount_usdc=4.0,
        intent="UNKNOWN",
        strategy_id="POLY-MM-BTC5M",
    )
    assert id_only.startswith("⚡ 实盘下单\n\n")
    assert "\n🧩 POLY-MM-BTC5M\n🎯 BTC 5m · 买Up\n" in id_only
    assert "[]" not in id_only


def test_format_window_alert_backward_compat_and_strategy_identity() -> None:
    legacy = format_window_alert(
        mode="PAPER",
        time_bj="12-06 10:45:05",
        symbol="BTC",
        interval_mins=5,
        side_label="Up",
        amount_usdc=23.00,
        net_pnl=2.00,
        cumulative_pnl=15.20,
        wins=4,
        losses=2,
    )
    assert legacy == (
        "🟢 模拟结算\n\n"
        "🕐 10:45:05 BJ\n"
        "━━━━━━━━━━━━━━━━━━\n"
        "🎯 BTC 5m\n"
        "💵 投入 $23.00 · ROI +8.7%\n"
        "💰 盈亏 +$2.00\n"
        "📊 累计 +$15.20\n"
        "🏆 胜率 66.7% (4/6) ▮▮▮▯▯"
    )

    # Loss with strategy_label on its own line
    loss_msg = format_window_alert(
        mode="LIVE",
        time_bj="2026-12-06 23:15:00",
        symbol="BTC",
        interval_mins=15,
        amount_usdc=3.20,
        net_pnl=-3.20,
        cumulative_pnl=-1.50,
        wins=0,
        losses=0,
        strategy_label="Sniper-15m",
        strategy_id="POLY-SNIPER-BTC15M",
    )
    assert loss_msg.startswith("🔴 实盘结算\n\n")
    assert "\n🧩 Sniper-15m\n🎯 BTC 15m\n" in loss_msg
    assert "💸 盈亏 -$3.20" in loss_msg
    assert "📊 累计 -$1.50" in loss_msg
    assert "🏆 胜率" not in loss_msg

    # Flat PnL
    flat_msg = format_window_alert(
        mode="LIVE",
        time_bj="23:20:00",
        symbol="ETH",
        interval_mins=5,
        amount_usdc=10.0,
        net_pnl=0.0,
        strategy_label="v5-Chop",
        strategy_id="POLY-MM-ETH5M",
    )
    assert flat_msg.startswith("⚪ 实盘结算\n\n")
    assert "\n🧩 v5-Chop\n🎯 ETH 5m\n" in flat_msg
    assert "➖ 盈亏 +$0.00" in flat_msg


def test_format_circuit_breaker_alert_live_paper_and_identity() -> None:
    live_cb = format_circuit_breaker_alert(
        mode="LIVE",
        time_bj="2026-12-06 23:30:12",
        symbol="BTC",
        interval_mins=5,
        reason_title="累计亏损触及硬上限",
        detail_lines=[
            "📊 累计盈亏：-10.00 USDC (上限 -10.00)",
            "",
            "💵 可用余额：$36.40",
        ],
        strategy_label="v5-Chop",
        strategy_id="POLY-MM-BTC5M",
    )
    assert live_cb == (
        "🛑 实盘风控熔断 · LIVE\n\n"
        "🕐 23:30:12 BJ\n"
        "━━━━━━━━━━━━━━━━━━\n"
        "🧩 v5-Chop\n"
        "🎯 BTC 5m\n"
        "🚫 原因：累计亏损触及硬上限\n"
        "📊 累计盈亏：-10.00 USDC (上限 -10.00)\n"
        "💵 可用余额：$36.40\n"
        "━━━━━━━━━━━━━━━━━━\n"
        "🛡️ 已暂停新开仓(BUILD)，保留止盈/止损与撤单"
    )

    paper_cb = format_circuit_breaker_alert(
        mode="PAPER",
        time_bj="23:35:00",
        symbol="BTC",
        interval_mins=15,
        reason_title="动态回撤触及熔断上限",
        strategy_label="Sniper",
        strategy_id="Sniper",
        action_note="已停止全部开仓",
    )
    assert paper_cb.startswith("🛑 模拟风控熔断 · PAPER\n\n")
    assert "\n🧩 Sniper\n🎯 BTC 15m\n" in paper_cb
    assert "🚫 原因：动态回撤触及熔断上限" in paper_cb
    assert "🛡️ 已停止全部开仓" in paper_cb

    # No strategy_label and empty action_note
    minimal_cb = format_circuit_breaker_alert(
        mode="LIVE",
        time_bj="23:40:00",
        symbol="BTC",
        interval_mins=5,
        reason_title="余额低于底线",
        action_note="",
    )
    assert "🎯 BTC 5m\n" in minimal_cb
    assert "🧩" not in minimal_cb
    assert "🛡️" not in minimal_cb


def test_format_service_lifecycle_alert_events_and_multi_strategy_list() -> None:
    strategies = [
        {
            "id": "POLY-MM-BTC5M",
            "label": "v5-Chop",
            "symbol": "BTC",
            "interval_mins": 5,
            "budget_usdc": 25.0,
            "wins": 12,
            "losses": 3,
            "pnl": 18.40,
        },
        {
            "id": "POLY-SNIPER-BTC15M",
            "label": "Sniper-15m",
            "strategy_type": "mtf_sniper",
            "symbol": "BTC",
            "interval_mins": 15,
            "budget_usdc": 25.0,
            "wins": 2,
            "losses": 1,
            "pnl": -1.25,
        },
        {
            "strategy_id": "POLY-SNIPER-BTC60M",
            "strategy_label": "Sniper-1h",
            "symbol": "BTC",
            "interval_mins": 60,
            "budget_usdc": 25.0,
            "wins": 0,
            "losses": 0,
        },
    ]

    started = format_service_lifecycle_alert(
        mode="LIVE",
        event="STARTED",
        time_bj="2026-12-06 23:00:00",
        service_name="poly-mm-btc-multi",
        strategies=strategies,
    )
    assert started == (
        "🚀 实盘服务启动\n"
        "━━━━━━━━━━━━━━━━━━\n"
        "🕐 23:00:00 BJ\n"
        "1️⃣ v5-Chop · BTC 5m ($25)\n"
        "2️⃣ Sniper-15m · BTC 15m ($25)\n"
        "3️⃣ Sniper-1h · BTC 1h ($25)"
    )

    stopped = format_service_lifecycle_alert(
        mode="PAPER",
        event="STOPPED",
        time_bj="23:59:59",
        service_name="poly-mm-paper",
        strategies=[{"symbol": "BTC", "interval_mins": 5}],
        total_pnl=-4.50,
    )
    assert stopped.startswith("⏹️ 模拟服务停止\n━━━━━━━━━━━━━━━━━━\n")
    assert "💰 累计 -$4.50" in stopped
    assert "1️⃣ BTC 5m" in stopped

    summary = format_service_lifecycle_alert(
        mode="LIVE",
        event="SUMMARY",
        time_bj="00:00:00",
        service_name="poly-mm-multi",
        strategies=strategies,
        free_usdc=75.0,
        total_pnl=17.15,
    )
    assert summary == (
        "📊 实盘周期汇总\n"
        "━━━━━━━━━━━━━━━━━━\n"
        "🕐 00:00:00 BJ\n"
        "💵 余额 $75.00\n"
        "💰 累计 +$17.15 · 14W/4L (78%) ▮▮▮▮▯\n\n"
        "1️⃣ 🟢 v5-Chop · BTC 5m ($25)\n"
        "   +$18.40 · 12W/3L (80%) ▮▮▮▮▯\n"
        "2️⃣ 🔴 Sniper-15m · BTC 15m ($25)\n"
        "   -$1.25 · 2W/1L (67%) ▮▮▮▯▯\n"
        "3️⃣ ⚪ Sniper-1h · BTC 1h ($25)\n"
        "   待成交\n"
        "━━━━━━━━━━━━━━━━━━\n"
        "💡 /summary · /risk · /paper · /status"
    )

    empty = format_service_lifecycle_alert(
        mode="LIVE",
        event="SUMMARY",
        time_bj="00:05:00",
        service_name="empty-svc",
        strategies=[],
    )
    assert "• 无活跃策略" in empty


def test_format_service_lifecycle_alert_mixed_live_and_paper() -> None:
    mixed = [
        {
            "id": "POLY-MM-BTC5M",
            "label": "v5-Chop",
            "symbol": "BTC",
            "interval_mins": 5,
            "mode": "LIVE",
            "budget_usdc": 25.0,
            "wins": 1,
            "losses": 0,
            "pnl": 1.25,
        },
        {
            "id": "POLY-SNIPER-BTC15M",
            "label": "Sniper-15m",
            "symbol": "BTC",
            "interval_mins": 15,
            "mode": "LIVE",
            "budget_usdc": 25.0,
            "wins": 0,
            "losses": 0,
            "pnl": 0.0,
        },
        {
            "id": "POLY-PAPER-ETH5M",
            "label": "ETH-Paper",
            "symbol": "ETH",
            "interval_mins": 5,
            "mode": "PAPER",
            "wins": 47,
            "losses": 35,
            "pnl": -44.59,
        },
    ]

    started = format_service_lifecycle_alert(
        mode="LIVE",
        event="STARTED",
        time_bj="2026-12-07 01:30:00",
        service_name="poly-mm-btc-multi",
        strategies=mixed,
    )
    assert started == (
        "🚀 服务启动\n"
        "━━━━━━━━━━━━━━━━━━\n"
        "🕐 01:30:00 BJ\n\n"
        "━━ ⚡ 实盘策略 ━━\n"
        "1️⃣ v5-Chop · BTC 5m ($25)\n"
        "2️⃣ Sniper-15m · BTC 15m ($25)\n\n"
        "━━ 📝 模拟纸盘（仅周期）━━\n"
        "1️⃣ ETH-Paper · ETH 5m"
    )

    summary = format_service_lifecycle_alert(
        mode="LIVE",
        event="SUMMARY",
        time_bj="2026-12-07 02:00:00",
        service_name="poly-mm-btc-multi",
        strategies=mixed,
        free_usdc=73.58,
        total_pnl=1.25,
    )
    assert summary == (
        "📊 周期汇总\n"
        "━━━━━━━━━━━━━━━━━━\n"
        "🕐 02:00:00 BJ\n"
        "💵 实盘余额 $73.58\n"
        "💰 实盘累计 +$1.25 · 1W/0L (100%) ▮▮▮▮▮\n\n"
        "━━ ⚡ 实盘策略 ━━\n"
        "1️⃣ 🟢 v5-Chop · BTC 5m ($25)\n"
        "   +$1.25 · 1W/0L (100%) ▮▮▮▮▮\n"
        "2️⃣ ⚪ Sniper-15m · BTC 15m ($25)\n"
        "   待成交\n\n"
        "━━ 📝 模拟纸盘（仅周期）━━\n"
        "💼 纸盘合计 -$44.59 · 47W/35L (57%) ▮▮▮▯▯\n"
        "1️⃣ 🔴 ETH-Paper · ETH 5m\n"
        "   -$44.59 · 47W/35L (57%) ▮▮▮▯▯\n"
        "━━━━━━━━━━━━━━━━━━\n"
        "💡 /summary · /risk · /paper · /status"
    )


def test_paper_status_help_cards_and_command_poller_auth() -> None:
    paper_card = format_paper_monitors_card(
        time_bj="2026-12-07 14:00:00",
        paper_strategies=[
            {
                "label": "ETH-5m-Paper",
                "symbol": "ETH",
                "interval_mins": 5,
                "mode": "PAPER",
                "wins": 2,
                "losses": 0,
                "pnl": 0.52,
                "volume_usdc": 9.0,
            },
            {
                "label": "SOL-5m-Paper",
                "symbol": "SOL",
                "interval_mins": 5,
                "mode": "PAPER",
                "wins": 0,
                "losses": 0,
                "pnl": 0.0,
            },
        ],
    )
    assert "📝 模拟纸盘明细（仅周期）" in paper_card
    assert "💼 纸盘合计 +$0.52 · 2W/0L (100%) · 投入 $9.00 (+5.8%)" in paper_card
    assert "1️⃣ 🟢 ETH-5m-Paper · ETH 5m" in paper_card
    assert "2️⃣ ⚪ SOL-5m-Paper · SOL 5m\n   待成交" in paper_card

    status_card = format_service_status_card(
        time_bj="14:00:00",
        service_name="poly-mm-btc-hybrid",
        uptime_sec=7500.0,
        free_usdc=85.09,
        live_count=3,
        paper_count=2,
        summary_mins=30,
        h1_tp_lock_enabled=False,
    )
    assert "🩺 服务运行状态" in status_card
    assert "2h 5m" in status_card
    assert "3 实盘 + 2 模拟纸盘（同进程）" in status_card
    assert "🔒 1h 锁利：关闭" in status_card

    help_card = format_tg_help_card()
    assert "/summary" in help_card
    assert "/paper" in help_card
    assert "/status" in help_card

    sent: list[str] = []

    class _FakeNotifier:
        enabled = True
        _chat_id = "12345"
        _bot_token = "tok"
        _opener = object()

        def send(self, text: str) -> bool:
            sent.append(text)
            return True

    poller = TelegramCommandPoller(
        _FakeNotifier(),  # type: ignore[arg-type]
        {
            "summary": lambda: "SUMMARY_OK",
            "paper": lambda: "PAPER_OK",
            "status": lambda: "STATUS_OK",
            "help": lambda: "HELP_OK",
        },
    )
    assert poller.normalize_command("/summary@MyPolyBot") == "summary"
    assert poller.normalize_command("/周期") == "summary"
    assert poller.normalize_command("/纸盘") == "paper"
    assert poller.normalize_command("/状态") == "status"
    assert poller.normalize_command("/帮助") == "help"
    assert poller.normalize_command("hello") is None

    # Unauthorized chat_id MUST be ignored; authorized commands reply cleanly
    replies = poller.handle_updates(
        [
            {"update_id": 10, "message": {"chat": {"id": 99999}, "text": "/summary"}},
            {"update_id": 11, "message": {"chat": {"id": 12345}, "text": "/周期"}},
            {"update_id": 12, "message": {"chat": {"id": 12345}, "text": "/paper@Bot"}},
            {"update_id": 13, "message": {"chat": {"id": 12345}, "text": "random text"}},
        ]
    )
    assert replies == ["SUMMARY_OK", "PAPER_OK"]
    assert sent == ["SUMMARY_OK", "PAPER_OK"]
    assert poller._offset == 14


def test_summary_line_keeps_twap_out_of_the_decision_headline() -> None:
    """Binance TWAP grades stay visible and out of the headline ROI."""
    unconfirmed = tg._format_strategy_summary_line(
        {
            "label": "Regime-MM-5m",
            "symbol": "BTC",
            "interval_mins": 5,
            "mode": "PAPER",
            "wins": 0,
            "losses": 0,
            "pnl": 0.0,
            "provisional_wins": 63,
            "provisional_losses": 33,
            "provisional_pnl": 43.67,
            "provisional_volume_usdc": 271.33,
        },
        index=1,
        multiline=True,
    )
    headline, provisional = unconfirmed.split("\n")[1:]
    assert headline.strip() == "合约未确认"
    assert "▮" not in provisional
    assert provisional.strip() == (
        "未确认 TWAP +$43.67 · 63W/33L (66%) · 投入 $271.33 (+16.1%)"
    )

    mixed = tg._format_strategy_summary_line(
        {
            "label": "Regime-MM-5m",
            "symbol": "BTC",
            "interval_mins": 5,
            "mode": "PAPER",
            "wins": 2,
            "losses": 1,
            "pnl": 1.20,
            "volume_usdc": 8.0,
            "provisional_wins": 62,
            "provisional_losses": 32,
            "provisional_pnl": 44.46,
        },
        index=1,
        multiline=True,
    )
    detail = mixed.split("\n")[1].strip()
    assert detail == "+$1.20 · 2W/1L (67%) ▮▮▮▯▯ · 投入 $8.00 (+15.0%)"
    assert "未确认 TWAP +$44.46 · 62W/32L (66%)" in mixed
    assert "▮" not in mixed.split("未确认 TWAP", 1)[1]


def test_telegram_notifier_retries_transient_connection_reset() -> None:
    notifier = tg.TelegramNotifier(
        bot_token="123:test",
        chat_id="999",
        enabled=True,
        max_retries=3,
        retry_backoff_sec=0.0,
    )
    attempts = 0

    class _FakeResp:
        status = 200

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    class _FlakyOpener:
        def open(self, _req: object, timeout: float = 8.0) -> _FakeResp:
            nonlocal attempts
            _ = timeout
            attempts += 1
            if attempts < 2:
                raise ConnectionResetError(104, "Connection reset by peer")
            return _FakeResp()

    try:
        notifier._opener = _FlakyOpener()  # type: ignore[assignment]
        ok = notifier.send_sync("🚀 服务启动\n\n🕐 03:00:00")
        assert ok is True
        assert attempts == 2
        assert notifier.sent_count == 1
        assert notifier.error_count == 0
    finally:
        notifier.stop(wait_sec=1.0)


def test_operator_commands_run_for_authorized_chat_only(
    pg_dsn: str,
) -> None:
    from types import SimpleNamespace

    from poly_mm.operator_control import run_strategy_control
    from poly_mm.storage import TradeStore
    from poly_mm.telegram import (
        TelegramCommandPoller,
        format_operator_control_card,
        format_tg_help_card,
    )

    help_card = format_tg_help_card()
    assert "/pause" in help_card
    assert "/resume" in help_card
    assert "/demote" in help_card
    assert "/promote" in help_card
    assert "/quota" in help_card
    assert "/配额" in help_card
    assert "/暂停" in help_card
    assert TelegramCommandPoller.normalize_command("/配额 POLY-HAR-BTC60M 16") == "quota"
    assert TelegramCommandPoller.split_command("/quota POLY-HAR-BTC60M 16") == (
        "quota",
        "POLY-HAR-BTC60M 16",
    )

    sent: list[str] = []

    class _FakeNotifier:
        enabled = True
        _chat_id = "12345"
        _bot_token = "tok"
        _opener = object()

        def send(self, text: str) -> bool:
            sent.append(text)
            return True

    calls: list[str] = []

    def pause_handler(argument: str) -> str:
        calls.append(argument)
        return f"PAUSED:{argument}"

    poller = TelegramCommandPoller(
        _FakeNotifier(),  # type: ignore[arg-type]
        {
            "summary": lambda: "SUMMARY_OK",
            "pause": pause_handler,
        },
    )
    assert poller.dispatch_command("/summary") == "SUMMARY_OK"
    assert poller.normalize_command("/pause@Bot POLY-HAR-BTC60M") == "pause"
    assert poller.normalize_command("/暂停 POLY-HAR-BTC60M") == "pause"

    replies = poller.handle_updates(
        [
            {
                "update_id": 20,
                "message": {"chat": {"id": 99999}, "text": "/pause POLY-HAR-BTC60M"},
            },
            {
                "update_id": 21,
                "message": {"chat": {"id": 12345}, "text": "/pause POLY-HAR-BTC60M"},
            },
            {
                "update_id": 22,
                "message": {
                    "chat": {"id": 12345},
                    "text": "/pause@Bot POLY-HAR-BTC60M",
                },
            },
        ]
    )
    assert calls == ["POLY-HAR-BTC60M", "POLY-HAR-BTC60M"]
    assert replies == ["PAUSED:POLY-HAR-BTC60M", "PAUSED:POLY-HAR-BTC60M"]
    assert sent == replies
    assert poller._offset == 23

    class _Strategy:
        def __init__(self) -> None:
            self.drain_reasons: list[str] = []
            self.promote_calls = 0
            self.demote_calls = 0
            self._drain_reason = ""
            self._draining = False

        def enter_drain_mode(self, *, reason: str = "upgrade_drain") -> None:
            self.drain_reasons.append(reason)
            self._drain_reason = reason
            self._draining = True

        def set_draining(self, enabled: bool) -> None:
            self._draining = bool(enabled)

        def promote_to_live(self, **_kwargs: object) -> None:
            self.promote_calls += 1

        def demote_to_paper(self, *, reason: str) -> None:
            self.demote_calls += 1
            self._demote_reason = reason

    live = _Strategy()
    paper = _Strategy()
    slots = [
        SimpleNamespace(
            strategy_id="POLY-HAR-BTC60M",
            mode="live",
            spec=SimpleNamespace(mode="live"),
            demoted_from_live=False,
            strategy=live,
        ),
        SimpleNamespace(
            strategy_id="POLY-PURE-BTC15M",
            mode="paper",
            spec=SimpleNamespace(mode="paper"),
            demoted_from_live=False,
            strategy=paper,
        ),
    ]
    dsn = pg_dsn
    memory: dict[str, bool] = {}
    pause_card = run_strategy_control(
        action="pause",
        argument="POLY-HAR-BTC60M",
        slots=slots,
        dsn=dsn,
        paused_memory=memory,
    )
    assert live.drain_reasons == ["operator_pause"]
    assert memory["POLY-HAR-BTC60M"] is True
    assert "已停止新的实盘建仓" in pause_card
    assert "⏸️ 策略已暂停" in pause_card
    stored = TradeStore.query_strategy_risk_states(dsn)["POLY-HAR-BTC60M"]
    assert stored.paused is True

    quota_card = run_strategy_control(
        action="quota",
        argument="POLY-HAR-BTC60M 16",
        slots=slots,
        dsn=dsn,
        paused_memory=memory,
    )
    assert "16%" in quota_card
    assert "📐 配额已更新" in quota_card
    assert "本进程已立即按这个比例开仓" in quota_card
    assert live._dynamic_budget_pct_override == 0.16
    pinned = TradeStore.query_strategy_risk_states(dsn)["POLY-HAR-BTC60M"]
    assert pinned.paused is True
    assert pinned.control_only is True
    assert pinned.operator_quota_pct is not None
    assert abs(pinned.operator_quota_pct - 0.16) < 1e-6

    cleared = run_strategy_control(
        action="quota",
        argument="POLY-HAR-BTC60M 自动",
        slots=slots,
        dsn=dsn,
        paused_memory=memory,
    )
    assert "自动分配" in cleared
    assert "本进程已取消固定比例" in cleared
    assert live._dynamic_budget_pct_override is None
    assert (
        TradeStore.query_strategy_risk_states(dsn)["POLY-HAR-BTC60M"].operator_quota_pct
        is None
    )

    paper_quota = run_strategy_control(
        action="quota",
        argument="POLY-PURE-BTC15M 10",
        slots=slots,
        dsn=dsn,
        paused_memory=memory,
    )
    assert "纸盘" in paper_quota
    assert not hasattr(paper, "_dynamic_budget_pct_override")

    rejected = run_strategy_control(
        action="promote",
        argument="POLY-PURE-BTC15M",
        slots=slots,
        dsn=dsn,
        paused_memory=memory,
    )
    assert paper.promote_calls == 0
    assert "mode=paper" in rejected
    assert "POLY-PURE-BTC15M" not in TradeStore.query_strategy_risk_states(dsn)

    demote_card = run_strategy_control(
        action="demote",
        argument="POLY-HAR-BTC60M",
        slots=slots,
        dsn=dsn,
        paused_memory=memory,
    )
    assert live.demote_calls == 1
    assert "已停止新的实盘建仓" in demote_card
    assert "🧊 策略已降为纸盘" in demote_card
    demoted = TradeStore.query_strategy_risk_states(dsn)["POLY-HAR-BTC60M"]
    assert demoted.tier.value == "DEMOTED_PAPER"
    assert demoted.manual_override == "FORCE_PAPER"

    sample = format_operator_control_card(
        strategy_id="POLY-HAR-BTC60M",
        action="resume",
        new_tier="RUNNING",
        paused=False,
        message="已恢复 POLY-HAR-BTC60M。未降级，已清除暂停，可以重新开仓。",
    )
    assert "▶️ 策略已恢复" in sample
    assert "POLY-HAR-BTC60M" in sample


