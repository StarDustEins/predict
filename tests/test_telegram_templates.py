"""Unit tests for the unified Telegram alert template system."""

from __future__ import annotations

import poly_mm.telegram as tg
from poly_mm.telegram import (
    _fmt_signed_usdc,
    _render_alert_card,
    format_circuit_breaker_alert,
    format_fill_alert,
    format_service_lifecycle_alert,
    format_target_header,
    format_window_alert,
    resolve_strategy_label,
)


def test_public_exports_include_all_template_functions() -> None:
    expected = {
        "TelegramNotifier",
        "format_target_header",
        "resolve_strategy_label",
        "format_fill_alert",
        "format_window_alert",
        "format_circuit_breaker_alert",
        "format_service_lifecycle_alert",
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
    assert format_target_header("btc", 15, strategy_label="Sniper") == "BTC 15m [Sniper]"
    assert (
        format_target_header(
            "ETH",
            60,
            strategy_label="  Sniper  ",
            strategy_id="POLY-SNIPER-ETH60M",
        )
        == "ETH 60m [Sniper]"
    )
    assert (
        format_target_header("BTC", 5, strategy_label=None, strategy_id="POLY-MM-BTC5M") == "BTC 5m"
    )


def test_format_fill_alert_backward_compat_and_strategy_identity() -> None:
    # Exact backward compatibility without strategy_id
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
        "⚡ 实盘开仓\n\n🕐 10:45:00\n🎯 BTC 5m · 买Up\n💵 $2.90 (5股)\n📈 58¢ · 1.72x"
    )

    # With strategy_label and distinct strategy_id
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
        strategy_label="Sniper",
        strategy_id="POLY-SNIPER-BTC60M",
    )
    assert "🎯 BTC 60m [Sniper] · 买Up" in sniper_with_id
    assert "🧩 策略 POLY-SNIPER-BTC60M" in sniper_with_id

    # When strategy_id matches strategy_label, suppress redundant line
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
    assert "🎯 BTC 15m [Sniper] · 买Down" in dedup
    assert "🧩 策略" not in dedup

    # When strategy_label is None but strategy_id is provided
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
    assert "🎯 BTC 5m · 买Up" in id_only
    assert "🧩 策略 POLY-MM-BTC5M" in id_only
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
        "🕐 10:45:05\n"
        "🎯 BTC 5m\n"
        "💵 投入 $23.00\n"
        "💰 盈亏 +$2.00\n"
        "📊 累计 +$15.20\n"
        "🏆 胜率 66.7% (4/6)"
    )

    # Loss with strategy_label + strategy_id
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
        strategy_label="Sniper",
        strategy_id="POLY-SNIPER-BTC15M",
    )
    assert loss_msg.startswith("🔴 实盘结算\n\n")
    assert "🎯 BTC 15m [Sniper]" in loss_msg
    assert "🧩 策略 POLY-SNIPER-BTC15M" in loss_msg
    assert "💸 盈亏 -$3.20" in loss_msg
    assert "📊 累计 -$1.50" in loss_msg
    assert "🏆 胜率" not in loss_msg

    # Flat PnL and matching strategy_id/label suppression
    flat_msg = format_window_alert(
        mode="LIVE",
        time_bj="23:20:00",
        symbol="ETH",
        interval_mins=5,
        amount_usdc=10.0,
        net_pnl=0.0,
        strategy_label="Favorite-MM",
        strategy_id="Favorite-MM",
    )
    assert flat_msg.startswith("⚪ 实盘结算\n\n")
    assert "➖ 盈亏 +$0.00" in flat_msg
    assert "🧩 策略" not in flat_msg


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
        strategy_label="Favorite-MM",
        strategy_id="POLY-MM-BTC5M",
    )
    assert live_cb == (
        "🛑 实盘风控熔断 · LIVE\n\n"
        "🕐 23:30:12\n"
        "🎯 BTC 5m [Favorite-MM]\n"
        "🧩 策略 POLY-MM-BTC5M\n"
        "🚫 原因：累计亏损触及硬上限\n"
        "📊 累计盈亏：-10.00 USDC (上限 -10.00)\n"
        "💵 可用余额：$36.40\n"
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
    assert "🎯 BTC 15m [Sniper]" in paper_cb
    assert "🧩 策略" not in paper_cb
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
    assert "[]" not in minimal_cb
    assert "🛡️" not in minimal_cb


def test_format_service_lifecycle_alert_events_and_multi_strategy_list() -> None:
    strategies = [
        {
            "id": "POLY-MM-BTC5M",
            "label": "Favorite-MM",
            "symbol": "BTC",
            "interval_mins": 5,
            "budget_usdc": 250.0,
            "wins": 12,
            "losses": 3,
            "pnl": 18.40,
        },
        {
            "id": "POLY-SNIPER-BTC15M",
            "strategy_type": "mtf_sniper",
            "symbol": "BTC",
            "interval_mins": 15,
            "budget_usdc": 15.0,
            "wins": 2,
            "losses": 1,
            "pnl": -1.25,
        },
        {
            "strategy_id": "POLY-SNIPER-BTC60M",
            "strategy_label": "Sniper",
            "symbol": "BTC",
            "interval_mins": 60,
            "wins": 0,
            "losses": 0,
        },
    ]

    started = format_service_lifecycle_alert(
        mode="LIVE",
        event="STARTED",
        time_bj="2026-12-06 23:00:00",
        service_name="poly-mm-multi",
        strategies=strategies,
        free_usdc=312.50,
        total_pnl=17.15,
    )
    assert started == (
        "🚀 实盘服务启动\n\n"
        "🕐 23:00:00\n"
        "🖥️ 服务 poly-mm-multi\n"
        "💵 可用余额 $312.50\n"
        "💰 累计盈亏 +$17.15\n"
        "🧩 策略列表 (3)\n"
        "• BTC 5m [Favorite-MM] (POLY-MM-BTC5M) · 预算 $250.00 · +$18.40 · 12W/3L (80.0%)\n"
        "• BTC 15m [Sniper] (POLY-SNIPER-BTC15M) · 预算 $15.00 · -$1.25 · 2W/1L (66.7%)\n"
        "• BTC 60m [Sniper] (POLY-SNIPER-BTC60M) · 0W/0L"
    )

    stopped = format_service_lifecycle_alert(
        mode="PAPER",
        event="STOPPED",
        time_bj="23:59:59",
        service_name="poly-mm-paper",
        strategies=[{"symbol": "BTC", "interval_mins": 5}],
        total_pnl=-4.50,
    )
    assert stopped.startswith("⏹️ 模拟服务停止\n\n")
    assert "💵 可用余额" not in stopped
    assert "💰 累计盈亏 -$4.50" in stopped
    assert "• BTC 5m" in stopped

    summary = format_service_lifecycle_alert(
        mode="LIVE",
        event="SUMMARY",
        time_bj="00:00:00",
        service_name="poly-mm-multi",
        strategies=[{"id": "Sniper", "label": "Sniper", "symbol": "BTC", "interval_mins": 15}],
    )
    assert summary.startswith("📊 实盘运行摘要\n\n")
    assert "• BTC 15m [Sniper]" in summary
    assert "(Sniper)" not in summary

    empty = format_service_lifecycle_alert(
        mode="LIVE",
        event="SUMMARY",
        time_bj="00:05:00",
        service_name="empty-svc",
        strategies=[],
    )
    assert "🧩 策略列表 (0)" in empty
    assert "• (无活跃策略)" in empty
