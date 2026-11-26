"""Compatibility re-export for Telegram notifications (canonical: ``predict.core.notify``)."""

from ...core.notify import (
    AsyncTelegramNotifier,
    fmt_bjt,
    fmt_side_cn,
    fmt_window_bjt,
    format_inplay_settlement_msg,
    format_inplay_trigger_msg,
    format_live_halt_msg,
    format_live_redeem_msg,
    format_preopen_decision_msg,
    format_preopen_settlement_msg,
    format_runtime_config_msg,
    format_status_card,
    resolve_telegram_credentials,
)

__all__ = [
    "AsyncTelegramNotifier",
    "fmt_bjt",
    "fmt_side_cn",
    "fmt_window_bjt",
    "format_inplay_settlement_msg",
    "format_inplay_trigger_msg",
    "format_live_halt_msg",
    "format_live_redeem_msg",
    "format_preopen_decision_msg",
    "format_preopen_settlement_msg",
    "format_runtime_config_msg",
    "format_status_card",
    "resolve_telegram_credentials",
]
