"""btc5m_buyonly: Standalone Polymarket BTC 5m Buy-Only Favorite-Side Market Making strategy."""

from __future__ import annotations

from btc5m_buyonly.config import BuyOnlyMMConfig, StrategyParams, load_params
from btc5m_buyonly.merge_worker import BatchMergeRedeemWorker
from btc5m_buyonly.node import build_live_node
from btc5m_buyonly.paper import PaperBuyOnlyMMStrategy
from btc5m_buyonly.sizing import BankrollTracker, SizingDecision, compute_dynamic_sizing
from btc5m_buyonly.state_machine import WindowStateMachine
from btc5m_buyonly.storage import TradeStore
from btc5m_buyonly.strategy import (
    BuyOnlyFavoriteMMStrategy,
    NoOpNotifier,
    Notifier,
    hwm_state_key,
)
from btc5m_buyonly.telegram import (
    TelegramNotifier,
    format_fill_alert,
    format_stats_summary,
    format_window_alert,
)

__version__ = "0.1.0"

__all__ = [
    "BankrollTracker",
    "BatchMergeRedeemWorker",
    "BuyOnlyFavoriteMMStrategy",
    "BuyOnlyMMConfig",
    "NoOpNotifier",
    "Notifier",
    "PaperBuyOnlyMMStrategy",
    "SizingDecision",
    "StrategyParams",
    "TelegramNotifier",
    "TradeStore",
    "WindowStateMachine",
    "__version__",
    "build_live_node",
    "compute_dynamic_sizing",
    "format_fill_alert",
    "format_stats_summary",
    "format_window_alert",
    "hwm_state_key",
    "load_params",
]
