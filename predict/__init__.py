"""predict — Polymarket PreOpen Alpha 5m 量化交易框架。

包结构：
- :mod:`predict.core`       核心基础设施（配置 / 客户端 / 市场发现 / 行情 / 交易 / 账户 / 通知）
- :mod:`predict.strategies` 交易策略（主力 ``preopen_alpha`` 实盘 & 盘中 Shadow 引擎）
- :mod:`predict.ops`        远端实盘部署、探针、安全切流与运维监控
- :mod:`predict.cli`        统一 Typer 命令行接口（``predict``）
"""

from .core import account, clients, config, discovery, market_data, notify, streams, trading
from .core.clients import create_secure_client, get_public_client
from .core.config import Settings, load_settings, require_settings
from .core.discovery import (
    Event,
    Market,
    TradableAsset,
    both_assets,
    get_event,
    get_market,
    list_live_events,
    list_markets_by_condition,
    search_events,
    tradable_asset,
)
from .core.market_data import MarketSnapshot, latest_price, take_snapshot
from .core.notify import AsyncTelegramNotifier
from .core.trading import OrderResult, Trader

__version__ = "0.2.0"

__all__ = [
    "AsyncTelegramNotifier",
    "Event",
    "Market",
    "MarketSnapshot",
    "OrderResult",
    "Settings",
    "TradableAsset",
    "Trader",
    "account",
    "both_assets",
    "clients",
    "config",
    "create_secure_client",
    "discovery",
    "get_event",
    "get_market",
    "get_public_client",
    "latest_price",
    "list_live_events",
    "list_markets_by_condition",
    "load_settings",
    "market_data",
    "notify",
    "require_settings",
    "search_events",
    "streams",
    "take_snapshot",
    "tradable_asset",
    "trading",
]
