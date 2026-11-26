"""Shared constants for the preopen paper/live runners."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from ....core.util import utc_iso

LOG = logging.getLogger("preopen_paper")


def _utc_iso(ts: float | None = None) -> str:
    """Runner timestamp with microsecond precision (matches historical format)."""
    return utc_iso(ts, microseconds=True)



BINANCE_REST = "https://api.binance.com/api/v3/klines"
BINANCE_WS = "wss://stream.binance.com:443/stream"
BINANCE_FAPI_REST = "https://fapi.binance.com/fapi/v1/klines"
BINANCE_FAPI_MARKET_WS = "wss://fstream.binance.com/market/stream"
BINANCE_FAPI_PUBLIC_WS = "wss://fstream.binance.com/public/stream"
GAMMA_MARKET_URL = "https://gamma-api.polymarket.com/markets/slug/{slug}"
CLOB_BOOK_URL = "https://clob.polymarket.com/book"
CLOB_WS = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
RTDS_WS = "wss://ws-live-data.polymarket.com"

CHAINLINK_TOPIC = "crypto_prices_chainlink"
TWAP60_TOPIC = "crypto_prices_twap_sixty"

SYMBOL_META: dict[str, dict[str, Any]] = {
    "ETH": {
        "binance": "ETHUSDT",
        "stream": "ethusdt@kline_1m",
        "book_stream": "ethusdt@bookTicker",
        "slug_prefix": "eth-updown-5m",
        "chainlink": "eth/usd",
        "default_fee": 0.01,
    },
    "BTC": {
        "binance": "BTCUSDT",
        "stream": "btcusdt@kline_1m",
        "book_stream": "btcusdt@bookTicker",
        "slug_prefix": "btc-updown-5m",
        "chainlink": "btc/usd",
        "default_fee": 0.05,
    },
}

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "preopen_paper"
BAR_BUFFER_SIZE = 1750
BAR_5M_VOL_BUFFER = 2100
PERP_BAR_BUFFER_SIZE = 120

LOG = logging.getLogger("preopen_paper")


def _utc_iso(ts: float | None = None) -> str:
    """Runner timestamp with microsecond precision (matches historical format)."""
    return utc_iso(ts, microseconds=True)
