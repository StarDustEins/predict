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

ALL_INPLAY_SYMBOLS: tuple[str, ...] = ("ETH", "BTC", "SOL", "XRP", "BNB", "HYPE", "DOGE")

SYMBOL_META: dict[str, dict[str, Any]] = {
    "ETH": {
        "binance": "ETHUSDT",
        "stream": "ethusdt@kline_1m",
        "book_stream": "ethusdt@bookTicker",
        "slug_prefix": "eth-updown-5m",
        "chainlink": "eth/usd",
        "default_fee": 0.01,
        "liquidity_tier": "major",
    },
    "BTC": {
        "binance": "BTCUSDT",
        "stream": "btcusdt@kline_1m",
        "book_stream": "btcusdt@bookTicker",
        "slug_prefix": "btc-updown-5m",
        "chainlink": "btc/usd",
        "default_fee": 0.05,
        "liquidity_tier": "major",
    },
    "SOL": {
        "binance": "SOLUSDT",
        "stream": "solusdt@kline_1m",
        "book_stream": "solusdt@bookTicker",
        "slug_prefix": "sol-updown-5m",
        "chainlink": "sol/usd",
        "default_fee": 0.01,
        "liquidity_tier": "alt",
    },
    "XRP": {
        "binance": "XRPUSDT",
        "stream": "xrpusdt@kline_1m",
        "book_stream": "xrpusdt@bookTicker",
        "slug_prefix": "xrp-updown-5m",
        "chainlink": "xrp/usd",
        "default_fee": 0.01,
        "liquidity_tier": "alt",
    },
    "BNB": {
        "binance": "BNBUSDT",
        "stream": "bnbusdt@kline_1m",
        "book_stream": "bnbusdt@bookTicker",
        "slug_prefix": "bnb-updown-5m",
        "chainlink": "bnb/usd",
        "default_fee": 0.01,
        "liquidity_tier": "alt",
    },
    "HYPE": {
        "binance": "HYPEUSDT",
        "stream": "hypeusdt@kline_1m",
        "book_stream": "hypeusdt@bookTicker",
        "slug_prefix": "hype-updown-5m",
        "chainlink": "hype/usd",
        "default_fee": 0.01,
        "liquidity_tier": "alt",
    },
    "DOGE": {
        "binance": "DOGEUSDT",
        "stream": "dogeusdt@kline_1m",
        "book_stream": "dogeusdt@bookTicker",
        "slug_prefix": "doge-updown-5m",
        "chainlink": "doge/usd",
        "default_fee": 0.01,
        "liquidity_tier": "alt",
    },
}

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "preopen_paper"
BAR_BUFFER_SIZE = 1750
BAR_5M_VOL_BUFFER = 2100
PERP_BAR_BUFFER_SIZE = 480

LOW_BALANCE_REASON_KEYWORDS: tuple[str, ...] = (
    "可用额度不足",
    "可用额度仅支持",
    "余额不足",
    "额度含费不足",
    "净值比例上限不足",
    "额度/余额不足",
    "insufficient_balance",
)


def is_low_balance_reason(reason: str | None) -> bool:
    """Return True if a skip/shadow/reject reason indicates insufficient wallet funds."""
    if not reason:
        return False
    txt = str(reason)
    return any(kw in txt for kw in LOW_BALANCE_REASON_KEYWORDS)
