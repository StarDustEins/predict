"""实时行情流：加密货币 / 股票预言机价格、TWAP 等流式订阅（异步）。"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager

from polymarket import AsyncSecureClient
from polymarket.streams import (
    CryptoPriceSpec,
    CryptoTwapPriceSpec,
    EquityPriceSpec,
    EquityTwapPriceSpec,
    PriceEvent,
)

from .config import Settings, require_settings

PriceSpec = CryptoPriceSpec | CryptoTwapPriceSpec | EquityPriceSpec | EquityTwapPriceSpec


@asynccontextmanager
async def stream_prices(
    specs: Sequence[PriceSpec],
    *,
    settings: Settings | None = None,
) -> AsyncIterator[AsyncIterator[PriceEvent]]:
    """订阅实时价格流。

    用法::

        async with stream_prices([CryptoPriceSpec(symbols=["btcusd"])]) as events:
            async for event in events:
                print(event.payload.symbol, event.payload.value)
    """
    s = settings or require_settings()
    client = await AsyncSecureClient.create(private_key=s.private_key, wallet=s.deposit_wallet)
    try:
        async with client, await client.subscribe(list(specs)) as events:
            yield events
    finally:
        await client.close()


def crypto_prices(*symbols: str) -> CryptoPriceSpec:
    """构建加密货币价格订阅，如 ``crypto_prices("btcusd", "ethusd")``。"""
    return CryptoPriceSpec(symbols=list(symbols))


def crypto_twap(*symbols: str) -> CryptoTwapPriceSpec:
    """构建加密货币 TWAP 价格订阅。"""
    return CryptoTwapPriceSpec(symbols=list(symbols))


def equity_price(symbol: str, provider: str | None = None) -> EquityPriceSpec:
    """构建股票价格订阅，如 ``equity_price("aapl", provider="chainlink")``。"""
    return EquityPriceSpec(symbol=symbol, provider=provider)


def equity_twap(symbol: str) -> EquityTwapPriceSpec:
    """构建股票 TWAP 价格订阅。"""
    return EquityTwapPriceSpec(symbol=symbol)
