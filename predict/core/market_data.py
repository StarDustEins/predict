"""行情数据：订单簿、价格、价差、历史走势的一站式快照。"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal

from polymarket import Market, OrderBook, PriceHistoryPoint, PublicClient

from .discovery import Outcome, tradable_asset

LiteralBuySell = Literal["BUY", "SELL"]


@dataclass(frozen=True, slots=True)
class MarketSnapshot:
    """一个结果资产的行情快照。"""

    question: str | None
    outcome: Outcome
    asset_id: str
    book: OrderBook
    best_bid: Decimal | None
    best_ask: Decimal | None
    midpoint: Decimal
    spread: Decimal
    last_trade_price: Decimal | None
    price_history: tuple[PriceHistoryPoint, ...] = field(default_factory=tuple)

    @property
    def implied_probability(self) -> Decimal:
        """以中间价表示的市场隐含概率。"""
        return self.midpoint


def _best_bid(book: OrderBook) -> Decimal | None:
    return max((level.price for level in book.bids), default=None)


def _best_ask(book: OrderBook) -> Decimal | None:
    return min((level.price for level in book.asks), default=None)


def take_snapshot(
    client: PublicClient,
    *,
    asset_id: str | None = None,
    market: Market | None = None,
    outcome: Outcome = "YES",
    with_history: bool = True,
    history_interval: str = "1h",
) -> MarketSnapshot:
    """抓取某结果资产的行情快照。

    传入 ``market`` 时自动解析对应方向的 ``asset_id``。
    """
    if asset_id is None:
        if market is None:
            raise ValueError("必须提供 asset_id 或 market")
        asset_id = tradable_asset(market, outcome).asset_id

    book = client.get_order_book(asset_id=asset_id)
    last = client.get_last_trade_price(asset_id=asset_id)

    history: tuple[PriceHistoryPoint, ...] = ()
    if with_history:
        points = (
            client.list_price_history(asset_id=asset_id, interval=history_interval)
            .first_page()
            .items
        )
        history = tuple(points)

    return MarketSnapshot(
        question=market.question if market else None,
        outcome=outcome,
        asset_id=asset_id,
        book=book,
        best_bid=_best_bid(book),
        best_ask=_best_ask(book),
        midpoint=client.get_midpoint(asset_id=asset_id),
        spread=client.get_spread(asset_id=asset_id),
        last_trade_price=last.price if last else None,
        price_history=history,
    )


def latest_price(client: PublicClient, asset_id: str, side: LiteralBuySell = "BUY") -> Decimal:
    """当前可成交价格：BUY 为最低卖价，SELL 为最高买价。"""
    return client.get_price(asset_id=asset_id, side=side)
