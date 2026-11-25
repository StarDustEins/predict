"""交易接口：限价 / 市价下单、撤单、订单查询。

所有价格均为 0~1 之间的概率价格（1 = 确定发生），size 为份额数量。
"""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal
from typing import Literal

from polymarket import (
    AcceptedOrder,
    Market,
    OpenOrder,
    RejectedOrder,
    SecureClient,
    SignedOrder,
)

from .config import Settings, load_settings
from .discovery import Outcome, tradable_asset

OrderResult = AcceptedOrder | RejectedOrder


class Trader:
    """交易封装：持有签名客户端，提供面向预测事件语义的交易方法。

    用法::

        with Trader() as trader:
            # 以 0.62 的价格买入 10 份 "Yes"
            trader.buy(slug="some-market", price="0.62", size=10)
            trader.cancel_all()
    """

    def __init__(
        self,
        client: SecureClient | None = None,
        *,
        settings: Settings | None = None,
        builder_code: str | None = None,
    ) -> None:
        self._owns_client = client is None
        self._client = client
        self._settings = settings or load_settings()
        self._builder_code = builder_code or self._settings.builder_code

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    @property
    def client(self) -> SecureClient:
        if self._client is None:
            raise RuntimeError("Trader 未绑定客户端（请在 with 语句内使用）")
        return self._client

    def __enter__(self) -> Trader:
        if self._client is None:
            from .clients import create_secure_client

            self._client = create_secure_client(self._settings)
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    # ------------------------------------------------------------------
    # 限价单
    # ------------------------------------------------------------------
    def place_limit(
        self,
        *,
        asset_id: str,
        price: Decimal | str | float,
        size: Decimal | str | float,
        side: Literal["BUY", "SELL"],
        post_only: bool = False,
        expiration: int | None = None,
    ) -> OrderResult:
        """挂限价单。post_only=True 时订单只挂不吃（maker 单）。"""
        return self.client.place_limit_order(
            asset_id=asset_id,
            price=price,
            size=size,
            side=side,
            post_only=post_only,
            expiration=expiration,
            builder_code=self._builder_code,
        )

    def create_limit(
        self,
        *,
        asset_id: str,
        price: Decimal | str | float,
        size: Decimal | str | float,
        side: Literal["BUY", "SELL"],
        post_only: bool = False,
    ) -> SignedOrder:
        """本地构建并签名限价单，不提交（可用于批量 post_orders）。"""
        return self.client.create_limit_order(
            asset_id=asset_id,
            price=price,
            size=size,
            side=side,
            post_only=post_only,
            builder_code=self._builder_code,
        )

    # ------------------------------------------------------------------
    # 市价单 / 预测语义入口
    # ------------------------------------------------------------------
    def place_market(
        self,
        *,
        asset_id: str,
        side: Literal["BUY", "SELL"],
        amount: Decimal | str | float | None = None,
        shares: Decimal | str | float | None = None,
        order_type: Literal["FAK", "FOK"] = "FAK",
        max_price: Decimal | str | float | None = None,
    ) -> OrderResult:
        """市价单：按金额（amount，USDC）或份额数（shares）成交。

        FAK 允许部分成交，FOK 全成或全撤。
        """
        return self.client.place_market_order(
            asset_id=asset_id,
            side=side,
            amount=amount,
            shares=shares,
            order_type=order_type,
            max_price=max_price,
            builder_code=self._builder_code,
        )

    def estimate_market_price(
        self,
        *,
        asset_id: str,
        side: Literal["BUY", "SELL"],
        amount: Decimal | str | float | None = None,
        shares: Decimal | str | float | None = None,
        order_type: Literal["FAK", "FOK"] = "FOK",
    ) -> Decimal:
        """估算给定数量的市价单可成交价格（滑点预览）。"""
        return self.client.estimate_market_price(
            asset_id=asset_id,
            side=side,
            amount=amount,
            shares=shares,
            order_type=order_type,
        )

    def _asset_id_for(
        self,
        *,
        asset_id: str | None,
        market: Market | None,
        outcome: Outcome,
    ) -> str:
        if asset_id:
            return asset_id
        if market is None:
            raise ValueError("必须提供 asset_id 或 market")
        return tradable_asset(market, outcome).asset_id

    def buy(
        self,
        *,
        price: Decimal | str | float,
        size: Decimal | str | float,
        outcome: Outcome = "YES",
        asset_id: str | None = None,
        market: Market | None = None,
        market_slug: str | None = None,
        post_only: bool = False,
    ) -> OrderResult:
        """对某个预测结果下限价买单。

        可用 ``market_slug`` 直接按市场 slug 下单，或传入已查询的 ``market`` /
        ``asset_id``。
        """
        asset_id = self._resolve_asset(asset_id, market, market_slug, outcome)
        return self.place_limit(
            asset_id=asset_id,
            price=price,
            size=size,
            side="BUY",
            post_only=post_only,
        )

    def sell(
        self,
        *,
        price: Decimal | str | float,
        size: Decimal | str | float,
        outcome: Outcome = "YES",
        asset_id: str | None = None,
        market: Market | None = None,
        market_slug: str | None = None,
        post_only: bool = False,
    ) -> OrderResult:
        """对某个预测结果下限价卖单。"""
        asset_id = self._resolve_asset(asset_id, market, market_slug, outcome)
        return self.place_limit(
            asset_id=asset_id,
            price=price,
            size=size,
            side="SELL",
            post_only=post_only,
        )

    def buy_now(
        self,
        *,
        amount: Decimal | str | float | None = None,
        shares: Decimal | str | float | None = None,
        outcome: Outcome = "YES",
        asset_id: str | None = None,
        market: Market | None = None,
        market_slug: str | None = None,
        max_price: Decimal | str | float | None = None,
    ) -> OrderResult:
        """立即买入（市价单）：按金额或份额，可设最高可接受价格。"""
        asset_id = self._resolve_asset(asset_id, market, market_slug, outcome)
        return self.place_market(
            asset_id=asset_id,
            side="BUY",
            amount=amount,
            shares=shares,
            max_price=max_price,
        )

    def sell_now(
        self,
        *,
        shares: Decimal | str | float,
        outcome: Outcome = "YES",
        asset_id: str | None = None,
        market: Market | None = None,
        market_slug: str | None = None,
        min_price: Decimal | str | float | None = None,
    ) -> OrderResult:
        """立即卖出（市价单）：按份额卖出，可设最低可接受价格。"""
        asset_id = self._resolve_asset(asset_id, market, market_slug, outcome)
        return self.client.place_market_order(
            asset_id=asset_id,
            side="SELL",
            shares=shares,
            min_price=min_price,
            builder_code=self._builder_code,
        )

    def _resolve_asset(
        self,
        asset_id: str | None,
        market: Market | None,
        market_slug: str | None,
        outcome: Outcome,
    ) -> str:
        if asset_id:
            return asset_id
        if market is None and market_slug:
            from .clients import get_public_client
            from .discovery import get_market

            market = get_market(get_public_client(), slug=market_slug)
        return self._asset_id_for(asset_id=None, market=market, outcome=outcome)

    # ------------------------------------------------------------------
    # 撤单
    # ------------------------------------------------------------------
    def cancel_order(self, order_id: str):
        """撤销单个订单。"""
        return self.client.cancel_order(order_id=order_id)

    def cancel_orders(self, order_ids: Sequence[str]):
        """批量撤单。"""
        return self.client.cancel_orders(order_ids=list(order_ids))

    def cancel_market_orders(
        self,
        *,
        market: str | None = None,
        asset_id: str | None = None,
    ):
        """撤销某市场 / 某资产上的全部挂单。"""
        return self.client.cancel_market_orders(market=market, asset_id=asset_id)

    def cancel_all(self):
        """撤销当前 API key 下全部挂单。"""
        return self.client.cancel_all()

    # ------------------------------------------------------------------
    # 订单查询
    # ------------------------------------------------------------------
    def open_orders(
        self,
        *,
        market: str | None = None,
        asset_id: str | None = None,
    ) -> list[OpenOrder]:
        """当前挂单列表。按资产过滤时需同时给出 market（condition id）。"""
        paginator = self.client.list_open_orders(market=market, asset_id=asset_id)
        return list(paginator.iter_items())

    def get_order(self, order_id: str) -> OpenOrder:
        """查询单个订单状态。"""
        return self.client.get_order(order_id=order_id)

    # ------------------------------------------------------------------
    # 结算
    # ------------------------------------------------------------------
    def redeem(
        self,
        *,
        condition_id: str | None = None,
        market_id: str | None = None,
        position_id: str | None = None,
    ):
        """赎回已赢得的头寸，返回交易句柄（调用 .wait() 等待上链）。"""
        return self.client.redeem_positions(
            condition_id=condition_id,
            market_id=market_id,
            position_id=position_id,
        )
