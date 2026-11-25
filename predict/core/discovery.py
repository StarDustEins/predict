"""事件与市场发现：搜索预测事件、解析可交易资产。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from polymarket import Event, Market, PublicClient

Outcome = Literal["YES", "NO"]


@dataclass(frozen=True, slots=True)
class TradableAsset:
    """一个可交易结果资产（某市场的 YES 或 NO）。"""

    outcome: Outcome
    #: CTF (v1) 市场用 token_id，V2 市场用 position_id
    asset_id: str
    price: Decimal | None
    label: str | None


def list_live_events(
    client: PublicClient,
    *,
    query: str | None = None,
    tag_slug: str | None = None,
    limit: int = 20,
) -> list[Event]:
    """列出进行中的预测事件，可按关键词或标签过滤。"""
    paginator = client.list_events(
        closed=False,
        title_search=query,
        tag_slug=tag_slug,
        order="volume",
        page_size=min(limit, 100),
    )
    return list(paginator.first_page().items)


def search_events(
    client: PublicClient,
    query: str,
    *,
    limit: int = 10,
    search_tags: bool = False,
    search_profiles: bool = False,
) -> list[Event]:
    """全站搜索事件（可选标签 / 主页）。"""
    page = client.search(
        q=query,
        search_tags=search_tags,
        search_profiles=search_profiles,
        page_size=min(limit, 100),
    ).first_page()
    events: list[Event] = []
    for results in page.items:
        events.extend(results.events)
    return events


def get_event(
    client: PublicClient,
    *,
    slug: str | None = None,
    url: str | None = None,
    event_id: str | None = None,
) -> Event:
    """按 slug / URL / ID 获取事件详情（含全部市场）。"""
    kwargs: dict = {}
    if slug:
        kwargs["slug"] = slug
    if url:
        kwargs["url"] = url
    if event_id:
        kwargs["id"] = event_id
    return client.get_event(**kwargs)


def get_market(
    client: PublicClient,
    *,
    slug: str | None = None,
    url: str | None = None,
    market_id: str | None = None,
) -> Market:
    """按 slug / URL / ID 获取单个市场。"""
    kwargs: dict = {}
    if slug:
        kwargs["slug"] = slug
    if url:
        kwargs["url"] = url
    if market_id:
        kwargs["id"] = market_id
    return client.get_market(**kwargs)


def list_markets_by_condition(
    client: PublicClient, condition_ids: str | Sequence[str]
) -> list[Market]:
    """按 condition id 批量查询市场。"""
    page = client.list_markets(condition_ids=condition_ids, page_size=100).first_page()
    return list(page.items)


def tradable_asset(market: Market, outcome: Outcome = "YES") -> TradableAsset:
    """解析市场某结果的可交易资产 ID。

    V1 (CTF) 市场使用 ``token_id``，V2 市场使用 ``position_id``。
    """
    mo = market.outcomes.yes if outcome == "YES" else market.outcomes.no
    asset_id = mo.token_id or mo.position_id
    if asset_id is None:
        raise ValueError(f"市场 {market.question!r} 的 {outcome} 结果没有可交易资产")
    return TradableAsset(
        outcome=outcome, asset_id=str(asset_id), price=mo.price, label=mo.label
    )


def both_assets(market: Market) -> dict[Outcome, TradableAsset]:
    """返回市场 YES/NO 两个方向的可交易资产。"""
    return {"YES": tradable_asset(market, "YES"), "NO": tradable_asset(market, "NO")}
