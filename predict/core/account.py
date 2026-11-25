"""账户接口：持仓、成交、资金、授权状态。"""

from __future__ import annotations

from decimal import Decimal
from typing import Literal

from polymarket import Position, PublicClient, SecureClient, Trade

from .clients import create_secure_client, get_public_client
from .config import Settings

LiteralAssetType = Literal["COLLATERAL", "CONDITIONAL", "CONDITIONAL-V2"]


def list_positions(
    client: PublicClient | SecureClient | None = None,
    *,
    wallet: str | None = None,
) -> list[Position]:
    """列出账户持仓。public 客户端需传 wallet；secure 客户端默认为自己。"""
    client = client or get_public_client()
    return list(client.list_positions(user=wallet, page_size=100).iter_items())


def position_for(
    client: PublicClient | SecureClient,
    condition_id: str,
    *,
    wallet: str | None = None,
) -> Position | None:
    """查找某市场（condition id）的持仓，无持仓返回 None。"""
    positions = client.list_positions(user=wallet, condition_id=condition_id)
    for pos in positions.iter_items():
        return pos
    return None


def list_trades(
    client: SecureClient,
    *,
    market: str | None = None,
    asset_id: str | None = None,
) -> list[Trade]:
    """账户成交记录，可按市场 / 资产过滤。"""
    paginator = client.list_account_trades(market=market, asset_id=asset_id)
    return list(paginator.iter_items())


def get_balance_allowance(
    client: SecureClient,
    asset_type: LiteralAssetType = "COLLATERAL",
    *,
    asset_id: str | None = None,
):
    """查询可交易余额与授权额度。asset_type: COLLATERAL / CONDITIONAL / CONDITIONAL-V2。"""
    kwargs: dict = {"asset_type": asset_type}
    if asset_id:
        kwargs["asset_id"] = asset_id
    return client.get_balance_allowance(**kwargs)


def portfolio_value(
    client: PublicClient | SecureClient | None = None,
    *,
    wallet: str | None = None,
) -> Decimal:
    """账户当前投资组合估值。"""
    client = client or get_public_client()
    value = client.get_portfolio_value(user=wallet)
    return value.value


def trading_approvals_state(
    client: SecureClient,
) -> str:
    """检查钱包的链上授权状态，返回缺失授权的说明。"""
    state = client.get_trading_approvals_state()
    return state.status if hasattr(state, "status") else str(state)

__all__ = [
    "Settings",
    "create_secure_client",
    "get_balance_allowance",
    "list_positions",
    "list_trades",
    "portfolio_value",
    "position_for",
    "trading_approvals_state",
]
