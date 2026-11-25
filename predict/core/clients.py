"""Polymarket 客户端工厂：按用途创建公共 / 签名客户端（同步）。"""

from __future__ import annotations

from functools import lru_cache

from polymarket import PublicClient, SecureClient
from polymarket.auth import RelayerApiKey

from .config import Settings, load_settings


@lru_cache(maxsize=1)
def get_public_client() -> PublicClient:
    """创建公共数据客户端（行情 / 事件 / 搜索，无需凭证）。

    客户端带连接池，进程内复用同一个实例。
    """
    return PublicClient()


def create_secure_client(settings: Settings | None = None) -> SecureClient:
    """创建签名交易客户端（下单 / 撤单 / 账户数据，需要私钥）。

    每次调用创建新实例；用 ``with`` 管理生命周期::

        with create_secure_client() as client:
            client.place_limit_order(...)
    """
    s = settings or load_settings()
    if not s.can_trade:
        raise RuntimeError(
            "创建交易客户端需要 POLYMARKET_PRIVATE_KEY 与 POLYMARKET_DEPOSIT_WALLET"
        )
    api_key = (
        RelayerApiKey(key=s.relayer_api_key, address=s.relayer_api_key_address)
        if s.has_relayer and s.relayer_api_key and s.relayer_api_key_address
        else None
    )
    return SecureClient.create(
        private_key=s.private_key,
        wallet=s.deposit_wallet,
        api_key=api_key,
    )
