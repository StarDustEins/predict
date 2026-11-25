"""生成和授权 Polymarket CLOB 会话密钥。"""

from __future__ import annotations

import json
import os
from pathlib import Path

from eth_account import Account
from polymarket import RelayerApiKey, SecureClient

DEFAULT_PATH = Path(".session-key.json")


def generate(path: Path = DEFAULT_PATH) -> dict[str, str]:
    """在本机生成会话密钥并以 0600 权限保存。"""
    if path.exists():
        raise FileExistsError(f"会话密钥文件已存在: {path}，请先备份或删除后重试")
    account = Account.create()
    payload = {"address": account.address, "private_key": account.key.hex()}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    path.chmod(0o600)
    return payload


def authorize(path: Path = DEFAULT_PATH) -> object:
    """由钱包所有者授权会话公钥使用 CLOB。"""
    payload = json.loads(path.read_text(encoding="utf-8"))
    owner_key = os.environ.get("POLYMARKET_OWNER_PRIVATE_KEY")
    wallet = os.environ.get("POLYMARKET_WALLET_ADDRESS")
    relayer_key = os.environ.get("POLYMARKET_RELAYER_API_KEY")
    relayer_address = os.environ.get("POLYMARKET_RELAYER_API_KEY_ADDRESS")
    missing = [
        name for name, value in {
            "POLYMARKET_OWNER_PRIVATE_KEY": owner_key,
            "POLYMARKET_WALLET_ADDRESS": wallet,
            "POLYMARKET_RELAYER_API_KEY": relayer_key,
            "POLYMARKET_RELAYER_API_KEY_ADDRESS": relayer_address,
        }.items() if not value
    ]
    if missing:
        raise ValueError("授权会话密钥缺少本地配置: " + ", ".join(missing))
    with SecureClient.create(
        private_key=owner_key,
        wallet=wallet,
        api_key=RelayerApiKey(key=relayer_key, address=relayer_address),
    ) as client:
        return client.authorize_session_key(
            address=payload["address"], scopes=["CLOB"],
        )
