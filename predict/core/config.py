"""配置加载：从环境变量 / .env 读取 Polymarket 凭证。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

#: 项目根目录下的 .env 文件
DEFAULT_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


@dataclass(frozen=True, slots=True)
class Settings:
    """Polymarket 交易配置。

    - ``private_key``: 签名私钥（0x...），下单等写操作必需
    - ``deposit_wallet``: 存托钱包地址（0x...），EOA 账户通常等于私钥对应地址
    - ``builder_code``: 可选的 builder 归因代码，用于手续费返佣
    """

    private_key: str | None = None
    deposit_wallet: str | None = None
    builder_code: str | None = None
    relayer_api_key: str | None = None
    relayer_api_key_address: str | None = None

    @property
    def can_trade(self) -> bool:
        """是否具备下单所需的全部凭证。"""
        return bool(self.private_key and self.deposit_wallet)

    @property
    def has_relayer(self) -> bool:
        """是否配置了 Relayer API Key（用于 gasless 赎回）。"""
        return bool(self.relayer_api_key and self.relayer_api_key_address)


def load_settings(env_file: str | os.PathLike[str] | None = None) -> Settings:
    """加载配置；默认读取项目根目录的 .env，环境变量优先。"""
    load_dotenv(dotenv_path=env_file or DEFAULT_ENV_FILE, override=False)
    return Settings(
        private_key=os.environ.get("POLYMARKET_PRIVATE_KEY"),
        deposit_wallet=os.environ.get("POLYMARKET_DEPOSIT_WALLET"),
        builder_code=os.environ.get("POLYMARKET_BUILDER_CODE"),
        relayer_api_key=os.environ.get("POLYMARKET_RELAYER_API_KEY"),
        relayer_api_key_address=os.environ.get("POLYMARKET_RELAYER_API_KEY_ADDRESS"),
    )


def require_settings(env_file: str | os.PathLike[str] | None = None) -> Settings:
    """加载配置并在缺少交易凭证时抛出可读错误。"""
    settings = load_settings(env_file)
    if not settings.can_trade:
        raise RuntimeError(
            "缺少交易凭证：请在 .env 中配置 POLYMARKET_PRIVATE_KEY 和 "
            "POLYMARKET_DEPOSIT_WALLET（参考 .env.example）"
        )
    return settings
