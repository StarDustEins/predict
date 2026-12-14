"""Pydantic config for the paper copy-follow runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

_WEIGHT_TOLERANCE = 1e-9


class WalletConfig(BaseModel):
    """One watched wallet. ``reference_equity_usdc`` is a floor, not a PnL guess."""

    model_config = ConfigDict(extra="forbid")

    alias: str
    address: str
    enabled: bool
    weight: float
    max_market_cap: float
    min_trigger_usd: float
    max_slippage: float
    min_entry_price: float
    max_entry_price: float
    reference_equity_usdc: float
    live: bool = False
    expanded_positions: bool = False
    fresh_only: bool = False
    fixed_order_usdc: float | None = None
    max_exposure_usdc: float | None = None


class CopyFollowConfig(BaseModel):
    """Account settings. Live sends only when a wallet is marked live and the CLI is armed."""

    model_config = ConfigDict(extra="forbid")

    execution: Literal["paper", "live"]
    total_equity_usdc: float
    cash_buffer: float
    min_order_usdc: float
    min_shares: float
    aggregate_window_sec: int
    daily_drawdown_halt: float
    max_consecutive_api_errors: int
    title_blocklist: list[str]
    wallets: list[WalletConfig]
    max_live_order_usdc: float | None = None
    paper_db: Path | None = None
    fixed_paper_usdc: float | None = None

    @model_validator(mode="after")
    def _enabled_weights_sum_to_one(self) -> CopyFollowConfig:
        total = sum(wallet.weight for wallet in self.wallets if wallet.enabled)
        if abs(total - 1.0) > _WEIGHT_TOLERANCE:
            msg = f"enabled wallet weights sum to {total}, expected 1.0"
            raise ValueError(msg)
        for wallet in self.wallets:
            target = wallet.fixed_order_usdc
            budget = wallet.max_exposure_usdc
            if target is None and budget is None:
                continue
            if (self.execution != "live" or not wallet.fresh_only or not wallet.live
                    or target is None or budget is None
                    or not self.min_order_usdc <= target <= (self.max_live_order_usdc or 0)
                    or not target <= wallet.max_market_cap * self.total_equity_usdc <= budget
                    or not budget <= self.total_equity_usdc * wallet.weight):
                raise ValueError("invalid fixed live order or exposure limits")
        if self.fixed_paper_usdc is not None:
            if (self.execution != "paper" or len(self.wallets) != 1 or not self.paper_db
                    or not self.min_order_usdc <= self.fixed_paper_usdc <= 10):
                raise ValueError("fixed paper requires one paper wallet and separate ledger")
        if self.execution == "paper":
            if any(wallet.live for wallet in self.wallets):
                msg = "paper config cannot mark a wallet live"
                raise ValueError(msg)
            return self
        cap = self.max_live_order_usdc
        if cap is None or cap <= 0 or cap > 10:
            msg = "live requires max_live_order_usdc in (0, 10]"
            raise ValueError(msg)
        if not any(wallet.enabled and wallet.live for wallet in self.wallets):
            msg = "live requires an enabled wallet with live=true"
            raise ValueError(msg)
        return self


def load_config(path: str | Path) -> CopyFollowConfig:
    """Load and validate a JSON config file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        msg = "config must be a JSON object"
        raise ValueError(msg)
    return CopyFollowConfig.model_validate(raw)
