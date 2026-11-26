"""Configuration for the Tail Certainty Sweep (尾盘确定性扫盘) strategy.

Parameters incorporate lessons from ``archive/twap-exec`` (Rust v3 engine):
- Explicit Polymarket quadratic taker fee check (strictly rejecting 5% high-fee markets like BTC 5m)
- Multi-level orderbook depth walking with ``max_depth_fraction`` and ``min_net_profit`` guardrails
- Exact ``tick_size`` and CLOB 2dp USDC / 4dp share precision alignment
- 60% capital allocation pool with single-market concentration cap and cash reserve
- Human-in-the-loop objective-source whitelist to prevent UMA oracle ambiguity disputes
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "tail_sweep"

OrderMode = Literal["fak", "fok", "limit_maker"]

DEFAULT_CATEGORIES: tuple[str, ...] = (
    "macro_econ",
    "sports_official",
    "crypto_expiry",
)


@dataclass(frozen=True, slots=True)
class TailSweepConfig:
    """Immutable configuration for scanning, filtering, sizing, and executing tail sweeps."""

    # --- 资金配比（主攻“稳”，资金占比 60%）---
    capital_allocation_pct: float = 0.60
    max_single_market_pct: float = 0.15
    max_positions_per_event: int = 2
    max_order_usdc: float = 100.0
    min_cash_reserve_usdc: float = 2.0

    # --- Gamma API 扫描节奏与时间窗口 ---
    scan_interval_secs: int = 600
    min_hours_to_expiry: float = 6.0
    max_hours_to_expiry: float = 72.0
    max_pages_per_version: int = 10
    page_size: int = 100

    # --- 买一 / 卖一价格与价差门槛（95¢ ~ 98.5¢）---
    min_price: float = 0.95
    max_price: float = 0.985
    macro_min_price: float = 0.960
    max_spread: float = 0.035

    # --- 低手续费硬过滤（严格剔除 5% 高费盘口，如 BTC 5m）---
    max_fee_rate: float = 0.02
    allowed_fee_exponents: tuple[int, ...] = (1,)

    # --- Rust v3 经验迁移：扣费净利、吃单深度与滑点控制 ---
    min_net_profit: float = 0.010
    execution_buffer: float = 0.002
    walk_max: float = 0.015
    max_depth_fraction: float = 0.50
    min_depth_usdc: float = 25.0
    min_liquidity_usdc: float = 500.0
    min_annualized_apr: float = 0.0

    # --- v2 量化优化：盘口稳定度（防 Gamma 瞬时尖峰）与加密现货肥尾定价护栏 ---
    enable_stability_filter: bool = True
    stability_lookback_hours: float = 6.0
    max_stability_range: float = 0.030
    min_dwell_hours: float = 1.0
    enable_crypto_spot_model: bool = True
    min_crypto_z_european: float = 3.5
    min_crypto_z_barrier: float = 4.2
    min_model_fair_prob: float = 0.995
    min_model_edge: float = 0.008

    # --- 下单模式与保护 ---
    order_mode: OrderMode = "fak"
    price_tick_buffer: int = 0

    # --- 客观数据源白名单 ---
    categories: tuple[str, ...] = DEFAULT_CATEGORIES
    require_resolution_source: bool = True

    # --- 账本风控（参考 Rust store.rs）---
    daily_loss_limit_usdc: float = 50.0
    max_consecutive_losses: int = 2
    cooldown_secs: int = 1800

    # --- 通知去重 ---
    alert_cooldown_secs: int = 3600
    alert_price_change_threshold: float = 0.005

    def __post_init__(self) -> None:
        if not (0.0 < self.capital_allocation_pct <= 1.0):
            raise ValueError("capital_allocation_pct 必须在 (0, 1] 之间")
        if not (0.0 < self.max_single_market_pct <= 1.0):
            raise ValueError("max_single_market_pct 必须在 (0, 1] 之间")
        if self.max_positions_per_event < 1:
            raise ValueError("max_positions_per_event 必须 >= 1")
        if self.min_hours_to_expiry <= 0.0 or self.max_hours_to_expiry <= self.min_hours_to_expiry:
            raise ValueError("必须满足 0 < min_hours_to_expiry < max_hours_to_expiry")
        if not (0.50 <= self.min_price < self.max_price < 1.0):
            raise ValueError("必须满足 0.50 <= min_price < max_price < 1.0")
        if not (self.min_price <= self.macro_min_price < self.max_price):
            raise ValueError("必须满足 min_price <= macro_min_price < max_price")
        if self.max_fee_rate < 0.0 or self.max_fee_rate >= 0.05:
            raise ValueError("max_fee_rate 必须在 [0, 0.05) 之间（严禁 5% 及以上高费市场）")
        if not (0.0 < self.max_depth_fraction <= 1.0):
            raise ValueError("max_depth_fraction 必须在 (0, 1] 之间")
        if self.min_net_profit <= 0.0:
            raise ValueError("min_net_profit 必须大于 0")
        if self.max_stability_range <= 0.0 or self.min_dwell_hours < 0.0:
            raise ValueError("稳定度参数非法：max_stability_range > 0 且 min_dwell_hours >= 0")
        if self.min_crypto_z_european < 0.0 or self.min_crypto_z_barrier < 0.0:
            raise ValueError("min_crypto_z 门槛不能为负")
        if self.scan_interval_secs < 10:
            raise ValueError("scan_interval_secs 不能小于 10 秒")
