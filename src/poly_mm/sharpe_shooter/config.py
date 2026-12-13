"""Configuration model for the standalone @sharpe-shooter Split + Sell-Only Maker engine."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class SharpeShooterConfig:
    """Complete configuration for the @sharpe-shooter BTC 5m live/dry-run engine."""

    # Market specification
    symbol: str = "BTC"
    binance_symbol: str = "btcusdt"
    slug_prefix: str = "btc-updown-5m-"
    interval_sec: int = 300
    twap_window_sec: int = 60

    # Capital & hard risk limits
    split_usdc: float = 5.0
    max_risk_pct: float = 0.15
    # When None, defaults to split_usdc * max_risk_pct.
    # For $5 canary (min_order_shares=5.0), set explicitly to 5.0 so 5-share quotes work.
    max_window_loss_usdc: float | None = 5.0
    # When enabled, cap both per-market and total outstanding principal.
    capital_limit_usdc: float | None = None
    paired_only: bool = False
    min_pair_proceeds: float = 1.02
    settlement_only: bool = False
    quote_shares: float = 5.0
    min_order_shares: float = 5.0
    max_concurrent_splits: int = 2
    min_free_usdc_reserve: float = 2.0
    max_daily_loss_usdc: float = 15.0
    max_consecutive_errors: int = 8

    # Window lifecycle timing (seconds relative to window_start `ws`)
    split_lead_sec: float = 290.0  # Split ~290s before open (matching @sharpe-shooter's -298s)
    preopen_start_sec: float = -60.0  # Quote pre-open only once opening 60s TWAP starts
    intraday_start_sec: float = 5.0  # Skip 0..4s open toxicity cliff
    low_wing_cutoff_sec: float = 210.0  # Stop low_flb quoting in final 90s (high-Gamma endgame)
    intraday_cutoff_sec: float = 290.0  # Pull all resting quotes 10s before settlement
    redeem_delay_sec: float = 40.0  # Auto-redeem ~40s after window close
    redeem_retry_sec: float = 25.0

    # Full-wing quoting bands (exact @sharpe-shooter full-wing DNA)
    preopen_enabled: bool = True
    preopen_min_price: float = 0.40
    preopen_max_price: float = 0.70
    preopen_min_edge_cents: float = 1.0
    # Max net single-side shares sold during preopen (0 = disabled). Prevents one-sided runaway.
    preopen_max_imbalance_shares: float = 0.0

    low_wing_enabled: bool = True
    low_min_price: float = 0.01
    low_max_price: float = 0.30
    low_min_edge_cents: float = 1.0

    high_wing_enabled: bool = True
    high_min_price: float = 0.95
    high_max_price: float = 0.99
    high_min_edge_cents: float = 1.0

    # Orderbook anchoring & toxic-flow protection
    tick_size: float = 0.01
    ask_offset_ticks: int = 0  # 0 = join BestAsk (post-only)
    max_behind_best_ask_cents: float = 3.0
    max_book_spread: float = 0.06
    fair_breach_cancel_cents: float = 0.5  # Cancel immediately if fair > resting_ask - 0.5c
    fair_jump_window_sec: float = 2.0
    fair_jump_cancel_cents: float = 1.5  # Gamma-aware: cancel if adverse 2s fair jump >= 1.5c
    spot_shock_window_sec: float = 2.0
    spot_shock_cancel_bps: float = 2.5  # Cancel immediately if adverse 2s BTC spot move >= 2.5bp
    cancel_cooldown_sec: float = 2.0
    min_requote_interval_ms: int = 250
    reprice_hysteresis_ticks: int = 1
    reprice_min_age_sec: float = 0.0  # Minimum resting age before voluntary book-follow reprice
    stale_book_sec: float = 5.0
    stale_spot_sec: float = 5.0

    # Volatility model (causal 15m realized vol)
    vol_lookback_sec: int = 900
    vol_scale: float = 1.0
    default_sigma_per_sqrt_sec: float = 0.00012
    min_sigma_per_sqrt_sec: float = 0.00005
    max_sigma_per_sqrt_sec: float = 0.00100

    # Latency probing & high-latency auto-pause guard
    latency_guard_enabled: bool = True
    latency_probe_interval_sec: float = 10.0
    latency_pause_clob_ms: float = 120.0
    latency_resume_clob_ms: float = 80.0
    latency_pause_cancel_ms: float = 250.0
    latency_pause_place_ms: float = 450.0
    latency_spike_exec_ms: float = 800.0
    latency_spike_pause_sec: float = 20.0
    latency_pause_consecutive_bad: int = 2
    latency_resume_consecutive_ok: int = 3
    latency_pause_min_sec: float = 30.0

    # Telegram notifications (PnL-only by default)
    tg_pnl_only: bool = True
    tg_timezone_offset_hours: int = 8

    # Runtime & persistence
    data_dir: str = "data/live/sharpe_shooter"
    env_file: str = ".env"
    builder_code: str = ""
    dry_run: bool = False
    check_geoblock: bool = True
    verify_approvals_on_start: bool = True
    order_reconcile_sec: float = 2.0
    heartbeat_log_sec: float = 30.0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def effective_max_window_loss_usdc(self) -> float:
        if self.capital_limit_usdc is not None:
            return min(
                self.split_usdc * self.max_risk_pct,
                self.split_usdc if self.max_window_loss_usdc is None else self.max_window_loss_usdc,
            )
        if self.max_window_loss_usdc is not None:
            return min(float(self.max_window_loss_usdc), float(self.split_usdc))
        return float(self.split_usdc) * float(self.max_risk_pct)

    def validate(self) -> None:
        if self.capital_limit_usdc is not None:
            if not (0 < self.split_usdc <= self.capital_limit_usdc <= 10):
                raise ValueError("capital limit must cover split and be at most 10 USDC")
            if not (0 < self.max_risk_pct <= 1 and self.max_daily_loss_usdc > 0):
                raise ValueError("invalid risk budget")
        if self.paired_only and not (
            1 <= self.min_pair_proceeds < 2 and self.quote_shares == self.min_order_shares
        ):
            raise ValueError("paired mode requires one minimum lot and nonnegative paired margin")
        if self.split_usdc < 1.0:
            raise ValueError(f"split_usdc must be >= 1.0, got {self.split_usdc}")
        if self.min_order_shares < 5.0:
            raise ValueError(
                f"Polymarket min_order_shares must be >= 5.0, got {self.min_order_shares}"
            )
        if self.quote_shares < self.min_order_shares:
            raise ValueError(
                f"quote_shares ({self.quote_shares}) < min_order_shares ({self.min_order_shares})"
            )
        if self.split_usdc < self.min_order_shares:
            raise ValueError(
                f"split_usdc ({self.split_usdc}) must be >= min_order_shares "
                f"({self.min_order_shares}) "
                "so split inventory can cover at least one Polymarket minimum order"
            )
        if self.effective_max_window_loss_usdc <= 0:
            raise ValueError("effective_max_window_loss_usdc must be > 0")
        if self.interval_sec <= 0 or self.twap_window_sec <= 0:
            raise ValueError("interval_sec and twap_window_sec must be > 0")
        if not (0.0 < self.tick_size <= 0.1):
            raise ValueError(f"invalid tick_size: {self.tick_size}")

    @classmethod
    def from_json(cls, path: str | Path) -> SharpeShooterConfig:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        known = set(cls.__dataclass_fields__.keys()) - {"extra"}
        kwargs = {k: v for k, v in raw.items() if k in known}
        extra = {k: v for k, v in raw.items() if k not in known}
        cfg = cls(**kwargs, extra=extra)
        cfg.validate()
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
