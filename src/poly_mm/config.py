"""Configuration models for the Buy-Only Favorite-Side Market Making strategy."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from nautilus_trader.model import InstrumentId
from nautilus_trader.trading import StrategyConfig
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrategyParams(BaseModel):
    """Pydantic v2 strategy parameters (strict schema, JSON loadable)."""

    model_config = ConfigDict(extra="forbid")

    # Market & horizon
    symbol: str = "BTC"
    interval_mins: int = Field(default=5, gt=0)
    taker_fee_theta: float = Field(default=0.05, ge=0.0, le=1.0)

    # Sizing & caps (reverse-engineered from mo-money / almach / bosona)
    clip_shares: float = Field(default=25.0, gt=0.0)
    max_net_shares: float = Field(default=100.0, gt=0.0)
    dust_shares: float = Field(default=1.0, ge=0.0)

    # Time-normalized window bounds (zero Pre-Open)
    min_open_sec: float = Field(default=8.0, ge=0.0)
    entry_cutoff_sec: float = Field(default=60.0, ge=0.0)
    entry_cutoff_pct: float = Field(default=0.80, gt=0.0, le=1.0)

    # Favorite-side quoting & FIFO protection
    entry_min_price: float = Field(default=0.53, ge=0.01, le=0.99)
    entry_max_price: float = Field(default=0.92, ge=0.01, le=0.99)
    min_fair_prob: float = Field(default=0.54, ge=0.0, le=1.0)
    maker_entry_edge: float = Field(default=0.025, ge=0.0)
    maker_add_edge: float = Field(default=0.020, ge=0.0)
    max_fair_overpay: float = Field(default=0.00, ge=-0.50, le=0.50)
    max_delta_cents_per_bp: float = Field(default=1.35, ge=0.0)
    max_pyramid_cents: float = Field(default=0.12, ge=0.0, le=1.0)
    add_cooldown_sec: float = Field(default=6.0, ge=0.0)
    lazy_requote_max_ticks: int = Field(default=1, ge=0)
    lazy_requote_max_age_sec: float = Field(default=30.0, ge=0.0)
    tick_size: float = Field(default=0.01, gt=0.0, lt=1.0)

    # Early-window inventory ramp & pullback add-throttling
    early_ramp_sec: float = Field(default=60.0, ge=0.0)
    early_ramp_max_inv_pct: float = Field(default=0.25, gt=0.0, le=1.0)
    early_ramp_override_fair_prob: float = Field(default=0.72, ge=0.0, le=1.0)
    pullback_throttle_inv_pct: float = Field(default=0.25, ge=0.0, le=1.0)
    pullback_throttle_30s_bps: float = Field(default=4.0, ge=0.0)

    # Low-latency Cancel-on-Move anti-toxic guard
    cancel_on_move_enabled: bool = True
    spot_shock_500ms_bps: float = Field(default=3.5, gt=0.0)
    spot_shock_1500ms_bps: float = Field(default=5.0, gt=0.0)
    spot_shock_3000ms_bps: float = Field(default=3.0, ge=0.0)
    activity_burst_ratio_cap: float = Field(default=1.8, ge=0.0)
    activity_burst_min_adverse_bps: float = Field(default=1.0, ge=0.0)
    cancel_min_edge: float = Field(default=0.005)
    cancel_cooldown_ms: int = Field(default=1500, ge=0)

    # Buy-Opposite Take-Profit Lock (TP_LOCK, 100% Buy-Only)
    tp_min_margin_cents: float = Field(default=0.10, ge=0.0, le=1.0)
    tp_max_opp_price: float = Field(default=0.06, ge=0.0, le=1.0)
    tp_dust_opp_price: float = Field(default=0.04, ge=0.0, le=1.0)
    tp_dust_min_margin_cents: float = Field(default=0.04, ge=0.0, le=1.0)
    tp_min_tau_sec: float = Field(default=30.0, ge=0.0)
    max_tp_cycles: int = Field(default=1, ge=1)
    post_tp_min_tau_sec: float = Field(default=240.0, ge=0.0)
    post_tp_max_price: float = Field(default=0.85, ge=0.01, le=0.99)

    # Two-Stage Synthetic Stop-Loss (Buy-Opposite + Merge)
    # Stage 1 Soft SL (Maker, gradual clip-by-clip with TWAP-BS confirmation)
    soft_sl_loss_cents: float = Field(default=0.24, ge=0.0, le=1.0)
    soft_sl_opp_price: float = Field(default=0.65, ge=0.0, le=1.0)
    soft_sl_fair_prob: float = Field(default=0.62, ge=0.0, le=1.0)
    soft_sl_clip_multiple: float = Field(default=1.0, gt=0.0)
    soft_sl_cooldown_sec: float = Field(default=5.0, ge=0.0)
    # Stage 2 Hard SL (Taker IOC/FAK)
    hard_sl_loss_cents: float = Field(default=0.34, ge=0.0, le=1.0)
    hard_sl_opp_price: float = Field(default=0.70, ge=0.0, le=1.0)
    hard_sl_fair_prob: float = Field(default=0.66, ge=0.0, le=1.0)
    taker_slip_cap: float = Field(default=0.03, ge=0.0, le=0.50)

    # Chop & Whipsaw Protection
    max_flips: int = Field(default=1, ge=0)
    post_flip_min_fair_prob: float = Field(default=0.72, ge=0.0, le=1.0)
    cross_deadband_bps: float = Field(default=5.0, ge=0.0)
    max_open_crosses: int = 4
    chop_filter_enabled: bool = False

    # 60s TWAP Settlement, Volatility & Merge thresholds
    twap_window_sec: float = Field(default=60.0, ge=0.0)
    vol_lookback_sec: float = Field(default=900.0, gt=0.0)
    vol_sample_sec: float = Field(default=15.0, gt=0.0)
    vol_iv_scale: float = Field(default=0.80, gt=0.0, le=2.0)
    default_sigma_1m_bps: float = Field(default=22.0, gt=0.0)
    min_sigma_1m_bps: float = Field(default=10.0, gt=0.0)
    max_sigma_1m_bps: float = Field(default=55.0, gt=0.0)
    sigma_ewma_alpha: float = Field(default=0.15, gt=0.0, le=1.0)
    min_merge_shares: float = Field(default=10.0, gt=0.0)
    merge_poll_sec: float = Field(default=12.0, gt=0.0)
    redeem_poll_sec: float = Field(default=300.0, gt=0.0)
    min_redeem_usdc: float = Field(default=1.50, ge=0.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> StrategyParams:
        if self.entry_min_price > self.entry_max_price:
            msg = (
                f"entry_min_price ({self.entry_min_price}) must be "
                f"<= entry_max_price ({self.entry_max_price})"
            )
            raise ValueError(msg)
        if self.min_sigma_1m_bps > self.max_sigma_1m_bps:
            msg = (
                f"min_sigma_1m_bps ({self.min_sigma_1m_bps}) must be "
                f"<= max_sigma_1m_bps ({self.max_sigma_1m_bps})"
            )
            raise ValueError(msg)
        return self

    @property
    def window_duration_sec(self) -> float:
        """Nominal market window duration in seconds."""
        return float(self.interval_mins * 60)

    def max_entry_elapsed_sec(self, duration_sec: float | None = None) -> float:
        """Latest elapsed second in the window allowed for new BUILD entries."""
        dur = self.window_duration_sec if duration_sec is None else duration_sec
        return min(dur - self.entry_cutoff_sec, dur * self.entry_cutoff_pct)


def load_params(path: str | Path) -> StrategyParams:
    """Load and validate StrategyParams from a JSON file."""
    return StrategyParams.model_validate_json(Path(path).read_text(encoding="utf-8"))


class BuyOnlyMMConfig(StrategyConfig):
    """NautilusTrader 2.0 PyO3-compatible StrategyConfig for BuyOnlyFavoriteMMStrategy."""

    spot_instrument_id: InstrumentId
    up_instrument_id: InstrumentId | None
    down_instrument_id: InstrumentId | None
    condition_id: str | None
    window_start_ns: int | None
    window_end_ns: int | None
    params: StrategyParams
    merge_callback: Callable[[str, float], None] | None

    def __new__(
        cls,
        spot_instrument_id: InstrumentId,
        up_instrument_id: InstrumentId | None = None,
        down_instrument_id: InstrumentId | None = None,
        condition_id: str | None = None,
        window_start_ns: int | None = None,
        window_end_ns: int | None = None,
        params: StrategyParams | None = None,
        merge_callback: Callable[[str, float], None] | None = None,
        **kwargs: Any,
    ) -> BuyOnlyMMConfig:
        inst = super().__new__(cls, **kwargs)
        inst.spot_instrument_id = spot_instrument_id
        inst.up_instrument_id = up_instrument_id
        inst.down_instrument_id = down_instrument_id
        inst.condition_id = condition_id
        inst.window_start_ns = window_start_ns
        inst.window_end_ns = window_end_ns
        inst.params = params if params is not None else StrategyParams()
        inst.merge_callback = merge_callback
        return inst
