"""Configuration models for the Buy-Only Favorite-Side Market Making strategy."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from nautilus_trader.model import InstrumentId
from nautilus_trader.trading import StrategyConfig
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ShadowTakerPolicy(BaseModel):
    """Optional per-slot execution and cash limits for simulated taker entries."""

    model_config = ConfigDict(extra="forbid")

    latency_ms: int = Field(ge=0)
    allow_partial_below_min: bool = False
    max_order_pct: float = Field(gt=0, le=1)
    max_daily_loss_pct: float = Field(gt=0, le=1)
    max_drawdown_pct: float = Field(gt=0, le=1)


class StrategyParams(BaseModel):
    """Pydantic v2 strategy parameters (strict schema, JSON loadable)."""

    model_config = ConfigDict(extra="forbid")

    # Market & horizon
    symbol: str = "BTC"
    interval_mins: int = Field(default=5, gt=0)
    strategy_type: Literal[
        "favorite_mm",
        "mtf_sniper",
        "pure_poly",
        "btc_1h_har_mr",
        "btc_5m_preopen_mr",
        "twap_endgame",
        "almach_btc5m",
        "convex_reversal",
        "convex_ask495",
        "regime_mm",
        "regime_mm_v2",
        "apex_alpha",
        "multi_horizon_15m",
    ] = "favorite_mm"
    pure_poly: dict[str, Any] | None = None
    har_mr_1h: dict[str, Any] | None = None
    preopen_mr_5m: dict[str, Any] | None = None
    twap_endgame: dict[str, Any] | None = None
    almach_btc5m: dict[str, Any] | None = None
    convex_reversal: dict[str, Any] | None = None
    regime_mm: dict[str, Any] | None = None
    regime_mm_v2: dict[str, Any] | None = None
    apex_alpha: dict[str, Any] | None = None
    multi_horizon_15m: dict[str, Any] | None = None
    strategy_label: str | None = None
    allocated_budget_usdc: float | None = Field(default=None, gt=0.0)
    allocated_budget_pct: float | None = Field(default=None, gt=0.0, le=1.0)
    taker_fee_theta: float = Field(default=0.05, ge=0.0, le=1.0)

    # Sizing & caps (reverse-engineered from mo-money / almach / bosona)
    clip_shares: float = Field(default=25.0, gt=0.0)
    max_net_shares: float = Field(default=100.0, gt=0.0)
    dust_shares: float = Field(default=1.0, ge=0.0)
    min_order_shares: float = Field(default=0.0, ge=0.0)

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
    high_fair_prob_thresh: float = Field(default=0.0, ge=0.0, le=0.99)
    high_fair_max_overpay: float = Field(default=-0.005, ge=-0.50, le=0.50)
    max_delta_cents_per_bp: float = Field(default=1.35, ge=0.0)
    max_pyramid_cents: float = Field(default=0.12, ge=0.0, le=1.0)
    add_cooldown_sec: float = Field(default=6.0, ge=0.0)
    lazy_requote_max_ticks: int = Field(default=1, ge=0)
    lazy_requote_max_age_sec: float = Field(default=30.0, ge=0.0)
    min_order_rest_sec: float = Field(default=0.0, ge=0.0, le=30.0)
    keep_cheap_resting_bid: bool = False
    tick_size: float = Field(default=0.01, gt=0.0, lt=1.0)

    # Early-window inventory ramp & pullback add-throttling
    early_ramp_sec: float = Field(default=60.0, ge=0.0)
    early_ramp_max_inv_pct: float = Field(default=0.25, gt=0.0, le=1.0)
    early_ramp_override_fair_prob: float = Field(default=0.72, ge=0.0, le=1.0)
    # Early-window conviction floor (opt-in; 0.0 = disabled)
    early_min_fair_sec: float = Field(default=0.0, ge=0.0)
    early_min_fair_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    pullback_throttle_inv_pct: float = Field(default=0.25, ge=0.0, le=1.0)
    pullback_throttle_30s_bps: float = Field(default=4.0, ge=0.0)
    # Anti-falling-knife 30s signed momentum floor for all BUILD/ADD entries (None = disabled)
    entry_min_signed_30s_bps: float | None = Field(default=None, ge=-100.0, le=100.0)
    # Submit-vs-cancel hysteresis deadband on entry_min_signed_30s_bps (opt-in; 0.0 = disabled)
    entry_signed_30s_cancel_hyst_bps: float = Field(default=0.0, ge=0.0, le=50.0)
    # Submit-only 30s signed momentum floor for Clip #2+ adds after full Clip #1 (None = disabled)
    add_min_signed_30s_bps: float | None = Field(default=None, ge=-100.0, le=100.0)
    # Favorable 10s vertical-spike anti-chase cap for BUILD (0.0 = disabled)
    entry_max_fav_10s_bps: float = Field(default=0.0, ge=0.0, le=200.0)

    # Low-latency Cancel-on-Move anti-toxic guard
    cancel_on_move_enabled: bool = True
    spot_shock_pre_submit_guard: bool = False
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
    # Notional-gated IOC taker dust TP_LOCK (opt-in; 0.0 = disabled)
    tp_taker_max_ask: float = Field(default=0.0, ge=0.0, le=0.25)
    tp_taker_min_notional_usdc: float = Field(default=1.02, ge=0.0)
    # Opt-in EV-gated TP_LOCK guard (consumed by state_machine)
    tp_require_ev_positive: bool = False
    tp_ev_min_edge_cents: float = Field(default=0.005, ge=0.0, le=0.20)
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
    vol_fast_lookback_sec: float = Field(default=0.0, ge=0.0, le=86400.0)
    vol_sample_sec: float = Field(default=15.0, gt=0.0)
    vol_iv_scale: float = Field(default=0.80, gt=0.0, le=2.0)
    default_sigma_1m_bps: float = Field(default=22.0, gt=0.0)
    min_sigma_1m_bps: float = Field(default=10.0, gt=0.0)
    max_sigma_1m_bps: float = Field(default=55.0, gt=0.0)
    sigma_ewma_alpha: float = Field(default=0.15, gt=0.0, le=1.0)
    min_merge_shares: float = Field(default=10.0, gt=0.0)
    merge_poll_sec: float = Field(default=12.0, gt=0.0)
    merge_settle_debounce_sec: float = Field(default=2.5, ge=0.0, le=30.0)
    redeem_poll_sec: float = Field(default=300.0, gt=0.0)
    redeem_grace_sec: float = Field(default=120.0, ge=0.0, le=600.0)
    min_redeem_usdc: float = Field(default=1.50, ge=0.0)

    # Live Capital Protection Circuit Breakers (0.0 = disabled)
    min_free_balance_usdc: float = Field(default=0.0, ge=0.0)
    max_session_loss_usdc: float = Field(default=0.0, ge=0.0)

    # Dynamic Fractional-Kelly & Buffett CPPI Compounding Sizer (opt-in; default disabled)
    dynamic_sizing_enabled: bool = False
    dynamic_max_risk_pct: float = Field(default=0.10, gt=0.0, le=0.50)
    dynamic_alpha_high_eq_pct: float = Field(default=0.0, ge=0.0, le=0.50)
    dynamic_alpha_taper_start_usdc: float = Field(default=250.0, gt=0.0)
    dynamic_alpha_taper_end_usdc: float = Field(default=500.0, gt=0.0)
    dynamic_clip_ratio: float = Field(default=0.50, gt=0.0, le=1.0)
    dynamic_ref_entry_price: float = Field(default=0.674, ge=0.50, le=0.95)
    dynamic_min_clip_shares: float = Field(default=5.0, gt=0.0)
    dynamic_max_clip_shares: float = Field(default=75.0, gt=0.0)
    dynamic_max_net_shares_cap: float = Field(default=150.0, gt=0.0)
    dynamic_share_step: float = Field(default=1.0, gt=0.0)
    # 3-Tier CPPI Asymmetric Drawdown Brake (from HWM; 0.0 = tier disabled)
    dynamic_dd_brake_1_pct: float = Field(default=0.08, ge=0.0, lt=1.0)
    dynamic_dd_brake_1_mult: float = Field(default=0.70, gt=0.0, le=1.0)
    dynamic_dd_brake_2_pct: float = Field(default=0.14, ge=0.0, lt=1.0)
    dynamic_dd_brake_2_mult: float = Field(default=0.45, gt=0.0, le=1.0)
    dynamic_dd_brake_3_pct: float = Field(default=0.20, ge=0.0, lt=1.0)
    dynamic_dd_brake_3_mult: float = Field(default=0.25, gt=0.0, le=1.0)
    # 2-Tier Causal Volatility Throttle (sigma_1m_bps; 0.0 = tier disabled)
    dynamic_vol_throttle_1_bps: float = Field(default=28.0, ge=0.0, le=200.0)
    dynamic_vol_throttle_1_mult: float = Field(default=0.60, gt=0.0, le=1.0)
    dynamic_vol_throttle_2_bps: float = Field(default=38.0, ge=0.0, le=200.0)
    dynamic_vol_throttle_2_mult: float = Field(default=0.40, gt=0.0, le=1.0)
    # Profit-Ratchet Reserve & Catastrophe Stop (0.0 = off; BUILD only)
    dynamic_min_free_reserve_pct: float = Field(default=0.25, ge=0.0, lt=0.90)
    dynamic_max_drawdown_stop_pct: float = Field(default=0.35, ge=0.0, lt=0.95)
    # Paper / Backtest Compounding Start Bankroll
    paper_initial_bankroll_usdc: float = Field(default=100.0, gt=0.0)

    # Multi-Timeframe Causal MA Regime & Timing System (opt-in; default disabled)
    ma_enabled: bool = False
    ma_max_bars: int = Field(default=300, ge=50, le=1000)
    ma_atr_period: int = Field(default=14, ge=2, le=100)
    ma_min_warmup_1m_bars: int = Field(default=20, ge=5, le=300)
    ma_wall_specs: tuple[str, ...] = (
        "5m_ema50",
        "15m_ema20",
        "5m_sma99",
        "5m_sma220",
        "15m_sma99",
        "15m_sma220",
        "1h_sma99",
        "1h_sma220",
        "1h_sma200",
        "1h_sma250",
    )

    # Module 1 (A4b): HTF MA Wall-Rejection SL Tightening (0.0 = off)
    ma_wall_sl_touch_atr: float = Field(default=0.60, ge=0.0, le=10.0)
    ma_wall_sl_tighten: float = Field(default=0.00, ge=0.0, le=0.25)

    # Module 2 (A4a): Open-Air & Support-Bounce Tailwind (0.0 = off)
    ma_open_air_atr: float = Field(default=1.25, ge=0.0, le=20.0)
    ma_tailwind_support_atr: float = Field(default=0.40, ge=0.0, le=10.0)
    ma_tailwind_overpay_bonus: float = Field(default=0.00, ge=0.0, le=0.03)
    ma_flip_require_open_air: bool = False

    # Module 3 (A1b/A1a/A1c): Structural S/R Wall Guard & Soft Penalty (0.0 = off)
    ma_wall_block_atr: float = Field(default=0.0, ge=0.0, le=10.0)
    ma_wall_confluence_min_count: int = Field(default=2, ge=2, le=20)
    ma_wall_confluence_block_atr: float = Field(default=0.0, ge=0.0, le=10.0)
    ma_wall_confluence_band_atr: float = Field(default=0.50, gt=0.0, le=5.0)
    ma_wall_caution_atr: float = Field(default=0.60, ge=0.0, le=10.0)
    ma_caution_overpay_penalty: float = Field(default=0.00, ge=0.0, le=0.10)
    ma_wall_caution_cap_single_clip: bool = False

    # Module 4 (A2): Vol-Gated MA5 Overextension Guard (0.0 = off)
    ma_stretch_period: int = Field(default=5, ge=2, le=50)
    ma_stretch_kind: Literal["sma", "ema"] = "sma"
    ma5_1m_max_stretch_atr: float = Field(default=0.0, ge=0.0, le=15.0)
    ma5_5m_max_stretch_atr: float = Field(default=0.0, ge=0.0, le=15.0)
    ma5_5m_max_counter_trend_atr: float = Field(default=0.0, ge=0.0, le=15.0)
    ma5_stretch_min_sigma_1m_bps: float = Field(default=15.0, ge=0.0, le=200.0)

    # Module 5 (A3): Closed-Bar 15m MA Chop / Hugging Filter (disabled by default)
    ma_chop_enabled: bool = False
    ma_chop_lookback_bars: int = Field(default=15, ge=5, le=60)
    ma_chop_ribbon_width_atr: float = Field(default=0.75, gt=0.0, le=10.0)
    ma_chop_anchor_dist_atr: float = Field(default=0.50, gt=0.0, le=10.0)
    ma_chop_min_crosses: int = Field(default=3, ge=1, le=30)
    ma_chop_max_range_ratio: float = Field(default=1.10, gt=0.0, le=10.0)

    # Module 5b: Causal 1m MA Ribbon Cross-Pinch No-Trade Zone (0.0 = off)
    ma_cross_pinch_ribbon_atr: float = Field(default=0.0, ge=0.0, le=5.0)
    ma_cross_pinch_anchor_atr: float = Field(default=0.0, ge=0.0, le=5.0)
    ma_cross_pinch_max_fair_prob: float = Field(default=0.78, ge=0.0, le=1.0)

    # Historical Binance REST warmup settings
    ma_warmup_limit: int = Field(default=300, ge=50, le=1000)
    ma_warmup_timeout_sec: float = Field(default=5.0, gt=0.0, le=30.0)

    # Intraday Session Regime Scheduler (opt-in; UTC-based, default disabled)
    session_regime_enabled: bool = False
    session_night_utc_hours: tuple[int, ...] = (13, 14, 15, 16)
    session_night_risk_mult: float = Field(default=0.50, gt=0.0, le=1.0)
    session_late_night_risk_mult: float = Field(default=1.0, gt=0.0, le=1.0)
    session_night_min_sigma_1m_bps: float = Field(default=0.0, ge=0.0, le=100.0)
    session_night_overpay_adjust: float = Field(default=0.0, ge=-0.10, le=0.05)
    session_night_min_eth_rel_bps: float | None = Field(default=None, ge=-50.0, le=50.0)
    session_pause_utc_ranges: tuple[tuple[int, int], ...] = ()

    # Real-Time Cross-Asset Confirmation (e.g. ETH vs BTC, opt-in; default disabled)
    cross_asset_enabled: bool = False
    cross_asset_symbol: str = "ETH"
    cross_asset_lookback_sec: float = Field(default=60.0, gt=0.0, le=300.0)
    cross_asset_max_stale_ms: int = Field(default=5000, ge=500, le=60000)
    cross_asset_block_opposite: bool = True
    cross_asset_opposite_deadband_bps: float = Field(default=0.5, ge=0.0, le=20.0)
    cross_asset_min_rel_bps: float | None = Field(default=None, ge=-50.0, le=50.0)
    cross_asset_cancel_hyst_bps: float = Field(default=1.5, ge=0.0, le=20.0)
    cross_asset_fail_closed: bool = False

    # Live High-Frequency Telemetry Recording (opt-in; non-blocking PG ledger)
    record_market_tape: bool = False
    record_market_tape_interval_ms: int = Field(default=1000, ge=200, le=60000)

    # Causal Volatility x Reversal Chop Regime Strategy (opt-in; default disabled)
    chop_regime_enabled: bool = False
    chop_lookback_bars: int = Field(default=30, ge=5, le=60)
    chop_min_bars: int = Field(default=10, ge=5, le=60)
    chop_wick_ratio_thresh: float = Field(default=1.65, ge=1.0, le=5.0)
    chop_dead_rv_max_bps: float = Field(default=6.0, ge=0.0, le=50.0)
    chop_calm_rv_max_bps: float = Field(default=4.5, ge=0.0, le=50.0)
    chop_dead_pause_build: bool = True
    chop_dead_risk_mult: float = Field(default=0.50, gt=0.0, le=1.0)
    chop_dead_overpay_adjust: float = Field(default=-0.015, ge=-0.10, le=0.05)
    chop_wide_risk_mult: float = Field(default=1.0, gt=0.0, le=1.0)
    chop_wide_overpay_adjust: float = Field(default=0.0, ge=-0.10, le=0.05)
    chop_wide_min_open_sec: float = Field(default=0.0, ge=0.0, le=240.0)
    chop_wide_block_eth_opposite: bool = True
    chop_wide_min_eth_rel_bps: float | None = Field(default=None, ge=-50.0, le=50.0)
    chop_calm_risk_mult: float = Field(default=1.0, gt=0.0, le=1.0)
    chop_calm_overpay_adjust: float = Field(default=0.0, ge=-0.10, le=0.05)
    chop_use_parkinson_vol_floor: bool = False
    chop_regime_fail_closed: bool = False

    # Multi-Timeframe Trend + Settlement-Countdown Sniper (strategy_type == "mtf_sniper")
    sniper_tf_weights_1m_5m_15m_1h: tuple[float, float, float, float] = (
        0.10,
        0.20,
        0.35,
        0.35,
    )
    sniper_macro_trend_min: float = Field(default=0.25, ge=0.0, le=1.0)
    sniper_max_trend_prob_shift: float = Field(default=0.05, ge=0.0, le=0.20)
    sniper_trend_drift_z_scale: float = Field(default=0.22, ge=0.0, le=2.0)
    sniper_dip_enabled: bool = True
    sniper_dip_min_open_sec: float = Field(default=60.0, ge=0.0)
    sniper_dip_min_tau_sec: float = Field(default=150.0, ge=0.0)
    sniper_dip_min_z: float = Field(default=0.80, ge=0.0, le=10.0)
    sniper_dip_min_price: float = Field(default=0.25, ge=0.02, le=0.95)
    sniper_dip_max_price: float = Field(default=0.72, ge=0.05, le=0.98)
    sniper_dip_min_maker_ev: float = Field(default=0.045, ge=0.0, le=0.50)
    sniper_dip_min_taker_ev: float = Field(default=0.065, ge=0.0, le=0.50)
    sniper_settle_enabled: bool = True
    sniper_settle_max_tau_sec: float = Field(default=180.0, ge=1.0)
    sniper_settle_min_tau_sec: float = Field(default=8.0, ge=1.0)
    sniper_settle_maker_min_tau_sec: float = Field(default=22.0, ge=1.0)
    sniper_settle_min_fair_prob: float = Field(default=0.78, ge=0.50, le=0.99)
    sniper_settle_min_price: float = Field(default=0.55, ge=0.05, le=0.98)
    sniper_settle_max_price: float = Field(default=0.93, ge=0.10, le=0.99)
    sniper_settle_min_maker_ev: float = Field(default=0.030, ge=0.0, le=0.50)
    sniper_settle_min_taker_ev: float = Field(default=0.035, ge=0.0, le=0.50)
    sniper_settle_max_adverse_1m_bps: float = Field(default=10.0, ge=0.0, le=200.0)
    sniper_htf_boundary_ev_discount: float = Field(default=0.005, ge=0.0, le=0.05)
    sniper_allow_maker: bool = True
    sniper_allow_taker: bool = True
    sniper_max_entries_per_window: int = Field(default=2, ge=1, le=10)
    sniper_entry_cooldown_sec: float = Field(default=15.0, ge=0.0)
    sniper_kelly_ref_fraction: float = Field(default=0.18, gt=0.0, le=1.0)
    sniper_min_clip_scale: float = Field(default=0.50, gt=0.0, le=1.0)
    sniper_enable_stop_loss: bool = False

    # Telegram Notification Switches (set False to suppress detail alerts for summary-only mode)
    tg_notify_fills: bool = True
    tg_notify_settlements: bool = True
    tg_notify_circuit_breakers: bool = True
    # Risk circuit-breaker handling: hot-demote live strategy to in-process Shadow Paper
    # instead of halting strategy execution when drawdown stop or hard session loss trips.
    demote_to_paper_on_circuit_breaker: bool = True

    @field_validator("symbol", "cross_asset_symbol", mode="before")
    @classmethod
    def _normalize_symbol(cls, v: Any) -> Any:
        if isinstance(v, str):
            cleaned = v.strip().upper().removesuffix("USDT")
            if not cleaned:
                msg = "symbol must be a non-empty string"
                raise ValueError(msg)
            return cleaned
        return v

    @model_validator(mode="before")
    @classmethod
    def _ask495_defaults(cls, values: Any) -> Any:
        if not isinstance(values, dict) or values.get("strategy_type") != "convex_ask495":
            return values
        return {
            "interval_mins": 15,
            "entry_min_price": 0.18,
            "entry_max_price": 0.495,
            "min_open_sec": 135.0,
            "entry_cutoff_sec": 135.0,
            "entry_cutoff_pct": 0.85,
            "clip_shares": 10.0,
            "max_net_shares": 10.0,
            "min_order_shares": 5.0,
            "taker_slip_cap": 0.02,
            **values,
        }

    @model_validator(mode="after")
    def _validate_bounds(self) -> StrategyParams:
        if self.strategy_type == "convex_ask495":
            block = self.convex_reversal or {}
            if (
                self.symbol != "BTC" or self.interval_mins != 15
                or block.get("interval_mins", 15) != 15
            ):
                raise ValueError("convex_ask495 requires BTC 15m")
            if self.entry_max_price != 0.495 or block.get("entry_max_price", 0.495) != 0.495:
                raise ValueError("convex_ask495 requires entry_max_price=0.495")
            # 独立纸盘和注册策略都从此处取得同一组反转参数。
            self.convex_reversal = {
                "min_impulse_bps": 3.5,
                "min_taker_ev": 0.06,
                **block,
                "entry_max_price": self.entry_max_price,
            }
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
        spec_re = re.compile(r"^(1m|5m|15m|1h)_(sma|ema)(\d+)$")
        for spec in self.ma_wall_specs:
            match = spec_re.fullmatch(spec)
            if match is None:
                msg = (
                    f"Invalid ma_wall_specs entry {spec!r}: expected "
                    f"'<1m|5m|15m|1h>_<sma|ema><period>'"
                )
                raise ValueError(msg)
            period = int(match.group(3))
            if period < 2 or period > self.ma_max_bars:
                msg = (
                    f"Invalid period {period} in ma_wall_specs entry {spec!r}: "
                    f"must satisfy 2 <= period <= ma_max_bars ({self.ma_max_bars})"
                )
                raise ValueError(msg)
        if self.ma_stretch_period > self.ma_max_bars:
            msg = (
                f"ma_stretch_period ({self.ma_stretch_period}) must be "
                f"<= ma_max_bars ({self.ma_max_bars})"
            )
            raise ValueError(msg)
        if (
            self.ma_wall_caution_atr > 0.0
            and self.ma_wall_caution_atr < self.ma_wall_block_atr
        ):
            msg = (
                f"ma_wall_caution_atr ({self.ma_wall_caution_atr}) must be 0.0 or "
                f">= ma_wall_block_atr ({self.ma_wall_block_atr})"
            )
            raise ValueError(msg)
        if (
            self.ma_wall_confluence_block_atr > 0.0
            and self.ma_wall_confluence_block_atr < self.ma_wall_block_atr
        ):
            msg = (
                f"ma_wall_confluence_block_atr ({self.ma_wall_confluence_block_atr}) must be 0.0 "
                f"or >= ma_wall_block_atr ({self.ma_wall_block_atr})"
            )
            raise ValueError(msg)
        if self.dynamic_min_clip_shares > self.dynamic_max_clip_shares:
            msg = (
                f"dynamic_min_clip_shares ({self.dynamic_min_clip_shares}) must be "
                f"<= dynamic_max_clip_shares ({self.dynamic_max_clip_shares})"
            )
            raise ValueError(msg)
        if self.dynamic_max_clip_shares > self.dynamic_max_net_shares_cap:
            msg = (
                f"dynamic_max_clip_shares ({self.dynamic_max_clip_shares}) must be "
                f"<= dynamic_max_net_shares_cap ({self.dynamic_max_net_shares_cap})"
            )
            raise ValueError(msg)
        if (
            self.dynamic_sizing_enabled
            and self.min_order_shares > 0.0
            and self.dynamic_max_clip_shares < self.min_order_shares
        ):
            msg = (
                f"dynamic_max_clip_shares ({self.dynamic_max_clip_shares}) must be "
                f">= min_order_shares ({self.min_order_shares}) when dynamic_sizing_enabled=True"
            )
            raise ValueError(msg)
        if (
            self.dynamic_dd_brake_1_pct > 0.0
            and self.dynamic_dd_brake_2_pct > 0.0
            and self.dynamic_dd_brake_2_pct < self.dynamic_dd_brake_1_pct
        ):
            msg = (
                f"dynamic_dd_brake_2_pct ({self.dynamic_dd_brake_2_pct}) must be "
                f">= dynamic_dd_brake_1_pct ({self.dynamic_dd_brake_1_pct})"
            )
            raise ValueError(msg)
        if (
            self.dynamic_dd_brake_2_pct > 0.0
            and self.dynamic_dd_brake_3_pct > 0.0
            and self.dynamic_dd_brake_3_pct < self.dynamic_dd_brake_2_pct
        ):
            msg = (
                f"dynamic_dd_brake_3_pct ({self.dynamic_dd_brake_3_pct}) must be "
                f">= dynamic_dd_brake_2_pct ({self.dynamic_dd_brake_2_pct})"
            )
            raise ValueError(msg)
        if (
            self.dynamic_dd_brake_1_pct > 0.0
            and self.dynamic_dd_brake_3_pct > 0.0
            and self.dynamic_dd_brake_3_pct < self.dynamic_dd_brake_1_pct
        ):
            msg = (
                f"dynamic_dd_brake_3_pct ({self.dynamic_dd_brake_3_pct}) must be "
                f">= dynamic_dd_brake_1_pct ({self.dynamic_dd_brake_1_pct})"
            )
            raise ValueError(msg)
        if self.dynamic_dd_brake_2_mult > self.dynamic_dd_brake_1_mult:
            msg = (
                f"dynamic_dd_brake_2_mult ({self.dynamic_dd_brake_2_mult}) must be "
                f"<= dynamic_dd_brake_1_mult ({self.dynamic_dd_brake_1_mult})"
            )
            raise ValueError(msg)
        if self.dynamic_dd_brake_3_mult > self.dynamic_dd_brake_2_mult:
            msg = (
                f"dynamic_dd_brake_3_mult ({self.dynamic_dd_brake_3_mult}) must be "
                f"<= dynamic_dd_brake_2_mult ({self.dynamic_dd_brake_2_mult})"
            )
            raise ValueError(msg)
        if self.dynamic_max_drawdown_stop_pct > 0.0:
            max_brake = max(
                self.dynamic_dd_brake_1_pct,
                self.dynamic_dd_brake_2_pct,
                self.dynamic_dd_brake_3_pct,
            )
            if self.dynamic_max_drawdown_stop_pct < max_brake:
                msg = (
                    f"dynamic_max_drawdown_stop_pct ({self.dynamic_max_drawdown_stop_pct}) "
                    f"must be >= max drawdown brake tier ({max_brake})"
                )
                raise ValueError(msg)
        if (
            self.dynamic_vol_throttle_1_bps > 0.0
            and self.dynamic_vol_throttle_2_bps > 0.0
            and self.dynamic_vol_throttle_2_bps < self.dynamic_vol_throttle_1_bps
        ):
            msg = (
                f"dynamic_vol_throttle_2_bps ({self.dynamic_vol_throttle_2_bps}) must be "
                f">= dynamic_vol_throttle_1_bps ({self.dynamic_vol_throttle_1_bps})"
            )
            raise ValueError(msg)
        if self.dynamic_vol_throttle_2_mult > self.dynamic_vol_throttle_1_mult:
            msg = (
                f"dynamic_vol_throttle_2_mult ({self.dynamic_vol_throttle_2_mult}) must be "
                f"<= dynamic_vol_throttle_1_mult ({self.dynamic_vol_throttle_1_mult})"
            )
            raise ValueError(msg)
        if self.dynamic_max_risk_pct + self.dynamic_min_free_reserve_pct > 1.0 + 1e-9:
            msg = (
                f"dynamic_max_risk_pct ({self.dynamic_max_risk_pct}) + "
                f"dynamic_min_free_reserve_pct ({self.dynamic_min_free_reserve_pct}) "
                "must be <= 1.0"
            )
            raise ValueError(msg)
        if self.high_fair_prob_thresh != 0.0 and not (0.5 <= self.high_fair_prob_thresh <= 0.99):
            msg = (
                f"high_fair_prob_thresh ({self.high_fair_prob_thresh}) must be 0.0 (disabled) "
                "or in [0.5, 0.99]"
            )
            raise ValueError(msg)
        if self.dynamic_alpha_high_eq_pct > 0.0:
            if not (
                self.dynamic_alpha_taper_end_usdc > self.dynamic_alpha_taper_start_usdc > 0.0
            ):
                msg = (
                    f"dynamic_alpha_taper_end_usdc ({self.dynamic_alpha_taper_end_usdc}) must be "
                    f"> dynamic_alpha_taper_start_usdc ({self.dynamic_alpha_taper_start_usdc}) "
                    "> 0.0 when dynamic_alpha_high_eq_pct > 0.0"
                )
                raise ValueError(msg)
            if self.dynamic_alpha_high_eq_pct + self.dynamic_min_free_reserve_pct > 1.0 + 1e-9:
                msg = (
                    f"dynamic_alpha_high_eq_pct ({self.dynamic_alpha_high_eq_pct}) + "
                    f"dynamic_min_free_reserve_pct ({self.dynamic_min_free_reserve_pct}) "
                    "must be <= 1.0"
                )
                raise ValueError(msg)
        for h in self.session_night_utc_hours:
            if not (0 <= h <= 23):
                msg = f"session_night_utc_hours entry ({h}) must be in [0, 23]"
                raise ValueError(msg)
        for start_min, end_min in self.session_pause_utc_ranges:
            if not (0 <= start_min < end_min <= 1440):
                msg = (
                    f"session_pause_utc_ranges entry ({start_min}, {end_min}) must satisfy "
                    "0 <= start_min < end_min <= 1440"
                )
                raise ValueError(msg)
        if self.sniper_dip_min_price > self.sniper_dip_max_price:
            msg = (
                f"sniper_dip_min_price ({self.sniper_dip_min_price}) must be "
                f"<= sniper_dip_max_price ({self.sniper_dip_max_price})"
            )
            raise ValueError(msg)
        if self.sniper_settle_min_price > self.sniper_settle_max_price:
            msg = (
                f"sniper_settle_min_price ({self.sniper_settle_min_price}) must be "
                f"<= sniper_settle_max_price ({self.sniper_settle_max_price})"
            )
            raise ValueError(msg)
        if self.sniper_settle_min_tau_sec > self.sniper_settle_max_tau_sec:
            msg = (
                f"sniper_settle_min_tau_sec ({self.sniper_settle_min_tau_sec}) must be "
                f"<= sniper_settle_max_tau_sec ({self.sniper_settle_max_tau_sec})"
            )
            raise ValueError(msg)
        if self.sniper_settle_min_tau_sec > self.sniper_settle_maker_min_tau_sec:
            msg = (
                f"sniper_settle_min_tau_sec ({self.sniper_settle_min_tau_sec}) must be "
                f"<= sniper_settle_maker_min_tau_sec ({self.sniper_settle_maker_min_tau_sec})"
            )
            raise ValueError(msg)
        if any(not math.isfinite(w) or w < 0.0 for w in self.sniper_tf_weights_1m_5m_15m_1h):
            msg = (
                "All entries in sniper_tf_weights_1m_5m_15m_1h "
                f"({self.sniper_tf_weights_1m_5m_15m_1h}) must be finite and >= 0.0"
            )
            raise ValueError(msg)
        if sum(self.sniper_tf_weights_1m_5m_15m_1h) <= 0.0:
            msg = (
                "sniper_tf_weights_1m_5m_15m_1h "
                f"({self.sniper_tf_weights_1m_5m_15m_1h}) must sum to > 0.0"
            )
            raise ValueError(msg)
        return self

    @property
    def execution_family(self) -> str:
        """Select the shared engine while preserving the registered strategy identity."""
        if self.strategy_type == "convex_ask495":
            return "convex_reversal"
        if self.strategy_type == "regime_mm_v2":
            return "regime_mm"
        return self.strategy_type

    @property
    def needs_ma_engine(self) -> bool:
        """Whether the multi-timeframe MA engine must be initialized and warmed up."""
        return bool(self.ma_enabled or self.strategy_type == "mtf_sniper")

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
    cross_asset_instrument_id: InstrumentId | None
    up_instrument_id: InstrumentId | None
    down_instrument_id: InstrumentId | None
    condition_id: str | None
    window_start_ns: int | None
    window_end_ns: int | None
    params: StrategyParams
    merge_callback: Callable[[str, float], None] | None
    redeem_callback: Callable[[str, float], None] | None
    notifier: Any | None
    tg_summary_mins: int
    store: Any | None
    ma_engine: Any | None
    chop_monitor: Any | None
    har_mr_tracker: Any | None
    intel_hub: Any | None
    initial_equity_usdc: float | None
    initial_peak_equity_usdc: float | None
    sibling_locked_collateral_fn: Callable[[], float] | None
    sibling_cumulative_pnl_fn: Callable[[], float] | None
    strategy_label: str | None
    allocated_budget_usdc: float | None
    allocated_budget_pct: float | None
    tg_notify_fills: bool | None
    tg_notify_settlements: bool | None
    tg_notify_circuit_breakers: bool | None
    on_circuit_breaker_demote_fn: Callable[[str, str], None] | None
    live_realtime_mode: bool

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
        redeem_callback: Callable[[str, float], None] | None = None,
        notifier: Any | None = None,
        tg_summary_mins: int = 30,
        store: Any | None = None,
        ma_engine: Any | None = None,
        initial_equity_usdc: float | None = None,
        initial_peak_equity_usdc: float | None = None,
        cross_asset_instrument_id: InstrumentId | None = None,
        chop_monitor: Any | None = None,
        har_mr_tracker: Any | None = None,
        intel_hub: Any | None = None,
        sibling_locked_collateral_fn: Callable[[], float] | None = None,
        sibling_cumulative_pnl_fn: Callable[[], float] | None = None,
        strategy_label: str | None = None,
        allocated_budget_usdc: float | None = None,
        allocated_budget_pct: float | None = None,
        tg_notify_fills: bool | None = None,
        tg_notify_settlements: bool | None = None,
        tg_notify_circuit_breakers: bool | None = None,
        on_circuit_breaker_demote_fn: Callable[[str, str], None] | None = None,
        live_realtime_mode: bool = False,
        **kwargs: Any,
    ) -> BuyOnlyMMConfig:
        if allocated_budget_usdc is not None and allocated_budget_usdc <= 0.0:
            msg = f"allocated_budget_usdc ({allocated_budget_usdc}) must be > 0.0"
            raise ValueError(msg)
        if allocated_budget_pct is not None and not (0.0 < allocated_budget_pct <= 1.0):
            msg = f"allocated_budget_pct ({allocated_budget_pct}) must be in (0.0, 1.0]"
            raise ValueError(msg)
        inst = super().__new__(cls, **kwargs)
        inst.spot_instrument_id = spot_instrument_id
        inst.cross_asset_instrument_id = cross_asset_instrument_id
        inst.up_instrument_id = up_instrument_id
        inst.down_instrument_id = down_instrument_id
        inst.condition_id = condition_id
        inst.window_start_ns = window_start_ns
        inst.window_end_ns = window_end_ns
        inst.params = params if params is not None else StrategyParams()
        inst.merge_callback = merge_callback
        inst.redeem_callback = redeem_callback
        inst.notifier = notifier
        inst.tg_summary_mins = max(5, int(tg_summary_mins))
        inst.store = store
        inst.ma_engine = ma_engine
        inst.chop_monitor = chop_monitor
        inst.har_mr_tracker = har_mr_tracker
        inst.intel_hub = intel_hub
        inst.initial_equity_usdc = initial_equity_usdc
        inst.initial_peak_equity_usdc = initial_peak_equity_usdc
        inst.sibling_locked_collateral_fn = sibling_locked_collateral_fn
        inst.sibling_cumulative_pnl_fn = sibling_cumulative_pnl_fn
        inst.strategy_label = strategy_label
        inst.allocated_budget_usdc = (
            float(allocated_budget_usdc) if allocated_budget_usdc is not None else None
        )
        inst.allocated_budget_pct = (
            float(allocated_budget_pct) if allocated_budget_pct is not None else None
        )
        inst.tg_notify_fills = tg_notify_fills
        inst.tg_notify_settlements = tg_notify_settlements
        inst.tg_notify_circuit_breakers = tg_notify_circuit_breakers
        inst.on_circuit_breaker_demote_fn = on_circuit_breaker_demote_fn
        inst.live_realtime_mode = bool(live_realtime_mode)
        return inst
