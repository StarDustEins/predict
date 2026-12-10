"""Optimized Almach-inspired Dual-Mode Buy-Only BTC 5m Market-Making State Machine.

Empirically derived from 200-day lifetime (43,286 BTC 5m windows) + 14-day lossless
microstructure forensics (3,888 windows / 58,826 fills) of ``almach``:

- **100% Buy-Only + Mid-Window MERGE Recycling**: Zero sell orders; exits and hedges
  execute via buying the opposite leg and immediately merging matched Up+Down pairs.
- **Causal 60s-TWAP Black-Scholes Fair-Value Gate**: Anchors to Binance 60s TWAP open
  (canceling the +15.5 bps USDT/USD Chainlink basis) and requires non-negative fair-value
  edge (``P_twap_bs - quote_px``), preventing negative-edge overpays.
- **Mode A (High-Probability Favorite Maker, ``[0.80, 0.98]``)**: Captures Almach's
  104%-profit band (``[0.85, 0.88)`` +5.76% ROI king and ``[0.88, 0.98]`` endgame) with
  Post-Only Maker-First execution, strictly banning the toxic ``[0.68, 0.80)`` passive
  trap, the ``0..12s`` open toxicity cliff, and the ``[0.80, 0.85) x 270..300s`` trap.
  Allows multi-clip ``ADD_HIGHER`` strictly above ``0.80`` under an SL-safe cost cap.
- **Mode B (Low-Price Contrarian Volatility / Pair-Arb, ``[0.15, 0.48]``)**: Automatically
  hot-swaps from Mode A on high volatility / crash drawdown / Late US hours (with
  hysteresis), buying oversold underdogs (``no_add_higher=True``) and aggressively locking
  opposite legs at ``PairCost <= 0.92`` + mid-window MERGE.
- **Two-Stage Synthetic Stop-Loss (SL-Safe, ``max_flips = 1``)**: Stage 1 Soft-SL Maker
  at ``21c`` unrealized loss -> Stage 2 Hard-SL Capped Taker at ``31c`` + adverse spot
  velocity flattening decisively to ``net = 0``, allowing at most 1 clean reversal while
  hard-banning 2+-flip whipsaw spirals.
- **Adverse-Only Cancel-on-Move**: Cancels resting BUILD bids only on ``>= 3 bp/s`` (1s)
  or ``>= 5 bp`` (3s) directional adverse spot impulses without ``v5-Chop`` over-filtering.
"""

from __future__ import annotations

import math
from collections import deque
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from poly_mm import state_machine as _sm
from poly_mm.intel import MarketIntelSnapshot, vol_regime_adjustments
from poly_mm.pricing import (
    RollingSubsampledVolEstimator,
    SpotTwapTracker,
    VolEstimator,
    twap_binary_fair_prob_up,
)

_WP = _sm.WindowPhase
_OI = _sm.OrderIntent
_TICK = 0.01
_DUST = 1.0
_DESYNC_THR = 0.02
_STALE_SEC = 45.0
_MERGE_DEBOUNCE_NS = 5_000_000_000
_TAKER_INFLIGHT_NS = 4_000_000_000
_HARD_SL_BACKOFF_MS: tuple[int, ...] = (250, 500, 1000, 2000)
_BUILD_FAK_BACKOFF_MS: tuple[int, ...] = (2000, 5000, 10000, 20000)
_FAK_KEYS = ("no orders found to match", "fak", "fok", "ioc", "no_match", "no match")
_HEDGE_INTENTS = (_OI.SOFT_SL, _OI.TP_LOCK)
_SL_INTENTS = (_OI.SOFT_SL, _OI.HARD_SL)
_SL_PHASES = (_WP.SOFT_SL, _WP.HARD_SL)


class AlmachBtc5mParams(BaseModel):
    """Strict, validated parameters for the optimized Almach BTC 5m dual-mode engine."""

    model_config = ConfigDict(extra="forbid")

    # Market & share-based clip sizing (Almach uses fixed share clips + 1:4 net cap)
    interval_mins: int = Field(default=5, gt=0)
    order_size: float = Field(default=5.0, gt=0.0)
    max_net_shares: float = Field(default=20.0, gt=0.0)
    min_order_shares: float = Field(default=5.0, ge=0.0)
    max_window_risk_cost_usdc: float = Field(default=25.0, gt=0.0)
    max_window_cumulative_cost_usdc: float = Field(default=0.0, ge=0.0)
    multi_cycle_merge_release: bool = False
    taker_fee_theta: float = Field(default=0.05, ge=0.0, le=1.0)
    twap_window_sec: float = Field(default=60.0, ge=0.0)
    use_har_vol: bool = False
    use_rv_vol_floor: bool = True
    require_bs_fair_value: bool = False
    max_open_anchor_lag_sec: float = Field(default=0.0, ge=0.0)

    # Mode A: High-probability Favorite Engine [0.80, 0.98]
    mode_a_entry_mode: Literal["maker", "taker_fak", "hybrid"] = "maker"
    hybrid_fak_max_tau_sec: float = Field(default=65.0, ge=0.0)
    hybrid_fak_min_edge_bs: float = Field(default=0.025, ge=0.0, le=0.25)
    mode_a_start_sec: float = Field(default=12.0, ge=0.0)
    mode_a_cutoff_sec: float = Field(default=10.0, ge=0.0)
    mode_a_min_price: float = Field(default=0.80, ge=0.50, le=0.98)
    mode_a_max_price: float = Field(default=0.98, ge=0.50, le=0.99)
    mode_a_late_trap_tau_sec: float = Field(default=30.0, ge=0.0)
    mode_a_late_trap_max_price: float = Field(default=0.85, ge=0.50, le=0.99)
    mode_a_vol_scale: float = Field(default=0.80, gt=0.1, le=3.0)
    mode_a_min_edge_bs: float = Field(default=-0.005, ge=-0.20, le=0.20)
    mode_a_add_cooldown_sec: float = Field(default=10.0, ge=0.0)
    mode_a_allow_add_higher: bool = True
    mode_a_tp_lock_enabled: bool = False
    mode_a_tp_max_opp_price: float = Field(default=0.04, ge=0.0, le=0.48)
    mode_a_tp_min_margin_cents: float = Field(default=0.06, ge=0.0, le=0.50)
    mode_a_tp_min_tau_sec: float = Field(default=30.0, ge=0.0)
    mode_a_tp_cancel_hyst_cents: float = Field(default=0.04, ge=0.0, le=0.20)
    post_tp_lockout: bool = True
    dual_band_allow_mode_a_after_mode_b: bool = False
    mode_a_skip_utc_hours: tuple[int, ...] = (21, 22, 23)
    mode_a_late_us_fallback_mode_b: bool = True

    # Mode B: Low-price Contrarian Volatility / Pair-Arb [0.15, 0.48]
    mode_b_enabled: bool = True
    mode_b_start_sec: float = Field(default=12.0, ge=0.0)
    mode_b_cutoff_sec: float = Field(default=60.0, ge=0.0)
    mode_b_min_price: float = Field(default=0.15, ge=0.02, le=0.49)
    mode_b_max_price: float = Field(default=0.48, ge=0.05, le=0.49)
    mode_b_vol_scale: float = Field(default=1.00, gt=0.1, le=3.0)
    mode_b_min_edge_bs: float = Field(default=0.005, ge=-0.20, le=0.25)
    mode_b_max_pair_cost: float = Field(default=0.92, ge=0.50, le=0.99)
    mode_b_leg2_max_price: float = Field(default=0.92, ge=0.05, le=0.95)
    mode_b_pair_cancel_hyst_cents: float = Field(default=0.03, ge=0.0, le=0.20)
    mode_b_tp_lock_max_opp_price: float = Field(default=0.12, ge=0.0, le=0.40)
    mode_b_add_cooldown_sec: float = Field(default=12.0, ge=0.0)
    mode_b_no_add_higher: bool = True
    mode_b_clip_scale: float = Field(default=1.0, gt=0.1, le=2.0)
    mode_b_max_net_shares: float = Field(default=0.0, ge=0.0)
    mode_b_vol_regimes: tuple[str, ...] = ("ELEVATED", "EXTREME")
    mode_b_max_rv15_bps: float = Field(default=20.0, ge=0.0)
    mode_b_adverse_shock_1s_bps: float = Field(default=6.0, gt=0.0)
    mode_b_adverse_shock_3s_bps: float = Field(default=10.0, gt=0.0)

    # Automatic cross-window Mode A <-> Mode B regime switcher (or Arch 3 dual_band)
    regime_mode: Literal["auto", "mode_a", "mode_b", "dual_band"] = "auto"
    mode_b_enter_sigma_1m_bps: float = Field(default=30.0, gt=0.0)
    mode_b_exit_sigma_1m_bps: float = Field(default=20.0, gt=0.0)
    mode_b_enter_consecutive_losses: int = Field(default=3, ge=1)
    mode_b_min_windows: int = Field(default=12, ge=1)

    # Two-stage synthetic Stop-Loss (SL-safe: never blocked by risk cost cap)
    sl_enabled: bool = True
    soft_sl_enabled: bool = True
    soft_sl_loss_cents: float = Field(default=0.21, ge=0.05, le=0.80)
    soft_sl_opp_price: float = Field(default=0.68, ge=0.35, le=0.95)
    soft_sl_fair_prob: float = Field(default=0.62, ge=0.35, le=0.99)
    soft_sl_trim_frac: float = Field(default=0.50, gt=0.0, le=1.0)
    hard_sl_enabled: bool = True
    hard_sl_loss_cents: float = Field(default=0.31, ge=0.05, le=0.90)
    hard_sl_opp_price: float = Field(default=0.70, ge=0.35, le=0.97)
    hard_sl_fair_prob: float = Field(default=0.68, ge=0.35, le=0.99)
    hard_sl_vel_lookback_sec: float = Field(default=60.0, ge=5.0, le=3600.0)
    hard_sl_min_vel_bps: float = Field(default=5.0, ge=0.0)
    hard_sl_force_loss_cents: float = Field(default=0.38, ge=0.10, le=0.95)
    hard_sl_max_taker_price: float = Field(default=0.96, ge=0.55, le=0.98)
    taker_slip_cap: float = Field(default=0.03, ge=0.0, le=0.15)
    max_flips: int = Field(default=1, ge=0, le=2)
    reversal_min_price: float = Field(default=0.80, ge=0.50, le=0.98)
    reversal_min_tau_sec: float = Field(default=60.0, ge=0.0)

    # Maker queue hygiene & adverse-only Cancel-on-Move (zero v5-Chop over-filtering)
    max_book_spread: float = Field(default=0.04, gt=0.0, le=0.50)
    reject_complement_desync: bool = True
    bid_offset_ticks: int = Field(default=0, ge=0, le=5)
    lazy_requote_max_ticks: int = Field(default=2, ge=0, le=10)
    min_order_rest_sec: float = Field(default=3.0, ge=0.0, le=30.0)
    stale_order_sec: float = Field(default=45.0, ge=0.0, le=3600.0)
    sticky_resting_bid: bool = True
    cancel_on_move_enabled: bool = True
    adverse_shock_1s_bps: float = Field(default=3.0, gt=0.0)
    adverse_shock_3s_bps: float = Field(default=5.0, gt=0.0)
    cancel_cooldown_sec: float = Field(default=2.0, ge=0.0)
    max_open_crosses: int = Field(default=5, ge=-1)
    cross_deadband_bps: float = Field(default=5.0, gt=0.0)
    max_window_lead_flips: int = Field(default=-1, ge=-1)
    lead_flip_min_sec: float = Field(default=15.0, ge=0.0)
    lead_flip_band_hi: float = Field(default=0.60, ge=0.51, le=0.85)
    perp_ofi_stepback_threshold: float = Field(default=-0.05, ge=-1.0, le=0.0)
    min_merge_shares: float = Field(default=1.0, ge=0.0)
    # Self-healing volatility regime adaptation (opt-in; fail-open to NORMAL)
    vol_regime_adapt_enabled: bool = False
    vol_elevated_min_price_add: float = Field(default=0.02, ge=0.0, le=0.15)
    vol_elevated_size_mult: float = Field(default=0.75, gt=0.1, le=1.0)
    vol_extreme_min_price_add: float = Field(default=0.05, ge=0.0, le=0.15)
    vol_extreme_size_mult: float = Field(default=0.50, gt=0.1, le=1.0)
    intel_stale_ttl_sec: float = Field(default=300.0, ge=30.0, le=3600.0)

    @model_validator(mode="after")
    def _validate(self) -> AlmachBtc5mParams:
        if self.mode_a_min_price > self.mode_a_max_price:
            raise ValueError("mode_a_min_price must be <= mode_a_max_price")
        if self.mode_b_min_price > self.mode_b_max_price:
            raise ValueError("mode_b_min_price must be <= mode_b_max_price")
        if self.order_size > self.max_net_shares:
            raise ValueError("order_size must be <= max_net_shares")
        if (
            self.soft_sl_enabled
            and self.hard_sl_enabled
            and self.hard_sl_loss_cents < self.soft_sl_loss_cents
        ):
            raise ValueError("hard_sl_loss_cents must be >= soft_sl_loss_cents")
        if (
            self.soft_sl_enabled
            and self.hard_sl_enabled
            and self.hard_sl_opp_price < self.soft_sl_opp_price
        ):
            raise ValueError("hard_sl_opp_price must be >= soft_sl_opp_price")
        if self.mode_b_exit_sigma_1m_bps > self.mode_b_enter_sigma_1m_bps:
            raise ValueError("mode_b_exit_sigma_1m_bps must be <= mode_b_enter_sigma_1m_bps")
        if any(not (0 <= h <= 23) for h in self.mode_a_skip_utc_hours):
            raise ValueError("mode_a_skip_utc_hours entries must be in 0..23")
        return self


class AlmachBtc5mRegimeTracker:
    """Cross-window Mode A <-> Mode B regime switcher shared across 5m windows."""

    def __init__(self) -> None:
        self.active_regime: Literal["mode_a", "mode_b"] = "mode_a"
        self.consecutive_mode_a_losses: int = 0
        self.windows_in_mode_b: int = 0
        self.last_switch_reason: str = "init"
        self.last_switch_ts_ns: int = 0
        self.recent_window_pnls: deque[float] = deque(maxlen=16)

    def resolve_window_mode(
        self,
        *,
        window_start_ns: int,
        sigma_1m_bps: float | None,
        params: AlmachBtc5mParams,
        now_ns: int = 0,
    ) -> Literal["mode_a", "mode_b"]:
        """Resolve which engine mode runs for a window before entry."""
        if params.regime_mode in ("mode_a", "dual_band") or not params.mode_b_enabled:
            self.active_regime = "mode_a"
            return "mode_a"
        if params.regime_mode == "mode_b":
            self.active_regime = "mode_b"
            return "mode_b"

        # Dynamic volatility trigger into Mode B (crash / high-vol protection)
        if (
            self.active_regime == "mode_a"
            and sigma_1m_bps is not None
            and sigma_1m_bps >= params.mode_b_enter_sigma_1m_bps
        ):
            self.active_regime = "mode_b"
            self.windows_in_mode_b = 0
            self.last_switch_reason = f"vol_spike_{sigma_1m_bps:.1f}bp"
            self.last_switch_ts_ns = now_ns or window_start_ns

        # Hysteresis exit from Mode B back to Mode A once calm
        elif (
            self.active_regime == "mode_b"
            and self.windows_in_mode_b >= params.mode_b_min_windows
            and sigma_1m_bps is not None
            and sigma_1m_bps <= params.mode_b_exit_sigma_1m_bps
        ):
            self.active_regime = "mode_a"
            self.consecutive_mode_a_losses = 0
            self.last_switch_reason = f"vol_calm_{sigma_1m_bps:.1f}bp"
            self.last_switch_ts_ns = now_ns or window_start_ns

        # Late US (21-24 UTC) window-local fallback: Almach Mode A bleeds -1.31% here
        utc_hour = datetime.fromtimestamp(window_start_ns / 1e9, tz=UTC).hour
        if (
            self.active_regime == "mode_a"
            and utc_hour in params.mode_a_skip_utc_hours
            and params.mode_a_late_us_fallback_mode_b
        ):
            return "mode_b"

        return self.active_regime

    def on_window_settled(
        self,
        *,
        window_mode: Literal["mode_a", "mode_b"],
        net_pnl: float,
        total_cost: float,
        sigma_1m_bps: float | None,
        params: AlmachBtc5mParams,
        ts_ns: int = 0,
    ) -> None:
        """Update cross-window loss streaks and Mode B persistence on settlement."""
        if total_cost > 1e-9:
            self.recent_window_pnls.append(net_pnl)

        if params.regime_mode != "auto" or not params.mode_b_enabled:
            return

        if window_mode == "mode_b":
            self.windows_in_mode_b += 1
            if (
                self.active_regime == "mode_b"
                and self.windows_in_mode_b >= params.mode_b_min_windows
                and (sigma_1m_bps is None or sigma_1m_bps <= params.mode_b_exit_sigma_1m_bps)
            ):
                self.active_regime = "mode_a"
                self.consecutive_mode_a_losses = 0
                self.last_switch_reason = "mode_b_completed_calm"
                self.last_switch_ts_ns = ts_ns
            return

        # Settled a Mode A window
        if total_cost <= 1e-9:
            return
        if net_pnl < -1e-6:
            self.consecutive_mode_a_losses += 1
            if self.consecutive_mode_a_losses >= params.mode_b_enter_consecutive_losses:
                self.active_regime = "mode_b"
                self.windows_in_mode_b = 0
                self.last_switch_reason = (
                    f"mode_a_loss_streak_{self.consecutive_mode_a_losses}"
                )
                self.last_switch_ts_ns = ts_ns
        elif net_pnl > 1e-6:
            self.consecutive_mode_a_losses = 0


class AlmachBtc5mStateMachine:
    """Dual-mode (Mode A Endgame Maker + Mode B Contrarian Pair-Arb) BTC 5m state machine."""

    def __init__(
        self,
        *,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
        params: AlmachBtc5mParams,
        vol_estimator: VolEstimator | None = None,
        twap_tracker: SpotTwapTracker | None = None,
        regime_tracker: AlmachBtc5mRegimeTracker | None = None,
        har_tracker: Any | None = None,
    ) -> None:
        self.condition_id = condition_id
        self.window_start_ns = window_start_ns
        self.window_end_ns = window_end_ns
        self.params = params
        self._har_tracker: Any | None = har_tracker
        self._vol_estimator: VolEstimator = (
            vol_estimator
            if vol_estimator is not None
            else RollingSubsampledVolEstimator(
                lookback_sec=900.0,
                fast_lookback_sec=180.0,
                sample_sec=15.0,
                default_sigma_1m_bps=18.0,
                min_sigma_1m_bps=8.0,
                max_sigma_1m_bps=80.0,
            )
        )
        self._twap_tracker: SpotTwapTracker = (
            twap_tracker if twap_tracker is not None else SpotTwapTracker(window_sec=120.0)
        )
        self._regime_tracker: AlmachBtc5mRegimeTracker = (
            regime_tracker if regime_tracker is not None else AlmachBtc5mRegimeTracker()
        )

        # Effective sizing (supports dynamic sizing injection before first fill)
        self.effective_order_size: float = params.order_size
        self.effective_max_net_shares: float = params.max_net_shares
        self.sizing_decision: Any = None
        self.sizing_frozen: bool = False

        # Regime for this window (locked once first fill occurs)
        self.window_mode: Literal["mode_a", "mode_b"] = self._regime_tracker.resolve_window_mode(
            window_start_ns=window_start_ns,
            sigma_1m_bps=self._current_sigma_1m_bps(),
            params=params,
        )
        self._mode_locked: bool = False

        # Pricing / spot state
        self._intel: MarketIntelSnapshot | None = None
        self.spot_open: float | None = None
        self.last_spot: float | None = None
        self.last_p_twap_bs_up: float | None = None
        self.last_mid_up: float | None = None
        self.last_best_bid_peg: float | None = None
        self._spot_ring: deque[tuple[int, float]] = deque()
        self._cross_sign: int = 0
        self.open_crosses: int = 0
        self._lead_side: _sm.Outcome | None = None
        self.total_lead_flips: int = 0

        # Inventory & cost ledger (100% Buy-Only)
        self.phase: _sm.WindowPhase = _WP.IDLE
        self.up_shares: float = 0.0
        self.dn_shares: float = 0.0
        self.up_cost: float = 0.0
        self.dn_cost: float = 0.0
        self.risk_increasing_cost_usdc: float = 0.0
        self.cumulative_cost_usdc: float = 0.0
        self.merged_shares: float = 0.0
        self.pending_merge_shares: float = 0.0
        self._last_merge_was_mode_b: bool = False
        self.total_fees: float = 0.0
        self.up_max_fill_px: float = 0.0
        self.dn_max_fill_px: float = 0.0
        self.up_min_fill_px: float = 1.0
        self.dn_min_fill_px: float = 1.0

        # Order & lifecycle state
        self.active_order: _sm.ActiveOrder | None = None
        self._pcid: str | None = None
        self._pending_taker_sl_id: str | None = None
        self._pending_taker_build_id: str | None = None
        self._pending_taker_intent: _sm.OrderIntent | None = None
        self._in_sl: bool = False
        self.flips: int = 0
        self.sl_exits: int = 0
        self.reversals_entered: int = 0
        self.tp_cycles: int = 0
        self.mode_a_tp_cycles: int = 0
        self.mode_b_pair_cycles: int = 0
        self.maker_fills: int = 0
        self.taker_fills: int = 0
        self.merge_requests: int = 0
        self._now: int = 0
        self.last_add_ns: int = 0
        self.last_merge_req_ns: int = 0
        self.cancel_cooldown_until_ns: int = 0
        self._tsl_ns: int = 0
        self._tbld_ns: int = 0
        self._hsl_rej: int = 0
        self._hsl_until: int = 0
        self._tbld_rej: int = 0
        self._tbld_until: int = 0
        self.cancels_by_reason: dict[str, int] = {}
        self.blocked_by_reason: dict[str, int] = {}
        self._settled_notified: bool = False

    # ------------------------------------------------------------------
    # Properties matching BasePolymarketStrategy / PurePoly contract
    # ------------------------------------------------------------------

    @property
    def duration_sec(self) -> float:
        return max(0.0, (self.window_end_ns - self.window_start_ns) / 1e9)

    @property
    def effective_clip_shares(self) -> float:
        return self.effective_order_size

    @property
    def net_shares(self) -> float:
        return self.up_shares - self.dn_shares

    @property
    def abs_net(self) -> float:
        return abs(self.up_shares - self.dn_shares)

    @property
    def matched_shares(self) -> float:
        return min(self.up_shares, self.dn_shares)

    @property
    def dominant_side(self) -> _sm.Outcome | None:
        if self.net_shares > _DUST:
            return "Up"
        if self.net_shares < -_DUST:
            return "Down"
        return None

    @property
    def opposite_side(self) -> _sm.Outcome | None:
        dom = self.dominant_side
        if dom is None:
            return None
        return "Down" if dom == "Up" else "Up"

    @property
    def dominant_vwap(self) -> float:
        dom = self.dominant_side
        if dom == "Up" and self.up_shares > 1e-9:
            return self.up_cost / self.up_shares
        if dom == "Down" and self.dn_shares > 1e-9:
            return self.dn_cost / self.dn_shares
        return 0.0

    def open_inventory_value_usdc(self) -> float:
        m = self.matched_shares
        u = (
            (self.up_shares - m) * self.up_cost / self.up_shares
            if self.up_shares > 1e-9
            else 0.0
        )
        d = (
            (self.dn_shares - m) * self.dn_cost / self.dn_shares
            if self.dn_shares > 1e-9
            else 0.0
        )
        return m + max(0.0, u) + max(0.0, d)

    def set_dynamic_order_size(self, order_size: float, max_net: float | None = None) -> bool:
        busy = (
            self.sizing_frozen
            or self.active_order is not None
            or self.maker_fills > 0
            or self.taker_fills > 0
        )
        if order_size <= 0.0 or busy or max(self.up_shares, self.dn_shares) > 1e-9:
            return False
        self.effective_order_size = max(self.params.min_order_shares, float(order_size))
        if max_net is not None:
            self.effective_max_net_shares = max(self.effective_order_size, float(max_net))
        return True

    def set_unfrozen_sizing(self, decision: Any) -> bool:
        ok = self.set_dynamic_order_size(decision.clip_shares, decision.max_net_shares)
        if ok:
            self.sizing_decision = decision
        return ok

    def freeze_sizing(self) -> None:
        self.sizing_frozen = True

    def clear_pending_cancel(self, client_order_id: str) -> None:
        if self._pcid == client_order_id:
            self._pcid = None

    def set_spot_open(self, spot_open: float, *, clean: bool = True) -> None:
        _ = clean
        if spot_open > 0.0:
            self.spot_open = float(spot_open)

    def set_intel_snapshot(self, snap: MarketIntelSnapshot | None) -> None:
        """Attach latest immutable ``MarketIntelSnapshot`` (non-blocking, fail-open)."""
        self._intel = snap

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    def _current_sigma_1m_bps(self) -> float | None:
        val = getattr(self._vol_estimator, "realized_sigma_1m_bps", None)
        if val is None or not math.isfinite(val) or val <= 0.0:
            val = getattr(self._vol_estimator, "sigma_1m_bps", None)
        if val is None or not math.isfinite(val) or val <= 0.0:
            return None
        return float(val)

    def _record_blocked(self, reason: str) -> None:
        self.blocked_by_reason[reason] = self.blocked_by_reason.get(reason, 0) + 1

    def _is_taker_sl_inflight(self, ts_ns: int) -> bool:
        return bool(
            self._pending_taker_sl_id is not None
            and ts_ns - self._tsl_ns < _TAKER_INFLIGHT_NS
        )

    def _is_taker_build_inflight(self, ts_ns: int) -> bool:
        return bool(
            self._pending_taker_build_id is not None
            and ts_ns - self._tbld_ns < _TAKER_INFLIGHT_NS
        )

    def _cancel(self, reason: str) -> list[_sm.Action]:
        ao = self.active_order
        if ao is None or self._pcid == ao.client_order_id:
            return []
        self._pcid = ao.client_order_id
        self.cancels_by_reason[reason] = self.cancels_by_reason.get(reason, 0) + 1
        return [_sm.CancelOrder(client_order_id=ao.client_order_id, reason=reason)]

    def _block(
        self,
        reason: str,
        acts: list[_sm.Action],
        phase: _sm.WindowPhase = _WP.IDLE,
    ) -> list[_sm.Action]:
        self.phase = phase
        self._record_blocked(reason)
        return acts + self._cancel(reason)

    @staticmethod
    def _bid_peg(book: _sm.BookTop, offset_ticks: int = 0) -> float | None:
        if book.bid <= 0.0 or book.ask <= _TICK or book.bid >= book.ask:
            return None
        tk = min(
            math.floor(book.bid / _TICK + 1e-9) - offset_ticks,
            math.floor((book.ask - _TICK) / _TICK + 1e-9),
        )
        if tk < 1 or tk >= 99:
            return None
        return round(tk * _TICK, 4)

    @staticmethod
    def _book_mid_up(up: _sm.BookTop, dn: _sm.BookTop) -> float | None:
        u = 0.0 < up.bid < up.ask < 1.0
        d = 0.0 < dn.bid < dn.ask < 1.0
        if u and d:
            return 0.25 * (up.bid + up.ask + 2.0 - dn.bid - dn.ask)
        if u:
            return 0.5 * (up.bid + up.ask)
        if d:
            return 1.0 - 0.5 * (dn.bid + dn.ask)
        return None

    def _spot_return_bps(self, ts_ns: int, lookback_sec: float) -> float | None:
        if not self._spot_ring or self.last_spot is None or self.last_spot <= 0.0:
            return None
        cutoff = ts_ns - int(lookback_sec * 1e9)
        # Never treat an ancient tick (e.g. >3x lookback ago) as a 1s/3s spot shock
        max_stale_ns = ts_ns - int(max(lookback_sec * 3.0, lookback_sec + 2.0) * 1e9)
        ref_px: float | None = None
        for t, px in self._spot_ring:
            if t < max_stale_ns:
                continue
            if t <= cutoff:
                ref_px = px
            else:
                if ref_px is None and t < ts_ns:
                    ref_px = px
                break
        if ref_px is None or ref_px <= 0.0:
            return None
        return (self.last_spot / ref_px - 1.0) * 10_000.0

    def _signed_spot_return_bps(
        self,
        outcome: _sm.Outcome,
        ts_ns: int,
        lookback_sec: float,
    ) -> float | None:
        ret = self._spot_return_bps(ts_ns, lookback_sec)
        if ret is None:
            return None
        return ret if outcome == "Up" else -ret

    def _compute_twap_bs_up(self, ts_ns: int, mode: Literal["mode_a", "mode_b"]) -> float | None:
        spot = self.last_spot
        open_px = self.spot_open
        if spot is None or spot <= 0.0 or open_px is None or open_px <= 0.0:
            return None
        tau_sec = max(0.0, (self.window_end_ns - ts_ns) / 1e9)
        vol_scale = (
            self.params.mode_a_vol_scale if mode == "mode_a" else self.params.mode_b_vol_scale
        )
        base_sigma = float(
            getattr(self._vol_estimator, "realized_sigma_1s", self._vol_estimator.sigma_1s)
        )
        if self.params.use_har_vol and self._har_tracker is not None:
            bar_cnt = int(getattr(self._har_tracker, "bar_count", 0))
            if bar_cnt >= 15 and hasattr(self._har_tracker, "estimate_sigma_1m_bps"):
                har_bps = float(
                    self._har_tracker.estimate_sigma_1m_bps(
                        ts_ns,
                        use_rv60_vol_floor=self.params.use_rv_vol_floor,
                    )
                )
                if math.isfinite(har_bps) and har_bps > 0.0:
                    har_sigma_1s = (har_bps * 1e-4) / math.sqrt(60.0)
                    base_sigma = (
                        max(har_sigma_1s, base_sigma)
                        if self.params.use_rv_vol_floor
                        else har_sigma_1s
                    )
        sigma_1s = max(1e-7, base_sigma * vol_scale)
        twap_w = self.params.twap_window_sec
        locked_mean: float | None = None
        if twap_w > 0.0 and 0.0 < tau_sec < twap_w:
            locked_sec = max(1.0, twap_w - tau_sec)
            locked_mean = self._twap_tracker.twap(
                end_ms=ts_ns // 1_000_000,
                window_sec=locked_sec,
            )
        p_up = twap_binary_fair_prob_up(
            spot,
            open_px,
            tau_sec,
            sigma_1s,
            twap_window_sec=twap_w,
            locked_twap_mean=locked_mean,
        )
        self.last_p_twap_bs_up = p_up
        return p_up

    def _update_open_crosses(self, mid: float, ts_ns: int) -> None:
        if self.spot_open is None or self.spot_open <= 0.0:
            return
        t_rel = (ts_ns - self.window_start_ns) / 1e9
        start_guard = (
            min(self.params.mode_a_start_sec, self.params.mode_b_start_sec)
            if self.params.mode_b_enabled
            else self.params.mode_a_start_sec
        )
        if t_rel < start_guard:
            return
        diff_bps = (mid / self.spot_open - 1.0) * 10_000.0
        db = self.params.cross_deadband_bps
        if diff_bps >= db:
            new_sign = 1
        elif diff_bps <= -db:
            new_sign = -1
        else:
            return
        if self._cross_sign != 0 and new_sign != self._cross_sign:
            self.open_crosses += 1
        self._cross_sign = new_sign

    def _ensure_spot_open(self, mid: float, ts_ns: int) -> None:
        if self.spot_open is not None and self.spot_open > 0.0:
            return
        if ts_ns < self.window_start_ns:
            return
        start_ms = self.window_start_ns // 1_000_000
        anchor = None
        if self.params.twap_window_sec > 0.0:
            anchor = self._twap_tracker.twap(
                end_ms=start_ms,
                window_sec=self.params.twap_window_sec,
            )
            if (
                (anchor is None or anchor <= 0.0)
                and self.params.max_open_anchor_lag_sec <= 0.0
            ):
                anchor = self._twap_tracker.twap(window_sec=self.params.twap_window_sec)
        if anchor is not None and anchor > 0.0:
            self.spot_open = float(anchor)
            return
        # Fallback to exact historical bar open from HAR tracker (mid-window 1h/4h/1d restarts)
        if self._har_tracker is not None and hasattr(self._har_tracker, "get_hour_open"):
            hist_open = self._har_tracker.get_hour_open(self.window_start_ns)
            if hist_open is not None and hist_open > 0.0:
                self.spot_open = float(hist_open)
                return
        # Guard against fabricating spot_open mid-window after a service restart
        if self.params.max_open_anchor_lag_sec > 0.0:
            lag_sec = (ts_ns - self.window_start_ns) / 1e9
            if lag_sec > self.params.max_open_anchor_lag_sec + 1e-9:
                return
        self.spot_open = float(mid)

    def _check_adverse_shock(
        self,
        outcome: _sm.Outcome,
        ts_ns: int,
        *,
        mode: Literal["mode_a", "mode_b"] | None = None,
    ) -> bool:
        if not self.params.cancel_on_move_enabled:
            return False
        eff_mode = mode if mode is not None else self.window_mode
        thr_1s = (
            self.params.mode_b_adverse_shock_1s_bps
            if eff_mode == "mode_b"
            else self.params.adverse_shock_1s_bps
        )
        thr_3s = (
            self.params.mode_b_adverse_shock_3s_bps
            if eff_mode == "mode_b"
            else self.params.adverse_shock_3s_bps
        )
        s1 = self._signed_spot_return_bps(outcome, ts_ns, 1.0)
        if s1 is not None and s1 <= -thr_1s:
            return True
        s3 = self._signed_spot_return_bps(outcome, ts_ns, 3.0)
        if s3 is not None and s3 <= -thr_3s:
            return True
        return False

    def _mode_b_dual_band_gate(self, ts_ns: int) -> bool:
        """Check whether Arch 3 dual_band Mode B is permitted under current vol regime."""
        p = self.params
        if not p.mode_b_enabled:
            return False
        rv15 = self._current_sigma_1m_bps()
        if p.mode_b_max_rv15_bps > 0.0 and rv15 is not None and rv15 > p.mode_b_max_rv15_bps:
            return False
        if p.mode_b_vol_regimes:
            snap = self._intel
            if snap is None or not (
                snap.is_binance_fresh(ts_ns, ttl_sec=p.intel_stale_ttl_sec)
                or snap.is_dvol_fresh(ts_ns, ttl_sec=p.intel_stale_ttl_sec)
            ):
                return False
            if snap.vol_regime not in p.mode_b_vol_regimes:
                return False
        return True

    def _perp_ofi_offset_add(self, side: _sm.Outcome, ts_ns: int) -> int:
        """Soft +1 tick Maker stepback when 5m perp OFI flows adversely against Mode A side."""
        thr = self.params.perp_ofi_stepback_threshold
        if thr >= 0.0:
            return 0
        snap = self._intel
        if snap is None or not snap.is_binance_fresh(
            ts_ns, ttl_sec=self.params.intel_stale_ttl_sec
        ):
            return 0
        ofi = snap.perp_ofi_5m
        if ofi is None or not math.isfinite(ofi):
            return 0
        signed = ofi if side == "Up" else -ofi
        return 1 if signed < thr else 0

    def _min_qty_ok(self, qty: float) -> bool:
        return qty >= max(_DUST, self.params.min_order_shares) - 1e-9

    # ------------------------------------------------------------------
    # Spot Hot Path (Adverse-Only Cancel-on-Move + Fast Hard-SL)
    # ------------------------------------------------------------------

    def on_spot_tick(
        self,
        spot_mid: float,
        ts_ns: int,
        book_up: _sm.BookTop | None = None,
        book_dn: _sm.BookTop | None = None,
    ) -> list[_sm.Action]:
        if spot_mid <= 0.0:
            return []
        ts_ns = max(ts_ns, self._now)
        self._now = ts_ns
        self.last_spot = float(spot_mid)

        if self._spot_ring and self._spot_ring[-1][0] == ts_ns:
            self._spot_ring.pop()
        self._spot_ring.append((ts_ns, float(spot_mid)))
        retain_sec = max(65.0, self.params.hard_sl_vel_lookback_sec + 15.0)
        cutoff = ts_ns - int(retain_sec * 1e9)
        while self._spot_ring and self._spot_ring[0][0] < cutoff:
            self._spot_ring.popleft()
        # Keep memory bounded on long 5m-velocity rings by compacting ticks older than 10s to 1s
        if len(self._spot_ring) > 1500:
            recent_cut = ts_ns - 10_000_000_000
            compacted: deque[tuple[int, float]] = deque()
            last_sec = -1
            for t, px in self._spot_ring:
                if t >= recent_cut:
                    compacted.append((t, px))
                else:
                    sec = t // 1_000_000_000
                    if sec != last_sec:
                        compacted.append((t, px))
                        last_sec = sec
            self._spot_ring = compacted

        self._ensure_spot_open(spot_mid, ts_ns)
        self._update_open_crosses(spot_mid, ts_ns)

        if self.phase == _WP.EXPIRED or ts_ns >= self.window_end_ns:
            return []

        if not self._mode_locked:
            self.window_mode = self._regime_tracker.resolve_window_mode(
                window_start_ns=self.window_start_ns,
                sigma_1m_bps=self._current_sigma_1m_bps(),
                params=self.params,
                now_ns=ts_ns,
            )

        acts: list[_sm.Action] = []
        ao = self.active_order
        if ao is not None and ao.intent == _OI.BUILD:
            ao_mode: Literal["mode_a", "mode_b"] = (
                "mode_b"
                if (self.params.regime_mode == "dual_band" and ao.price < 0.50)
                else self.window_mode
            )
            if self._check_adverse_shock(ao.outcome, ts_ns, mode=ao_mode):
                self.cancel_cooldown_until_ns = max(
                    self.cancel_cooldown_until_ns,
                    ts_ns + int(self.params.cancel_cooldown_sec * 1e9),
                )
                acts.extend(self._cancel("cancel_on_move"))

        # Fast-path stop-loss check on spot jumps when books are available
        if book_up is not None and book_dn is not None and self.dominant_side is not None:
            sl_acts = self._evaluate_sl_only(ts_ns, book_up, book_dn)
            if sl_acts:
                acts.extend(sl_acts)
        return acts

    # ------------------------------------------------------------------
    # Main Quote Decision Engine (on_book_update + on_timer contract)
    # ------------------------------------------------------------------

    def on_timer(self, ts_ns: int) -> list[_sm.Action]:
        ts_ns = max(ts_ns, self._now)
        self._now = ts_ns
        acts: list[_sm.Action] = []
        m = self.check_merge(ts_ns)
        if m is not None:
            acts.append(m)
        tau = (self.window_end_ns - ts_ns) / 1e9
        if tau <= 0.0:
            self.phase = _WP.EXPIRED
            return acts + self._cancel("window_expired")
        ao = self.active_order
        if self.params.regime_mode == "dual_band" and ao is not None and ao.intent == _OI.BUILD:
            cutoff = (
                self.params.mode_b_cutoff_sec
                if ao.price < 0.50
                else self.params.mode_a_cutoff_sec
            )
        else:
            cutoff = (
                self.params.mode_b_cutoff_sec
                if self.window_mode == "mode_b"
                else self.params.mode_a_cutoff_sec
            )
        if tau <= cutoff + 1e-9 and ao is not None and ao.intent == _OI.BUILD:
            return self._block("entry_cutoff", acts)
        if self.phase == _WP.COOLDOWN and ts_ns >= self.cancel_cooldown_until_ns:
            self.phase = _WP.IDLE
        return acts

    def on_book_update(
        self,
        ts_ns: int,
        book_up: _sm.BookTop,
        book_dn: _sm.BookTop,
    ) -> list[_sm.Action]:
        """Evaluate Polymarket L1 book and emit deterministic 100% Buy-Only actions."""
        return self.decide(ts_ns, book_up, book_dn)

    def decide(
        self,
        ts_ns: int,
        book_up: _sm.BookTop,
        book_dn: _sm.BookTop,
    ) -> list[_sm.Action]:
        ts_ns = max(ts_ns, self._now)
        self._now = ts_ns
        acts: list[_sm.Action] = []

        if ts_ns >= self.window_end_ns:
            self.phase = _WP.EXPIRED
            return self._cancel("window_expired")

        # Always check mid-window MERGE recycling first
        merge_act = self.check_merge(ts_ns)
        if merge_act is not None:
            acts.append(merge_act)

        # Strict Zero Pre-Open
        t_rel = (ts_ns - self.window_start_ns) / 1e9
        if t_rel < 0.0:
            self.phase = _WP.IDLE
            return acts + self._cancel("pre_open")

        mid_up = self._book_mid_up(book_up, book_dn)
        if mid_up is None:
            return self._block("invalid_book", acts)
        self.last_mid_up = mid_up
        # R-05: Track clean leader flips only after early open noise and on tight, synced books
        books_clean = (
            t_rel >= self.params.lead_flip_min_sec - 1e-9
            and (book_up.ask - book_up.bid) <= self.params.max_book_spread + 1e-9
            and (book_dn.ask - book_dn.bid) <= self.params.max_book_spread + 1e-9
            and (
                not self.params.reject_complement_desync
                or abs(book_up.bid + book_dn.ask - 1.0) < _DESYNC_THR
            )
        )
        if books_clean:
            hi_b = self.params.lead_flip_band_hi
            lo_b = 1.0 - hi_b
            ls: _sm.Outcome | None = (
                "Up" if mid_up >= hi_b else ("Down" if mid_up <= lo_b else None)
            )
            if ls is not None:
                if self._lead_side is not None and ls != self._lead_side:
                    self.total_lead_flips += 1
                self._lead_side = ls

        if self.params.regime_mode == "dual_band" and self.params.mode_b_enabled:
            if self.dominant_side is not None:
                self.window_mode = "mode_b" if self.dominant_vwap < 0.50 else "mode_a"
            else:
                self.window_mode = "mode_a"
        elif not self._mode_locked:
            self.window_mode = self._regime_tracker.resolve_window_mode(
                window_start_ns=self.window_start_ns,
                sigma_1m_bps=self._current_sigma_1m_bps(),
                params=self.params,
                now_ns=ts_ns,
            )

        tau_sec = max(0.0, (self.window_end_ns - ts_ns) / 1e9)
        p_fair_up = self._compute_twap_bs_up(ts_ns, self.window_mode)

        # Priority 1: Two-Stage Synthetic Stop-Loss (SL-Safe: NEVER blocked by risk cap)
        if self.dominant_side is not None:
            sl_acts = self._evaluate_sl(ts_ns, tau_sec, book_up, book_dn, p_fair_up)
            if sl_acts is not None:
                return acts + sl_acts

        # Priority 2: Mode B Leg-2 Pair-Arb Lock (Risk-Reducing — NEVER blocked by risk cap)
        if self.window_mode == "mode_b" and self.dominant_side is not None:
            pair_acts = self._evaluate_mode_b_pair_lock(ts_ns, tau_sec, book_up, book_dn)
            if pair_acts is not None:
                return acts + pair_acts

        # Priority 3: Mode A optional TP-Lock
        if (
            self.window_mode == "mode_a"
            and self.params.mode_a_tp_lock_enabled
            and self.dominant_side is not None
        ):
            tp_acts = self._evaluate_mode_a_tp_lock(ts_ns, tau_sec, book_up, book_dn)
            if tp_acts is not None:
                return acts + tp_acts

        # Cleanly cancel stale hedge orders once hedge/TP clears (never let BUILD cancel TP_LOCK)
        if self.active_order is not None and self.active_order.intent in (_OI.TP_LOCK, _OI.SOFT_SL):
            return acts + self._cancel("hedge_condition_cleared")

        # Priority 4: Build / Scale Inventory
        if self.params.regime_mode == "dual_band" and self.params.mode_b_enabled:
            if self.dominant_side is not None:
                if self.window_mode == "mode_b":
                    return acts + self._evaluate_mode_b_build(
                        ts_ns, t_rel, tau_sec, book_up, book_dn, mid_up, p_fair_up
                    )
                return acts + self._evaluate_mode_a_build(
                    ts_ns, t_rel, tau_sec, book_up, book_dn, mid_up, p_fair_up
                )
            # Flat dual_band: honor universal UTC skip hours (e.g. 1h funding [0, 8, 16])
            utc_hour = datetime.fromtimestamp(self.window_start_ns / 1e9, tz=UTC).hour
            if (
                utc_hour in self.params.mode_a_skip_utc_hours
                and not self.params.mode_a_late_us_fallback_mode_b
            ):
                return self._block("skip_utc_hour", acts)
            # Opportunistic early Mode B when vol-gated, else Mode A.
            # If a resting Mode B BUILD order (< 0.50) is already live on the book,
            # Mode B owns its lifecycle (never fall through into Mode A's early_open guard!).
            resting_mode_b = (
                self.active_order is not None
                and self.active_order.intent == _OI.BUILD
                and self.active_order.price < 0.50
            )
            if resting_mode_b or (
                t_rel >= self.params.mode_b_start_sec - 1e-9
                and tau_sec > self.params.mode_b_cutoff_sec + 1e-9
                and self._mode_b_dual_band_gate(ts_ns)
            ):
                p_fair_b = self._compute_twap_bs_up(ts_ns, "mode_b")
                mb_acts = self._evaluate_mode_b_build(
                    ts_ns,
                    t_rel,
                    tau_sec,
                    book_up,
                    book_dn,
                    mid_up,
                    p_fair_b,
                    dual_band_probe=not resting_mode_b,
                )
                if mb_acts is not None:
                    self.window_mode = "mode_b"
                    return acts + mb_acts
            self.window_mode = "mode_a"
            p_fair_a = self._compute_twap_bs_up(ts_ns, "mode_a")
            return acts + self._evaluate_mode_a_build(
                ts_ns, t_rel, tau_sec, book_up, book_dn, mid_up, p_fair_a
            )

        if self.window_mode == "mode_b":
            return acts + self._evaluate_mode_b_build(
                ts_ns, t_rel, tau_sec, book_up, book_dn, mid_up, p_fair_up
            )
        return acts + self._evaluate_mode_a_build(
            ts_ns, t_rel, tau_sec, book_up, book_dn, mid_up, p_fair_up
        )

    # ------------------------------------------------------------------
    # Priority 1: Two-Stage Synthetic Stop-Loss (Soft Maker -> Hard Taker)
    # ------------------------------------------------------------------

    def _evaluate_sl_only(
        self,
        ts_ns: int,
        book_up: _sm.BookTop,
        book_dn: _sm.BookTop,
    ) -> list[_sm.Action]:
        if self.dominant_side is None or not self.params.sl_enabled:
            return []
        tau_sec = max(0.0, (self.window_end_ns - ts_ns) / 1e9)
        p_fair_up = self._compute_twap_bs_up(ts_ns, self.window_mode)
        res = self._evaluate_sl(ts_ns, tau_sec, book_up, book_dn, p_fair_up)
        return res if res is not None else []

    def _evaluate_sl(
        self,
        ts_ns: int,
        tau_sec: float,
        book_up: _sm.BookTop,
        book_dn: _sm.BookTop,
        p_fair_up: float | None,
    ) -> list[_sm.Action] | None:
        p = self.params
        dom = self.dominant_side
        opp = self.opposite_side
        if not p.sl_enabled or dom is None or opp is None:
            return None

        # Only trigger SL on higher-cost directional inventory (>= 0.50); Mode B cheap
        # underdogs (< 0.50) have bounded downside and profit from Pair-Arb / convexity.
        vwap = self.dominant_vwap
        if vwap < 0.50 - 1e-9:
            return None

        net_qty = self.abs_net
        if not self._min_qty_ok(net_qty):
            return None

        opp_book = book_up if opp == "Up" else book_dn
        if opp_book.bid <= 0.0 or opp_book.ask <= 0.0 or opp_book.ask >= 0.99:
            return None

        p_fair_opp = (
            (p_fair_up if opp == "Up" else 1.0 - p_fair_up)
            if p_fair_up is not None
            else 0.5 * (opp_book.bid + opp_book.ask)
        )

        # Stage 2: Hard-SL Capped Taker (configurable velocity lookback; opt-out for 100% Maker 1d)
        hard_loss = vwap + opp_book.ask - 1.0
        opp_vel = self._signed_spot_return_bps(opp, ts_ns, p.hard_sl_vel_lookback_sec)
        vel_confirmed = (
            hard_loss >= p.hard_sl_force_loss_cents - 1e-9
            or opp_vel is None
            or opp_vel >= p.hard_sl_min_vel_bps - 1e-9
        )
        if (
            p.hard_sl_enabled
            and hard_loss >= p.hard_sl_loss_cents - 1e-9
            and opp_book.ask >= p.hard_sl_opp_price - 1e-9
            and opp_book.ask <= p.hard_sl_max_taker_price + 1e-9
            and p_fair_opp >= p.hard_sl_fair_prob - 1e-9
            and vel_confirmed
            and tau_sec >= 5.0
        ):
            self._in_sl = True
            self.phase = _WP.HARD_SL
            acts = self._cancel("escalate_hard_sl")
            if self._is_taker_sl_inflight(ts_ns) or ts_ns < self._hsl_until:
                return acts
            # Strict cap at hard_sl_max_taker_price (never repeats pure_mm.py:476 0.99 bug!)
            limit_px = min(
                p.hard_sl_max_taker_price,
                round(math.ceil((opp_book.ask + p.taker_slip_cap) / _TICK - 1e-9) * _TICK, 4),
            )
            return acts + [_sm.PlaceTakerBuy(opp, net_qty, limit_px, _OI.HARD_SL)]

        # Stage 1: Soft-SL Maker (Almach exact p50 = 21c loss, gradual trim; opt-out for high-lat)
        soft_loss = vwap + opp_book.bid - 1.0
        if (
            p.soft_sl_enabled
            and soft_loss >= p.soft_sl_loss_cents - 1e-9
            and opp_book.bid >= p.soft_sl_opp_price - 1e-9
            and p_fair_opp >= p.soft_sl_fair_prob - 1e-9
            and tau_sec >= 15.0
        ):
            peg = self._bid_peg(opp_book, 0)
            if peg is None:
                return None
            self._in_sl = True
            self.phase = _WP.SOFT_SL
            trim_qty = max(
                min(net_qty, max(_DUST, p.min_order_shares)),
                round(net_qty * p.soft_sl_trim_frac, 4),
            )
            trim_qty = min(net_qty, trim_qty)
            if not self._min_qty_ok(trim_qty):
                return []
            return self._reconcile(opp, peg, trim_qty, _OI.SOFT_SL, ts_ns)

        return None

    # ------------------------------------------------------------------
    # Priority 2 & 3: Mode B Pair-Arb Lock & Optional Mode A TP-Lock
    # ------------------------------------------------------------------

    def _evaluate_mode_b_pair_lock(
        self,
        ts_ns: int,
        tau_sec: float,
        book_up: _sm.BookTop,
        book_dn: _sm.BookTop,
    ) -> list[_sm.Action] | None:
        p = self.params
        dom = self.dominant_side
        opp = self.opposite_side
        if dom is None or opp is None or tau_sec < 10.0:
            return None

        vwap = self.dominant_vwap
        opp_book = book_up if opp == "Up" else book_dn
        peg = self._bid_peg(opp_book, 0)
        if peg is None:
            return None

        max_opp_for_pair = p.mode_b_max_pair_cost - vwap
        pair_locked_px = min(max_opp_for_pair, p.mode_b_leg2_max_price)
        is_cheap_tp = (
            peg is not None
            and peg <= p.mode_b_tp_lock_max_opp_price + 1e-9
            and vwap + peg <= p.mode_b_max_pair_cost + 1e-9
        )
        is_pair_arb = peg is not None and peg <= pair_locked_px + 1e-9

        if is_cheap_tp or is_pair_arb:
            qty = self.abs_net
            if not self._min_qty_ok(qty):
                return None
            assert peg is not None
            self.phase = _WP.TP_LOCKING
            return self._reconcile(opp, peg, qty, _OI.TP_LOCK, ts_ns)

        # B-03: Hysteresis guard keeps resting Mode B Pair-Lock alive across minor flickers
        ao = self.active_order
        if (
            ao is not None
            and ao.intent == _OI.TP_LOCK
            and ao.outcome == opp
            and ao.price <= pair_locked_px + 1e-9
            and (
                peg is None
                or peg <= pair_locked_px + p.mode_b_pair_cancel_hyst_cents + 1e-9
            )
        ):
            self.phase = _WP.TP_LOCKING
            return []
        return None

    def _evaluate_mode_a_tp_lock(
        self,
        ts_ns: int,
        tau_sec: float,
        book_up: _sm.BookTop,
        book_dn: _sm.BookTop,
    ) -> list[_sm.Action] | None:
        p = self.params
        dom = self.dominant_side
        opp = self.opposite_side
        if dom is None or opp is None or tau_sec < p.mode_a_tp_min_tau_sec:
            return None

        opp_book = book_up if opp == "Up" else book_dn
        peg = self._bid_peg(opp_book, 0)
        tp_cap = min(
            p.mode_a_tp_max_opp_price,
            1.0 - self.dominant_vwap - p.mode_a_tp_min_margin_cents,
        )
        if peg is not None and peg <= tp_cap + 1e-9:
            qty = self.abs_net
            if not self._min_qty_ok(qty):
                return None
            self.phase = _WP.TP_LOCKING
            return self._reconcile(opp, peg, qty, _OI.TP_LOCK, ts_ns)

        # Hysteresis guard: keep resting TP_LOCK alive across minor 0.04 <-> 0.05 book flickers
        ao = self.active_order
        if (
            ao is not None
            and ao.intent == _OI.TP_LOCK
            and ao.outcome == opp
            and ao.price <= tp_cap + 1e-9
            and (
                peg is None
                or peg <= p.mode_a_tp_max_opp_price + p.mode_a_tp_cancel_hyst_cents + 1e-9
            )
        ):
            self.phase = _WP.TP_LOCKING
            return []

        return None

    # ------------------------------------------------------------------
    # Priority 4A: Mode A Build / Scale Engine ([0.80, 0.98] Maker-First)
    # ------------------------------------------------------------------

    def _evaluate_mode_a_build(
        self,
        ts_ns: int,
        t_rel: float,
        tau_sec: float,
        book_up: _sm.BookTop,
        book_dn: _sm.BookTop,
        mid_up: float,
        p_fair_up: float | None,
    ) -> list[_sm.Action]:
        p = self.params
        acts: list[_sm.Action] = []

        # Late US pause if Mode B fallback is disabled
        utc_hour = datetime.fromtimestamp(self.window_start_ns / 1e9, tz=UTC).hour
        if (
            utc_hour in p.mode_a_skip_utc_hours
            and not p.mode_a_late_us_fallback_mode_b
            and self.dominant_side is None
        ):
            return self._block("late_us_paused", acts)

        if t_rel < p.mode_a_start_sec - 1e-9:
            return self._block("early_open_toxicity_guard", acts)
        if tau_sec <= p.mode_a_cutoff_sec + 1e-9:
            return self._block("entry_cutoff", acts)
        if ts_ns < self.cancel_cooldown_until_ns:
            return self._block("cancel_cooldown", acts, _WP.COOLDOWN)
        if self.flips > p.max_flips or (
            self.dominant_side is None
            and self.sl_exits > 0
            and self.reversals_entered >= p.max_flips
        ):
            return self._block("max_flips_reached", acts)
        if p.post_tp_lockout and self.dominant_side is None:
            locked_by_tp = self.mode_a_tp_cycles > 0 or (
                self.mode_b_pair_cycles > 0 and not p.dual_band_allow_mode_a_after_mode_b
            )
            if locked_by_tp:
                return self._block("post_tp_lockout", acts)
        if (
            p.max_window_lead_flips >= 0
            and self.total_lead_flips > p.max_window_lead_flips
            and self.dominant_side is None
        ):
            return self._block("max_window_lead_flips", acts)
        if self.flips >= 1 and self.dominant_side is None and tau_sec < p.reversal_min_tau_sec:
            return self._block("post_flip_late", acts)
        if (
            p.max_open_crosses > 0
            and self.open_crosses >= p.max_open_crosses
            and self.dominant_side is None
        ):
            return self._block("max_open_crosses", acts)
        if (
            p.reject_complement_desync
            and self.active_order is None
            and book_up.bid > 0.0
            and book_dn.ask > 0.0
            and abs(book_up.bid + book_dn.ask - 1.0) >= _DESYNC_THR
        ):
            self._record_blocked("complement_desync")
            return acts

        dom = self.dominant_side
        side: _sm.Outcome = dom if dom is not None else ("Up" if mid_up >= 0.50 else "Down")
        side_book = book_up if side == "Up" else book_dn

        if self._check_adverse_shock(side, ts_ns, mode="mode_a"):
            self.cancel_cooldown_until_ns = max(
                self.cancel_cooldown_until_ns,
                ts_ns + int(p.cancel_cooldown_sec * 1e9),
            )
            return self._block("adverse_spot_shock", acts, _WP.COOLDOWN)

        eff_offset = p.bid_offset_ticks + (
            0 if p.mode_a_entry_mode == "taker_fak" else self._perp_ofi_offset_add(side, ts_ns)
        )
        peg = self.last_best_bid_peg = self._bid_peg(side_book, eff_offset)
        is_taker_mode = p.mode_a_entry_mode == "taker_fak"
        is_hybrid_mode = p.mode_a_entry_mode == "hybrid"
        ref_px = side_book.ask if is_taker_mode else peg
        if ref_px is None or ref_px <= 0.0 or (is_taker_mode and side_book.ask >= 0.99):
            return self._block("invalid_book", acts)
        if side_book.ask - side_book.bid > p.max_book_spread + 1e-9:
            return self._block("wide_spread", acts)

        # Effective Mode A price band: [0.80, 0.98], with self-healing vol-regime adaptation
        lo_px = p.mode_a_min_price
        vol_sz_mult = 1.0
        if dom is None and p.vol_regime_adapt_enabled:
            px_add, vol_sz_mult, _, _ = vol_regime_adjustments(
                self._intel,
                ts_ns,
                ttl_sec=p.intel_stale_ttl_sec,
                elevated_min_price_add=p.vol_elevated_min_price_add,
                elevated_size_mult=p.vol_elevated_size_mult,
                extreme_min_price_add=p.vol_extreme_min_price_add,
                extreme_size_mult=p.vol_extreme_size_mult,
            )
            lo_px = min(p.mode_a_max_price, round(lo_px + px_add, 4))
        if self.flips >= 1 and dom is None:
            lo_px = max(lo_px, p.reversal_min_price)
        if tau_sec <= p.mode_a_late_trap_tau_sec + 1e-9:
            lo_px = max(lo_px, p.mode_a_late_trap_max_price)
        hi_px = p.mode_a_max_price

        if ref_px < lo_px - 1e-9 or ref_px > hi_px + 1e-9:
            ao = self.active_order
            if (
                not is_taker_mode
                and p.sticky_resting_bid
                and ao is not None
                and ao.intent == _OI.BUILD
                and ao.outcome == side
                and ref_px > hi_px + 1e-9
                and lo_px - 1e-9 <= ao.price <= hi_px + 1e-9
            ):
                self.phase = _WP.BUILDING
                return acts
            return self._block("price_out_of_band", acts)

        # TWAP-BS positive fair-value edge discipline (check BOTH new quote AND resting order!)
        p_fair_side: float | None = None
        if p_fair_up is None and p.require_bs_fair_value:
            return self._block("missing_spot_open", acts)
        if p_fair_up is not None:
            p_fair_side = p_fair_up if side == "Up" else 1.0 - p_fair_up
            ao = self.active_order
            if (
                not is_taker_mode
                and ao is not None
                and ao.intent == _OI.BUILD
                and ao.outcome == side
                and (p_fair_side - ao.price) < p.mode_a_min_edge_bs - 0.01 - 1e-9
            ):
                return self._block("stale_overpriced_bid", acts)
            fee_adj = (
                p.taker_fee_theta * ref_px * (1.0 - ref_px)
                if is_taker_mode
                else 0.0
            )
            edge_bs = p_fair_side - (ref_px + fee_adj)
            if edge_bs < p.mode_a_min_edge_bs - 1e-9:
                return self._block("negative_twap_bs_edge", acts)

        # M-01: Keep partially-filled resting BUILD order alive instead of self-canceling remainder
        rem_shares = self.effective_max_net_shares - self.abs_net
        rem_budget = max(0.0, p.max_window_risk_cost_usdc - self.risk_increasing_cost_usdc)
        if p.max_window_cumulative_cost_usdc > 0.0:
            rem_budget = min(
                rem_budget,
                max(0.0, p.max_window_cumulative_cost_usdc - self.cumulative_cost_usdc),
            )
        ao = self.active_order
        if (
            not is_taker_mode
            and dom is not None
            and ao is not None
            and ao.intent == _OI.BUILD
            and ao.outcome == side
            and ao.size > _DUST * 0.1
            and ao.size <= rem_shares + 1e-9
            and ao.size * ao.price <= rem_budget + 1e-6
        ):
            assert peg is not None
            if peg < ao.price - 1e-9:
                return acts + self._cancel("requote_down")
            self.phase = _WP.BUILDING
            return acts

        # Respect no_add_higher ONLY if disabled; Mode A >= 0.80 allows multi-clip scaling
        if dom is not None and not p.mode_a_allow_add_higher:
            prior_max = self.up_max_fill_px if dom == "Up" else self.dn_max_fill_px
            if prior_max > 0.0 and ref_px > prior_max + 1e-9:
                return self._block("no_add_higher", acts)

        # Cooldown on subsequent clips
        if (
            dom is not None
            and (self.active_order is None or self.active_order.intent != _OI.BUILD)
            and self.last_add_ns > 0
            and (ts_ns - self.last_add_ns) / 1e9 < p.mode_a_add_cooldown_sec - 1e-9
        ):
            self._record_blocked("add_cooldown")
            return acts

        # SL-safe inventory and risk-increasing cost caps
        max_by_budget = math.floor((rem_budget / ref_px) + 1e-9) if ref_px > 0.0 else 0.0
        qty = min(self.effective_order_size, rem_shares, max_by_budget)
        if dom is None and vol_sz_mult < 0.999 and qty > p.min_order_shares:
            qty = max(p.min_order_shares, float(math.floor(qty * vol_sz_mult + 1e-9)))
        if not self._min_qty_ok(qty):
            return self._block("max_inventory_or_risk_cap", acts)

        # M-08 Hybrid fallback: Maker-First, cross with capped FAK near cutoff on high edge
        if (
            is_hybrid_mode
            and dom is None
            and tau_sec <= p.hybrid_fak_max_tau_sec + 1e-9
            and lo_px - 1e-9 <= side_book.ask <= hi_px + 1e-9
            and side_book.ask < 0.99
            and p_fair_side is not None
        ):
            fak_fee = p.taker_fee_theta * side_book.ask * (1.0 - side_book.ask)
            if (p_fair_side - (side_book.ask + fak_fee)) >= p.hybrid_fak_min_edge_bs - 1e-9:
                if ts_ns < self._tbld_until:
                    self._record_blocked("taker_build_backoff")
                    return acts
                if self.active_order is not None:
                    return acts + self._cancel("hybrid_fak_escalate")
                if self._is_taker_build_inflight(ts_ns):
                    return acts
                limit_px = min(
                    hi_px,
                    round(math.ceil((side_book.ask + p.taker_slip_cap) / _TICK - 1e-9) * _TICK, 4),
                )
                self.phase = _WP.BUILDING
                return acts + [_sm.PlaceTakerBuy(side, qty, limit_px, _OI.BUILD)]

        if is_taker_mode:
            if ts_ns < self._tbld_until:
                self._record_blocked("taker_build_backoff")
                return acts
            if self._is_taker_build_inflight(ts_ns):
                return acts
            # Strict cap at hi_px (NEVER repeats pure_mm.py:476 0.99 over-sweep bug!)
            limit_px = min(
                hi_px,
                round(math.ceil((side_book.ask + p.taker_slip_cap) / _TICK - 1e-9) * _TICK, 4),
            )
            self.phase = _WP.BUILDING
            return acts + [_sm.PlaceTakerBuy(side, qty, limit_px, _OI.BUILD)]

        assert peg is not None
        self.phase = _WP.BUILDING
        return acts + self._reconcile(side, peg, qty, _OI.BUILD, ts_ns)

    # ------------------------------------------------------------------
    # Priority 4B: Mode B Build Engine ([0.15, 0.48] Contrarian Maker)
    # ------------------------------------------------------------------

    def _evaluate_mode_b_build(
        self,
        ts_ns: int,
        t_rel: float,
        tau_sec: float,
        book_up: _sm.BookTop,
        book_dn: _sm.BookTop,
        mid_up: float,
        p_fair_up: float | None,
        *,
        dual_band_probe: bool = False,
    ) -> list[_sm.Action] | None:
        p = self.params
        acts: list[_sm.Action] = []

        if t_rel < p.mode_b_start_sec - 1e-9:
            return None if dual_band_probe else self._block("early_open_toxicity_guard", acts)
        if tau_sec <= p.mode_b_cutoff_sec + 1e-9:
            return None if dual_band_probe else self._block("mode_b_entry_cutoff", acts)
        if ts_ns < self.cancel_cooldown_until_ns:
            return None if dual_band_probe else self._block("cancel_cooldown", acts, _WP.COOLDOWN)
        if (
            p.reject_complement_desync
            and self.active_order is None
            and book_up.bid > 0.0
            and book_dn.ask > 0.0
            and abs(book_up.bid + book_dn.ask - 1.0) >= _DESYNC_THR
        ):
            if dual_band_probe:
                return None
            self._record_blocked("complement_desync")
            return acts

        # Mode B targets the UNDERDOG (< 0.50); if already holding a leg, only add on same
        # side at lower-or-equal price (no_add_higher=True strictly enforced below 0.50!)
        dom = self.dominant_side
        if dom is not None:
            side: _sm.Outcome = dom
        else:
            side = "Up" if mid_up < 0.50 else "Down"
        side_book = book_up if side == "Up" else book_dn

        if self._check_adverse_shock(side, ts_ns, mode="mode_b"):
            self.cancel_cooldown_until_ns = max(
                self.cancel_cooldown_until_ns,
                ts_ns + int(p.cancel_cooldown_sec * 1e9),
            )
            if dual_band_probe:
                return None
            return self._block("adverse_spot_shock", acts, _WP.COOLDOWN)

        peg = self.last_best_bid_peg = self._bid_peg(side_book, p.bid_offset_ticks)
        if peg is None:
            return None if dual_band_probe else self._block("invalid_book", acts)
        if (
            self.active_order is None
            and side_book.ask - side_book.bid > p.max_book_spread + 1e-9
        ):
            return None if dual_band_probe else self._block("wide_spread", acts)
        if peg < p.mode_b_min_price - 1e-9 or peg > p.mode_b_max_price + 1e-9:
            return None if dual_band_probe else self._block("mode_b_price_out_of_band", acts)

        # Positive TWAP-BS fair-value edge gate (proved +35.3% vs -5.4% in 1.00x RV 1s Mode B)
        if p_fair_up is None and p.require_bs_fair_value:
            return None if dual_band_probe else self._block("missing_spot_open", acts)
        if p_fair_up is not None:
            p_fair_side = p_fair_up if side == "Up" else 1.0 - p_fair_up
            edge_bs = p_fair_side - peg
            if edge_bs < p.mode_b_min_edge_bs - 1e-9:
                return None if dual_band_probe else self._block("mode_b_negative_edge", acts)

        mb_cap = (
            min(self.effective_max_net_shares, p.mode_b_max_net_shares)
            if p.mode_b_max_net_shares > 0.0
            else self.effective_max_net_shares
        )
        rem_shares = mb_cap - self.abs_net
        rem_budget = max(0.0, p.max_window_risk_cost_usdc - self.risk_increasing_cost_usdc)
        if p.max_window_cumulative_cost_usdc > 0.0:
            rem_budget = min(
                rem_budget,
                max(0.0, p.max_window_cumulative_cost_usdc - self.cumulative_cost_usdc),
            )
        # M-01: Keep partially-filled resting Mode B BUILD order alive
        ao = self.active_order
        if (
            dom is not None
            and ao is not None
            and ao.intent == _OI.BUILD
            and ao.outcome == side
            and ao.size > _DUST * 0.1
            and ao.size <= rem_shares + 1e-9
            and ao.size * ao.price <= rem_budget + 1e-6
        ):
            if peg < ao.price - 1e-9:
                return acts + self._cancel("requote_down")
            self.phase = _WP.BUILDING
            return acts

        if dom is not None and p.mode_b_no_add_higher:
            prior_min = self.up_min_fill_px if dom == "Up" else self.dn_min_fill_px
            if peg > prior_min + 1e-9:
                return self._block("mode_b_no_add_higher", acts)

        if (
            dom is not None
            and (self.active_order is None or self.active_order.intent != _OI.BUILD)
            and self.last_add_ns > 0
            and (ts_ns - self.last_add_ns) / 1e9 < p.mode_b_add_cooldown_sec - 1e-9
        ):
            self._record_blocked("add_cooldown")
            return acts

        base_clip = max(p.min_order_shares, round(self.effective_order_size * p.mode_b_clip_scale))
        max_by_budget = math.floor((rem_budget / peg) + 1e-9) if peg > 0.0 else 0.0
        qty = min(base_clip, rem_shares, max_by_budget)
        if not self._min_qty_ok(qty):
            return None if dual_band_probe else self._block("max_inventory_or_risk_cap", acts)

        self.phase = _WP.BUILDING
        return acts + self._reconcile(side, peg, qty, _OI.BUILD, ts_ns)

    # ------------------------------------------------------------------
    # Maker Order Reconciliation (FIFO-Preserving Lazy Requote)
    # ------------------------------------------------------------------

    def _reconcile(
        self,
        outcome: _sm.Outcome,
        price: float,
        size: float,
        intent: _sm.OrderIntent,
        ts_ns: int,
    ) -> list[_sm.Action]:
        ao = self.active_order
        if ao is None:
            return [_sm.PlaceMakerBid(outcome=outcome, price=price, size=size, intent=intent)]
        if self._pcid == ao.client_order_id:
            return []
        if ao.outcome != outcome or ao.intent != intent:
            return self._cancel("intent_change")
        if intent in _HEDGE_INTENTS and abs(size - ao.size) >= _DUST:
            return self._cancel("hedge_resize")

        drift = self.params.lazy_requote_max_ticks * _TICK + 1e-9
        age_sec = (ts_ns - ao.created_ns) / 1e9
        # M-04: 0-tick tolerance on downward book drops (never sit overpriced above dropping bid!)
        is_down = price < ao.price - 1e-9
        if is_down:
            return self._cancel("requote_down")
        stale_sec = self.params.stale_order_sec
        stale = (
            stale_sec > 0.0
            and age_sec >= stale_sec
            and not (self.params.sticky_resting_bid and intent == _OI.BUILD)
        )
        rest_sec = -1.0 if ao.accepted_ns is None else (ts_ns - ao.accepted_ns) / 1e9
        if (abs(price - ao.price) <= drift and not stale) or (
            rest_sec < 0.0 or rest_sec < self.params.min_order_rest_sec - 1e-9
        ):
            return []
        return self._cancel("stale_order" if stale else "requote")

    # ------------------------------------------------------------------
    # Mid-Window MERGE Recycling & Order Callbacks
    # ------------------------------------------------------------------

    def check_merge(self, ts_ns: int) -> _sm.RequestMerge | None:
        avail = self.matched_shares - self.pending_merge_shares
        if avail < max(_DUST, self.params.min_merge_shares) - 1e-9:
            return None
        if self.last_merge_req_ns > 0 and ts_ns - self.last_merge_req_ns < _MERGE_DEBOUNCE_NS:
            return None
        self.pending_merge_shares += avail
        self.last_merge_req_ns = ts_ns
        self.merge_requests += 1
        up_vwap = (self.up_cost / self.up_shares) if self.up_shares > 1e-9 else 1.0
        dn_vwap = (self.dn_cost / self.dn_shares) if self.dn_shares > 1e-9 else 1.0
        self._last_merge_was_mode_b = (
            self.window_mode == "mode_b" or min(up_vwap, dn_vwap) < 0.50 - 1e-9
        )
        return _sm.RequestMerge(condition_id=self.condition_id, matched_shares=avail)

    def on_merge_complete(self, merged_shares: float) -> None:
        m = min(max(0.0, merged_shares), self.up_shares, self.dn_shares)
        if m <= 0.0:
            return
        released_cost = 0.0
        for leg in ("up", "dn"):
            sh = getattr(self, f"{leg}_shares")
            cost = getattr(self, f"{leg}_cost")
            rem = 0.0 if sh - m <= 1e-9 else sh - m
            leg_rel = cost if rem == 0.0 else (m * cost / sh)
            released_cost += leg_rel
            setattr(self, f"{leg}_shares", rem)
            setattr(self, f"{leg}_cost", 0.0 if rem == 0.0 else max(0.0, cost - leg_rel))
        self.merged_shares += m
        self.pending_merge_shares = max(0.0, self.pending_merge_shares - m)
        # B-06 / Multi-Cycle: Release merged principal & reset price bounds when cycle closes flat
        allow_recycle = self._last_merge_was_mode_b or (
            self.params.multi_cycle_merge_release and not self._in_sl
        )
        if self.abs_net <= _DUST and allow_recycle:
            self.risk_increasing_cost_usdc = max(
                0.0, self.risk_increasing_cost_usdc - released_cost
            )
            self.up_min_fill_px = 1.0
            self.dn_min_fill_px = 1.0
            self.up_max_fill_px = 0.0
            self.dn_max_fill_px = 0.0
            self._last_merge_was_mode_b = False

    on_merge_confirmed = on_merge_complete

    def on_order_acked(
        self,
        client_order_id: str,
        outcome: _sm.Outcome,
        price: float,
        size: float,
        intent: _sm.OrderIntent,
        ts_ns: int,
    ) -> None:
        ts_ns = max(ts_ns, self._now)
        self._now = ts_ns
        self.active_order = _sm.ActiveOrder(client_order_id, outcome, price, size, intent, ts_ns)
        if self._pcid == client_order_id:
            self._pcid = None

    def on_order_venue_accepted(self, client_order_id: str, ts_ns: int) -> None:
        ts_ns = max(ts_ns, self._now)
        self._now = ts_ns
        if self.active_order is not None and self.active_order.client_order_id == client_order_id:
            if self.active_order.accepted_ns is None:
                self.active_order.accepted_ns = ts_ns

    def on_taker_submitted(
        self,
        client_order_id: str,
        ts_ns: int,
        shares: float = 0.0,
        intent: _sm.OrderIntent | None = None,
    ) -> None:
        _ = shares
        ts_ns = max(ts_ns, self._now)
        self._now = ts_ns
        if intent == _OI.BUILD:
            self._pending_taker_build_id = client_order_id
            self._tbld_ns = ts_ns
        else:
            self._pending_taker_sl_id = client_order_id
            self._pending_taker_intent = intent
            self._tsl_ns = ts_ns

    def on_order_canceled(self, client_order_id: str | None = None) -> None:
        if self.active_order is not None and client_order_id in (
            None,
            self.active_order.client_order_id,
        ):
            if self.active_order.intent in _SL_INTENTS:
                self._in_sl = False
            self.active_order = None
        if client_order_id in (None, self._pcid):
            self._pcid = None
        if client_order_id in (None, self._pending_taker_sl_id):
            self._pending_taker_sl_id = None
            self._pending_taker_intent = None
            self._in_sl = False
        if client_order_id in (None, self._pending_taker_build_id):
            self._pending_taker_build_id = None

    def on_order_rejected(
        self,
        client_order_id: str | None = None,
        reason: str = "",
        ts_ns: int = 0,
        intent: _sm.OrderIntent | None = None,
    ) -> None:
        was_sl = (
            intent == _OI.HARD_SL
            or (
                client_order_id is not None
                and client_order_id == self._pending_taker_sl_id
                and self._pending_taker_intent == _OI.HARD_SL
            )
            or (intent is None and self.phase == _WP.HARD_SL and self.active_order is None)
        )
        was_build = not was_sl and (
            intent == _OI.BUILD
            or (client_order_id is not None and client_order_id == self._pending_taker_build_id)
        )
        self.on_order_canceled(client_order_id)
        if was_sl and (not reason or any(k in reason.lower() for k in _FAK_KEYS)):
            now = max(ts_ns, self._now) if ts_ns > 0 else self._now
            self._now = now
            ms = _HARD_SL_BACKOFF_MS[min(self._hsl_rej, len(_HARD_SL_BACKOFF_MS) - 1)]
            self._hsl_rej += 1
            self._hsl_until = max(self._hsl_until, now + ms * 1_000_000)
        elif was_build and (not reason or any(k in reason.lower() for k in _FAK_KEYS)):
            now = max(ts_ns, self._now) if ts_ns > 0 else self._now
            self._now = now
            ms = _BUILD_FAK_BACKOFF_MS[min(self._tbld_rej, len(_BUILD_FAK_BACKOFF_MS) - 1)]
            self._tbld_rej += 1
            self._tbld_until = max(self._tbld_until, now + ms * 1_000_000)

    def on_fill(
        self,
        outcome: _sm.Outcome,
        qty: float,
        price: float,
        is_taker: bool,
        ts_ns: int,
        fee: float = 0.0,
        client_order_id: str | None = None,
        intent: _sm.OrderIntent | None = None,
        order_closed: bool = True,
    ) -> None:
        if qty <= 0.0:
            return
        ts_ns = max(ts_ns, self._now)
        self._now = ts_ns
        prev_dom = self.dominant_side
        prev_abs = self.abs_net

        if outcome == "Up":
            self.up_shares += qty
            self.up_cost += qty * price
            self.up_max_fill_px = max(self.up_max_fill_px, price)
            self.up_min_fill_px = min(self.up_min_fill_px, price)
        else:
            self.dn_shares += qty
            self.dn_cost += qty * price
            self.dn_max_fill_px = max(self.dn_max_fill_px, price)
            self.dn_min_fill_px = min(self.dn_min_fill_px, price)

        self.sizing_frozen = True
        self._mode_locked = True
        self.total_fees += max(0.0, fee)
        if is_taker:
            self.taker_fills += 1
        else:
            self.maker_fills += 1

        # Track cumulative spend & SL-safe risk-increasing cost
        self.cumulative_cost_usdc += qty * price + max(0.0, fee)
        if self.abs_net > prev_abs + 1e-9:
            self.risk_increasing_cost_usdc += qty * price + max(0.0, fee)

        if self.active_order is not None and client_order_id in (
            None,
            self.active_order.client_order_id,
        ):
            rem = self.active_order.size - qty
            if rem <= max(1e-6, _DUST * 0.1):
                self.active_order = None
                self._pcid = None
            else:
                self.active_order.size = rem

        if (prev_dom is None or outcome == prev_dom) and (
            order_closed or self.active_order is None
        ):
            self.last_add_ns = ts_ns

        if (
            (client_order_id is not None and client_order_id == self._pending_taker_sl_id)
            or (client_order_id is None and is_taker and intent != _OI.BUILD)
        ):
            self._hsl_rej = 0
            self._hsl_until = 0
            if order_closed:
                self._pending_taker_sl_id = None
                self._pending_taker_intent = None
        if (
            (client_order_id is not None and client_order_id == self._pending_taker_build_id)
            or (client_order_id is None and is_taker and intent == _OI.BUILD)
        ):
            self._tbld_rej = 0
            self._tbld_until = 0
            if order_closed:
                self._pending_taker_build_id = None

        if prev_dom is None and self.sl_exits > 0 and self.dominant_side is not None:
            self.reversals_entered += 1

        if prev_dom is not None and outcome != prev_dom and (
            self.abs_net <= _DUST or self.dominant_side != prev_dom
        ):
            is_sl_exit = intent in _SL_INTENTS or (
                intent is None and (self._in_sl or self.phase in _SL_PHASES)
            )
            if is_sl_exit:
                self.sl_exits += 1
                self.flips += 1
                self._in_sl = False
                self._hsl_rej = 0
                self._hsl_until = 0
            elif intent == _OI.TP_LOCK or self.phase == _WP.TP_LOCKING:
                self.tp_cycles += 1
                if self.window_mode == "mode_b":
                    self.mode_b_pair_cycles += 1
                else:
                    self.mode_a_tp_cycles += 1
                self._in_sl = False
            self.phase = _WP.IDLE

    def on_window_settled(
        self,
        *,
        net_pnl: float,
        total_cost: float,
        winner: str | None = None,
        ts_ns: int = 0,
    ) -> None:
        """Notify shared regime tracker upon window settlement (idempotent)."""
        _ = winner
        if self._settled_notified:
            return
        self._settled_notified = True
        self._regime_tracker.on_window_settled(
            window_mode=self.window_mode,
            net_pnl=net_pnl,
            total_cost=total_cost,
            sigma_1m_bps=self._current_sigma_1m_bps(),
            params=self.params,
            ts_ns=ts_ns or self._now,
        )

    def drain_probes(self) -> list[dict[str, Any]]:
        return []

    def pricing_snapshot(self) -> dict[str, Any]:
        return {
            "spot_twap_open": None if self.spot_open is None else round(self.spot_open, 2),
            "sigma_1m_bps": (
                None
                if (sig := self._current_sigma_1m_bps()) is None
                else round(sig, 2)
            ),
            "p_twap_bs_up": (
                None if self.last_p_twap_bs_up is None else round(self.last_p_twap_bs_up, 4)
            ),
            "delta_cents_per_bp": None,
            "best_bid_peg": (
                None if self.last_best_bid_peg is None else round(self.last_best_bid_peg, 4)
            ),
            "flips": self.flips,
            "mid_up": None if self.last_mid_up is None else round(self.last_mid_up, 4),
            "whipsaw_crosses": self.open_crosses,
            "tp_cycles": self.tp_cycles,
            "window_mode": self.window_mode,
            "regime_active": self._regime_tracker.active_regime,
            "sizing_frozen": self.sizing_frozen,
            "effective_clip_shares": self.effective_order_size,
            "effective_max_net_shares": self.effective_max_net_shares,
            "sizing_reason": getattr(self.sizing_decision, "reason", None),
        }

    def get_metrics(self) -> dict[str, Any]:
        return {
            "condition_id": self.condition_id,
            "window_mode": self.window_mode,
            "regime_active": self._regime_tracker.active_regime,
            "regime_switch_reason": self._regime_tracker.last_switch_reason,
            "up_shares": self.up_shares,
            "dn_shares": self.dn_shares,
            "up_cost": self.up_cost,
            "dn_cost": self.dn_cost,
            "risk_increasing_cost_usdc": self.risk_increasing_cost_usdc,
            "net_shares": self.net_shares,
            "matched_shares": self.matched_shares,
            "merged_shares": self.merged_shares,
            "dominant_side": self.dominant_side,
            "dominant_vwap": self.dominant_vwap,
            "flips": self.flips,
            "sl_exits": self.sl_exits,
            "tp_cycles": self.tp_cycles,
            "maker_fills": self.maker_fills,
            "taker_fills": self.taker_fills,
            "merge_requests": self.merge_requests,
            "open_crosses": self.open_crosses,
            "total_fees": self.total_fees,
            "last_mid_up": self.last_mid_up,
            "last_best_bid_peg": self.last_best_bid_peg,
            "last_p_twap_bs_up": self.last_p_twap_bs_up,
            "phase": self.phase.value,
            "hard_sl_rejects": self._hsl_rej,
            "cancels_by_reason": dict(self.cancels_by_reason),
            "blocked_by_reason": dict(self.blocked_by_reason),
        }


__all__ = [
    "AlmachBtc5mParams",
    "AlmachBtc5mRegimeTracker",
    "AlmachBtc5mStateMachine",
]
