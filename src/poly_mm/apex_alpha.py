"""ApexAlpha: Multi-sleeve maximum-profitability Polymarket strategy engine.

Synthesized from the 2026-12-10 quantitative research trilogy:
- ``01_strategy_forensics.md``: live-vs-paper divergence, 525ms FAK drift, anti-chase OFI,
  elimination of deep-discount toxic fills and 5m coin-flip maker adverse selection.
- ``02_short_horizon_alpha.md``: BTC 15m fat-tail fair-value dislocation + 2-tranche dip
  scaling, ETH 5m uncorrelated opening favorite continuation, 20s frozen-book guard, and
  100% hold-to-settlement convexity preservation.
- ``03_macro_intel_and_sizing.md``: 65% RV60 + 35% DVOL blended volatility + Student-t(12)
  calibration, anti-chase ``spot_ofi_15m`` / ``cb_prem_z_4h`` / ``ret_5m`` guards, and
  Capped-Edge Calibrated Fractional Kelly sizing with CPPI drawdown braking.

Hard invariants (all 3 sleeve modes):
1. **100% Buy-Only & 100% Hold-to-Settlement**: NEVER emits ``SELL``, ``TP_LOCK``,
   ``SOFT_SL``, or ``HARD_SL`` actions.
2. **20-Second Stale/Frozen Book Guard**: blocks entry whenever L1 quotes stop moving
   for ``> max_book_frozen_sec`` or before ``min_book_updates_before_entry`` quotes arrive.
3. **Hard Price Floor (never below 0.15)**, complement desync check, spread check, and
   dynamic EV-proportional Capped-FAK limit pricing.
4. **Zero Lookahead**: strictly causal Binance spot, ``HarMr1hTracker`` closed 1m bars,
   and ``MarketIntelSnapshot`` (fail-open when warming up / stale).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from poly_mm import state_machine as _sm
from poly_mm.convex_reversal import ConvexRegimeStats, compute_causal_regime_stats
from poly_mm.har_mr_1h import (
    MS_PER_MIN,
    NS_PER_MS,
    NS_PER_SEC,
    Closed1mBar,
    HarMr1hTracker,
    effective_taker_ask,
)
from poly_mm.intel import (
    MarketIntelSnapshot,
    compute_calibrated_kelly_shares,
    student_t_cdf_df12,
)

_TICK = 0.01
_DUST = 1.0
_HARD_MIN_PRICE_FLOOR = 0.15
_MERGE_POLL_NS = 15_000_000_000
_TAKER_INFLIGHT_NS = 10_000_000_000
_BUILD_FAK_BACKOFF_MS: tuple[int, ...] = (250, 500, 1000, 2000, 4000)
_FAK_REJECT_KEYS: tuple[str, ...] = (
    "no orders found to match",
    "fak",
    "fok",
    "ioc",
    "no_match",
    "not_crossed",
    "insufficient",
    "liquidity",
)

ApexSleeveMode = Literal["convex_dislocation", "calibrated_har_fav", "open_fav_momentum"]
ApexVolMode = Literal["rv60_dvol_65_35", "dvol_heavy", "har_blend"]


def _floor_tick(price: float, tick: float = _TICK) -> float:
    return round(math.floor(price / tick + 1e-9) * tick, 4)


@dataclass(frozen=True, slots=True)
class ApexFairValue:
    """Point-in-time Student-t(df=12) fair-value diagnostics for ApexAlpha."""

    p_up: float
    sigma_1m_bps: float
    eff_sigma_1m_bps: float
    vol_source: str
    tau_sec: float
    dist_up_bps: float
    z_up: float
    impulse_up_bps: float | None


class ApexAlphaParams(BaseModel):
    """Strict Pydantic v2 parameter schema for :class:`ApexAlphaStateMachine`."""

    model_config = ConfigDict(extra="forbid")

    # Sleeve mode & market horizon
    sleeve_mode: ApexSleeveMode = "convex_dislocation"
    interval_mins: int = Field(default=15, gt=0)
    entry_start_sec: float = Field(default=45.0, ge=0.0)
    entry_cutoff_sec: float = Field(default=90.0, ge=0.0)
    entry_end_sec: float | None = Field(default=None, gt=0.0)
    skip_utc_hours: tuple[int, ...] = ()

    # Mandatory safety guards (all sleeve modes)
    entry_min_price: float = Field(default=0.18, ge=_HARD_MIN_PRICE_FLOOR, le=0.95)
    entry_max_price: float = Field(default=0.48, ge=_HARD_MIN_PRICE_FLOOR, le=0.96)
    max_book_spread: float = Field(default=0.04, gt=0.0, le=0.50)
    reject_complement_desync: bool = True
    min_complement_ask_sum: float = Field(default=0.94, gt=0.0, le=1.20)
    max_complement_ask_sum: float = Field(default=1.08, gt=0.50, le=1.50)
    max_book_frozen_sec: float = Field(default=20.0, gt=0.0, le=300.0)
    min_book_updates_before_entry: int = Field(default=2, ge=1, le=20)
    spot_max_stale_sec: float = Field(default=5.0, gt=0.0, le=60.0)
    require_spot_fresh: bool = True

    # Pricing engine (blended vol + Student-t(df=12))
    vol_mode: ApexVolMode = "rv60_dvol_65_35"
    dvol_vol_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    vol_mult: float = Field(default=1.20, gt=0.1, le=3.0)
    twap_open_sec: float = Field(default=0.0, ge=0.0, le=300.0)
    default_sigma_1m_bps: float = Field(default=8.0, gt=0.0)
    min_sigma_1m_bps: float = Field(default=4.0, gt=0.0)
    max_sigma_1m_bps: float = Field(default=45.0, gt=0.0)
    max_vr_5m: float = Field(default=0.0, ge=0.0, le=10.0)
    max_er_30m: float = Field(default=0.0, ge=0.0, le=1.0)
    intel_stale_ttl_sec: float = Field(default=180.0, ge=30.0, le=3600.0)

    # Signal & anti-chase thresholds
    min_taker_ev: float = Field(default=0.07, ge=0.0, le=0.50)
    max_taker_ev: float = Field(default=0.22, ge=0.0, le=1.0)
    min_p_side: float = Field(default=0.0, ge=0.0, le=0.99)
    impulse_lookback_sec: float = Field(default=10.0, ge=1.0, le=60.0)
    min_impulse_bps: float = Field(default=2.0, ge=0.0, le=100.0)
    pure_dislocation_ev: float = Field(default=0.095, ge=0.0, le=0.50)
    max_side_spot_ofi_15m: float | None = Field(default=0.02, ge=-0.5, le=0.5)
    max_side_spot_ofi_5m: float | None = Field(default=0.04, ge=-0.5, le=0.5)
    max_side_cb_prem_z: float | None = Field(default=None, ge=-10.0, le=10.0)
    max_ret_5m_exhaustion_bps: float | None = Field(default=None, ge=0.0, le=500.0)
    open_fav_prior_edge: float = Field(default=0.06, ge=0.0, le=0.30)

    # 2-Tranche Dip Scaling & window exposure limits
    max_entries_per_window: int = Field(default=2, ge=1, le=4)
    scale_min_drop: float = Field(default=0.09, ge=0.0, le=0.50)
    max_window_risk_pct: float = Field(default=0.16, gt=0.0, le=0.50)

    # Dynamic EV-proportional FAK slip cap & fee schedule
    taker_fee_theta: float = Field(default=0.05, ge=0.0, le=1.0)
    taker_slip_cap: float = Field(default=0.04, ge=0.0, le=0.20)
    slip_ev_fraction: float = Field(default=0.45, ge=0.0, le=1.0)
    min_post_slip_ev: float = Field(default=0.025, ge=0.0, le=0.50)

    # Capped-Edge Calibrated Fractional Kelly parameters
    kelly_fraction: float = Field(default=0.25, gt=0.0, le=1.0)
    edge_shrink: float = Field(default=0.65, gt=0.0, le=1.0)
    edge_cap: float = Field(default=0.075, gt=0.0, le=0.50)
    adverse_ev_threshold: float = Field(default=0.16, ge=0.0, le=1.0)
    adverse_ev_floor: float = Field(default=0.035, ge=0.0, le=0.50)
    max_single_risk_pct: float = Field(default=0.10, gt=0.0, le=0.50)
    free_reserve_pct: float = Field(default=0.05, ge=0.0, le=0.50)
    min_order_shares: float = Field(default=5.0, ge=1.0)
    max_order_shares: float = Field(default=40.0, ge=1.0)
    default_equity_usdc: float = Field(default=100.0, gt=0.0)
    cppi_enabled: bool = True
    min_merge_shares: float = Field(default=1.0, gt=0.0)

    @model_validator(mode="after")
    def _validate(self) -> ApexAlphaParams:
        if self.entry_min_price < _HARD_MIN_PRICE_FLOOR - 1e-9:
            raise ValueError(
                f"entry_min_price ({self.entry_min_price}) must be >= {_HARD_MIN_PRICE_FLOOR}"
            )
        if self.entry_min_price > self.entry_max_price:
            raise ValueError("entry_min_price must be <= entry_max_price")
        if self.min_sigma_1m_bps > self.max_sigma_1m_bps:
            raise ValueError("min_sigma_1m_bps must be <= max_sigma_1m_bps")
        if self.min_order_shares > self.max_order_shares:
            raise ValueError("min_order_shares must be <= max_order_shares")
        if self.min_complement_ask_sum >= self.max_complement_ask_sum:
            raise ValueError("min_complement_ask_sum must be < max_complement_ask_sum")
        if self.max_taker_ev > 0.0 and self.min_taker_ev > self.max_taker_ev:
            raise ValueError("min_taker_ev must be <= max_taker_ev when max_taker_ev > 0")
        dur_sec = self.interval_mins * 60.0
        if self.entry_end_sec is not None:
            if self.entry_start_sec >= self.entry_end_sec:
                raise ValueError("entry_start_sec must be < entry_end_sec")
            if self.entry_end_sec > dur_sec:
                raise ValueError("entry_end_sec must be <= window duration")
        elif self.entry_start_sec + self.entry_cutoff_sec >= dur_sec:
            raise ValueError(
                f"entry_start_sec ({self.entry_start_sec}) + entry_cutoff_sec "
                f"({self.entry_cutoff_sec}) must be < window duration ({dur_sec}s)"
            )
        for hr in self.skip_utc_hours:
            if not (0 <= hr <= 23):
                raise ValueError(f"Invalid UTC hour in skip_utc_hours: {hr}")
        return self


class ApexAlphaStateMachine:
    """Strictly causal, 100% Buy-Only, Hold-to-Settlement multi-sleeve state machine.

    Compatible with ``BuyOnlyFavoriteMMStrategy``, ``PaperBuyOnlyMMStrategy``, and
    ``ShadowPaperBuyOnlyMMStrategy``.
    """

    def __init__(
        self,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
        params: ApexAlphaParams,
        har_tracker: HarMr1hTracker | None = None,
    ) -> None:
        self.condition_id = condition_id
        self.window_start_ns = window_start_ns
        self.window_end_ns = window_end_ns
        self.params = params
        self.tracker = har_tracker if har_tracker is not None else HarMr1hTracker()

        self.window_mode: str = params.sleeve_mode
        self.effective_order_size: float = params.min_order_shares
        self.effective_max_net_shares: float = (
            params.max_order_shares * params.max_entries_per_window
        )
        self.sizing_frozen: bool = False
        self.sizing_decision: Any = None
        self._intel: MarketIntelSnapshot | None = None

        # Live/paper bankroll context for calibrated Kelly + CPPI
        self._equity_usdc: float = float(params.default_equity_usdc)
        self._free_usdc: float = float(params.default_equity_usdc)
        self._peak_equity_usdc: float = float(params.default_equity_usdc)

        # Spot anchor & causal ring buffer for snap-back impulse + optional 60s TWAP open
        self.spot_open: float | None = None
        self._spot_open_locked_from_twap: bool = False
        self._spot_hist: deque[tuple[int, float]] = deque()
        max_hist_sec = max(65.0, params.twap_open_sec + 15.0, params.impulse_lookback_sec + 10.0)
        self._spot_hist_max_ns: int = int(max_hist_sec * NS_PER_SEC)
        self._cached_regime_key: tuple[int, int] | None = None
        self._cached_regime_stats: ConvexRegimeStats | None = None
        self._refresh_exact_spot_open()

        # Frozen-book guard state
        self._last_book_tuple: tuple[float, float, float, float] | None = None
        self._last_book_change_ns: int = 0
        self._book_update_count: int = 0

        # Order & exponential FAK rejection backoff state
        self.active_order: _sm.ActiveOrder | None = None
        self._pcid: str | None = None
        self._pending_taker_id: str | None = None
        self._pending_taker_ts_ns: int = 0
        self._pending_taker_intent: _sm.OrderIntent | None = None
        self._build_rej_count: int = 0
        self._build_backoff_until_ns: int = 0

        # Inventory & tranche state (100% hold-to-settlement)
        self.phase: _sm.WindowPhase = _sm.WindowPhase.IDLE
        self.up_shares: float = 0.0
        self.dn_shares: float = 0.0
        self.up_cost: float = 0.0
        self.dn_cost: float = 0.0
        self.merged_shares: float = 0.0
        self.pending_merge_shares: float = 0.0
        self.total_fees: float = 0.0
        self.flips: int = 0
        self.sl_exits: int = 0
        self.tp_cycles: int = 0
        self.maker_fills: int = 0
        self.taker_fills: int = 0
        self.merge_requests: int = 0
        self.entries_count: int = 0
        self._entry_cids: set[str] = set()
        self._first_entry_side: _sm.Outcome | None = None
        self._last_fill_price: float | None = None
        self._window_cost_usdc: float = 0.0

        # Telemetry
        self.last_mid_up: float | None = None
        self.last_best_bid_peg: float | None = None
        self.last_p_twap_bs_up: float | None = None
        self._last_fv: ApexFairValue | None = None
        self._cached_fallback_sigma_key: tuple[int, int] | None = None
        self._cached_fallback_sigma_val: float = float(params.default_sigma_1m_bps)
        self._now: int = 0
        self.last_merge_req_ns: int = 0
        self.cancels_by_reason: dict[str, int] = {}
        self.blocked_by_reason: dict[str, int] = {}

    # ---- Standard state-machine properties ----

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

    # ---- Bankroll, sizing & intel hooks ----

    def open_inventory_value_usdc(self) -> float:
        m = self.matched_shares
        u = (self.up_shares - m) * self.up_cost / self.up_shares if self.up_shares > 1e-9 else 0.0
        d = (self.dn_shares - m) * self.dn_cost / self.dn_shares if self.dn_shares > 1e-9 else 0.0
        return m + max(0.0, u) + max(0.0, d)

    def set_bankroll_context(
        self,
        equity_usdc: float,
        free_usdc: float,
        peak_equity_usdc: float | None = None,
    ) -> None:
        """Inject live/paper equity, free USDC, and HWM peak equity for calibrated Kelly + CPPI."""
        if math.isfinite(equity_usdc) and equity_usdc >= 0.0:
            self._equity_usdc = float(equity_usdc)
        if math.isfinite(free_usdc) and free_usdc >= 0.0:
            self._free_usdc = float(free_usdc)
        if (
            peak_equity_usdc is not None
            and math.isfinite(peak_equity_usdc)
            and peak_equity_usdc > 0.0
        ):
            self._peak_equity_usdc = max(float(peak_equity_usdc), self._equity_usdc)
        else:
            self._peak_equity_usdc = max(self._peak_equity_usdc, self._equity_usdc)

    set_equity_context = set_bankroll_context

    def set_dynamic_order_size(self, order_size: float, max_net: float | None = None) -> bool:
        busy = self.sizing_frozen or self.active_order or self.maker_fills or self.taker_fills
        if order_size <= 0.0 or busy or max(self.up_shares, self.dn_shares) > 1e-9:
            return False
        self.effective_order_size = float(order_size)
        if max_net is not None:
            self.effective_max_net_shares = max(
                float(max_net),
                self.params.max_order_shares * self.params.max_entries_per_window,
            )
        return True

    def set_unfrozen_sizing(self, decision: Any) -> bool:
        """Consume BankrollTracker SizingDecision without overriding calibrated Kelly caps."""
        eq = getattr(decision, "equity_usdc", None)
        free = getattr(decision, "free_usdc", None)
        peak = getattr(decision, "peak_equity_usdc", None)
        if eq is not None and free is not None:
            self.set_bankroll_context(
                float(eq),
                float(free),
                float(peak) if peak is not None else None,
            )
        self.sizing_decision = decision
        if self.sizing_frozen or self.maker_fills or self.taker_fills:
            return False
        self.effective_max_net_shares = max(
            self.effective_max_net_shares,
            self.params.max_order_shares * self.params.max_entries_per_window,
        )
        return True

    def freeze_sizing(self) -> None:
        self.sizing_frozen = True

    def clear_pending_cancel(self, client_order_id: str) -> None:
        if self._pcid == client_order_id:
            self._pcid = None

    def set_intel_snapshot(self, snap: MarketIntelSnapshot | None) -> None:
        """Attach the latest immutable ``MarketIntelSnapshot`` (non-blocking)."""
        self._intel = snap

    # ---- Spot anchor, volatility & fair value ----

    def _record_blocked(self, reason: str) -> None:
        self.blocked_by_reason[reason] = self.blocked_by_reason.get(reason, 0) + 1

    def _is_taker_inflight(self, ts_ns: int) -> bool:
        return bool(
            self._pending_taker_id is not None
            and ts_ns - self._pending_taker_ts_ns < _TAKER_INFLIGHT_NS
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
        phase: _sm.WindowPhase = _sm.WindowPhase.IDLE,
    ) -> list[_sm.Action]:
        self.phase = phase
        self._record_blocked(reason)
        return acts + self._cancel(reason)

    def _compute_preopen_twap(self, ts_ns: int | None = None) -> float | None:
        """Compute causal TWAP spot strictly over [start - twap_open_sec, start]."""
        twap_sec = self.params.twap_open_sec
        if twap_sec <= 0.0 or self.window_start_ns <= 0 or not self._spot_hist:
            return None
        if ts_ns is not None and ts_ns < self.window_start_ns:
            return None
        t0 = self.window_start_ns - int(twap_sec * NS_PER_SEC)
        t1 = self.window_start_ns
        pts = [(t, p) for t, p in self._spot_hist if t0 <= t <= t1 and p > 0.0]
        if len(pts) < 3:
            return None
        wsum = 0.0
        cov = 0.0
        for i in range(len(pts)):
            cur_t, cur_p = pts[i]
            nxt_t = pts[i + 1][0] if i + 1 < len(pts) else t1
            dt = max(0.0, (nxt_t - cur_t) / 1e9)
            if dt > 0.0:
                wsum += cur_p * dt
                cov += dt
        if cov >= min(20.0, twap_sec * 0.35) and wsum > 0.0:
            return wsum / cov
        return None

    def _lookup_tracker_window_open(self) -> float | None:
        if self.window_start_ns <= 0:
            return None
        start_ms = self.window_start_ns // NS_PER_MS
        bar_map = getattr(self.tracker, "_bar_by_open_ms", None)
        if self.params.twap_open_sec > 0.0 and isinstance(bar_map, dict):
            # Best closed-bar proxy for 60s TWAP[-60s, 0s] on mid-window restart: prev_bar OHLC4
            prev_bar = bar_map.get(start_ms - MS_PER_MIN)
            if prev_bar is not None and prev_bar.close > 0.0:
                ohlc4 = 0.25 * (prev_bar.open + prev_bar.high + prev_bar.low + prev_bar.close)
                if math.isfinite(ohlc4) and ohlc4 > 0.0:
                    return float(ohlc4)
        hr_open = self.tracker.get_hour_open(self.window_start_ns)
        if hr_open is not None and hr_open > 0.0:
            return float(hr_open)
        if isinstance(bar_map, dict):
            bar = bar_map.get(start_ms)
            if bar is not None and bar.open > 0.0:
                return float(bar.open)
            prev_bar = bar_map.get(start_ms - MS_PER_MIN)
            if prev_bar is not None and prev_bar.close > 0.0:
                return float(prev_bar.close)
        forming_ms = getattr(self.tracker, "_forming_open_ms", None)
        forming_open = getattr(self.tracker, "_forming_open", 0.0)
        forming_clean = bool(getattr(self.tracker, "_forming_clean_open", False))
        if forming_ms == start_ms and forming_clean and forming_open > 0.0:
            return float(forming_open)
        return None

    def _refresh_exact_spot_open(self, ts_ns: int | None = None) -> None:
        if self._spot_open_locked_from_twap and self.spot_open is not None and self.spot_open > 0.0:
            return
        if self.params.twap_open_sec > 0.0:
            twap = self._compute_preopen_twap(ts_ns)
            if twap is not None and math.isfinite(twap) and twap > 0.0:
                self.spot_open = float(twap)
                self._spot_open_locked_from_twap = True
                return
        if self.spot_open is not None and self.spot_open > 0.0:
            return
        seeded = self._lookup_tracker_window_open()
        if seeded is not None and math.isfinite(seeded) and seeded > 0.0:
            self.spot_open = seeded

    def set_spot_open(self, spot_open: float, *, clean: bool = True) -> None:
        """Anchor window open spot price without allowing dirty mid-window overwrites."""
        self._refresh_exact_spot_open(self._now if self._now > 0 else None)
        if self._spot_open_locked_from_twap and self.spot_open is not None:
            return
        if not clean:
            return
        if math.isfinite(spot_open) and spot_open > 0.0:
            if self.params.twap_open_sec > 0.0:
                self.spot_open = float(spot_open)
                self._spot_open_locked_from_twap = True
            elif self.spot_open is None or self.spot_open <= 0.0:
                self.spot_open = float(spot_open)

    def _regime_stats(self, ts_ns: int) -> ConvexRegimeStats:
        ver = int(getattr(self.tracker, "_version", 0))
        bucket = ts_ns // (MS_PER_MIN * NS_PER_MS)
        key = (ver, bucket)
        if self._cached_regime_key == key and self._cached_regime_stats is not None:
            return self._cached_regime_stats
        p = self.params
        st = compute_causal_regime_stats(
            self.tracker,
            ts_ns,
            vol_mode="har",
            min_sigma_1m_bps=p.min_sigma_1m_bps,
            max_sigma_1m_bps=p.max_sigma_1m_bps,
            default_sigma_1m_bps=p.default_sigma_1m_bps,
        )
        self._cached_regime_key = key
        self._cached_regime_stats = st
        return st

    def _causal_impulse_up_bps(self, ts_ns: int, current_spot: float) -> float | None:
        if current_spot <= 0.0 or not self._spot_hist:
            return None
        target_ns = ts_ns - int(self.params.impulse_lookback_sec * NS_PER_SEC)
        past_px: float | None = None
        for h_ts, h_px in self._spot_hist:
            if h_ts <= target_ns:
                past_px = h_px
            else:
                break
        if past_px is None or past_px <= 0.0:
            return None
        return math.log(current_spot / past_px) * 1e4

    def _tracker_fallback_sigma_1m_bps(self, ts_ns: int) -> float:
        ver = int(getattr(self.tracker, "_version", 0))
        bucket = ts_ns // (MS_PER_MIN * NS_PER_MS)
        key = (ver, bucket)
        if self._cached_fallback_sigma_key == key:
            return self._cached_fallback_sigma_val
        p = self.params
        bars: list[Closed1mBar] = [b for b in self.tracker.bars if b.close_ns <= ts_ns]
        val = float(p.default_sigma_1m_bps)
        if len(bars) >= 60:
            val = float(
                self.tracker.estimate_sigma_1m_bps(
                    ts_ns,
                    min_sigma_1m_bps=p.min_sigma_1m_bps,
                    max_sigma_1m_bps=p.max_sigma_1m_bps,
                    default_sigma_1m_bps=p.default_sigma_1m_bps,
                )
            )
        elif len(bars) >= 6:
            sl = bars[-61:]
            rets = [
                math.log(sl[i].close / sl[i - 1].close)
                for i in range(1, len(sl))
                if sl[i - 1].close > 0.0 and sl[i].close > 0.0
            ]
            if len(rets) >= 5:
                rv = math.sqrt(sum(r * r for r in rets) / len(rets)) * 1e4
                val = max(p.min_sigma_1m_bps, min(p.max_sigma_1m_bps, rv))
        self._cached_fallback_sigma_key = key
        self._cached_fallback_sigma_val = val
        return val

    def _compute_sigma_1m_bps(self, ts_ns: int) -> tuple[float, float, str]:
        """Return ``(clamped_sigma_1m_bps, eff_sigma_1m_bps, vol_source)``."""
        p = self.params
        snap = self._intel
        ttl = p.intel_stale_ttl_sec

        rv60: float | None = None
        dvol: float | None = None
        if snap is not None:
            if (
                snap.is_binance_fresh(ts_ns, ttl)
                and snap.spot_rv_60m_bps is not None
                and math.isfinite(snap.spot_rv_60m_bps)
                and snap.spot_rv_60m_bps > 0.0
            ):
                rv60 = float(snap.spot_rv_60m_bps)
            if (
                snap.is_dvol_fresh(ts_ns, ttl)
                and snap.dvol_1m_bps is not None
                and math.isfinite(snap.dvol_1m_bps)
                and snap.dvol_1m_bps > 0.0
            ):
                dvol = float(snap.dvol_1m_bps)

        if p.vol_mode == "rv60_dvol_65_35":
            if rv60 is not None and dvol is not None:
                raw = 0.65 * rv60 + 0.35 * dvol
                src = "rv60_dvol_65_35"
            elif rv60 is not None:
                raw = rv60
                src = "rv60"
            elif dvol is not None:
                raw = dvol
                src = "dvol"
            else:
                raw = self._tracker_fallback_sigma_1m_bps(ts_ns)
                src = "har_fallback"
        elif p.vol_mode == "dvol_heavy":
            if rv60 is not None and dvol is not None:
                raw = 0.50 * rv60 + 0.50 * dvol
                src = "dvol_heavy"
            elif dvol is not None:
                raw = dvol
                src = "dvol"
            elif rv60 is not None:
                raw = rv60
                src = "rv60"
            else:
                raw = self._tracker_fallback_sigma_1m_bps(ts_ns)
                src = "har_fallback"
        else:  # "har_blend"
            har_sig = self._tracker_fallback_sigma_1m_bps(ts_ns)
            base = max(har_sig, rv60) if rv60 is not None else har_sig
            if dvol is not None and p.dvol_vol_weight > 0.0:
                w = p.dvol_vol_weight
                raw = (1.0 - w) * base + w * dvol
                src = "har_blend"
            else:
                raw = base
                src = "har"

        clamped = max(p.min_sigma_1m_bps, min(p.max_sigma_1m_bps, raw))
        eff = clamped * p.vol_mult
        return (clamped, eff, src)

    def _compute_fair_value(
        self,
        ts_ns: int,
        spot_px: float,
        tau_sec: float,
    ) -> ApexFairValue:
        assert self.spot_open is not None and self.spot_open > 0.0
        sigma_1m, eff_sigma_1m, vol_src = self._compute_sigma_1m_bps(ts_ns)
        tau_min = max(1e-4, tau_sec / 60.0)
        sigma_tau = (eff_sigma_1m / 10_000.0) * math.sqrt(tau_min)
        log_moneyness = math.log(spot_px / self.spot_open)
        z_up = (log_moneyness - 0.5 * sigma_tau * sigma_tau) / max(sigma_tau, 1e-9)
        p_up = student_t_cdf_df12(z_up)
        imp_up = self._causal_impulse_up_bps(ts_ns, spot_px)
        fv = ApexFairValue(
            p_up=p_up,
            sigma_1m_bps=sigma_1m,
            eff_sigma_1m_bps=eff_sigma_1m,
            vol_source=vol_src,
            tau_sec=tau_sec,
            dist_up_bps=log_moneyness * 1e4,
            z_up=z_up,
            impulse_up_bps=imp_up,
        )
        self.last_p_twap_bs_up = p_up
        self._last_fv = fv
        return fv

    def _check_anti_chase_intel(
        self,
        side: _sm.Outcome,
        ts_ns: int,
    ) -> str | None:
        """Fail-open when intel is missing/stale; strictly enforce anti-chase gates when fresh."""
        snap = self._intel
        if snap is None:
            return None
        p = self.params
        ttl = p.intel_stale_ttl_sec
        sign = 1.0 if side == "Up" else -1.0

        if snap.is_binance_fresh(ts_ns, ttl):
            if (
                p.max_side_spot_ofi_15m is not None
                and snap.spot_ofi_15m is not None
                and math.isfinite(snap.spot_ofi_15m)
                and sign * snap.spot_ofi_15m > p.max_side_spot_ofi_15m + 1e-9
            ):
                return "chase_spot_ofi_15m"
            if (
                p.max_side_spot_ofi_5m is not None
                and snap.spot_ofi_5m is not None
                and math.isfinite(snap.spot_ofi_5m)
                and sign * snap.spot_ofi_5m > p.max_side_spot_ofi_5m + 1e-9
            ):
                return "chase_spot_ofi_5m"
            if (
                p.max_ret_5m_exhaustion_bps is not None
                and snap.btc_ret_5m_bps is not None
                and math.isfinite(snap.btc_ret_5m_bps)
                and sign * snap.btc_ret_5m_bps > p.max_ret_5m_exhaustion_bps + 1e-9
            ):
                return "ret_5m_exhaustion"

        if (
            p.max_side_cb_prem_z is not None
            and snap.is_coinbase_fresh(ts_ns, ttl)
            and snap.cb_prem_z_4h is not None
            and math.isfinite(snap.cb_prem_z_4h)
            and sign * snap.cb_prem_z_4h > p.max_side_cb_prem_z + 1e-9
        ):
            return "chase_cb_prem_z"

        return None

    def _compute_dynamic_limit_price(
        self,
        *,
        ask: float,
        p_side: float | None,
        raw_ev: float,
    ) -> float:
        p = self.params
        if p.sleeve_mode == "open_fav_momentum" or p_side is None:
            return min(
                0.99,
                round(p.entry_max_price + 0.01, 4),
                round(ask + p.taker_slip_cap, 2),
            )

        dyn_slip = min(p.taker_slip_cap, p.slip_ev_fraction * max(0.0, raw_ev))
        max_px_cap = min(0.99, round(p.entry_max_price + 0.02, 4))
        cand = min(max_px_cap, _floor_tick(ask + dyn_slip))
        if cand < ask:
            cand = round(ask, 4)

        while cand > ask + 1e-9:
            post_ev = p_side - effective_taker_ask(cand, p.taker_fee_theta)
            if post_ev >= p.min_post_slip_ev - 1e-9:
                break
            cand = round(max(ask, cand - _TICK), 4)
        return cand

    # ---- Spot, Merge, Timer & Window End Hooks ----

    def on_spot_tick(
        self,
        price: float,
        ts_ns: int,
        book_up: _sm.BookTop | None = None,
        book_dn: _sm.BookTop | None = None,
        *,
        volume: float = 0.0,
        taker_buy_base: float = 0.0,
    ) -> list[_sm.Action]:
        """Update spot ring buffer and tracker. ALWAYS returns ``[]``."""
        _ = (book_up, book_dn)
        if not math.isfinite(price) or price <= 0.0 or ts_ns <= 0:
            return []
        self._now = max(self._now, ts_ns)
        self.tracker.on_spot_tick(price, ts_ns, volume=volume, taker_buy_base=taker_buy_base)
        if not self._spot_hist or ts_ns >= self._spot_hist[-1][0]:
            self._spot_hist.append((ts_ns, float(price)))
        cutoff = ts_ns - self._spot_hist_max_ns
        while self._spot_hist and self._spot_hist[0][0] < cutoff:
            self._spot_hist.popleft()
        self._refresh_exact_spot_open(ts_ns)
        if (
            self.spot_open is None
            and self.window_start_ns <= ts_ns <= self.window_start_ns + 10 * NS_PER_SEC
        ):
            self.spot_open = float(price)
        return []

    def check_merge(self, ts_ns: int) -> _sm.RequestMerge | None:
        # 100% hold-to-settlement: never buys opposite side, so matched_shares is 0.
        self._now = max(ts_ns, self._now)
        return None

    def on_timer(self, ts_ns: int) -> list[_sm.Action]:
        self._now = ts_ns = max(ts_ns, self._now)
        tau = (self.window_end_ns - ts_ns) / 1e9
        if tau <= 0.0:
            self.phase = _sm.WindowPhase.EXPIRED
            return self._cancel("window_expired")
        return []

    def on_window_end(self, ts_ns: int | None = None) -> list[_sm.Action]:
        if ts_ns is not None:
            self._now = max(self._now, ts_ns)
        self.phase = _sm.WindowPhase.EXPIRED
        return self._cancel("window_expired")

    # ---- Core Book Update (All 3 Sleeves, 100% Hold-to-Settlement) ----

    def on_book_update(
        self,
        ts_ns: int,
        book_up: _sm.BookTop,
        book_dn: _sm.BookTop,
    ) -> list[_sm.Action]:
        """Evaluate mandatory safety guards, sleeve signal, anti-chase intel, and Kelly sizing."""
        self._now = ts_ns = max(ts_ns, self._now)
        acts: list[_sm.Action] = []
        tau = (self.window_end_ns - ts_ns) / 1e9
        t_rel = (ts_ns - self.window_start_ns) / 1e9
        if tau <= 0.0:
            self.phase = _sm.WindowPhase.EXPIRED
            return self._cancel("window_expired")

        u_ok = 0.0 < book_up.bid < book_up.ask < 1.0
        d_ok = 0.0 < book_dn.bid < book_dn.ask < 1.0
        if u_ok and d_ok:
            self.last_mid_up = 0.25 * (book_up.bid + book_up.ask + 2.0 - book_dn.bid - book_dn.ask)
        elif u_ok:
            self.last_mid_up = 0.5 * (book_up.bid + book_up.ask)
        elif d_ok:
            self.last_mid_up = 1.0 - 0.5 * (book_dn.bid + book_dn.ask)
        else:
            return self._block("invalid_book", acts)

        # Update frozen-book tracker on every valid dual-sided book tick inside window
        if u_ok and d_ok and ts_ns >= self.window_start_ns:
            self._book_update_count += 1
            cur_book = (book_up.bid, book_up.ask, book_dn.bid, book_dn.ask)
            if self._last_book_tuple is None or any(
                abs(a - b) >= 1e-6 for a, b in zip(cur_book, self._last_book_tuple, strict=True)
            ):
                self._last_book_tuple = cur_book
                self._last_book_change_ns = ts_ns

        self._refresh_exact_spot_open(ts_ns)
        p = self.params

        # 1. UTC hour filter
        utc_hour = ((self.window_start_ns // NS_PER_SEC) // 3600) % 24
        if utc_hour in p.skip_utc_hours:
            return self._block("skip_utc_hour", acts)

        # 2. Entry count & inflight / backoff gates
        if self.entries_count >= p.max_entries_per_window:
            self._record_blocked("max_entries")
            return acts
        if self._is_taker_inflight(ts_ns):
            return acts
        if ts_ns < self._build_backoff_until_ns:
            self._record_blocked("taker_build_backoff")
            return acts

        # 3. Timing window gate
        if t_rel < p.entry_start_sec - 1e-9:
            return self._block("pre_open", acts)
        if p.entry_end_sec is not None:
            if t_rel > p.entry_end_sec + 1e-9:
                return self._block("entry_cutoff", acts)
        elif tau <= p.entry_cutoff_sec + 1e-9:
            return self._block("entry_cutoff", acts)

        # 4. Mandatory Safety Guard: Dual-sided book & 20s Stale/Frozen Book Guard
        if not (u_ok and d_ok):
            return self._block("invalid_book", acts)
        frozen_limit_ns = int(p.max_book_frozen_sec * NS_PER_SEC)
        if self._last_book_change_ns <= 0 or (ts_ns - self._last_book_change_ns) > frozen_limit_ns:
            return self._block("book_frozen", acts)
        if self._book_update_count < p.min_book_updates_before_entry:
            return self._block("book_frozen", acts)
        if (
            p.sleeve_mode == "open_fav_momentum"
            and (ts_ns - self.window_start_ns) > frozen_limit_ns
        ):
            return self._block("book_frozen", acts)

        # 5. Mandatory Safety Guard: Complement Desync Guard
        ask_sum = book_up.ask + book_dn.ask
        if p.reject_complement_desync and (
            ask_sum < p.min_complement_ask_sum - 1e-9 or ask_sum > p.max_complement_ask_sum + 1e-9
        ):
            self._record_blocked("complement_desync")
            return acts

        # 6. Mandatory Safety Guard: Spot Freshness
        spot_px = self.tracker.last_spot_price
        spot_ts = self.tracker.last_spot_ts_ns
        spot_is_fresh = (
            spot_px is not None
            and spot_px > 0.0
            and spot_ts > 0
            and (ts_ns - spot_ts) / 1e9 <= p.spot_max_stale_sec + 1e-9
        )
        if p.require_spot_fresh and not spot_is_fresh:
            return self._block("spot_stale", acts)

        # 7. Dispatch to sleeve-specific evaluation
        if p.sleeve_mode == "open_fav_momentum":
            return self._eval_open_fav_momentum(ts_ns, book_up, book_dn, acts)

        if not spot_is_fresh or spot_px is None:
            return self._block("spot_stale", acts)
        if self.spot_open is None or self.spot_open <= 0.0:
            return self._block("spot_open_missing", acts)

        fv = self._compute_fair_value(ts_ns, spot_px, tau)
        if p.sleeve_mode == "convex_dislocation":
            return self._eval_convex_dislocation(ts_ns, book_up, book_dn, fv, acts)
        return self._eval_calibrated_har_fav(ts_ns, book_up, book_dn, fv, acts)

    # ---- Sleeve 1: BTC 15m Convex Dislocation + 2-Tranche Dip Scaling ----

    def _eval_convex_dislocation(
        self,
        ts_ns: int,
        book_up: _sm.BookTop,
        book_dn: _sm.BookTop,
        fv: ApexFairValue,
        acts: list[_sm.Action],
    ) -> list[_sm.Action]:
        p = self.params
        if p.max_vr_5m > 0.0 or p.max_er_30m > 0.0:
            regime = self._regime_stats(ts_ns)
            if (
                p.max_vr_5m > 0.0
                and regime.vr_5m is not None
                and regime.vr_5m > p.max_vr_5m + 1e-9
            ):
                self._record_blocked("vr_breakout_regime")
                return acts
            if (
                p.max_er_30m > 0.0
                and regime.er_30m is not None
                and regime.er_30m > p.max_er_30m + 1e-9
            ):
                self._record_blocked("er_runaway_trend")
                return acts
        is_scale = self.entries_count >= 1
        req_ev = p.min_taker_ev + (0.01 if is_scale else 0.0)

        candidates: tuple[tuple[_sm.Outcome, _sm.BookTop, float, float], ...] = (
            ("Up", book_up, fv.p_up, 1.0),
            ("Down", book_dn, 1.0 - fv.p_up, -1.0),
        )
        if is_scale:
            if self._first_entry_side is None or self._last_fill_price is None:
                self._record_blocked("scale_state_missing")
                return acts
            candidates = tuple(c for c in candidates if c[0] == self._first_entry_side)

        best_side: _sm.Outcome | None = None
        best_book: _sm.BookTop | None = None
        best_p_side = 0.0
        best_ev = -1.0
        best_c_eff = 0.0
        fail_reason: str | None = None

        for side, sb, p_side, sign in candidates:
            if sb.ask < _HARD_MIN_PRICE_FLOOR - 1e-9 or not (
                p.entry_min_price - 1e-9 <= sb.ask <= p.entry_max_price + 1e-9
            ):
                fail_reason = fail_reason or "price_out_of_band"
                continue
            if sb.ask - sb.bid > p.max_book_spread + 1e-9:
                fail_reason = "wide_spread"
                continue
            if is_scale and self._last_fill_price is not None:
                if sb.ask > self._last_fill_price - p.scale_min_drop + 1e-9:
                    fail_reason = "scale_drop_insufficient"
                    continue

            c_eff = effective_taker_ask(sb.ask, p.taker_fee_theta)
            raw_ev = p_side - c_eff
            if raw_ev < req_ev - 1e-9:
                fail_reason = "insufficient_ev"
                continue
            if p.max_taker_ev > 0.0 and raw_ev > p.max_taker_ev + 1e-9:
                fail_reason = "extreme_ev_cap"
                continue

            # Dual-path trigger: causal snap-back impulse OR clean pure dislocation EV
            imp_ok = (
                fv.impulse_up_bps is not None
                and (sign * fv.impulse_up_bps) >= p.min_impulse_bps - 1e-9
            )
            pure_ok = p.pure_dislocation_ev > 0.0 and raw_ev >= p.pure_dislocation_ev - 1e-9
            if not (imp_ok or pure_ok):
                fail_reason = "no_trigger"
                continue

            if raw_ev > best_ev:
                best_ev = raw_ev
                best_side = side
                best_book = sb
                best_p_side = p_side
                best_c_eff = c_eff

        if best_side is None or best_book is None:
            self._record_blocked(fail_reason or "price_out_of_band")
            return acts

        veto = self._check_anti_chase_intel(best_side, ts_ns)
        if veto is not None:
            self._record_blocked(veto)
            return acts

        return self._size_and_emit(
            side=best_side,
            book=best_book,
            p_model=best_p_side,
            raw_ev=best_ev,
            c_eff=best_c_eff,
            is_underdog=True,
            acts=acts,
        )

    # ---- Sleeve 2: BTC 1h & 4h Calibrated HAR Favorite ----

    def _eval_calibrated_har_fav(
        self,
        ts_ns: int,
        book_up: _sm.BookTop,
        book_dn: _sm.BookTop,
        fv: ApexFairValue,
        acts: list[_sm.Action],
    ) -> list[_sm.Action]:
        p = self.params
        best_side: _sm.Outcome | None = None
        best_book: _sm.BookTop | None = None
        best_p_side = 0.0
        best_ev = -1.0
        best_c_eff = 0.0
        fail_reason: str | None = None

        for side, sb, p_side in (
            ("Up", book_up, fv.p_up),
            ("Down", book_dn, 1.0 - fv.p_up),
        ):
            if sb.ask < _HARD_MIN_PRICE_FLOOR - 1e-9 or not (
                p.entry_min_price - 1e-9 <= sb.ask <= p.entry_max_price + 1e-9
            ):
                fail_reason = fail_reason or "price_out_of_band"
                continue
            if sb.ask - sb.bid > p.max_book_spread + 1e-9:
                fail_reason = "wide_spread"
                continue
            if p_side < p.min_p_side - 1e-9:
                fail_reason = "low_p_side"
                continue
            c_eff = effective_taker_ask(sb.ask, p.taker_fee_theta)
            raw_ev = p_side - c_eff
            if raw_ev < p.min_taker_ev - 1e-9:
                fail_reason = "insufficient_ev"
                continue
            if p.max_taker_ev > 0.0 and raw_ev > p.max_taker_ev + 1e-9:
                fail_reason = "extreme_ev_cap"
                continue
            if raw_ev > best_ev:
                best_ev = raw_ev
                best_side = side
                best_book = sb
                best_p_side = p_side
                best_c_eff = c_eff

        if best_side is None or best_book is None:
            self._record_blocked(fail_reason or "price_out_of_band")
            return acts

        veto = self._check_anti_chase_intel(best_side, ts_ns)
        if veto is not None:
            self._record_blocked(veto)
            return acts

        return self._size_and_emit(
            side=best_side,
            book=best_book,
            p_model=best_p_side,
            raw_ev=best_ev,
            c_eff=best_c_eff,
            is_underdog=False,
            acts=acts,
        )

    # ---- Sleeve 3: ETH 5m Opening Favorite Momentum ----

    def _eval_open_fav_momentum(
        self,
        ts_ns: int,
        book_up: _sm.BookTop,
        book_dn: _sm.BookTop,
        acts: list[_sm.Action],
    ) -> list[_sm.Action]:
        _ = ts_ns
        p = self.params
        best_side: _sm.Outcome | None = None
        best_book: _sm.BookTop | None = None
        fail_reason: str | None = None

        for side, sb in (("Up", book_up), ("Down", book_dn)):
            if sb.ask < _HARD_MIN_PRICE_FLOOR - 1e-9 or not (
                p.entry_min_price - 1e-9 <= sb.ask <= p.entry_max_price + 1e-9
            ):
                fail_reason = fail_reason or "price_out_of_band"
                continue
            if sb.ask - sb.bid > p.max_book_spread + 1e-9:
                fail_reason = "wide_spread"
                continue
            if sb.ask_size > 0.0 and sb.ask_size < p.min_order_shares - 1e-9:
                fail_reason = "insufficient_l1_depth"
                continue
            if best_book is None or sb.ask > best_book.ask:
                best_side = side
                best_book = sb

        if best_side is None or best_book is None:
            self._record_blocked(fail_reason or "price_out_of_band")
            return acts

        c_eff = effective_taker_ask(best_book.ask, p.taker_fee_theta)
        p_model = min(0.85, c_eff + p.open_fav_prior_edge)
        raw_ev = p_model - c_eff
        return self._size_and_emit(
            side=best_side,
            book=best_book,
            p_model=p_model,
            raw_ev=raw_ev,
            c_eff=c_eff,
            is_underdog=False,
            acts=acts,
        )

    # ---- Shared Calibrated Kelly Sizing & Capped-FAK Emission ----

    def _size_and_emit(
        self,
        *,
        side: _sm.Outcome,
        book: _sm.BookTop,
        p_model: float,
        raw_ev: float,
        c_eff: float,
        is_underdog: bool,
        acts: list[_sm.Action],
    ) -> list[_sm.Action]:
        p = self.params
        ask_sz: float | None = float(book.ask_size) if book.ask_size > 0.0 else None

        shares = compute_calibrated_kelly_shares(
            equity_usdc=self._equity_usdc,
            free_usdc=self._free_usdc,
            peak_equity_usdc=self._peak_equity_usdc,
            ask=book.ask,
            ask_size=ask_sz,
            p_model=p_model,
            taker_fee_theta=p.taker_fee_theta,
            kelly_fraction=p.kelly_fraction,
            edge_shrink=p.edge_shrink,
            edge_cap=p.edge_cap,
            adverse_ev_threshold=p.adverse_ev_threshold,
            adverse_ev_floor=p.adverse_ev_floor,
            max_single_risk_pct=p.max_single_risk_pct,
            free_reserve_pct=p.free_reserve_pct,
            min_order_shares=p.min_order_shares,
            max_order_shares=p.max_order_shares,
            is_underdog=is_underdog,
            cppi_enabled=p.cppi_enabled,
        )
        if shares < p.min_order_shares - 1e-9:
            self._record_blocked("kelly_zero_size")
            return acts

        # Enforce total per-window risk cap (critical for 2-tranche dip scaling)
        max_window_budget = p.max_window_risk_pct * self._equity_usdc
        rem_budget = max(0.0, max_window_budget - self._window_cost_usdc)
        max_budget_shares = float(math.floor(rem_budget / max(c_eff, 1e-9) + 1e-9))
        shares = min(shares, max_budget_shares)
        if shares < p.min_order_shares - 1e-9:
            self._record_blocked("max_window_risk")
            return acts

        limit_px = self._compute_dynamic_limit_price(
            ask=book.ask,
            p_side=None if p.sleeve_mode == "open_fav_momentum" else p_model,
            raw_ev=raw_ev,
        )
        self.effective_order_size = shares
        self.phase = _sm.WindowPhase.BUILDING
        return acts + [
            _sm.PlaceTakerBuy(
                outcome=side,
                shares=shares,
                max_price=limit_px,
                intent=_sm.OrderIntent.BUILD,
            )
        ]

    # ---- Order Lifecycle, Exponential FAK Backoff & Fills ----

    def on_order_acked(
        self,
        client_order_id: str,
        outcome: _sm.Outcome,
        price: float,
        size: float,
        intent: _sm.OrderIntent,
        ts_ns: int,
    ) -> None:
        self._now = ts_ns = max(ts_ns, self._now)
        self.active_order = _sm.ActiveOrder(client_order_id, outcome, price, size, intent, ts_ns)
        if self._pcid == client_order_id:
            self._pcid = None

    def on_order_venue_accepted(self, client_order_id: str, ts_ns: int) -> None:
        self._now = ts_ns = max(ts_ns, self._now)
        if self.active_order is not None and self.active_order.client_order_id == client_order_id:
            self.active_order.accepted_ns = self.active_order.accepted_ns or ts_ns

    def on_taker_submitted(
        self,
        client_order_id: str,
        ts_ns: int,
        shares: float = 0.0,
        intent: _sm.OrderIntent | None = None,
    ) -> None:
        _ = shares
        self._now = max(ts_ns, self._now)
        self._pending_taker_id = client_order_id
        self._pending_taker_ts_ns = self._now
        self._pending_taker_intent = intent

    def on_order_canceled(self, client_order_id: str | None = None) -> None:
        if self.active_order is not None and client_order_id in (
            None,
            self.active_order.client_order_id,
        ):
            self.active_order = None
        if client_order_id in (None, self._pcid):
            self._pcid = None
        if client_order_id in (None, self._pending_taker_id):
            self._pending_taker_id = None
            self._pending_taker_intent = None

    def on_order_rejected(
        self,
        client_order_id: str | None = None,
        reason: str = "",
        ts_ns: int = 0,
        intent: _sm.OrderIntent | None = None,
    ) -> None:
        """Clear rejected order and apply exponential FAK backoff to prevent spam."""
        _ = intent
        self.on_order_canceled(client_order_id)
        reason_l = (reason or "").lower()
        is_fak_reject = (not reason_l) or any(k in reason_l for k in _FAK_REJECT_KEYS)
        now = max(ts_ns, self._now) if ts_ns > 0 else self._now
        self._now = now
        if is_fak_reject:
            delay_ms = _BUILD_FAK_BACKOFF_MS[
                min(self._build_rej_count, len(_BUILD_FAK_BACKOFF_MS) - 1)
            ]
            self._build_rej_count += 1
            self._build_backoff_until_ns = max(
                self._build_backoff_until_ns,
                now + delay_ms * NS_PER_MS,
            )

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
        _ = intent
        if qty <= 0.0:
            return
        self._now = ts_ns = max(ts_ns, self._now)

        if outcome == "Up":
            self.up_shares += qty
            self.up_cost += qty * price
        else:
            self.dn_shares += qty
            self.dn_cost += qty * price

        eff_fee = max(0.0, float(fee))
        self.total_fees += eff_fee
        self._window_cost_usdc += qty * price + eff_fee
        self.sizing_frozen = True
        if is_taker:
            self.taker_fills += 1
        else:
            self.maker_fills += 1

        if self._first_entry_side is None:
            self._first_entry_side = outcome
        self._last_fill_price = (
            price if self._last_fill_price is None else min(self._last_fill_price, price)
        )

        self._build_rej_count = 0
        self._build_backoff_until_ns = 0
        if client_order_id is not None:
            if client_order_id not in self._entry_cids:
                self._entry_cids.add(client_order_id)
                self.entries_count += 1
        else:
            self.entries_count += 1

        if self.active_order is not None and client_order_id in (
            None,
            self.active_order.client_order_id,
        ):
            rem_ao = self.active_order.size - qty
            if rem_ao <= max(1e-6, _DUST * 0.1):
                self.active_order = None
                self._pcid = None
            else:
                self.active_order.size = rem_ao

        if (client_order_id == self._pending_taker_id) if client_order_id else is_taker:
            if order_closed:
                self._pending_taker_id = None
                self._pending_taker_intent = None

    def on_merge_complete(self, merged_shares: float) -> None:
        m = min(max(0.0, merged_shares), self.up_shares, self.dn_shares)
        if m <= 0.0:
            return
        for leg in ("up", "dn"):
            sh = getattr(self, f"{leg}_shares")
            cost = getattr(self, f"{leg}_cost")
            rem = 0.0 if sh - m <= 1e-9 else sh - m
            setattr(self, f"{leg}_shares", rem)
            setattr(self, f"{leg}_cost", 0.0 if rem == 0.0 else max(0.0, cost - m * cost / sh))
        self.merged_shares += m
        self.pending_merge_shares = max(0.0, self.pending_merge_shares - m)

    on_merge_confirmed = on_merge_complete

    # ---- Telemetry ----

    def pricing_snapshot(self) -> dict[str, Any]:
        fv = self._last_fv
        mid = self.last_mid_up
        spot_age = (
            round(max(0.0, (self._now - self.tracker.last_spot_ts_ns) / 1e9), 3)
            if (self._now > 0 and self.tracker.last_spot_ts_ns > 0)
            else None
        )
        return {
            "sleeve_mode": self.params.sleeve_mode,
            "spot_twap_open": self.spot_open,
            "sigma_1m_bps": None if fv is None else round(fv.sigma_1m_bps, 4),
            "eff_sigma_1m_bps": None if fv is None else round(fv.eff_sigma_1m_bps, 4),
            "vol_source": None if fv is None else fv.vol_source,
            "p_twap_bs_up": None if fv is None else round(fv.p_up, 4),
            "p_model_up": None if fv is None else round(fv.p_up, 4),
            "dist_up_bps": None if fv is None else round(fv.dist_up_bps, 4),
            "z_up": None if fv is None else round(fv.z_up, 4),
            "impulse_up_bps": (
                None if (fv is None or fv.impulse_up_bps is None) else round(fv.impulse_up_bps, 4)
            ),
            "spot_price": self.tracker.last_spot_price,
            "spot_age_sec": spot_age,
            "mid_up": None if mid is None else round(mid, 4),
            "entries_count": self.entries_count,
            "window_cost_usdc": round(self._window_cost_usdc, 4),
            "equity_usdc": round(self._equity_usdc, 4),
            "free_usdc": round(self._free_usdc, 4),
            "peak_equity_usdc": round(self._peak_equity_usdc, 4),
            "sizing_frozen": self.sizing_frozen,
            "effective_clip_shares": self.effective_order_size,
            "effective_max_net_shares": self.effective_max_net_shares,
        }

    status_snapshot = pricing_snapshot

    def get_metrics(self) -> dict[str, Any]:
        keys = (
            "condition_id",
            "window_mode",
            "up_shares",
            "dn_shares",
            "up_cost",
            "dn_cost",
            "net_shares",
            "matched_shares",
            "merged_shares",
            "dominant_side",
            "dominant_vwap",
            "flips",
            "sl_exits",
            "tp_cycles",
            "maker_fills",
            "taker_fills",
            "merge_requests",
            "total_fees",
            "entries_count",
            "spot_open",
            "last_mid_up",
            "last_p_twap_bs_up",
            "effective_order_size",
            "effective_clip_shares",
            "effective_max_net_shares",
        )
        return {k: getattr(self, k) for k in keys} | {
            "phase": self.phase.value,
            "window_cost_usdc": self._window_cost_usdc,
            "equity_usdc": self._equity_usdc,
            "free_usdc": self._free_usdc,
            "peak_equity_usdc": self._peak_equity_usdc,
            "cancels_by_reason": dict(self.cancels_by_reason),
            "blocked_by_reason": dict(self.blocked_by_reason),
        }


__all__ = [
    "ApexAlphaParams",
    "ApexAlphaStateMachine",
    "ApexFairValue",
    "ApexSleeveMode",
    "ApexVolMode",
]
