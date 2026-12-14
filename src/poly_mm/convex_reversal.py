"""Strictly causal, 100% Buy-Only Impulse-Confirmed Convex Reversal Taker engine.

Designed from first principles to complement favorite-buyer strategies (Pure-15m,
Almach-5m, HAR-1h, Classic-5m) that suffer inverted favorite-longshot bias during
low/normal-volatility mean-reverting chop:

1. **Positive Convexity Underdog Band** (``entry_min_price`` .. ``entry_max_price``,
   default ``0.18–0.45``): asymmetric ``1.2x–4.5x`` payoff ratio per unit risked.
2. **Causal Binance Snap-Back Impulse Confirmation** (never catches a falling knife):
   requires real-time Binance spot to rebound in favor of the cheap underdog by
   ``>= min_impulse_bps`` over the trailing ``impulse_lookback_sec`` seconds
   (plus optional rebound from the causal window adverse extreme).
3. **Causal Volatility & Variance-Ratio / Efficiency-Ratio Regime Gate**:
   uses strictly closed 1-minute Binance bars (via :class:`HarMr1hTracker`) to compute
   HAR-Parkinson volatility ``sigma_1m_bps``, 5m Variance Ratio ``vr_5m``, and 30m
   Kaufman Efficiency Ratio ``er_30m`` — blocking runaway straight-line macro breakouts.
4. **Student-t(df=12) Fair Value & Fee-Adjusted EV Lag Gate**:
   enters via EV-preserving Capped-FAK Taker BUY only when
   ``p_t12(side) - effective_taker_ask(ask, theta) >= min_taker_ev``.
5. **Optional Convex Profit-Lock (MERGE)**:
   when enabled, buys the opposite leg once ``dominant_vwap + opp_eff_ask <= max_lock_pair_cost``
   and recycles guaranteed USDC via ``RequestMerge`` (100% Buy-Only, zero SELL orders).
6. **Strict Production Resilience**:
   exponential FAK rejection backoff in ``on_order_rejected``, zero micro-cancels on
   spot ticks (``on_spot_tick`` always returns ``[]``), and automatic ``spot_open``
   seeding from closed 1m Binance bars on mid-window restarts.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from poly_mm import state_machine as _sm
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
    book_obi_net,
    odds_and_kelly_shares,
    student_t_cdf_df12,
)

_TICK = 0.01
_DUST = 1.0
_DESYNC_THR = 0.015
_MERGE_POLL_NS = 15_000_000_000
_TAKER_INFLIGHT_NS = 10_000_000_000
_BUILD_FAK_BACKOFF_MS: tuple[int, ...] = (250, 500, 1000, 2000, 4000)
_TP_FAK_BACKOFF_MS: tuple[int, ...] = (250, 500, 1000, 2000, 4000)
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


def _round_up_tick(price: float, tick: float = _TICK) -> float:
    return round(math.ceil(price / tick - 1e-9) * tick, 4)


# ---------------------------------------------------------------------------
# 1. Causal Regime & Valuation Value Objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ConvexRegimeStats:
    """Strictly causal volatility and mean-reversion regime diagnostics."""

    sigma_1m_bps: float
    rv_15m_bps: float | None
    rv_60m_bps: float | None
    vr_5m: float | None
    er_30m: float | None
    vol_source: str


@dataclass(frozen=True, slots=True)
class ConvexFairValue:
    """Point-in-time Student-t(df=12) binary valuation for the active window."""

    p_up: float
    sigma_1m_bps: float
    tau_min: float
    dist_up_bps: float
    z_up: float
    impulse_up_bps: float | None
    vr_5m: float | None
    er_30m: float | None


def compute_causal_regime_stats(
    tracker: HarMr1hTracker,
    ts_ns: int,
    *,
    vol_mode: Literal["har", "rv_blend", "rv60"] = "har",
    min_sigma_1m_bps: float = 4.0,
    max_sigma_1m_bps: float = 45.0,
    default_sigma_1m_bps: float = 8.0,
) -> ConvexRegimeStats:
    """Compute strictly causal volatility, 5m Variance Ratio, and 30m Efficiency Ratio.

    Only consumes closed 1-minute bars with ``bar.close_ns <= ts_ns`` (zero lookahead).
    """
    bars: list[Closed1mBar] = [b for b in tracker.bars if b.close_ns <= ts_ns]

    rv_15m: float | None = None
    rv_60m: float | None = None
    vr_5m: float | None = None
    er_30m: float | None = None

    if len(bars) >= 6:
        sl15 = bars[-16:]
        r15 = [
            math.log(sl15[i].close / sl15[i - 1].close)
            for i in range(1, len(sl15))
            if sl15[i - 1].close > 0.0 and sl15[i].close > 0.0
        ]
        if len(r15) >= 5:
            rv_15m = math.sqrt(sum(r * r for r in r15) / len(r15)) * 1e4

    if len(bars) >= 16:
        sl60 = bars[-61:]
        r60 = [
            math.log(sl60[i].close / sl60[i - 1].close)
            for i in range(1, len(sl60))
            if sl60[i - 1].close > 0.0 and sl60[i].close > 0.0
        ]
        if len(r60) >= 15:
            var_1m = sum(r * r for r in r60) / len(r60)
            rv_60m = math.sqrt(var_1m) * 1e4

            # Variance Ratio VR(5m) = Var(5m return) / (5 * Var(1m return))
            r5 = [
                math.log(sl60[i].close / sl60[i - 5].close)
                for i in range(5, len(sl60))
                if sl60[i - 5].close > 0.0 and sl60[i].close > 0.0
            ]
            if len(r5) >= 10 and var_1m > 1e-12:
                var_5m = sum(r * r for r in r5) / len(r5)
                vr_5m = var_5m / (5.0 * var_1m)

    if len(bars) >= 31:
        sl30 = bars[-31:]
        path = 0.0
        for i in range(1, len(sl30)):
            if sl30[i - 1].close > 0.0 and sl30[i].close > 0.0:
                path += abs(math.log(sl30[i].close / sl30[i - 1].close))
        if path > 1e-12 and sl30[0].close > 0.0 and sl30[-1].close > 0.0:
            net = abs(math.log(sl30[-1].close / sl30[0].close))
            er_30m = max(0.0, min(1.0, net / path))
        else:
            er_30m = 0.0

    # Volatility selection
    vol_source = "default"
    raw_sigma = default_sigma_1m_bps
    if vol_mode == "har" and len(bars) >= 60:
        raw_sigma = tracker.estimate_sigma_1m_bps(
            ts_ns,
            min_sigma_1m_bps=min_sigma_1m_bps,
            max_sigma_1m_bps=max_sigma_1m_bps,
            default_sigma_1m_bps=default_sigma_1m_bps,
        )
        vol_source = "har"
    elif vol_mode == "rv_blend" and rv_15m is not None and rv_60m is not None:
        raw_sigma = 0.5 * rv_15m + 0.5 * rv_60m
        vol_source = "rv_blend"
    elif rv_60m is not None:
        raw_sigma = rv_60m
        vol_source = "rv60"
    elif rv_15m is not None:
        raw_sigma = rv_15m
        vol_source = "rv15"

    sigma = max(min_sigma_1m_bps, min(max_sigma_1m_bps, raw_sigma))
    return ConvexRegimeStats(
        sigma_1m_bps=sigma,
        rv_15m_bps=rv_15m,
        rv_60m_bps=rv_60m,
        vr_5m=vr_5m,
        er_30m=er_30m,
        vol_source=vol_source,
    )


# ---------------------------------------------------------------------------
# 2. ConvexReversalParams (Strict Pydantic v2)
# ---------------------------------------------------------------------------


class ConvexFirstSignalFilter(BaseModel):
    """Evaluate the first eligible entry once, even if vetoed or not filled."""

    model_config = ConfigDict(extra="forbid")

    min_sigma_bps: float = Field(gt=0.0)
    max_sigma_bps: float = Field(gt=0.0)
    max_l1_age_ms: int = Field(gt=0)


class ConvexReversalParams(BaseModel):
    """Strict Pydantic v2 parameters for the Impulse-Confirmed Convex Reversal Taker."""

    model_config = ConfigDict(extra="forbid")

    # Horizon & timing bounds
    interval_mins: int = Field(default=15, gt=0)
    entry_start_sec: float = Field(default=135.0, ge=0.0)
    entry_cutoff_sec: float = Field(default=135.0, ge=0.0)
    skip_utc_hours: tuple[int, ...] = ()

    # Underdog price band & liquidity quality
    entry_min_price: float = Field(default=0.18, ge=0.01, le=0.50)
    entry_max_price: float = Field(default=0.45, ge=0.05, le=0.55)
    max_book_spread: float = Field(default=0.04, gt=0.0, le=1.0)
    reject_complement_desync: bool = True

    # Causal Binance snap-back impulse confirmation (anti-falling-knife)
    impulse_lookback_sec: float = Field(default=10.0, ge=1.0, le=60.0)
    min_impulse_bps: float = Field(default=4.0, ge=0.0, le=100.0)
    min_rebound_from_extreme_bps: float = Field(default=0.0, ge=0.0, le=100.0)
    signal_confirm_sec: float = Field(default=0.0, ge=0.0, le=15.0)
    spot_max_stale_sec: float = Field(default=5.0, gt=0.0, le=60.0)

    # Fair-value EV & causal volatility / regime gates
    vol_mode: Literal["har", "rv_blend", "rv60"] = "har"
    min_taker_ev: float = Field(default=0.08, ge=0.0, le=0.50)
    default_sigma_1m_bps: float = Field(default=8.0, gt=0.0)
    min_sigma_1m_bps: float = Field(default=4.0, gt=0.0)
    max_sigma_1m_bps: float = Field(default=45.0, gt=0.0)
    max_vr_5m: float = Field(default=1.45, ge=0.0, le=10.0)
    max_er_30m: float = Field(default=0.45, ge=0.0, le=1.0)
    max_rv_15m_bps: float = Field(default=0.0, ge=0.0, le=200.0)

    # Sizing & Capped-FAK execution
    first_signal_filter: ConvexFirstSignalFilter | None = None
    retry_zero_fill_v3: bool = False
    persistent_v4: bool = False
    max_entries_per_window: int = Field(default=1, ge=1, le=5)
    order_size: float = Field(default=5.0, gt=0.0)
    max_net_shares: float = Field(default=5.0, gt=0.0)
    min_order_shares: float = Field(default=5.0, gt=0.0)
    taker_slip_cap: float = Field(default=0.02, ge=0.0, le=0.20)
    taker_fee_theta: float = Field(default=0.05, ge=0.0, le=1.0)
    min_merge_shares: float = Field(default=1.0, gt=0.0)

    # Optional Convex Profit-Lock (Buy-Opposite + MERGE; off by default to preserve convexity)
    profit_lock_enabled: bool = False
    profit_lock_mode: Literal["taker_fak", "maker"] = "taker_fak"
    max_lock_pair_cost: float = Field(default=0.58, gt=0.10, le=0.98)
    profit_lock_min_tau_sec: float = Field(default=30.0, ge=0.0)
    profit_lock_slip_cap: float = Field(default=0.02, ge=0.0, le=0.20)

    # Optional external MarketIntel / OBI guard & odds/Kelly sizing (opt-in)
    min_book_obi: float = Field(default=-1.0, ge=-1.0, le=1.0)
    max_iv_rv_ratio: float = Field(default=0.0, ge=0.0, le=10.0)
    intel_stale_ttl_sec: float = Field(default=300.0, ge=30.0, le=3600.0)
    odds_aware_sizing: bool = False
    kelly_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    kelly_ref_risk_pct: float = Field(default=0.15, gt=0.0, le=1.0)
    ref_entry_price: float = Field(default=0.30, gt=0.01, le=0.99)

    @model_validator(mode="after")
    def _validate(self) -> ConvexReversalParams:
        if (
            self.entry_min_price > self.entry_max_price
            or self.order_size > self.max_net_shares
            or self.min_sigma_1m_bps > self.max_sigma_1m_bps
        ):
            raise ValueError("Invalid price band, sizing, or volatility bounds")
        gate = self.first_signal_filter
        if self.persistent_v4 and (
            not self.retry_zero_fill_v3 or self.taker_fee_theta != 0.05
            or self.max_lock_pair_cost != 0.95 or self.profit_lock_slip_cap != 0.02
            or self.profit_lock_min_tau_sec != 90
        ):
            raise ValueError("V4 requires V3 entry limits and fee-aware dynamic lock settings")
        if self.retry_zero_fill_v3 and (
            gate is None or self.interval_mins != 15 or self.profit_lock_enabled
            or self.order_size != 5 or self.max_net_shares != 5
            or self.kelly_fraction or self.odds_aware_sizing
        ):
            raise ValueError("V3 requires a single fixed five-share 15m entry")
        if gate is not None and (
            self.max_entries_per_window != 1
            or self.vol_mode != "har"
            or not self.min_sigma_1m_bps < gate.min_sigma_bps
            <= gate.max_sigma_bps < self.max_sigma_1m_bps
        ):
            raise ValueError("First signal requires one entry and an interior HAR sigma band")
        dur_sec = self.interval_mins * 60.0
        if self.entry_start_sec + self.entry_cutoff_sec >= dur_sec:
            raise ValueError(
                f"entry_start_sec ({self.entry_start_sec}) + entry_cutoff_sec "
                f"({self.entry_cutoff_sec}) must be < window duration ({dur_sec}s)"
            )
        for hr in self.skip_utc_hours:
            if not (0 <= hr <= 23):
                raise ValueError(f"Invalid UTC hour in skip_utc_hours: {hr}")
        return self


# ---------------------------------------------------------------------------
# 3. ConvexReversalStateMachine (100% Buy-Only, Zero Lookahead)
# ---------------------------------------------------------------------------


class ConvexReversalStateMachine:
    """Strictly causal, 100% Buy-Only Impulse-Confirmed Convex Reversal state machine.

    Matches the exact state-machine contract expected by ``BuyOnlyFavoriteMMStrategy``
    and ``ShadowPaperBuyOnlyMMStrategy``.
    """

    def __init__(
        self,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
        params: ConvexReversalParams,
        har_tracker: HarMr1hTracker | None = None,
    ) -> None:
        self.condition_id = condition_id
        self.window_start_ns = window_start_ns
        self.window_end_ns = window_end_ns
        self.params = params
        self.tracker = har_tracker if har_tracker is not None else HarMr1hTracker()

        self.effective_order_size: float = params.order_size
        self.effective_max_net_shares: float = params.max_net_shares
        self.sizing_frozen: bool = False
        self.sizing_decision: Any = None
        self._intel: MarketIntelSnapshot | None = None

        self.spot_open: float | None = None
        self._refresh_exact_spot_open()

        # Causal trailing spot ring buffer for short snap-back impulse calculation
        self._spot_hist: deque[tuple[int, float]] = deque()
        max_hist_sec = max(
            76.0 if params.persistent_v4 else 65.0, params.impulse_lookback_sec + 10.0,
        )
        self._spot_hist_max_ns: int = int(max_hist_sec * NS_PER_SEC)
        self._max_up_dist_bps: float = 0.0
        self._max_dn_dist_bps: float = 0.0

        # Order & exponential FAK rejection backoff state
        self.active_order: _sm.ActiveOrder | None = None
        self._pcid: str | None = None
        self._pending_taker_id: str | None = None
        self._pending_taker_ts_ns: int = 0
        self._pending_taker_intent: _sm.OrderIntent | None = None
        self._build_rej_count: int = 0
        self._build_backoff_until_ns: int = 0
        self._tp_rej_count: int = 0
        self._tp_backoff_until_ns: int = 0
        self._sig_confirm_side: _sm.Outcome | None = None
        self._sig_confirm_since_ns: int = 0

        # Inventory & accounting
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

        # Telemetry & cached regime stats (recomputed only when tracker bar version changes)
        self.last_mid_up: float | None = None
        self.last_best_bid_peg: float | None = None
        self.last_p_twap_bs_up: float | None = None
        self._last_fv: ConvexFairValue | None = None
        self._last_regime: ConvexRegimeStats | None = None
        self._cached_regime_key: tuple[int, int] | None = None

        self._now: int = 0
        self._first_signal_consumed = False
        self.distance_anchor: float | None = None
        self._v4_sigma = 0.0
        self._v4_fill_ns = 0
        self._v4_check_sec = -1
        self._v4_lock_cap = 0.0
        self._v4_lock_sent = False
        self._first_build: _sm.PlaceTakerBuy | None = None
        self._build_attempts = 0
        self._retry_due_ns = 0
        self._previous_l1: tuple[float, ...] | None = None
        self._last_l1_change_ns = 0
        self.last_merge_req_ns: int = 0
        self.cancels_by_reason: dict[str, int] = {}
        self.blocked_by_reason: dict[str, int] = {}

    # ---- Properties matching BuyOnlyFavoriteMMStrategy contract ----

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

    # ---- Sizing & inventory helpers ----

    def open_inventory_value_usdc(self) -> float:
        m = self.matched_shares
        u = (self.up_shares - m) * self.up_cost / self.up_shares if self.up_shares > 1e-9 else 0.0
        d = (self.dn_shares - m) * self.dn_cost / self.dn_shares if self.dn_shares > 1e-9 else 0.0
        return m + max(0.0, u) + max(0.0, d)

    def set_dynamic_order_size(self, order_size: float, max_net: float | None = None) -> bool:
        busy = self.sizing_frozen or self.active_order or self.maker_fills or self.taker_fills
        if order_size <= 0.0 or busy or max(self.up_shares, self.dn_shares) > 1e-9:
            return False
        self.effective_order_size = float(order_size)
        self.effective_max_net_shares = max(
            self.effective_order_size,
            float(max_net) if max_net is not None else self.effective_max_net_shares,
        )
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

    # ---- Anchor, regime & impulse helpers ----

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

    @staticmethod
    def _bid_peg(book: _sm.BookTop) -> float | None:
        tk = min(
            math.floor(book.bid / _TICK + 1e-9),
            math.floor((book.ask - _TICK) / _TICK + 1e-9),
        )
        return round(tk * _TICK, 4) if (book.bid > 0.0 and book.ask > _TICK and tk >= 1) else None

    def _lookup_tracker_window_open(self) -> float | None:
        """Look up exact causal window open from ``HarMr1hTracker`` (1h or closed 1m bar)."""
        if self.window_start_ns <= 0:
            return None
        start_ms = self.window_start_ns // NS_PER_MS
        # 1. Exact 1h anchor when aligned to hour boundary
        hr_open = self.tracker.get_hour_open(self.window_start_ns)
        if hr_open is not None and hr_open > 0.0:
            return float(hr_open)
        # 2. Exact closed 1m bar whose open_ms == window_start_ms
        bar_map = getattr(self.tracker, "_bar_by_open_ms", None)
        if isinstance(bar_map, dict):
            bar = bar_map.get(start_ms)
            if bar is not None and bar.open > 0.0:
                return float(bar.open)
            # 3. Close of the immediately preceding closed 1m bar (open_ms == start_ms - 60_000)
            prev_bar = bar_map.get(start_ms - MS_PER_MIN)
            if prev_bar is not None and prev_bar.close > 0.0:
                return float(prev_bar.close)
        # 4. Forming bar if it started cleanly right at window_start_ms
        forming_ms = getattr(self.tracker, "_forming_open_ms", None)
        forming_open = getattr(self.tracker, "_forming_open", 0.0)
        forming_clean = bool(getattr(self.tracker, "_forming_clean_open", False))
        if forming_ms == start_ms and forming_clean and forming_open > 0.0:
            return float(forming_open)
        return None

    def _refresh_exact_spot_open(self) -> None:
        if self.spot_open is not None and self.spot_open > 0.0:
            return
        seeded = self._lookup_tracker_window_open()
        if seeded is not None and math.isfinite(seeded) and seeded > 0.0:
            self.spot_open = seeded

    def set_spot_open(self, spot_open: float, *, clean: bool = True) -> None:
        """Anchor window open spot price without allowing dirty mid-window overwrites."""
        self._refresh_exact_spot_open()
        if self.spot_open is not None and self.spot_open > 0.0:
            return
        if not clean:
            return
        if math.isfinite(spot_open) and spot_open > 0.0:
            self.spot_open = float(spot_open)

    def set_intel_snapshot(self, snap: MarketIntelSnapshot | None) -> None:
        """Attach the latest immutable ``MarketIntelSnapshot`` (non-blocking)."""
        self._intel = snap

    def _causal_impulse_up_bps(self, ts_ns: int, current_spot: float) -> float | None:
        """Return signed spot log-return in bps over the trailing ``impulse_lookback_sec``."""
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

    def _v4_motion(self, ts_ns: int, sign: float, sigma: float):
        """Sample last-known spot at one-second intervals, newest first."""
        if not self.distance_anchor or sigma <= 0:
            return None
        samples: list[float] = []
        target = ts_ns
        for stamp, price in reversed(self._spot_hist):
            while stamp <= target:
                if target - stamp > self.params.spot_max_stale_sec * NS_PER_SEC:
                    return None
                samples.append(price)
                target -= NS_PER_SEC
                if len(samples) == 70:
                    break
            if len(samples) == 70:
                break
        if len(samples) < 70:
            return None
        tau = (self.window_end_ns - ts_ns) / NS_PER_SEC
        if tau < 90:
            return None

        def move(a: float, b: float) -> float:
            return sign * 1e4 * math.log(a / b)

        spot = samples[0]
        r5, r10, r20 = (move(spot, samples[k]) for k in (5, 10, 20))
        total = math.fsum(samples[:60])
        slope = move(total, math.fsum(samples[10:]))
        roll = move(math.fsum(samples[:50]) + 10 * spot, total)
        gap = move(spot, self.distance_anchor)
        pace = .5 * r5 + .5 * r10 + .125 * r20
        strength = pace + min(0., slope) + min(0., roll) - max(0., -gap) * 10 / (tau - 30)
        z = (gap + max(-sigma, min(sigma, pace)) + slope) / (sigma * math.sqrt((tau-40)/60))
        hold = 1 / (1 + math.exp(max(-700., min(700., -1.7 * z))))
        return slope <= 0 and roll > 0, strength, r5, r20, hold

    def v4_lock_allowed(self, side: _sm.Outcome, shares: float, price: float) -> bool:
        """Validate rounded IOC against the single lock authorized for this position."""
        return (
            self.params.persistent_v4 and not self._v4_lock_sent
            and self._pending_taker_id is None and not self.matched_shares
            and side == self.opposite_side and shares == 5.0 and self.abs_net >= shares
            and .20 <= price <= self._v4_lock_cap + 1e-9
        )

    def _v4_lock(self, ts_ns: int, up: _sm.BookTop, dn: _sm.BookTop) -> list[_sm.Action]:
        side = self.opposite_side
        if (
            not side or not self._v4_sigma or self._v4_lock_cap or not self._v4_fill_ns
            or self.abs_net < 5 or self.matched_shares or self._pending_taker_id
            or ts_ns < self._v4_fill_ns + 10 * NS_PER_SEC
            or self.window_end_ns - ts_ns < 90 * NS_PER_SEC
            or self._v4_check_sec == ts_ns // NS_PER_SEC
            or not 0 <= ts_ns - self._last_l1_change_ns <= NS_PER_SEC
        ):
            return []
        book = dn if side == "Down" else up
        if not (
            book.ask_size >= 5 and 0 < book.bid < book.ask < 1
            and book.ask - book.bid <= .04000001 and .999999 <= up.ask + dn.ask <= 1.040001
        ):
            return []
        self._v4_check_sec = ts_ns // NS_PER_SEC
        motion = self._v4_motion(ts_ns, 1 if side == "Down" else -1, self._v4_sigma)
        if motion is None:
            return []
        _, strength, r5, _, hold = motion
        if strength > 0 or r5 > 0:
            return []
        fee = self.params.taker_fee_theta
        # Price improvement can return more shares for the same quote spend.
        # Charge the entire entry against five pairs, valuing excess shares at zero.
        entry_cost = max(
            self.abs_net * effective_taker_ask(self.dominant_vwap, fee),
            self.up_cost + self.dn_cost + self.total_fees,
        )
        budget = min(self.params.max_lock_pair_cost - entry_cost / 5, 1 - hold - .02)
        for ticks in (2, 1, 0):
            cap = _round_up_tick(book.ask + ticks * _TICK)
            # Never target more than the inventory at the observed ask. If the
            # arrival price improves further, bound fees by theta * quote spend.
            if (
                .20 <= cap < 1 and cap * 5 <= book.ask * self.abs_net + 1e-9
                and cap * (1 + fee) <= budget + 1e-9
            ):
                self._v4_lock_cap = cap
                self.phase = _sm.WindowPhase.TP_LOCKING
                return [_sm.PlaceTakerBuy(outcome=side, shares=5., max_price=cap,
                                          intent=_sm.OrderIntent.TP_LOCK)]
        return []

    def _regime_stats(self, ts_ns: int) -> ConvexRegimeStats:
        ver = int(getattr(self.tracker, "_version", 0))
        bucket = ts_ns // (MS_PER_MIN * NS_PER_MS)
        cache_key = (ver, bucket)
        if self._cached_regime_key == cache_key and self._last_regime is not None:
            return self._last_regime
        p = self.params
        stats = compute_causal_regime_stats(
            self.tracker,
            ts_ns,
            vol_mode=p.vol_mode,
            min_sigma_1m_bps=p.min_sigma_1m_bps,
            max_sigma_1m_bps=p.max_sigma_1m_bps,
            default_sigma_1m_bps=p.default_sigma_1m_bps,
        )
        self._last_regime = stats
        self._cached_regime_key = cache_key
        return stats

    def _reconcile_tp_maker(
        self,
        outcome: _sm.Outcome,
        price: float,
        size: float,
    ) -> list[_sm.Action]:
        ao = self.active_order
        if ao is None:
            return [
                _sm.PlaceMakerBid(
                    outcome=outcome,
                    price=price,
                    size=size,
                    intent=_sm.OrderIntent.TP_LOCK,
                )
            ]
        if self._pcid == ao.client_order_id:
            return []
        if ao.outcome != outcome or ao.intent != _sm.OrderIntent.TP_LOCK:
            return self._cancel("intent_change")
        if abs(size - ao.size) >= _DUST:
            return self._cancel("hedge_resize")
        if abs(price - ao.price) > _TICK + 1e-9:
            return self._cancel("requote")
        return []

    def _intel_and_obi_veto(
        self,
        side: _sm.Outcome,
        ts_ns: int,
        book_up: _sm.BookTop,
        book_dn: _sm.BookTop,
    ) -> str | None:
        p = self.params
        if p.min_book_obi > -0.999:
            obi = book_obi_net(book_up, book_dn, side)
            if obi is not None and obi < p.min_book_obi - 1e-9:
                return "book_obi_adverse"
        snap = self._intel
        if snap is None:
            return None
        if (
            p.max_iv_rv_ratio > 0.0
            and snap.is_dvol_fresh(ts_ns, p.intel_stale_ttl_sec)
            and snap.iv_rv60_ratio is not None
            and snap.iv_rv60_ratio > p.max_iv_rv_ratio + 1e-9
        ):
            return "iv_rv_spike"
        return None

    # ---- Spot, Merge & Timer Hooks ----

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
        """Update spot ring buffer, tracker, and causal extremes. ALWAYS returns ``[]``."""
        _ = (book_up, book_dn)
        if not math.isfinite(price) or price <= 0.0 or ts_ns <= 0:
            return []
        self._now = max(self._now, ts_ns)
        self.tracker.on_spot_tick(price, ts_ns, volume=volume, taker_buy_base=taker_buy_base)
        self._refresh_exact_spot_open()

        if not self._spot_hist or ts_ns >= self._spot_hist[-1][0]:
            self._spot_hist.append((ts_ns, float(price)))
        cutoff = ts_ns - self._spot_hist_max_ns
        while self._spot_hist and self._spot_hist[0][0] < cutoff:
            self._spot_hist.popleft()

        if (
            self.spot_open is not None
            and self.spot_open > 0.0
            and self.window_start_ns <= ts_ns <= self.window_end_ns
        ):
            dist_bps = math.log(price / self.spot_open) * 1e4
            if dist_bps > self._max_up_dist_bps:
                self._max_up_dist_bps = dist_bps
            if -dist_bps > self._max_dn_dist_bps:
                self._max_dn_dist_bps = -dist_bps

        return []

    def check_merge(self, ts_ns: int) -> _sm.RequestMerge | None:
        self._now = ts_ns = max(ts_ns, self._now)
        matched = self.matched_shares
        min_m = max(1e-9, self.params.min_merge_shares)
        poll = (
            self.pending_merge_shares > 0.0
            and ts_ns - self.last_merge_req_ns >= _MERGE_POLL_NS
        )
        if matched < min_m or (matched - self.pending_merge_shares < min_m and not poll):
            return None
        self.pending_merge_shares = matched
        self.last_merge_req_ns = ts_ns
        self.merge_requests += 1
        return _sm.RequestMerge(condition_id=self.condition_id, matched_shares=matched)

    def on_timer(self, ts_ns: int) -> list[_sm.Action]:
        self._now = ts_ns = max(ts_ns, self._now)
        acts: list[_sm.Action] = [m] if (m := self.check_merge(ts_ns)) else []
        tau = (self.window_end_ns - ts_ns) / 1e9
        if tau <= 0.0:
            self.phase = _sm.WindowPhase.EXPIRED
            return acts + self._cancel("window_expired")
        if (
            tau <= self.params.entry_cutoff_sec
            and self.active_order is not None
            and self.active_order.intent == _sm.OrderIntent.BUILD
        ):
            return self._block("entry_cutoff", acts)
        return acts

    # ---- Core Book Update (100% Buy-Only Impulse-Confirmed Capped-FAK Taker) ----

    @staticmethod
    def _l1_snapshot(up: _sm.BookTop, dn: _sm.BookTop) -> tuple[float, ...]:
        return (
            up.bid, up.ask, up.bid_size, up.ask_size,
            dn.bid, dn.ask, dn.bid_size, dn.ask_size,
        )

    def record_l1_change(self, ts_ns: int, up: _sm.BookTop, dn: _sm.BookTop) -> None:
        """Preserve the actual change time when evaluations are throttled or sampled."""
        if self.params.first_signal_filter is not None and (
            not self._first_signal_consumed or self.params.retry_zero_fill_v3
        ):
            self._previous_l1 = self._l1_snapshot(up, dn)
            self._last_l1_change_ns = ts_ns

    def on_book_update(
        self,
        ts_ns: int,
        book_up: _sm.BookTop,
        book_dn: _sm.BookTop,
    ) -> list[_sm.Action]:
        """Evaluate Polymarket L1 book + Binance snap-back impulse + Student-t12 fair value."""
        self._now = ts_ns = max(ts_ns, self._now)
        acts: list[_sm.Action] = [m] if (m := self.check_merge(ts_ns)) else []
        tau = (self.window_end_ns - ts_ns) / 1e9
        t_rel = (ts_ns - self.window_start_ns) / 1e9
        if tau <= 0.0:
            self.phase = _sm.WindowPhase.EXPIRED
            return acts + self._cancel("window_expired")

        gate = self.params.first_signal_filter
        if gate is not None and (not self._first_signal_consumed or self.params.retry_zero_fill_v3):
            l1 = self._l1_snapshot(book_up, book_dn)
            if l1 != self._previous_l1:
                self._previous_l1 = l1
                self._last_l1_change_ns = ts_ns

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

        self._refresh_exact_spot_open()
        p = self.params

        # 1. Optional Convex Profit-Lock (Buy-Opposite + MERGE; strictly Buy-Only)
        dom, opp, qty = self.dominant_side, self.opposite_side, self.abs_net
        vwap, ao = self.dominant_vwap, self.active_order
        if dom is not None and opp is not None:
            if p.persistent_v4:
                return acts + self._v4_lock(ts_ns, book_up, book_dn)
            if p.profit_lock_enabled and tau >= p.profit_lock_min_tau_sec - 1e-9:
                opp_book = book_dn if opp == "Down" else book_up
                if 0.0 < opp_book.bid < opp_book.ask < 1.0:
                    if p.profit_lock_mode == "taker_fak":
                        opp_eff = effective_taker_ask(opp_book.ask, p.taker_fee_theta)
                        if vwap + opp_eff <= p.max_lock_pair_cost + 1e-9:
                            if self._is_taker_inflight(ts_ns):
                                return acts
                            if ts_ns < self._tp_backoff_until_ns:
                                self._record_blocked("tp_lock_backoff")
                                return acts
                            max_opp_raw = min(
                                0.99,
                                _round_up_tick(opp_book.ask + p.profit_lock_slip_cap),
                            )
                            # Keep pair cost bounded by max_lock_pair_cost + slip_cap
                            cap_px = min(
                                max_opp_raw,
                                max(
                                    opp_book.ask,
                                    round(
                                        max(_TICK, p.max_lock_pair_cost - vwap),
                                        4,
                                    ),
                                ),
                            )
                            self.phase = _sm.WindowPhase.TP_LOCKING
                            return acts + [
                                _sm.PlaceTakerBuy(
                                    outcome=opp,
                                    shares=qty,
                                    max_price=cap_px,
                                    intent=_sm.OrderIntent.TP_LOCK,
                                )
                            ]
                    else:
                        peg = self._bid_peg(opp_book)
                        self.last_best_bid_peg = peg
                        if peg is not None and vwap + peg <= p.max_lock_pair_cost + 1e-9:
                            self.phase = _sm.WindowPhase.TP_LOCKING
                            return acts + self._reconcile_tp_maker(opp, peg, qty)
            if ao is not None and ao.intent == _sm.OrderIntent.TP_LOCK:
                return acts + self._cancel("hedge_condition_cleared")
        elif ao is not None and ao.intent == _sm.OrderIntent.TP_LOCK:
            return acts + self._cancel("hedge_condition_cleared")

        # 2. Entry Gates
        if self._first_signal_consumed:
            if self._retry_due_ns and ts_ns >= self._retry_due_ns:
                due, self._retry_due_ns = self._retry_due_ns, 0
                order = self._first_build
                if (
                    order is not None and self._build_attempts == 1
                    and ts_ns < due + 2 * NS_PER_SEC
                    and ts_ns >= self._build_backoff_until_ns
                    and self._pending_taker_id is None and ao is None
                    and self.entries_count == self.up_shares == self.dn_shares == 0
                    and tau > p.entry_cutoff_sec and u_ok and d_ok
                    and gate is not None
                    and 0 <= ts_ns - self._last_l1_change_ns <= gate.max_l1_age_ms * NS_PER_MS
                    and self._spot_hist
                    and 0 <= ts_ns - self._spot_hist[-1][0] <= p.spot_max_stale_sec * NS_PER_SEC
                ):
                    book = book_up if order.outcome == "Up" else book_dn
                    if (
                        p.entry_min_price <= book.ask <= order.max_price and book.ask_size > 0
                        and book.ask - book.bid <= p.max_book_spread + 1e-9
                        and 1 - 1e-9 <= book_up.ask + book_dn.ask <= 1 + p.max_book_spread + 1e-9
                    ):
                        return acts + [order]
            return acts
        utc_hour = ((self.window_start_ns // NS_PER_SEC) // 3600) % 24
        if utc_hour in p.skip_utc_hours:
            return self._block("skip_utc_hour", acts)

        if self.entries_count >= p.max_entries_per_window:
            self._record_blocked("max_entries")
            return acts

        rem = self.effective_max_net_shares - qty
        if rem < _DUST:
            self._record_blocked("max_inventory")
            return acts

        if tau <= p.entry_cutoff_sec + 1e-9:
            return self._block("entry_cutoff", acts)

        if t_rel < p.entry_start_sec - 1e-9:
            return self._block("pre_open", acts)

        if not (u_ok and d_ok):
            return self._block("invalid_book", acts)

        if self._is_taker_inflight(ts_ns):
            return acts

        if ts_ns < self._build_backoff_until_ns:
            self._record_blocked("taker_build_backoff")
            return acts

        if (
            p.reject_complement_desync
            and abs(book_up.bid + book_dn.ask - 1.0) >= _DESYNC_THR
        ):
            self._record_blocked("complement_desync")
            return acts

        # 3. Causal Spot Freshness & Anchor
        spot_px = self.tracker.last_spot_price
        spot_ts = self.tracker.last_spot_ts_ns
        if (
            spot_px is None
            or spot_px <= 0.0
            or spot_ts <= 0
            or (ts_ns - spot_ts) / 1e9 > p.spot_max_stale_sec + 1e-9
        ):
            return self._block("spot_stale", acts)

        if self.spot_open is None or self.spot_open <= 0.0:
            return self._block("spot_open_missing", acts)

        # 4. Causal Volatility & Runaway-Trend Regime Filter (VR / ER / RV)
        regime = self._regime_stats(ts_ns)
        if p.max_vr_5m > 0.0 and regime.vr_5m is not None and regime.vr_5m > p.max_vr_5m + 1e-9:
            self._record_blocked("vr_breakout_regime")
            return acts
        if p.max_er_30m > 0.0 and regime.er_30m is not None and regime.er_30m > p.max_er_30m + 1e-9:
            self._record_blocked("er_runaway_trend")
            return acts
        if (
            p.max_rv_15m_bps > 0.0
            and regime.rv_15m_bps is not None
            and regime.rv_15m_bps > p.max_rv_15m_bps + 1e-9
        ):
            self._record_blocked("rv15_extreme_vol")
            return acts

        # 5. Causal Snap-Back Impulse + Student-t(df=12) Fair Value
        impulse_up = self._causal_impulse_up_bps(ts_ns, spot_px)
        dist_up = math.log(spot_px / self.spot_open) * 1e4
        tau_min = max(1e-4, tau / 60.0)
        z_up = dist_up / (regime.sigma_1m_bps * math.sqrt(tau_min))
        p_t12_up = student_t_cdf_df12(z_up)

        self.last_p_twap_bs_up = p_t12_up
        self._last_fv = ConvexFairValue(
            p_up=p_t12_up,
            sigma_1m_bps=regime.sigma_1m_bps,
            tau_min=tau_min,
            dist_up_bps=dist_up,
            z_up=z_up,
            impulse_up_bps=impulse_up,
            vr_5m=regime.vr_5m,
            er_30m=regime.er_30m,
        )

        if impulse_up is None:
            self._record_blocked("impulse_warmup")
            return acts

        sz = min(self.effective_order_size, rem)
        if sz < _DUST:
            return acts

        # Evaluate both binary outcomes as candidate cheap underdogs
        best_side: _sm.Outcome | None = None
        best_ask: float = 0.0
        best_p_side: float = 0.0
        best_ev: float = -1.0
        best_eff_ask: float = 0.0
        wide_cnt = 0
        band_fail_cnt = 0
        imp_fail_cnt = 0
        rebound_fail_cnt = 0
        ev_fail_cnt = 0

        for side, sb, p_side, sign, worst_adv in (
            ("Up", book_up, p_t12_up, 1.0, self._max_dn_dist_bps),
            ("Down", book_dn, 1.0 - p_t12_up, -1.0, self._max_up_dist_bps),
        ):
            if sb.ask - sb.bid > p.max_book_spread + 1e-9:
                wide_cnt += 1
                continue
            if not (p.entry_min_price - 1e-9 <= sb.ask <= p.entry_max_price + 1e-9):
                band_fail_cnt += 1
                continue

            # Never catch a falling knife: require causal spot snap-back in favor of `side`
            imp_side = sign * impulse_up
            if imp_side < p.min_impulse_bps - 1e-9:
                imp_fail_cnt += 1
                continue

            if p.min_rebound_from_extreme_bps > 0.0:
                rebound = worst_adv + sign * dist_up
                if rebound < p.min_rebound_from_extreme_bps - 1e-9:
                    rebound_fail_cnt += 1
                    continue

            eff_ask = effective_taker_ask(sb.ask, p.taker_fee_theta)
            ev = p_side - eff_ask
            if ev < p.min_taker_ev - 1e-9:
                ev_fail_cnt += 1
                continue

            if ev > best_ev:
                best_ev = ev
                best_side = side  # type: ignore[assignment]
                best_ask = sb.ask
                best_p_side = p_side
                best_eff_ask = eff_ask

        if best_side is None:
            self._sig_confirm_side = None
            self._sig_confirm_since_ns = 0
            if wide_cnt == 2:
                self._record_blocked("wide_spread")
            elif ev_fail_cnt > 0:
                self._record_blocked("insufficient_ev")
            elif rebound_fail_cnt > 0:
                self._record_blocked("insufficient_rebound")
            elif imp_fail_cnt > 0:
                self._record_blocked("no_snapback_impulse")
            elif band_fail_cnt > 0:
                self._record_blocked("price_out_of_band")
            else:
                self._record_blocked("wide_spread")
            return acts

        veto = self._intel_and_obi_veto(best_side, ts_ns, book_up, book_dn)
        if veto is not None:
            self._sig_confirm_side = None
            self._sig_confirm_since_ns = 0
            self._record_blocked(veto)
            return acts

        if p.signal_confirm_sec > 0.0:
            confirm_ns = int(p.signal_confirm_sec * NS_PER_SEC)
            if self._sig_confirm_side != best_side:
                self._sig_confirm_side = best_side
                self._sig_confirm_since_ns = ts_ns
            if ts_ns - self._sig_confirm_since_ns < confirm_ns:
                self._record_blocked("signal_confirming")
                return acts
            self._sig_confirm_side = None
            self._sig_confirm_since_ns = 0

        if gate is not None:
            # Consume before the additional vetoes and before any execution callback.
            self._first_signal_consumed = True
            if regime.vol_source != "har":
                return self._block("first_signal_har_unready", acts)
            if not gate.min_sigma_bps <= regime.sigma_1m_bps <= gate.max_sigma_bps:
                return self._block("first_signal_sigma", acts)
            if not 0 <= ts_ns - self._last_l1_change_ns <= gate.max_l1_age_ms * NS_PER_MS:
                return self._block("first_signal_stale_l1", acts)

        if p.persistent_v4:
            motion = self._v4_motion(ts_ns, 1 if best_side == "Up" else -1, regime.sigma_1m_bps)
            if motion is None:
                return self._block("v4_missing_history", acts)
            fragile, strength, r5, r20, _ = motion
            if fragile:
                if strength <= 0 or r5 < 1.75 or r20 <= 0:
                    return self._block("v4_weak_reversal", acts)
                self._v4_sigma = regime.sigma_1m_bps

        # Compute EV-preserving Capped-FAK limit price:
        # Entry trigger already verified best_ask <= entry_max_price and best_ev >= min_taker_ev.
        # Allow up to taker_slip_cap above best_ask (not starved at entry_max_price) as long as
        # post-slippage net EV remains strictly positive (>= 0.5 * min_taker_ev).
        raw_cap = min(
            0.99,
            round(p.entry_max_price + p.taker_slip_cap, 4),
            _round_up_tick(best_ask + p.taker_slip_cap),
        )
        min_slip_ev = 0.5 * p.min_taker_ev
        ev_cap = best_ask
        max_steps = max(0, int(round((raw_cap - best_ask) / _TICK)))
        for step in range(1, max_steps + 1):
            cand = round(best_ask + step * _TICK, 4)
            if cand > raw_cap + 1e-9:
                break
            if (
                effective_taker_ask(cand, p.taker_fee_theta)
                <= best_p_side - min_slip_ev + 1e-9
            ):
                ev_cap = cand
            else:
                break
        cap_px = min(raw_cap, ev_cap)

        order_sz = (
            odds_and_kelly_shares(
                base_shares=sz,
                min_shares=p.min_order_shares,
                actual_ask=best_ask,
                ref_entry_price=p.ref_entry_price,
                ev=best_ev,
                eff_ask=best_eff_ask,
                kelly_fraction=p.kelly_fraction,
                kelly_ref_risk_pct=p.kelly_ref_risk_pct,
                odds_aware=p.odds_aware_sizing,
            )
            if (p.odds_aware_sizing or p.kelly_fraction > 0.0)
            else sz
        )

        self.phase = _sm.WindowPhase.BUILDING
        order = _sm.PlaceTakerBuy(
            outcome=best_side, shares=order_sz, max_price=cap_px, intent=_sm.OrderIntent.BUILD,
        )
        if p.retry_zero_fill_v3:
            self._first_build = order
        return acts + [order]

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
        if self.params.persistent_v4 and intent == _sm.OrderIntent.TP_LOCK:
            self._v4_lock_sent = True
        if self.params.retry_zero_fill_v3 and intent == _sm.OrderIntent.BUILD:
            self._build_attempts += 1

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
        eff_intent = intent
        if eff_intent is None and client_order_id is not None:
            if client_order_id == self._pending_taker_id:
                eff_intent = self._pending_taker_intent
            elif (
                self.active_order is not None
                and client_order_id == self.active_order.client_order_id
            ):
                eff_intent = self.active_order.intent
        was_tp = eff_intent == _sm.OrderIntent.TP_LOCK or (
            eff_intent is None and self.phase == _sm.WindowPhase.TP_LOCKING
        )
        was_build = not was_tp and (
            eff_intent == _sm.OrderIntent.BUILD
            or (
                client_order_id is not None
                and client_order_id == self._pending_taker_id
            )
            or (eff_intent is None and self.phase == _sm.WindowPhase.BUILDING)
        )

        reason_l = (reason or "").lower()
        if (
            self.params.retry_zero_fill_v3 and self._build_attempts == 1
            and client_order_id and client_order_id == self._pending_taker_id
            and eff_intent == _sm.OrderIntent.BUILD
            and "no orders found to match" in reason_l
            and self.entries_count == self.up_shares == self.dn_shares == 0
        ):
            self._retry_due_ns = self._pending_taker_ts_ns + 3 * NS_PER_SEC
        self.on_order_canceled(client_order_id)

        is_fak_reject = (not reason_l) or any(k in reason_l for k in _FAK_REJECT_KEYS)
        now = max(ts_ns, self._now) if ts_ns > 0 else self._now
        self._now = now

        if was_tp and is_fak_reject:
            delay_ms = _TP_FAK_BACKOFF_MS[min(self._tp_rej_count, len(_TP_FAK_BACKOFF_MS) - 1)]
            self._tp_rej_count += 1
            self._tp_backoff_until_ns = max(self._tp_backoff_until_ns, now + delay_ms * NS_PER_MS)
        elif was_build and is_fak_reject:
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
        if qty <= 0.0:
            return
        self._now = ts_ns = max(ts_ns, self._now)
        prev_dom = self.dominant_side

        if outcome == "Up":
            self.up_shares += qty
            self.up_cost += qty * price
        else:
            self.dn_shares += qty
            self.dn_cost += qty * price

        self.sizing_frozen = True
        self.total_fees += max(0.0, fee)
        if is_taker:
            self.taker_fills += 1
        else:
            self.maker_fills += 1

        eff_intent = intent
        if eff_intent is None:
            if (
                self.active_order is not None
                and client_order_id in (None, self.active_order.client_order_id)
            ):
                eff_intent = self.active_order.intent
            elif client_order_id is not None and client_order_id == self._pending_taker_id:
                eff_intent = self._pending_taker_intent

        is_build_fill = eff_intent == _sm.OrderIntent.BUILD or (
            eff_intent is None and (prev_dom is None or outcome == prev_dom)
        )
        if is_build_fill:
            self._v4_fill_ns = ts_ns
            self._build_rej_count = 0
            self._build_backoff_until_ns = 0
            if client_order_id is not None:
                if client_order_id not in self._entry_cids:
                    self._entry_cids.add(client_order_id)
                    self.entries_count += 1
            else:
                self.entries_count += 1
        else:
            self._tp_rej_count = 0
            self._tp_backoff_until_ns = 0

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

        if prev_dom is not None and outcome != prev_dom and self.abs_net <= _DUST:
            if eff_intent == _sm.OrderIntent.TP_LOCK or self.phase == _sm.WindowPhase.TP_LOCKING:
                self.tp_cycles += 1
            self.phase = _sm.WindowPhase.IDLE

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
            "spot_twap_open": self.spot_open,
            "sigma_1m_bps": None if fv is None else round(fv.sigma_1m_bps, 4),
            "p_twap_bs_up": None if fv is None else round(fv.p_up, 4),
            "p_model_up": None if fv is None else round(fv.p_up, 4),
            "dist_up_bps": None if fv is None else round(fv.dist_up_bps, 4),
            "z_up": None if fv is None else round(fv.z_up, 4),
            "impulse_up_bps": (
                None if (fv is None or fv.impulse_up_bps is None) else round(fv.impulse_up_bps, 4)
            ),
            "vr_5m": None if (fv is None or fv.vr_5m is None) else round(fv.vr_5m, 4),
            "er_30m": None if (fv is None or fv.er_30m is None) else round(fv.er_30m, 4),
            "spot_price": self.tracker.last_spot_price,
            "spot_age_sec": spot_age,
            "mid_up": None if mid is None else round(mid, 4),
            "flips": self.flips,
            "tp_cycles": self.tp_cycles,
            "entries_count": self.entries_count,
            "sizing_frozen": self.sizing_frozen,
            "effective_clip_shares": self.effective_order_size,
            "effective_max_net_shares": self.effective_max_net_shares,
            "sizing_reason": getattr(self.sizing_decision, "reason", None),
        }

    def get_metrics(self) -> dict[str, Any]:
        keys = (
            "condition_id",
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
            "cancels_by_reason": dict(self.cancels_by_reason),
            "blocked_by_reason": dict(self.blocked_by_reason),
        }


__all__ = [
    "ConvexFairValue",
    "ConvexRegimeStats",
    "ConvexReversalParams",
    "ConvexReversalStateMachine",
    "compute_causal_regime_stats",
]
