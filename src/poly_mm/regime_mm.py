"""Strictly causal, 100% Buy-Only Regime-Adaptive Fair-Value & Pre-Open TWAP engine.

Implements :class:`RegimeAdaptiveMMStateMachine` (``regime_mm``), a 3-state causal
execution engine engineered to eliminate negative-skew favorite blowups, ``TP_LOCK``
dust-hedging drag, and ``HARD_SL`` flip traps:

1. **Causal Microstructure Regime Detector** (computed strictly from closed 1m bars
   ``close_ns <= ts_ns`` plus optional fail-open Deribit/Intel ``iv_rv_ratio``):
   - ``rv_1m_bps``: rolling close-to-close 1m realized volatility (bp/min).
   - ``vr_5m`` / ``vr_15m``: Lo-MacKinlay variance ratios separating persistent trends
     (``VR >= min_trend_vr``) from mean-reverting chop (``VR < min_trend_vr``).
   - Classifies each evaluation into:
     - ``PREOPEN_TWAP`` (``t_rel in [preopen_start_t_rel, preopen_end_t_rel]``):
       exploits Polymarket's 60s Chainlink TWAP opening-strike lock-in when live spot
       diverges meaningfully from ``expected_open_strike`` and CLOB ask lags fair
       ``P(Up)`` in the symmetric band (``0.48-0.65``).
     - ``TREND_SYMMETRIC`` (``rv_1m_bps >= min_trend_rv_bps`` AND
       ``vr >= min_trend_vr`` AND optional ``iv_rv_ratio <= max_iv_rv_ratio``):
       uses causal HAR-Parkinson + Student-t12 + Pre-Open MR fair probability with
       exact 60s-TWAP opening strike and TWAP-adjusted ``eff_tau`` in the symmetric
       sweet spot (``0.55-0.82``). Executes Capped-FAK Taker (or optional Hybrid
       Binance-guarded Maker when spread is wide and spot is calm).
     - ``LOW_VOL_CHOP`` (``rv_1m_bps < min_trend_rv_bps`` OR ``vr < min_trend_vr``):
       hard-blocks negative-skew favorite chasing; either stays completely flat
       (capital preservation) or only trades extreme fair-value mispricings
       (``ev >= chop_min_ev``) in the symmetric mid-band (``0.45-0.68``).
2. **Kelly-Fractional Symmetric Sizing**:
   Uses :func:`poly_mm.intel.odds_and_kelly_shares` capped cleanly to ``[min_order_shares,
   max_net_shares]`` so no single adverse window exceeds ``~3-5%`` of bankroll.
3. **100% Buy-Only Pure Hold & Exponential FAK Backoff**:
   Zero SELL orders, zero ``TP_LOCK`` dust hedges, zero ``HARD_SL`` flips, and strict
   exponential backoff on FAK/post-only rejections.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from statistics import median
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from poly_mm import state_machine as _sm
from poly_mm.har_mr_1h import (
    MS_PER_MIN,
    NS_PER_MS,
    NS_PER_SEC,
    HarMr1hTracker,
    effective_taker_ask,
)
from poly_mm.har_mr_1h import (
    eff_tau_min as _eff_tau_1h_min,
)
from poly_mm.intel import (
    MarketIntelSnapshot,
    book_obi_net,
    odds_and_kelly_shares,
    student_t_cdf_df12,
)
from poly_mm.pricing import SpotTwapTracker
from poly_mm.twap_preopen_probe import (
    preopen_twap_eff_tau_sec,
    preopen_twap_locked_fraction,
)

RegimeState = Literal["PREOPEN_TWAP", "TREND_SYMMETRIC", "LOW_VOL_CHOP"]
ExecutionMode = Literal["taker_only", "hybrid"]

_TICK = 0.01
_DUST = 1.0
_DESYNC_THR = 0.015
_MERGE_POLL_NS = 15_000_000_000
_TAKER_INFLIGHT_NS = 10_000_000_000
_FAK_BACKOFF_MS: tuple[int, ...] = (500, 1000, 2000, 4000, 8000)
_FAK_REJ_KEYS: tuple[str, ...] = (
    "fak",
    "fok",
    "no_match",
    "no match",
    "insufficient",
    "killed",
    "not filled",
    "liquidity",
    "post_only",
    "post-only",
    "crossed",
    "rejected",
)


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _round_up_tick(price: float, tick: float = _TICK) -> float:
    return round(math.ceil(price / tick - 1e-9) * tick, 4)


def _compute_variance_ratio(closes: list[float], k: int, lookback: int) -> float | None:
    """Strictly causal Lo-MacKinlay variance ratio ``Var(r_k) / (k * Var(r_1))``."""
    if k < 2 or len(closes) < max(k * 3 + 1, 16):
        return None
    sl = closes[-(lookback + 1) :] if len(closes) > lookback + 1 else closes
    r1: list[float] = []
    for i in range(1, len(sl)):
        c0, c1 = sl[i - 1], sl[i]
        if c0 > 0.0 and c1 > 0.0:
            r1.append(math.log(c1 / c0))
    if len(r1) < k * 3:
        return None
    m1 = sum(r1) / len(r1)
    v1 = sum((x - m1) ** 2 for x in r1) / max(1, len(r1) - 1)
    if v1 <= 1e-14:
        return None
    rk: list[float] = []
    for i in range(k, len(sl)):
        c0, c1 = sl[i - k], sl[i]
        if c0 > 0.0 and c1 > 0.0:
            rk.append(math.log(c1 / c0))
    if len(rk) < 3:
        return None
    mk = sum(rk) / len(rk)
    vk = sum((x - mk) ** 2 for x in rk) / max(1, len(rk) - 1)
    return vk / (k * v1)


def _compute_rv_1m_bps(closes: list[float], lookback: int) -> float | None:
    """Strictly causal 1m close-to-close realized volatility in bp/min."""
    if len(closes) < 6:
        return None
    sl = closes[-(lookback + 1) :] if len(closes) > lookback + 1 else closes
    lr2: list[float] = []
    for i in range(1, len(sl)):
        c0, c1 = sl[i - 1], sl[i]
        if c0 > 0.0 and c1 > 0.0:
            r = math.log(c1 / c0)
            lr2.append(r * r)
    if len(lr2) < 5:
        return None
    return math.sqrt(sum(lr2) / len(lr2)) * 1e4


def _eff_tau_short_min(tau_sec: float, twap_window_sec: float) -> float:
    """Effective remaining variance time (in minutes) for TWAP-settled short windows."""
    if tau_sec <= 0.0:
        return 0.0
    if twap_window_sec <= 0.0:
        return max(1.0 / 60.0, tau_sec / 60.0)
    if tau_sec >= twap_window_sec:
        eff_sec = max(1.0, tau_sec - (2.0 / 3.0) * twap_window_sec)
        return eff_sec / 60.0
    eff_sec = max(0.25, (tau_sec**3) / (3.0 * twap_window_sec * twap_window_sec))
    return eff_sec / 60.0


@dataclass(frozen=True, slots=True)
class RegimeSnapshot:
    """Strictly causal microstructure regime classification at ``ts_ns``."""

    regime: RegimeState
    ready: bool
    bars_used: int
    rv_1m_bps: float | None
    vr_5m: float | None
    vr_15m: float | None
    iv_rv_ratio: float | None
    reason: str


@dataclass(frozen=True, slots=True)
class RegimeFairValue:
    """Detailed fair-value valuation output for telemetry & auditability."""

    regime: RegimeState
    p_up: float
    sigma_1m_bps: float
    eff_tau_min: float
    strike: float
    expected_spot: float
    delta_bps: float
    z_raw: float
    mr_comp: float
    z_adj: float
    rv_1m_bps: float | None
    vr_5m: float | None
    vr_15m: float | None


class RegimeAdaptiveMMParams(BaseModel):
    """Strict Pydantic v2 parameters for ``RegimeAdaptiveMMStrategy`` (``regime_mm``)."""

    model_config = ConfigDict(extra="forbid")

    # Market & window geometry
    symbol: str = Field(default="BTC")
    interval_mins: int = Field(default=5, gt=0)
    twap_window_sec: float = Field(default=60.0, ge=0.0, le=300.0)
    entry_start_sec: float = Field(default=20.0, ge=0.0)
    entry_cutoff_sec: float = Field(default=35.0, ge=0.0)
    max_entries_per_window: int = Field(default=1, ge=1, le=5)
    skip_utc_hours: tuple[int, ...] = ()

    # Execution mode: Capped-FAK Taker-Only vs Hybrid (Binance-guarded Maker + FAK)
    execution_mode: ExecutionMode = "taker_only"
    taker_fee_theta: float = Field(default=0.05, ge=0.0, le=1.0)
    taker_slip_cap: float = Field(default=0.02, ge=0.0, le=0.15)
    # Optional EV floor used ONLY when computing the FAK limit-price cap (ev_cap).
    # Signal entry still requires ev >= min_ev; when set lower than min_ev (e.g. 0.015),
    # marginal triggers can use their taker_slip_cap headroom instead of locking at 0c slip.
    taker_slip_ev_floor: float | None = Field(default=None, ge=0.0, le=0.50)
    max_book_spread: float = Field(default=0.03, gt=0.0, le=0.50)
    reject_complement_desync: bool = True
    spot_max_stale_sec: float = Field(default=5.0, gt=0.0)
    max_book_frozen_sec: float = Field(default=30.0, ge=0.0, le=300.0)
    signal_confirm_sec: float = Field(default=0.0, ge=0.0, le=15.0)

    # Hybrid Maker guards (only active when execution_mode == "hybrid")
    maker_min_spread: float = Field(default=0.02, ge=0.01, le=0.20)
    maker_min_ev: float = Field(default=0.035, ge=0.0, le=0.50)
    maker_adverse_shock_1s_bps: float = Field(default=3.0, gt=0.0)
    maker_adverse_shock_3s_bps: float = Field(default=5.0, gt=0.0)
    maker_cancel_cooldown_sec: float = Field(default=2.0, ge=0.0)

    # Causal Microstructure Regime Detector
    rv_lookback_bars: int = Field(default=30, ge=10, le=240)
    vr_lookback_bars: int = Field(default=60, ge=20, le=360)
    min_regime_bars: int = Field(default=15, ge=5, le=120)
    min_trend_rv_bps: float = Field(default=9.5, ge=0.0, le=100.0)
    min_trend_vr: float = Field(default=0.85, ge=0.0, le=3.0)
    use_vr_15m_gate: bool = False
    max_iv_rv_ratio: float = Field(default=1.45, ge=0.0, le=10.0)
    intel_stale_ttl_sec: float = Field(default=300.0, ge=30.0, le=3600.0)
    fail_closed_when_unwarmed: bool = False

    # State 1: PREOPEN_TWAP ([-15s, +15s] 60s TWAP strike-lock head-start)
    preopen_enabled: bool = True
    preopen_start_t_rel: float = Field(default=-15.0, ge=-60.0, le=30.0)
    preopen_end_t_rel: float = Field(default=15.0, ge=-30.0, le=60.0)
    preopen_min_delta_bps: float = Field(default=6.0, ge=0.0, le=100.0)
    preopen_min_ev: float = Field(default=0.035, ge=0.0, le=0.50)
    preopen_min_price: float = Field(default=0.48, ge=0.05, le=0.95)
    preopen_max_price: float = Field(default=0.65, ge=0.05, le=0.95)
    preopen_min_twap_covered_sec: float = Field(default=20.0, ge=0.0, le=60.0)

    # State 2: TREND_SYMMETRIC (HAR-Parkinson + Student-t12 + Pre-Open MR in symmetric sweet spot)
    entry_min_price: float = Field(default=0.55, ge=0.05, le=0.95)
    entry_max_price: float = Field(default=0.82, ge=0.05, le=0.95)
    min_fair_prob: float = Field(default=0.56, ge=0.50, le=0.99)
    min_taker_ev: float = Field(default=0.030, ge=0.0, le=0.50)

    # State 3: LOW_VOL_CHOP (flat or extreme mispricing in symmetric mid-band)
    chop_only: bool = False
    min_open_twap_sec: float = Field(default=0.0, ge=0.0, le=300.0)
    settlement_basis_bps: float = Field(default=0.0, ge=0.0, le=100.0)
    chop_allow_extreme_ev: bool = True
    chop_min_ev: float = Field(default=0.050, ge=0.0, le=0.50)
    chop_min_price: float = Field(default=0.45, ge=0.05, le=0.90)
    chop_turn_max_tau_sec: float = Field(default=120.0, gt=0.0)
    chop_turn_min_price: float | None = Field(default=None, ge=0.05, lt=0.50)
    chop_max_price: float = Field(default=0.68, ge=0.05, le=0.90)

    # Fair-Value Volatility & Student-t12 Calibration
    default_sigma_1m_bps: float = Field(default=10.0, gt=0.0)
    min_sigma_1m_bps: float = Field(default=4.0, gt=0.0)
    max_sigma_1m_bps: float = Field(default=65.0, gt=0.0)
    use_rv60_vol_floor: bool = True
    dvol_vol_weight: float = Field(default=0.20, ge=0.0, le=0.90)
    beta_mr: float = Field(default=-0.0681)
    min_book_obi: float = Field(default=-0.60, ge=-1.0, le=1.0)

    # Kelly-Fractional Symmetric Sizing (5-8 shares cap)
    order_size: float = Field(default=8.0, gt=0.0)
    max_net_shares: float = Field(default=8.0, gt=0.0)
    min_order_shares: float = Field(default=5.0, gt=0.0)
    odds_aware_sizing: bool = True
    kelly_fraction: float = Field(default=0.25, ge=0.0, le=1.0)
    kelly_ref_risk_pct: float = Field(default=0.15, gt=0.0, le=1.0)
    ref_entry_price: float = Field(default=0.65, gt=0.05, le=0.95)
    min_merge_shares: float = Field(default=1.0, gt=0.0)

    @model_validator(mode="after")
    def _validate(self) -> RegimeAdaptiveMMParams:
        if self.min_open_twap_sec > self.twap_window_sec:
            raise ValueError("min_open_twap_sec must be <= twap_window_sec")
        if self.chop_only and (self.preopen_enabled or not self.chop_allow_extreme_ev):
            raise ValueError("chop_only requires preopen disabled and chop entries enabled")
        if self.entry_min_price > self.entry_max_price:
            raise ValueError("entry_min_price must be <= entry_max_price")
        if self.preopen_min_price > self.preopen_max_price:
            raise ValueError("preopen_min_price must be <= preopen_max_price")
        if self.preopen_start_t_rel > self.preopen_end_t_rel:
            raise ValueError("preopen_start_t_rel must be <= preopen_end_t_rel")
        if self.chop_min_price > self.chop_max_price:
            raise ValueError("chop_min_price must be <= chop_max_price")
        if self.chop_turn_min_price is not None and (
            not self.chop_only or self.chop_min_price != 0.50 or self.execution_mode != "taker_only"
        ):
            raise ValueError("Depth turn requires taker-only chop with a 0.50 regular floor")
        if self.min_sigma_1m_bps > self.max_sigma_1m_bps:
            raise ValueError("min_sigma_1m_bps must be <= max_sigma_1m_bps")
        if self.order_size > self.max_net_shares:
            raise ValueError("order_size must be <= max_net_shares")
        if self.min_order_shares > self.max_net_shares:
            raise ValueError("min_order_shares must be <= max_net_shares")
        for hr in self.skip_utc_hours:
            if not (0 <= hr <= 23):
                raise ValueError(f"Invalid UTC hour in skip_utc_hours: {hr}")
        return self


def seed_spot_open_from_har_tracker(
    tracker: HarMr1hTracker,
    window_start_ns: int,
    *,
    twap_window_sec: float = 60.0,
) -> float | None:
    """Causally auto-seed ``spot_open`` from ``HarMr1hTracker`` for mid-flight restarts.

    Works for ANY 1m-aligned window (5m, 15m, 60m):
    - If ``twap_window_sec >= 60.0`` and the closed 1m bar ``[T0 - 60s, T0]`` exists,
      uses its OHLC4 average (an accurate proxy for the 60s opening TWAP).
    - Otherwise checks the exact 1m bar at ``open_ms == window_start_ms`` (closed or
      forming with clean open) and ``tracker.get_hour_open(window_start_ns)``.
    """
    window_start_ms = window_start_ns // NS_PER_MS
    bar_map = getattr(tracker, "_bar_by_open_ms", {})
    if twap_window_sec >= 60.0:
        prev_bar = bar_map.get(window_start_ms - MS_PER_MIN)
        if prev_bar is not None and prev_bar.close > 0.0:
            ohlc4 = 0.25 * (prev_bar.open + prev_bar.high + prev_bar.low + prev_bar.close)
            if math.isfinite(ohlc4) and ohlc4 > 0.0:
                return ohlc4
    bar = bar_map.get(window_start_ms)
    if bar is not None and bar.open > 0.0:
        return bar.open
    forming_ms = getattr(tracker, "_forming_open_ms", None)
    forming_clean = bool(getattr(tracker, "_forming_clean_open", False))
    forming_open = float(getattr(tracker, "_forming_open", 0.0) or 0.0)
    if forming_ms == window_start_ms and forming_clean and forming_open > 0.0:
        return forming_open
    return tracker.get_hour_open(window_start_ns)


class RegimeAdaptiveMMStateMachine:
    """Strictly causal, 100% Buy-Only 3-state Regime-Adaptive Fair-Value state machine.

    Satisfies the complete ``BuyOnlyFavoriteMMStrategy`` and
    ``ShadowPaperBuyOnlyMMStrategy`` state-machine contract with zero ``TP_LOCK``,
    zero ``HARD_SL``, zero SELL orders, and strict exponential FAK backoff.
    """

    def __init__(
        self,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
        params: RegimeAdaptiveMMParams,
        *,
        tracker: HarMr1hTracker | None = None,
        twap_tracker: SpotTwapTracker | None = None,
    ) -> None:
        self.condition_id = condition_id
        self.window_start_ns = int(window_start_ns)
        self.window_end_ns = int(window_end_ns)
        self.params = params
        self.tracker = tracker if tracker is not None else HarMr1hTracker()
        self._shared_twap = twap_tracker
        self._local_twap = SpotTwapTracker(
            window_sec=max(params.twap_window_sec + 30.0, 90.0),
            bucket_ms=200,
        )

        # Dynamic sizing state
        self.effective_order_size: float = params.order_size
        self.effective_max_net_shares: float = params.max_net_shares
        self.sizing_frozen: bool = False
        self.sizing_decision: Any = None
        self._intel: MarketIntelSnapshot | None = None

        # Spot-open anchor (auto-seeded causally from TWAP or HarMr1hTracker)
        self.spot_open: float | None = None
        self._spot_open_locked_from_twap: bool = False
        self._auto_seed_spot_open()

        # Order & backoff state
        self.active_order: _sm.ActiveOrder | None = None
        self._pcid: str | None = None
        self._pending_taker_id: str | None = None
        self._pending_taker_ts_ns: int = 0
        self._pending_taker_intent: _sm.OrderIntent | None = None
        self._fak_rej_count: int = 0
        self._fak_backoff_until_ns: int = 0
        self._maker_cooldown_until_ns: int = 0
        self._sig_confirm_side: _sm.Outcome | None = None
        self._sig_confirm_since_ns: int = 0

        # Short rolling spot history for optional Hybrid Maker shock guard
        self._spot_hist: deque[tuple[int, float]] = deque(maxlen=128)
        self._depth_history: deque[tuple[int, tuple[float, float], tuple[float, float]]] = deque(
            maxlen=11
        )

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
        self.entry_regime: RegimeState | None = None

        # Telemetry
        self.last_mid_up: float | None = None
        self.last_best_bid_peg: float | None = None
        self.last_p_twap_bs_up: float | None = None
        self.current_regime: RegimeState = "LOW_VOL_CHOP"
        self._last_regime_snap: RegimeSnapshot | None = None
        self._regime_cache_key: tuple[int, int] | None = None
        self._regime_cache_stats: tuple[int, float | None, float | None, float | None] | None = None
        self._last_fv: RegimeFairValue | None = None
        self._last_book_sig: tuple[float, float, float, float] | None = None
        self._book_last_changed_ns: int = 0
        self._now: int = 0
        self.last_merge_req_ns: int = 0

        self.cancels_by_reason: dict[str, int] = {}
        self.blocked_by_reason: dict[str, int] = {}

    # ---- Properties matching BuyOnlyFavoriteMMStrategy contract ----

    @property
    def duration_sec(self) -> float:
        return max(60.0, (self.window_end_ns - self.window_start_ns) / 1e9)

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

    def set_intel_snapshot(self, snap: MarketIntelSnapshot | None) -> None:
        """Attach the latest immutable ``MarketIntelSnapshot`` (fail-open when absent)."""
        self._intel = snap

    # ---- Spot-Open & TWAP Anchor Helpers ----

    def _twap_interval_stats(self, start_ms: int, end_ms: int) -> tuple[float, float]:
        """Return best ``(weighted_price_sec_sum, covered_sec)`` without future extrapolation."""
        best_w, best_c = 0.0, 0.0
        for trk in (self._local_twap, self._shared_twap):
            if trk is None:
                continue
            last_ms = getattr(trk, "_last_ts_ms", None)
            if last_ms is None or last_ms < start_ms:
                continue
            eff_end_ms = min(end_ms, last_ms)
            if eff_end_ms <= start_ms:
                continue
            w, c = trk.interval_stats(start_ms, eff_end_ms)
            if c > best_c:
                best_w, best_c = w, c
        return best_w, best_c

    def _auto_seed_spot_open(self, ts_ns: int | None = None) -> None:
        """Causally lock ``spot_open`` from 60s TWAP or auto-seed from ``HarMr1hTracker``."""
        if self._spot_open_locked_from_twap and self.spot_open is not None and self.spot_open > 0.0:
            return
        start_ms = self.window_start_ns // NS_PER_MS
        twap_sec = self.params.twap_window_sec
        # Never lock 60s opening TWAP before window_start_ns (avoids 30m-stale future windows)
        if twap_sec > 0.0 and ts_ns is not None and ts_ns >= self.window_start_ns:
            pre_start_ms = start_ms - int(round(twap_sec * 1000.0))
            wsum, cov = self._twap_interval_stats(pre_start_ms, start_ms)
            has_fresh = any(
                trk is not None
                and getattr(trk, "_last_ts_ms", None) is not None
                and int(getattr(trk, "_last_ts_ms", 0)) >= start_ms - 5_000
                for trk in (self._local_twap, self._shared_twap)
            )
            required = max(self.params.min_open_twap_sec, min(25.0, twap_sec * 0.5))
            if has_fresh and cov >= required and wsum > 0.0:
                self.spot_open = wsum / cov
                self._spot_open_locked_from_twap = True
                return
        if self.spot_open is None or self.spot_open <= 0.0:
            seeded = seed_spot_open_from_har_tracker(
                self.tracker,
                self.window_start_ns,
                twap_window_sec=twap_sec,
            )
            if seeded is not None and seeded > 0.0:
                self.spot_open = seeded

    def set_spot_open(self, spot_open: float, *, clean: bool = True) -> None:
        """Accept an explicit causal open anchor without overwriting a locked 60s TWAP."""
        self._auto_seed_spot_open(self._now if self._now > 0 else None)
        if self._spot_open_locked_from_twap and self.spot_open is not None:
            return
        if not clean and self.spot_open is not None:
            return
        if math.isfinite(spot_open) and spot_open > 0.0:
            self.spot_open = float(spot_open)

    # ---- Causal Regime Classification ----

    def evaluate_regime(self, ts_ns: int) -> RegimeSnapshot:
        """Classify the strictly causal microstructure regime at ``ts_ns``."""
        p = self.params
        t_rel = (ts_ns - self.window_start_ns) / 1e9
        cache_key = (int(getattr(self.tracker, "_version", 0)), int(ts_ns // 60_000_000_000))
        if self._regime_cache_key == cache_key and self._regime_cache_stats is not None:
            n_bars, rv_1m, vr_5m, vr_15m = self._regime_cache_stats
        else:
            bars = self.tracker._causal_bars(ts_ns)
            closes = [b.close for b in bars if b.close > 0.0]
            n_bars = len(closes)

            rv_1m = _compute_rv_1m_bps(closes, p.rv_lookback_bars)
            vr_5m = _compute_variance_ratio(closes, 5, p.vr_lookback_bars)
            vr_15m = _compute_variance_ratio(closes, 15, max(p.vr_lookback_bars * 2, 120))
            self._regime_cache_key = cache_key
            self._regime_cache_stats = (n_bars, rv_1m, vr_5m, vr_15m)

        iv_rv: float | None = None
        if (
            self._intel is not None
            and self._intel.iv_rv60_ratio is not None
            and self._intel.is_dvol_fresh(ts_ns, p.intel_stale_ttl_sec)
        ):
            iv_rv = float(self._intel.iv_rv60_ratio)

        # State 1: PREOPEN_TWAP ([-15s, +15s])
        if (
            p.preopen_enabled
            and p.preopen_start_t_rel - 1e-9 <= t_rel <= p.preopen_end_t_rel + 1e-9
        ):
            snap = RegimeSnapshot(
                regime="PREOPEN_TWAP",
                ready=n_bars >= p.min_regime_bars,
                bars_used=n_bars,
                rv_1m_bps=rv_1m,
                vr_5m=vr_5m,
                vr_15m=vr_15m,
                iv_rv_ratio=iv_rv,
                reason="preopen_twap_window",
            )
            self._last_regime_snap = snap
            self.current_regime = snap.regime
            return snap

        # Cold-warmup handling
        ready = n_bars >= p.min_regime_bars and rv_1m is not None
        if not ready:
            reg: RegimeState = "LOW_VOL_CHOP" if p.fail_closed_when_unwarmed else "TREND_SYMMETRIC"
            snap = RegimeSnapshot(
                regime=reg,
                ready=False,
                bars_used=n_bars,
                rv_1m_bps=rv_1m,
                vr_5m=vr_5m,
                vr_15m=vr_15m,
                iv_rv_ratio=iv_rv,
                reason=(
                    "unwarmed_fail_closed"
                    if p.fail_closed_when_unwarmed
                    else "unwarmed_fail_open"
                ),
            )
            self._last_regime_snap = snap
            self.current_regime = snap.regime
            return snap

        assert rv_1m is not None
        # Check optional Deribit/Intel IV/RV spike veto (fail-open when absent)
        if p.max_iv_rv_ratio > 0.0 and iv_rv is not None and iv_rv > p.max_iv_rv_ratio + 1e-9:
            snap = RegimeSnapshot(
                regime="LOW_VOL_CHOP",
                ready=True,
                bars_used=n_bars,
                rv_1m_bps=rv_1m,
                vr_5m=vr_5m,
                vr_15m=vr_15m,
                iv_rv_ratio=iv_rv,
                reason="iv_rv_spike",
            )
            self._last_regime_snap = snap
            self.current_regime = snap.regime
            return snap

        vr_check = vr_15m if (p.use_vr_15m_gate and vr_15m is not None) else vr_5m
        rv_ok = rv_1m >= p.min_trend_rv_bps - 1e-9
        vr_ok = vr_check is None or vr_check >= p.min_trend_vr - 1e-9

        if rv_ok and vr_ok:
            reg = "TREND_SYMMETRIC"
            reason = "trend_confirmed"
        else:
            reg = "LOW_VOL_CHOP"
            if not rv_ok and not vr_ok:
                reason = "low_rv_and_low_vr"
            elif not rv_ok:
                reason = "low_rv"
            else:
                reason = "low_vr_mean_reverting"

        snap = RegimeSnapshot(
            regime=reg,
            ready=True,
            bars_used=n_bars,
            rv_1m_bps=rv_1m,
            vr_5m=vr_5m,
            vr_15m=vr_15m,
            iv_rv_ratio=iv_rv,
            reason=reason,
        )
        self._last_regime_snap = snap
        self.current_regime = snap.regime
        return snap

    # ---- Fair Value Valuation (HAR-Parkinson + Student-t12 + Pre-Open MR + 60s TWAP) ----

    def _compute_fair_value(
        self,
        *,
        spot_px: float,
        ts_ns: int,
        regime_snap: RegimeSnapshot,
    ) -> RegimeFairValue | None:
        p = self.params
        t_rel = (ts_ns - self.window_start_ns) / 1e9
        tau_sec = (self.window_end_ns - ts_ns) / 1e9
        if tau_sec <= 0.0 or spot_px <= 0.0:
            return None

        live_dvol_1m = (
            self._intel.dvol_1m_bps
            if (
                self._intel is not None
                and p.dvol_vol_weight > 0.0
                and self._intel.is_dvol_fresh(ts_ns, p.intel_stale_ttl_sec)
            )
            else None
        )
        utc_hour = ((self.window_start_ns // NS_PER_SEC) // 3600) % 24
        sigma_bps = self.tracker.estimate_sigma_1m_bps(
            ts_ns,
            utc_hour=utc_hour,
            min_sigma_1m_bps=p.min_sigma_1m_bps,
            max_sigma_1m_bps=p.max_sigma_1m_bps,
            default_sigma_1m_bps=p.default_sigma_1m_bps,
            use_rv60_vol_floor=p.use_rv60_vol_floor,
            dvol_1m_bps=live_dvol_1m,
            dvol_vol_weight=p.dvol_vol_weight,
        )
        sigma_1m = sigma_bps * 1e-4

        # Resolve strike & effective variance time
        twap_sec = p.twap_window_sec
        ts_ms = ts_ns // NS_PER_MS
        start_ms = self.window_start_ns // NS_PER_MS
        end_ms = self.window_end_ns // NS_PER_MS

        if regime_snap.regime == "PREOPEN_TWAP" and t_rel < 0.0 and twap_sec > 0.0:
            pre_start_ms = start_ms - int(round(twap_sec * 1000.0))
            wsum, cov = self._twap_interval_stats(pre_start_ms, min(ts_ms, start_ms))
            if cov < p.preopen_min_twap_covered_sec or wsum <= 0.0:
                return None
            s_pre = wsum / cov
            f_lock = preopen_twap_locked_fraction(t_rel, twap_sec)
            strike = f_lock * s_pre + (1.0 - f_lock) * spot_px
            expected_spot = spot_px
            etau_min = preopen_twap_eff_tau_sec(
                t_rel,
                duration_sec=self.duration_sec,
                twap_window_sec=twap_sec,
            ) / 60.0
        else:
            self._auto_seed_spot_open(ts_ns)
            if self.spot_open is None or self.spot_open <= 0.0:
                return None
            strike = self.spot_open
            if twap_sec > 0.0 and tau_sec < twap_sec:
                # Inside final TWAP averaging window: blend locked progress with live spot
                twap_start_ms = end_ms - int(round(twap_sec * 1000.0))
                wsum, cov = self._twap_interval_stats(twap_start_ms, ts_ms)
                locked_dur = max(0.0, twap_sec - tau_sec)
                if cov > 0.0 and wsum > 0.0:
                    locked_mean = wsum / cov
                    expected_spot = (locked_mean * locked_dur + tau_sec * spot_px) / twap_sec
                else:
                    expected_spot = spot_px
            else:
                expected_spot = spot_px

            if twap_sec > 0.0:
                etau_min = _eff_tau_short_min(tau_sec, twap_sec)
            elif self.duration_sec <= 3605.0 and self.duration_sec >= 3595.0:
                etau_min = max(
                    1e-6,
                    _eff_tau_1h_min(max(0.0, t_rel), duration_sec=self.duration_sec),
                )
            else:
                etau_min = max(1e-6, tau_sec / 60.0)

        if strike <= 0.0 or expected_spot <= 0.0 or etau_min <= 0.0:
            return None

        log_ret = math.log(expected_spot / strike)
        delta_bps = log_ret * 1e4
        mr_comp = self.tracker.compute_pre_open_mr(self.window_start_ns)
        deviation = sigma_1m * math.sqrt(etau_min)
        if p.settlement_basis_bps:
            # A spot-feed proxy can differ from the oracle even as time runs out.
            deviation = math.hypot(deviation, p.settlement_basis_bps * 1e-4)
        z_raw = log_ret / deviation
        z_adj = z_raw + p.beta_mr * mr_comp * math.sqrt(min(60.0, etau_min) / 60.0)
        p_up = _clamp(student_t_cdf_df12(z_adj), 0.001, 0.999)

        fv = RegimeFairValue(
            regime=regime_snap.regime,
            p_up=p_up,
            sigma_1m_bps=sigma_bps,
            eff_tau_min=etau_min,
            strike=strike,
            expected_spot=expected_spot,
            delta_bps=delta_bps,
            z_raw=z_raw,
            mr_comp=mr_comp,
            z_adj=z_adj,
            rv_1m_bps=regime_snap.rv_1m_bps,
            vr_5m=regime_snap.vr_5m,
            vr_15m=regime_snap.vr_15m,
        )
        self._last_fv = fv
        self.last_p_twap_bs_up = p_up
        return fv

    # ---- Internal Order & Guard Helpers ----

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

    def _adverse_spot_shock(self, outcome: _sm.Outcome, ts_ns: int, spot_px: float) -> bool:
        """Check whether spot moved adversely over 1s or 3s (for optional Hybrid Maker guard)."""
        if len(self._spot_hist) < 2 or spot_px <= 0.0:
            return False
        sign = 1.0 if outcome == "Up" else -1.0
        for win_sec, thr_bps in (
            (1.0, self.params.maker_adverse_shock_1s_bps),
            (3.0, self.params.maker_adverse_shock_3s_bps),
        ):
            cutoff_ns = ts_ns - int(win_sec * NS_PER_SEC)
            ref_px: float | None = None
            for h_ts, h_px in reversed(self._spot_hist):
                if h_ts <= cutoff_ns:
                    ref_px = h_px
                    break
            if ref_px is not None and ref_px > 0.0:
                ret_bps = math.log(spot_px / ref_px) * 1e4
                if sign * ret_bps <= -thr_bps:
                    return True
        return False

    def _compute_order_shares(
        self,
        *,
        max_shares: float,
        actual_ask: float,
        ev: float,
        eff_ask: float,
    ) -> float:
        p = self.params
        if not (p.odds_aware_sizing or p.kelly_fraction > 0.0):
            return max_shares
        return odds_and_kelly_shares(
            base_shares=max_shares,
            min_shares=p.min_order_shares,
            actual_ask=actual_ask,
            ref_entry_price=p.ref_entry_price,
            ev=ev,
            eff_ask=eff_ask,
            kelly_fraction=p.kelly_fraction,
            kelly_ref_risk_pct=p.kelly_ref_risk_pct,
            odds_aware=p.odds_aware_sizing,
        )

    # ---- Spot & Timer Hooks ----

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
        """Update trackers on live spot tick; cancels resting Hybrid Maker bid on adverse shock."""
        _ = (book_up, book_dn)
        if not math.isfinite(price) or price <= 0.0 or ts_ns <= 0:
            return []
        self._now = max(ts_ns, self._now)
        self.tracker.on_spot_tick(price, ts_ns, volume=volume, taker_buy_base=taker_buy_base)
        self._local_twap.update(price, ts_ns // NS_PER_MS)
        self._spot_hist.append((ts_ns, float(price)))
        self._auto_seed_spot_open(ts_ns)

        # In taker_only mode: zero micro-cancels (matches HarMr1h invariant)
        if self.params.execution_mode != "hybrid" or self.active_order is None:
            return []

        ao = self.active_order
        if ao.intent == _sm.OrderIntent.BUILD and self._adverse_spot_shock(
            ao.outcome, ts_ns, price
        ):
            self._maker_cooldown_until_ns = max(
                self._maker_cooldown_until_ns,
                ts_ns + int(self.params.maker_cancel_cooldown_sec * NS_PER_SEC),
            )
            return self._cancel("adverse_spot_shock")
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

    # ---- Core Book Update (100% Buy-Only, Zero TP_LOCK, Zero HARD_SL) ----

    def _record_depth(self, ts_ns: int, up: _sm.BookTop, down: _sm.BookTop) -> None:
        # One observation per second so bursts of quote updates cannot dominate the vote.
        sec = ts_ns // NS_PER_SEC
        history = self._depth_history
        if history and history[-1][0] == sec:
            history.pop()
        history.append((sec, (up.bid_size, up.ask_size), (down.bid_size, down.ask_size)))

    def _depth_turned(self, side: _sm.Outcome) -> bool:
        history = self._depth_history
        if len(history) != 11 or history[-1][0] - history[0][0] != 10:
            return False
        index = 1 if side == "Up" else 2
        books = [sample[index] for sample in history]
        if any(not (0 < size < math.inf) for pair in books for size in pair):
            return False
        bid, ask = books.pop()
        return (
            bid > ask
            and sum(bq > aq for bq, aq in books) <= 5
            and bid > median(bq for bq, _ in books)
        )

    def on_book_update(
        self,
        ts_ns: int,
        book_up: _sm.BookTop,
        book_dn: _sm.BookTop,
    ) -> list[_sm.Action]:
        """Evaluate Polymarket L1 book under the 3-state causal regime engine."""
        self._now = ts_ns = max(ts_ns, self._now)
        acts: list[_sm.Action] = [m] if (m := self.check_merge(ts_ns)) else []
        tau = (self.window_end_ns - ts_ns) / 1e9
        t_rel = (ts_ns - self.window_start_ns) / 1e9
        if tau <= 0.0:
            self.phase = _sm.WindowPhase.EXPIRED
            return acts + self._cancel("window_expired")

        u_ok = 0.0 < book_up.bid < book_up.ask < 1.0
        d_ok = 0.0 < book_dn.bid < book_dn.ask < 1.0
        if u_ok and d_ok:
            self.last_mid_up = 0.25 * (
                book_up.bid + book_up.ask + 2.0 - book_dn.bid - book_dn.ask
            )
        elif u_ok:
            self.last_mid_up = 0.5 * (book_up.bid + book_up.ask)
        elif d_ok:
            self.last_mid_up = 1.0 - 0.5 * (book_dn.bid + book_dn.ask)
        else:
            return self._block("invalid_book", acts)

        p = self.params
        utc_hour = ((self.window_start_ns // NS_PER_SEC) // 3600) % 24
        if utc_hour in p.skip_utc_hours:
            return self._block("skip_utc_hour", acts)

        # Single-entry pure-hold invariant (zero TP_LOCK, zero HARD_SL flips)
        if self.entries_count >= p.max_entries_per_window:
            self._record_blocked("max_entries")
            return acts + self._cancel("max_entries")

        rem = self.effective_max_net_shares - self.abs_net
        if rem < _DUST:
            self._record_blocked("max_inventory")
            return acts + self._cancel("max_inventory")

        if tau <= p.entry_cutoff_sec + 1e-9:
            return self._block("entry_cutoff", acts)

        if not (u_ok and d_ok):
            return self._block("invalid_book", acts)

        book_sig = (book_up.bid, book_up.ask, book_dn.bid, book_dn.ask)
        if self._last_book_sig != book_sig:
            self._last_book_sig = book_sig
            self._book_last_changed_ns = ts_ns
        elif (
            p.max_book_frozen_sec > 0.0
            and t_rel > 15.0
            and self._book_last_changed_ns > 0
            and (ts_ns - self._book_last_changed_ns) / 1e9 >= p.max_book_frozen_sec
        ):
            return self._block("stale_frozen_book", acts)

        if p.chop_turn_min_price is not None and (
            not p.reject_complement_desync
            or abs(book_up.bid + book_dn.ask - 1.0) < _DESYNC_THR
        ):
            self._record_depth(ts_ns, book_up, book_dn)

        if self._is_taker_inflight(ts_ns):
            return acts

        if ts_ns < self._fak_backoff_until_ns:
            self._record_blocked("fak_backoff")
            return acts

        if (
            p.reject_complement_desync
            and abs(book_up.bid + book_dn.ask - 1.0) >= _DESYNC_THR
        ):
            return self._block("complement_desync", acts)

        # Spot freshness check
        spot_px = self.tracker.last_spot_price
        spot_ts = self.tracker.last_spot_ts_ns
        if (
            spot_px is None
            or spot_px <= 0.0
            or spot_ts <= 0
            or (ts_ns - spot_ts) / 1e9 > p.spot_max_stale_sec + 1e-9
        ):
            return self._block("spot_stale", acts)

        # Classify strictly causal regime
        regime_snap = self.evaluate_regime(ts_ns)
        regime = regime_snap.regime

        # Time-window gating outside PREOPEN_TWAP
        if regime != "PREOPEN_TWAP" and t_rel < p.entry_start_sec - 1e-9:
            return self._block("pre_open", acts)

        if p.chop_only and (not regime_snap.ready or regime != "LOW_VOL_CHOP"):
            return self._block("chop_only", acts)
        if p.min_open_twap_sec > 0.0:
            self._auto_seed_spot_open(ts_ns)
            if not self._spot_open_locked_from_twap:
                return self._block("open_twap_incomplete", acts)

        # State 3 flat gate (capital preservation in LOW_VOL_CHOP when extreme-EV disabled)
        if regime == "LOW_VOL_CHOP" and not p.chop_allow_extreme_ev:
            return self._block("low_vol_chop_flat", acts)

        # Compute fair value
        fv = self._compute_fair_value(spot_px=spot_px, ts_ns=ts_ns, regime_snap=regime_snap)
        if fv is None:
            reason = (
                "preopen_twap_insufficient"
                if regime == "PREOPEN_TWAP"
                else "spot_open_missing"
            )
            return self._block(reason, acts)

        # Regime-specific bounds
        if regime == "PREOPEN_TWAP":
            if abs(fv.delta_bps) < p.preopen_min_delta_bps - 1e-9:
                return self._block("preopen_delta_small", acts)
            min_px = p.preopen_min_price
            max_px = p.preopen_max_price
            min_ev = p.preopen_min_ev
            min_p_side = max(0.50, min_px)
        elif regime == "TREND_SYMMETRIC":
            min_px = p.entry_min_price
            max_px = p.entry_max_price
            min_ev = p.min_taker_ev
            min_p_side = p.min_fair_prob
        else:  # LOW_VOL_CHOP with extreme-EV symmetric mid-band enabled
            min_px = p.chop_min_price
            if p.chop_turn_min_price is not None and tau <= p.chop_turn_max_tau_sec:
                min_px = p.chop_turn_min_price
            max_px = p.chop_max_price
            min_ev = p.chop_min_ev
            min_p_side = max(0.50, p.chop_min_price)

        sz_cap = min(self.effective_order_size, rem)
        if sz_cap < _DUST:
            return acts

        # Evaluate Capped-FAK Taker opportunities across Up / Down
        best_side: _sm.Outcome | None = None
        best_ask: float = 0.0
        best_p_side: float = 0.0
        best_ev: float = -1.0
        best_eff_ask: float = 0.0
        wide_cnt = 0
        band_fail_cnt = 0
        ev_fail_cnt = 0

        for side, sb, p_side in (
            ("Up", book_up, fv.p_up),
            ("Down", book_dn, 1.0 - fv.p_up),
        ):
            if sb.ask - sb.bid > p.max_book_spread + 1e-9:
                wide_cnt += 1
                continue
            if (
                p_side < min_p_side - 1e-9
                or sb.ask < min_px - 1e-9
                or sb.ask > max_px + 1e-9
                or sb.ask >= 0.99
                or sb.ask < _TICK - 1e-9
            ):
                band_fail_cnt += 1
                continue
            eff_ask = effective_taker_ask(sb.ask, p.taker_fee_theta)
            ev = p_side - eff_ask
            if ev < min_ev - 1e-9:
                ev_fail_cnt += 1
                continue
            if ev > best_ev:
                best_ev = ev
                best_side = side  # type: ignore[assignment]
                best_ask = sb.ask
                best_p_side = p_side
                best_eff_ask = eff_ask

        if best_side is not None:
            if (
                regime == "LOW_VOL_CHOP"
                and best_ask < p.chop_min_price - 1e-9
                and not self._depth_turned(best_side)
            ):
                self._sig_confirm_side = None
                self._sig_confirm_since_ns = 0
                return self._block("depth_turn_unconfirmed", acts)
            if p.min_book_obi > -0.999:
                obi = book_obi_net(book_up, book_dn, best_side)
                if obi is not None and obi < p.min_book_obi - 1e-9:
                    self._sig_confirm_side = None
                    self._sig_confirm_since_ns = 0
                    return self._block("book_obi_adverse", acts)

            if p.signal_confirm_sec > 0.0:
                confirm_ns = int(p.signal_confirm_sec * NS_PER_SEC)
                if self._sig_confirm_side != best_side:
                    self._sig_confirm_side = best_side
                    self._sig_confirm_since_ns = ts_ns
                if ts_ns - self._sig_confirm_since_ns < confirm_ns:
                    return self._block("signal_confirming", acts)
                self._sig_confirm_side = None
                self._sig_confirm_since_ns = 0

            # Cancel any resting maker bid before firing FAK taker
            if self.active_order is not None:
                return acts + self._cancel("switch_to_taker")

            raw_cap = min(0.99, max_px, _round_up_tick(best_ask + p.taker_slip_cap))
            ev_floor = (
                min(min_ev, p.taker_slip_ev_floor)
                if p.taker_slip_ev_floor is not None
                else min_ev
            )
            ev_cap = best_ask
            max_steps = max(0, int(round((raw_cap - best_ask) / _TICK)))
            for step in range(1, max_steps + 1):
                cand = round(best_ask + step * _TICK, 4)
                if cand > raw_cap + 1e-9:
                    break
                if effective_taker_ask(cand, p.taker_fee_theta) <= best_p_side - ev_floor + 1e-9:
                    ev_cap = cand
                else:
                    break
            cap_px = min(raw_cap, ev_cap)
            order_sz = self._compute_order_shares(
                max_shares=sz_cap,
                actual_ask=best_ask,
                ev=best_ev,
                eff_ask=best_eff_ask,
            )
            self.phase = _sm.WindowPhase.BUILDING
            return acts + [
                _sm.PlaceTakerBuy(
                    outcome=best_side,
                    shares=order_sz,
                    max_price=cap_px,
                    intent=_sm.OrderIntent.BUILD,
                )
            ]

        self._sig_confirm_side = None
        self._sig_confirm_since_ns = 0

        # Optional Hybrid Maker branch (only in TREND_SYMMETRIC when spread is wide & spot calm)
        if p.execution_mode == "hybrid" and regime == "TREND_SYMMETRIC":
            if ts_ns < self._maker_cooldown_until_ns:
                return self._block("maker_cooldown", acts)
            maker_side: _sm.Outcome | None = None
            maker_peg: float = 0.0
            maker_ev: float = -1.0
            for side, sb, p_side in (
                ("Up", book_up, fv.p_up),
                ("Down", book_dn, 1.0 - fv.p_up),
            ):
                spread = sb.ask - sb.bid
                if spread < p.maker_min_spread - 1e-9 or spread > p.max_book_spread * 2.0 + 1e-9:
                    continue
                peg = self._bid_peg(sb)
                if peg is None:
                    continue
                if p_side < min_p_side - 1e-9 or not (min_px - 1e-9 <= peg <= max_px + 1e-9):
                    continue
                ev_m = p_side - peg  # 0 maker fee
                if ev_m < max(min_ev, p.maker_min_ev) - 1e-9:
                    continue
                if self._adverse_spot_shock(side, ts_ns, spot_px):  # type: ignore[arg-type]
                    continue
                if ev_m > maker_ev:
                    maker_ev = ev_m
                    maker_side = side  # type: ignore[assignment]
                    maker_peg = peg

            if maker_side is not None:
                self.last_best_bid_peg = maker_peg
                order_sz = self._compute_order_shares(
                    max_shares=sz_cap,
                    actual_ask=maker_peg,
                    ev=maker_ev,
                    eff_ask=maker_peg,
                )
                ao = self.active_order
                if ao is None:
                    self.phase = _sm.WindowPhase.BUILDING
                    return acts + [
                        _sm.PlaceMakerBid(
                            outcome=maker_side,
                            price=maker_peg,
                            size=order_sz,
                            intent=_sm.OrderIntent.BUILD,
                        )
                    ]
                if self._pcid == ao.client_order_id:
                    return acts
                if ao.outcome != maker_side or abs(maker_peg - ao.price) > _TICK + 1e-9:
                    return acts + self._cancel("requote")
                return acts

        if wide_cnt == 2:
            return self._block("wide_spread", acts)
        if ev_fail_cnt > 0:
            return self._block(
                f"insufficient_ev_{regime.lower()}",
                acts,
            )
        if band_fail_cnt > 0:
            return self._block("price_out_of_band", acts)
        return self._block("no_signal", acts)

    # ---- Order Lifecycle & Fills ----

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
        """Clear rejected order and enforce exponential FAK backoff."""
        was_taker = (
            intent == _sm.OrderIntent.BUILD
            or (client_order_id is not None and client_order_id == self._pending_taker_id)
            or self._pending_taker_id is not None
        )
        self.on_order_canceled(client_order_id)
        low_reason = (reason or "").lower()
        if was_taker and (not low_reason or any(k in low_reason for k in _FAK_REJ_KEYS)):
            now = max(ts_ns, self._now) if ts_ns > 0 else self._now
            self._now = now
            ms = _FAK_BACKOFF_MS[min(self._fak_rej_count, len(_FAK_BACKOFF_MS) - 1)]
            self._fak_rej_count += 1
            self._fak_backoff_until_ns = max(self._fak_backoff_until_ns, now + ms * NS_PER_MS)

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

        # Reset FAK backoff after any successful fill
        self._fak_rej_count = 0
        self._fak_backoff_until_ns = 0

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
            if self.entry_regime is None:
                self.entry_regime = self.current_regime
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
        reg = self._last_regime_snap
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
            "delta_cents_per_bp": None,
            "eff_tau_min": None if fv is None else round(fv.eff_tau_min, 4),
            "z_raw": None if fv is None else round(fv.z_raw, 4),
            "mr_comp": None if fv is None else round(fv.mr_comp, 4),
            "z_adj": None if fv is None else round(fv.z_adj, 4),
            "spot_price": self.tracker.last_spot_price,
            "spot_age_sec": spot_age,
            "regime": self.current_regime,
            "regime_reason": None if reg is None else reg.reason,
            "rv_1m_bps": (
                None if (reg is None or reg.rv_1m_bps is None) else round(reg.rv_1m_bps, 3)
            ),
            "vr_5m": None if (reg is None or reg.vr_5m is None) else round(reg.vr_5m, 3),
            "vr_15m": None if (reg is None or reg.vr_15m is None) else round(reg.vr_15m, 3),
            "entry_regime": self.entry_regime,
            "best_bid_peg": (
                None if self.last_best_bid_peg is None else round(self.last_best_bid_peg, 4)
            ),
            "flips": self.flips,
            "mid_up": None if self.last_mid_up is None else round(self.last_mid_up, 4),
            "tp_cycles": self.tp_cycles,
            "entries_count": self.entries_count,
            "fak_rej_count": self._fak_rej_count,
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
            "last_best_bid_peg",
            "last_p_twap_bs_up",
            "current_regime",
            "entry_regime",
        )
        return {k: getattr(self, k) for k in keys} | {
            "phase": self.phase.value,
            "cancels_by_reason": dict(self.cancels_by_reason),
            "blocked_by_reason": dict(self.blocked_by_reason),
        }


__all__ = [
    "ExecutionMode",
    "RegimeAdaptiveMMParams",
    "RegimeAdaptiveMMStateMachine",
    "RegimeFairValue",
    "RegimeSnapshot",
    "RegimeState",
    "seed_spot_open_from_har_tracker",
]
