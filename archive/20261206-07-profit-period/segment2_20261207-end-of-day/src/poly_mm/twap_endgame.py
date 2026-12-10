"""Strictly causal 60s TWAP Variance Collapse Endgame Harvester (Module A).

Production invariants:
- Pure, deterministic, zero-IO, 100% Buy-Only (never emits any SELL action).
- Exploits Polymarket BTC 5m / 15m Chainlink 60s TWAP settlement variance collapse
  inside the final countdown when remaining TWAP volatility shrinks as
  ``sigma_twap_rem(r) = (r / 60) * sigma_1s * sqrt(r / 3)``.
- Strict anti-blowup safety for high-cost (``$0.95 - $0.985``) entries where 1 loss
  wipes out 25-65 wins:
  1. Never fabricates opening 60s TWAP benchmark ``K`` mid-window (requires clean
     open anchor or ``>= min_open_twap_coverage_sec`` coverage over
     ``[window_start - 60s, window_start]``).
  2. Conservative volatility floor + safety multiplier (immune to IV-discounting).
  3. Chainlink-vs-Binance basis safety buffer: shrinks favorable log-distance by
     ``basis_buffer_bps`` AND adds irreducible ``basis_sigma_bps`` in quadrature
     with ``sigma_twap_rem`` so ``r -> 0`` never produces fake infinite certainty.
  4. Fat-tail Merton jump-diffusion mixture probability (not bare Gaussian CDF).
  5. Polymarket book confirmation (target mid floor, spread cap, complement desync).
  6. Fast Cancel-on-Spike on every Binance spot tick (immediate ``CancelOrder``
     with ``"twap_z_drop"`` if ``z_score``, ``p_true``, or predicted winner degrades).
  7. Zero-rebate execution discipline: primary Post-Only Maker (0% fee) + optional
     EV-gated Taker IOC (net of exact ``theta * p * (1 - p)`` fee), single-shot
     per window, pure hold to expiry (no averaging down, no TP lock, no SL).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from poly_mm.pricing import (
    RollingSubsampledVolEstimator,
    SpotTwapTracker,
    VolEstimator,
    binary_fair_prob_up,
    polymarket_taker_fee,
    round_down_tick,
    round_up_tick,
)
from poly_mm.state_machine import (
    Action,
    ActiveOrder,
    BookTop,
    CancelOrder,
    OrderIntent,
    Outcome,
    PlaceMakerBid,
    PlaceTakerBuy,
    RequestMerge,
    WindowPhase,
)

_SQRT_2 = math.sqrt(2.0)
_SQRT_60 = math.sqrt(60.0)
_TAKER_INFLIGHT_NS = 1_500_000_000


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / _SQRT_2))


def _merton_fav_prob(z: float, q_jump: float, s_jump: float, max_prob: float) -> float:
    """Conservative 2-component Merton jump-diffusion probability for ``z >= 0``."""
    if z <= 0.0:
        return 0.5
    q = max(0.0, min(0.5, q_jump))
    s = max(1.0, s_jump)
    p = (1.0 - q) * _norm_cdf(z) + q * _norm_cdf(z / s)
    return max(0.5, min(max_prob, p))


def _detect_tick_size(
    book: BookTop,
    default_tick: float,
    fine_tick: float,
    fine_threshold: float,
    fine_tick_enabled: bool,
) -> float:
    """Return ``fine_tick`` (0.001) at extreme prices or when sub-cent quotes appear."""
    if not fine_tick_enabled or fine_tick <= 0.0 or fine_tick >= default_tick:
        return default_tick
    if book.bid >= fine_threshold - 1e-9 or book.ask >= fine_threshold - 1e-9:
        return fine_tick
    for px in (book.bid, book.ask):
        if px > 0.0:
            cents = px / default_tick
            if abs(cents - round(cents)) > 1e-3:
                return fine_tick
    return default_tick


@dataclass(frozen=True, slots=True)
class TwapEndgameEstimate:
    """Causal TWAP variance-collapse pricing snapshot at a point in time."""

    tau_sec: float
    expected_twap: float
    locked_mean: float | None
    locked_sec: float
    sigma_1s_cons: float
    sigma_twap_rem: float
    sigma_eff: float
    raw_dist_bps: float
    net_dist_bps: float
    z_score: float
    pred_side: Outcome | None
    p_true: float
    p_twap_bs_up: float
    coverage_ok: bool


class TwapEndgameParams(BaseModel):
    """Pydantic v2 parameters for the 60s TWAP Variance Collapse Endgame Harvester."""

    model_config = ConfigDict(extra="forbid")

    # Market & timing window
    interval_mins: int = Field(default=15, gt=0)
    twap_window_sec: float = Field(default=60.0, gt=0.0, le=300.0)
    entry_last_sec: float = Field(default=180.0, gt=2.0, le=3600.0)
    cancel_cutoff_sec: float = Field(default=3.0, ge=0.0, le=60.0)

    # Opening 60s TWAP integrity guards (never fabricate K mid-window)
    min_open_twap_coverage_sec: float = Field(default=45.0, ge=0.0, le=60.0)
    max_open_anchor_lag_sec: float = Field(default=15.0, ge=0.0, le=60.0)
    min_closing_twap_coverage_frac: float = Field(default=0.70, ge=0.0, le=1.0)
    max_spot_stale_sec: float = Field(default=5.0, gt=0.0, le=60.0)

    # Conservative volatility, basis buffer & fat-tail probability
    min_sigma_1m_bps: float = Field(default=10.0, gt=0.0, le=200.0)
    vol_safety_mult: float = Field(default=1.25, ge=1.0, le=5.0)
    basis_buffer_bps: float = Field(default=6.0, ge=0.0, le=50.0)
    basis_sigma_bps: float = Field(default=2.0, ge=0.0, le=50.0)
    jump_prob: float = Field(default=0.03, ge=0.0, le=0.50)
    jump_vol_mult: float = Field(default=2.5, ge=1.0, le=10.0)
    max_p_true: float = Field(default=0.999, ge=0.90, le=0.9999)

    # Entry conviction & fast cancel-on-spike thresholds
    min_z_score: float = Field(default=3.0, gt=0.0, le=20.0)
    cancel_z_score: float = Field(default=2.2, gt=0.0, le=20.0)
    min_p_true: float = Field(default=0.975, ge=0.50, le=0.9999)
    cancel_p_true: float = Field(default=0.960, ge=0.50, le=0.9999)
    cancel_min_ev: float = Field(default=0.002, ge=-0.05, le=0.20)
    cancel_cooldown_ms: int = Field(default=1500, ge=0, le=30000)

    # Polymarket book confirmation & price band
    min_book_mid: float = Field(default=0.90, ge=0.50, le=0.995)
    max_book_spread: float = Field(default=0.06, gt=0.0, le=0.50)
    max_complement_desync: float = Field(default=0.04, gt=0.0, le=0.50)
    reject_complement_desync: bool = True
    min_entry_price: float = Field(default=0.95, ge=0.90, le=0.995)
    max_entry_price: float = Field(default=0.985, ge=0.90, le=0.999)

    # Tick geometry
    tick_size: float = Field(default=0.01, gt=0.0, lt=0.50)
    fine_tick_enabled: bool = True
    fine_tick_size: float = Field(default=0.001, gt=0.0, lt=0.10)
    fine_tick_threshold: float = Field(default=0.98, ge=0.90, le=0.999)

    # Zero-rebate execution discipline (Maker primary, optional EV-gated Taker)
    allow_maker: bool = True
    allow_taker: bool = True
    prefer_maker: bool = True
    taker_only_below_tau_sec: float = Field(default=45.0, ge=0.0, le=1800.0)
    maker_improve_ticks: int = Field(default=1, ge=0, le=5)
    min_maker_ev: float = Field(default=0.010, ge=0.0, le=0.20)
    min_taker_ev: float = Field(default=0.010, ge=0.0, le=0.20)
    taker_fee_theta: float = Field(default=0.05, ge=0.0, le=1.0)
    taker_slip_cap: float = Field(default=0.0, ge=0.0, le=0.05)
    taker_retry_cooldown_ms: int = Field(default=2000, ge=0, le=30000)
    lazy_requote_ticks: int = Field(default=2, ge=1, le=20)
    min_order_rest_sec: float = Field(default=3.0, ge=0.0, le=60.0)

    # Hard single-shot risk caps
    order_size: float = Field(default=5.0, gt=0.0)
    max_net_shares: float = Field(default=5.0, gt=0.0)

    @model_validator(mode="after")
    def _validate_consistency(self) -> TwapEndgameParams:
        if self.entry_last_sec >= self.interval_mins * 60.0:
            msg = "entry_last_sec must be strictly less than interval_mins * 60"
            raise ValueError(msg)
        if self.cancel_cutoff_sec >= self.entry_last_sec:
            msg = "cancel_cutoff_sec must be strictly less than entry_last_sec"
            raise ValueError(msg)
        if self.min_entry_price > self.max_entry_price + 1e-12:
            msg = "min_entry_price must be <= max_entry_price"
            raise ValueError(msg)
        if self.cancel_z_score > self.min_z_score + 1e-12:
            msg = "cancel_z_score must be <= min_z_score"
            raise ValueError(msg)
        if self.cancel_p_true > self.min_p_true + 1e-12:
            msg = "cancel_p_true must be <= min_p_true"
            raise ValueError(msg)
        if not self.allow_maker and not self.allow_taker:
            msg = "at least one of allow_maker or allow_taker must be True"
            raise ValueError(msg)
        if self.order_size > self.max_net_shares + 1e-9:
            msg = "order_size must be <= max_net_shares"
            raise ValueError(msg)
        return self


class TwapEndgameStateMachine:
    """Strictly causal 60s TWAP Variance Collapse Endgame Harvester state machine.

    Implements the complete 40-attribute ``WindowStateMachine`` contract consumed by
    ``BuyOnlyFavoriteMMStrategy``, ``PaperBuyOnlyMMStrategy``, and
    ``ShadowPaperBuyOnlyMMStrategy``.
    """

    def __init__(
        self,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
        params: TwapEndgameParams,
        *,
        vol_estimator: VolEstimator | None = None,
        twap_tracker: SpotTwapTracker | None = None,
    ) -> None:
        self.condition_id = condition_id
        self.window_start_ns = window_start_ns
        self.window_end_ns = window_end_ns
        self.params = params

        self._owns_vol_estimator = vol_estimator is None
        self.vol_estimator: VolEstimator = (
            vol_estimator
            if vol_estimator is not None
            else RollingSubsampledVolEstimator(
                default_sigma_1m_bps=max(params.min_sigma_1m_bps, 18.0),
                lookback_sec=900.0,
                sample_sec=15.0,
                iv_scale=1.0,
                min_sigma_1m_bps=params.min_sigma_1m_bps,
                max_sigma_1m_bps=80.0,
            )
        )
        self._owns_twap_tracker = twap_tracker is None
        self.twap_tracker: SpotTwapTracker = (
            twap_tracker
            if twap_tracker is not None
            else SpotTwapTracker(window_sec=max(params.twap_window_sec, 60.0), bucket_ms=200)
        )

        # Sizing & lifecycle state (WindowStateMachine contract)
        self.effective_order_size: float = params.order_size
        self.effective_max_net_shares: float = params.max_net_shares
        self.sizing_decision: Any = None
        self.sizing_frozen: bool = False
        self.phase: WindowPhase = WindowPhase.IDLE
        self.active_order: ActiveOrder | None = None

        # Opening 60s TWAP benchmark K (strictly causal, never fabricated mid-window)
        self.spot_open: float | None = None
        self._spot_open_clean: bool = False
        self._open_anchor_failed: bool = False
        self.open_twap_coverage_sec: float = 0.0

        # Live spot & book telemetry
        self.last_spot: float | None = None
        self.last_spot_ts_ns: int = 0
        self.last_mid_up: float | None = None
        self.last_p_twap_bs_up: float | None = None
        self.last_estimate: TwapEndgameEstimate | None = None
        self._last_book_up: BookTop | None = None
        self._last_book_dn: BookTop | None = None

        # Inventory & counters
        self.up_shares: float = 0.0
        self.dn_shares: float = 0.0
        self.up_cost: float = 0.0
        self.dn_cost: float = 0.0
        self.merged_shares: float = 0.0
        self.pending_merge_shares: float = 0.0
        self.total_fees: float = 0.0
        self.flips: int = 0
        self.tp_cycles: int = 0
        self.maker_fills: int = 0
        self.taker_fills: int = 0
        self.merge_requests: int = 0
        self.cancels_by_reason: dict[str, int] = {}
        self.blocked_by_reason: dict[str, int] = {}

        # Internal order / timing guards
        self._now_ns: int = 0
        self._pending_cancel_id: str | None = None
        self._pending_taker_id: str | None = None
        self._pending_taker_ns: int = 0
        self._cancel_cooldown_until_ns: int = 0
        self._taker_cooldown_until_ns: int = 0
        self._entry_filled: bool = False

    # ------------------------------------------------------------------
    # WindowStateMachine Properties & Accounting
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
    def dominant_side(self) -> Outcome | None:
        if self.up_shares > self.dn_shares + 1e-6:
            return "Up"
        if self.dn_shares > self.up_shares + 1e-6:
            return "Down"
        return None

    @property
    def dominant_vwap(self) -> float | None:
        side = self.dominant_side
        if side == "Up" and self.up_shares > 1e-9:
            return self.up_cost / self.up_shares
        if side == "Down" and self.dn_shares > 1e-9:
            return self.dn_cost / self.dn_shares
        return None

    @property
    def spot_open_clean(self) -> bool:
        return self._spot_open_clean

    def open_inventory_value_usdc(self) -> float:
        matched = self.matched_shares
        net_up = max(0.0, self.up_shares - matched)
        net_dn = max(0.0, self.dn_shares - matched)
        mid_up = self.last_mid_up if self.last_mid_up is not None else 0.5
        mid_up = max(0.01, min(0.99, mid_up))
        return matched + net_up * mid_up + net_dn * (1.0 - mid_up)

    def _record_blocked(self, reason: str) -> None:
        self.blocked_by_reason[reason] = self.blocked_by_reason.get(reason, 0) + 1

    def _record_cancel(self, reason: str) -> None:
        self.cancels_by_reason[reason] = self.cancels_by_reason.get(reason, 0) + 1

    def _monotonic_ts(self, ts_ns: int) -> int:
        if ts_ns > self._now_ns:
            self._now_ns = ts_ns
        return self._now_ns

    def drain_probes(self) -> list[dict[str, Any]]:
        return []

    def check_merge(self, ts_ns: int) -> RequestMerge | None:
        _ = ts_ns
        return None

    # ------------------------------------------------------------------
    # Spot Anchor, Conservative Vol & 60s TWAP Math
    # ------------------------------------------------------------------

    def set_spot_open(self, spot_open: float, *, clean: bool = True) -> None:
        """Anchor opening 60s TWAP benchmark ``K``.

        Passing ``clean=False`` stores the telemetry value but keeps trading
        disabled so mid-window restarts never trade on a fabricated benchmark.
        """
        if spot_open <= 0.0:
            return
        self.spot_open = float(spot_open)
        self._spot_open_clean = bool(clean)
        if clean:
            self._open_anchor_failed = False

    def _maybe_anchor_spot_open(self, ts_ns: int) -> None:
        """Attempt causal opening 60s TWAP anchor once ``ts_ns >= window_start_ns``."""
        if self._spot_open_clean or self._open_anchor_failed:
            return
        if ts_ns < self.window_start_ns:
            return

        p = self.params
        start_ms = self.window_start_ns // 1_000_000
        twap_ms = int(round(p.twap_window_sec * 1000.0))
        lsum, lsec = self.twap_tracker.interval_stats(start_ms - twap_ms, start_ms)
        if lsec >= p.min_open_twap_coverage_sec - 1e-9 and lsum > 0.0:
            self.spot_open = lsum / lsec
            self._spot_open_clean = True
            self.open_twap_coverage_sec = lsec
            return

        lag_sec = (ts_ns - self.window_start_ns) / 1e9
        if lag_sec > p.max_open_anchor_lag_sec:
            self._open_anchor_failed = True
            self.open_twap_coverage_sec = lsec

    def _conservative_sigma_1s(self) -> float:
        """Conservative 1-second volatility floor + safety multiplier (no IV discount)."""
        p = self.params
        raw_sigma_1s = self.vol_estimator.sigma_1s
        realized = getattr(self.vol_estimator, "realized_sigma_1s", None)
        if isinstance(realized, (int, float)) and realized > raw_sigma_1s:
            raw_sigma_1s = float(realized)
        floor_1s = (p.min_sigma_1m_bps / 10_000.0) / _SQRT_60
        return max(raw_sigma_1s, floor_1s) * p.vol_safety_mult

    def _compute_estimate(self, ts_ns: int) -> TwapEndgameEstimate | None:
        """Compute causal TWAP expectation, basis-buffered z-score, and fat-tail P_true."""
        if self.last_spot is None or self.last_spot <= 0.0:
            return None
        if not self._spot_open_clean or self.spot_open is None or self.spot_open <= 0.0:
            return None

        p = self.params
        tau_sec = (self.window_end_ns - ts_ns) / 1e9
        if tau_sec <= 0.0:
            return None

        twap_win = p.twap_window_sec
        sigma_1s_cons = self._conservative_sigma_1s()

        locked_mean: float | None = None
        locked_sec = 0.0
        locked_sum: float | None = None
        coverage_ok = True

        if tau_sec < twap_win:
            locked_target = max(0.0, twap_win - tau_sec)
            final_start_ms = (self.window_end_ns // 1_000_000) - int(round(twap_win * 1000.0))
            now_ms = ts_ns // 1_000_000
            lsum, lsec = self.twap_tracker.interval_stats(final_start_ms, now_ms)
            locked_sec = lsec
            if locked_target >= 5.0 and lsec < p.min_closing_twap_coverage_frac * locked_target:
                coverage_ok = False
            if lsec > 0.0:
                locked_sum = lsum
                locked_mean = lsum / lsec
                expected_twap = (locked_mean * locked_target + tau_sec * self.last_spot) / twap_win
            else:
                expected_twap = self.last_spot
            eff_tau = max(0.25, (tau_sec**3) / (3.0 * (twap_win**2)))
        else:
            expected_twap = self.last_spot
            eff_tau = max(1.0, tau_sec - (2.0 / 3.0) * twap_win)

        if expected_twap <= 0.0:
            return None

        sigma_twap_rem = sigma_1s_cons * math.sqrt(eff_tau)
        basis_sigma = p.basis_sigma_bps * 1e-4
        sigma_eff = math.hypot(sigma_twap_rem, basis_sigma)

        signed_log_dist = math.log(expected_twap / self.spot_open)
        raw_dist = abs(signed_log_dist)
        basis_buf = p.basis_buffer_bps * 1e-4
        net_dist = max(0.0, raw_dist - basis_buf)

        if net_dist <= 0.0 or sigma_eff <= 0.0:
            z_score = 0.0
            pred_side: Outcome | None = None
            p_true = 0.5
        else:
            z_score = net_dist / sigma_eff
            pred_side = "Up" if signed_log_dist > 0.0 else "Down"
            p_true = _merton_fav_prob(z_score, p.jump_prob, p.jump_vol_mult, p.max_p_true)

        # Standard pricing.py TWAP-BS probability for telemetry consistency
        p_twap_bs_up = binary_fair_prob_up(
            self.last_spot,
            self.spot_open,
            tau_sec,
            sigma_1s_cons,
            twap_window_sec=twap_win,
            locked_twap_sum=locked_sum,
            locked_twap_sec=locked_sec,
            locked_twap_mean=locked_mean,
        )
        self.last_p_twap_bs_up = p_twap_bs_up

        est = TwapEndgameEstimate(
            tau_sec=tau_sec,
            expected_twap=expected_twap,
            locked_mean=locked_mean,
            locked_sec=locked_sec,
            sigma_1s_cons=sigma_1s_cons,
            sigma_twap_rem=sigma_twap_rem,
            sigma_eff=sigma_eff,
            raw_dist_bps=raw_dist * 1e4,
            net_dist_bps=net_dist * 1e4,
            z_score=z_score,
            pred_side=pred_side,
            p_true=p_true,
            p_twap_bs_up=p_twap_bs_up,
            coverage_ok=coverage_ok,
        )
        self.last_estimate = est
        return est

    # ------------------------------------------------------------------
    # Cancellation & Execution Helpers
    # ------------------------------------------------------------------

    def _emit_cancel(self, reason: str, ts_ns: int, *, apply_cooldown: bool) -> list[Action]:
        if self.active_order is None:
            return []
        cid = self.active_order.client_order_id
        if self._pending_cancel_id == cid:
            return []
        self._pending_cancel_id = cid
        self._record_cancel(reason)
        if apply_cooldown and self.params.cancel_cooldown_ms > 0:
            self._cancel_cooldown_until_ns = max(
                self._cancel_cooldown_until_ns,
                ts_ns + self.params.cancel_cooldown_ms * 1_000_000,
            )
        return [CancelOrder(client_order_id=cid, reason=reason)]

    def _check_active_order_safety(
        self,
        ts_ns: int,
        est: TwapEndgameEstimate | None,
    ) -> list[Action]:
        """Fast anti-adverse safety guard for any resting maker order."""
        if self.active_order is None:
            return []

        p = self.params
        tau_sec = (self.window_end_ns - ts_ns) / 1e9
        if tau_sec <= p.cancel_cutoff_sec + 1e-9:
            return self._emit_cancel("endgame_cutoff", ts_ns, apply_cooldown=False)

        if self._entry_filled or self.abs_net >= self.effective_max_net_shares - 1e-6:
            return self._emit_cancel("max_inventory", ts_ns, apply_cooldown=False)

        if est is None or not est.coverage_ok:
            return self._emit_cancel("twap_z_drop", ts_ns, apply_cooldown=True)

        if (
            est.pred_side != self.active_order.outcome
            or est.z_score < p.cancel_z_score - 1e-9
            or est.p_true < p.cancel_p_true - 1e-9
            or (est.p_true - self.active_order.price) < p.cancel_min_ev - 1e-9
        ):
            return self._emit_cancel("twap_z_drop", ts_ns, apply_cooldown=True)

        return []

    def _compute_maker_bid_price(self, sb: BookTop, p_true: float) -> float | None:
        """Compute strictly post-only maker bid inside ``[min_entry_price, max_entry_price]``.

        Never posts passively *behind* the current best bid (e.g. hanging a 0.985 bid
        when best bid is already 0.99), which only fills via toxic reversal crashes.
        """
        p = self.params
        if sb.bid <= 0.0 or sb.ask <= 0.0:
            return None
        if sb.bid > p.max_entry_price + 1e-9:
            return None
        tick = _detect_tick_size(
            sb,
            p.tick_size,
            p.fine_tick_size,
            p.fine_tick_threshold,
            p.fine_tick_enabled,
        )
        po_cap = round(round_down_tick(sb.ask - tick, tick), 4)
        if po_cap < p.min_entry_price - 1e-9:
            return None

        max_ev_bid = round(round_down_tick(p_true - p.min_maker_ev, tick), 4)
        max_allowed = min(p.max_entry_price, po_cap, max_ev_bid)
        if max_allowed < p.min_entry_price - 1e-9:
            return None

        if p.maker_improve_ticks > 0:
            desired = round(round_down_tick(sb.bid + p.maker_improve_ticks * tick, tick), 4)
            target = min(max_allowed, max(desired, round_up_tick(p.min_entry_price, tick)))
        else:
            desired = round(round_down_tick(sb.bid, tick), 4)
            if desired < p.min_entry_price - 1e-9:
                return None
            target = min(max_allowed, desired)

        target = round(round_down_tick(target, tick), 4)
        if target < p.min_entry_price - 1e-9 or target > p.max_entry_price + 1e-9:
            return None
        if target < sb.bid - 1e-9:
            return None
        if target > po_cap + 1e-9:
            return None
        if p_true - target < p.min_maker_ev - 1e-9:
            return None
        return target

    def _evaluate_execution(
        self,
        ts_ns: int,
        book_up: BookTop,
        book_dn: BookTop,
        est: TwapEndgameEstimate | None,
    ) -> list[Action]:
        """Evaluate cancellation, lazy requote, maker placement, or EV-gated taker buy."""
        p = self.params
        tau_sec = (self.window_end_ns - ts_ns) / 1e9

        if tau_sec <= 0.0:
            self.phase = WindowPhase.EXPIRED
            return self._emit_cancel("window_expired", ts_ns, apply_cooldown=False)

        # 1. Always enforce resting order safety first
        safety_actions = self._check_active_order_safety(ts_ns, est)
        if safety_actions:
            return safety_actions

        # 2. Check timing window
        if tau_sec > p.entry_last_sec + 1e-9:
            self._record_blocked("before_endgame_window")
            return []
        if tau_sec <= p.cancel_cutoff_sec + 1e-9:
            self._record_blocked("endgame_cutoff")
            return []

        # 3. Single-shot inventory cap (no averaging down, pure hold)
        if (
            self._entry_filled
            or self.abs_net >= 1.0
            or self.abs_net >= self.effective_max_net_shares - 1e-6
        ):
            self._record_blocked("max_inventory")
            return []

        # 4. In-flight taker & cooldown guards
        if (
            self._pending_taker_id is not None
            and ts_ns - self._pending_taker_ns < _TAKER_INFLIGHT_NS
        ):
            return []
        if ts_ns < self._cancel_cooldown_until_ns:
            self._record_blocked("cancel_cooldown")
            return []

        # 5. Clean opening TWAP & fresh spot guards
        if not self._spot_open_clean or self.spot_open is None:
            self._record_blocked("no_clean_spot_open")
            return []
        if self.last_spot is None or self.last_spot_ts_ns <= 0:
            self._record_blocked("no_spot_tick")
            return []
        if (ts_ns - self.last_spot_ts_ns) / 1e9 > p.max_spot_stale_sec:
            self._record_blocked("stale_spot")
            return self._emit_cancel("twap_z_drop", ts_ns, apply_cooldown=True)
        if est is None or not est.coverage_ok:
            self._record_blocked("closing_twap_gap")
            return []

        # 6. Conviction gates
        if est.pred_side is None or est.z_score < p.min_z_score - 1e-9:
            self._record_blocked("z_below_threshold")
            return []
        if est.p_true < p.min_p_true - 1e-9:
            self._record_blocked("p_true_below_threshold")
            return []

        # 7. Polymarket book confirmation & hygiene
        if (
            p.reject_complement_desync
            and book_up.bid > 0.0
            and book_dn.ask > 0.0
            and abs(book_up.bid + book_dn.ask - 1.0) >= p.max_complement_desync - 1e-9
        ):
            self._record_blocked("complement_desync")
            return []

        side = est.pred_side
        sb = book_up if side == "Up" else book_dn
        if sb.bid <= 0.0 or sb.ask <= 0.0:
            self._record_blocked("empty_book")
            return []
        mid = 0.5 * (sb.bid + sb.ask)
        if mid < p.min_book_mid - 1e-9:
            self._record_blocked("book_mid_too_low")
            if self.active_order is not None:
                return self._emit_cancel("book_confirm_lost", ts_ns, apply_cooldown=True)
            return []
        if sb.ask - sb.bid > p.max_book_spread + 1e-9:
            self._record_blocked("wide_spread")
            return []

        # 8. If a maker order is already resting, only lazy-requote if meaningfully stale
        if self.active_order is not None:
            if self._pending_cancel_id == self.active_order.client_order_id:
                return []
            target_bid = self._compute_maker_bid_price(sb, est.p_true)
            if target_bid is None:
                return self._emit_cancel("twap_z_drop", ts_ns, apply_cooldown=True)
            tick = _detect_tick_size(
                sb,
                p.tick_size,
                p.fine_tick_size,
                p.fine_tick_threshold,
                p.fine_tick_enabled,
            )
            rest_base = (
                self.active_order.accepted_ns
                if self.active_order.accepted_ns is not None
                else self.active_order.created_ns
            )
            rest_sec = max(0.0, (ts_ns - rest_base) / 1e9)
            if (
                rest_sec >= p.min_order_rest_sec - 1e-9
                and abs(target_bid - self.active_order.price) >= p.lazy_requote_ticks * tick - 1e-9
            ):
                return self._emit_cancel("requote", ts_ns, apply_cooldown=False)
            return []

        # 9. No active order: evaluate Maker vs EV-Gated Taker
        qty = min(self.effective_order_size, self.effective_max_net_shares - self.abs_net)
        if qty <= 0.0:
            self._record_blocked("max_inventory")
            return []

        maker_px = self._compute_maker_bid_price(sb, est.p_true) if p.allow_maker else None

        taker_valid = False
        taker_cap_px = 0.0
        if p.allow_taker and ts_ns >= self._taker_cooldown_until_ns:
            if p.min_entry_price - 1e-9 <= sb.ask <= p.max_entry_price + 1e-9:
                fee_1 = polymarket_taker_fee(1.0, sb.ask, p.taker_fee_theta)
                taker_ev = est.p_true - sb.ask - fee_1
                if taker_ev >= p.min_taker_ev - 1e-9:
                    tick = _detect_tick_size(
                        sb,
                        p.tick_size,
                        p.fine_tick_size,
                        p.fine_tick_threshold,
                        p.fine_tick_enabled,
                    )
                    max_ev_taker = round_down_tick(
                        est.p_true - p.min_taker_ev - fee_1, tick
                    )
                    slip_cap = round_up_tick(sb.ask + p.taker_slip_cap, tick)
                    taker_cap_px = round(min(p.max_entry_price, slip_cap, max_ev_taker), 4)
                    if taker_cap_px >= sb.ask - 1e-9:
                        taker_valid = True

        use_maker = (
            maker_px is not None
            and (p.prefer_maker or not taker_valid)
            and not (taker_valid and tau_sec <= p.taker_only_below_tau_sec + 1e-9)
        )
        if use_maker and maker_px is not None:
            self.phase = WindowPhase.BUILDING
            return [PlaceMakerBid(side, maker_px, qty, OrderIntent.BUILD)]

        if taker_valid:
            self.phase = WindowPhase.BUILDING
            return [PlaceTakerBuy(side, qty, taker_cap_px, OrderIntent.BUILD)]

        self._record_blocked("no_positive_ev_price")
        return []

    # ------------------------------------------------------------------
    # Event Handlers (WindowStateMachine Contract)
    # ------------------------------------------------------------------

    def on_spot_tick(
        self,
        spot_mid: float,
        ts_ns: int,
        book_up: BookTop | None = None,
        book_dn: BookTop | None = None,
    ) -> list[Action]:
        """Ingest Binance spot tick, anchor K cleanly, and run fast Cancel-on-Spike."""
        ts_ns = self._monotonic_ts(ts_ns)
        if spot_mid > 0.0:
            self.last_spot = float(spot_mid)
            self.last_spot_ts_ns = ts_ns
            ts_ms = ts_ns // 1_000_000
            if self._owns_twap_tracker or (
                self.twap_tracker.last_ts_ms is None or ts_ms > self.twap_tracker.last_ts_ms
            ):
                self.twap_tracker.update(spot_mid, ts_ms)
            if self._owns_vol_estimator:
                self.vol_estimator.update(spot_mid, ts_ms)
            self._maybe_anchor_spot_open(ts_ns)

        if book_up is not None:
            self._last_book_up = book_up
            if book_up.bid > 0.0 and book_up.ask > 0.0:
                self.last_mid_up = 0.5 * (book_up.bid + book_up.ask)
        if book_dn is not None:
            self._last_book_dn = book_dn

        tau_sec = (self.window_end_ns - ts_ns) / 1e9
        if tau_sec <= 0.0:
            self.phase = WindowPhase.EXPIRED
            return self._emit_cancel("window_expired", ts_ns, apply_cooldown=False)

        est = self._compute_estimate(ts_ns)

        # Fast Cancel-on-Spike path: always fires immediately even if book args are None
        safety = self._check_active_order_safety(ts_ns, est)
        if safety:
            return safety

        # Optional opportunistic evaluation if live books are available
        b_up = book_up if book_up is not None else self._last_book_up
        b_dn = book_dn if book_dn is not None else self._last_book_dn
        if b_up is not None and b_dn is not None and self.active_order is None:
            return self._evaluate_execution(ts_ns, b_up, b_dn, est)
        return []

    def on_book_update(
        self,
        ts_ns: int,
        book_up: BookTop,
        book_dn: BookTop,
    ) -> list[Action]:
        """Process Polymarket L1 book update and emit Maker/Taker/Cancel actions."""
        ts_ns = self._monotonic_ts(ts_ns)
        self._last_book_up = book_up
        self._last_book_dn = book_dn
        if book_up.bid > 0.0 and book_up.ask > 0.0:
            self.last_mid_up = 0.5 * (book_up.bid + book_up.ask)

        self._maybe_anchor_spot_open(ts_ns)
        est = self._compute_estimate(ts_ns)
        return self._evaluate_execution(ts_ns, book_up, book_dn, est)

    def on_timer(self, ts_ns: int) -> list[Action]:
        ts_ns = self._monotonic_ts(ts_ns)
        tau_sec = (self.window_end_ns - ts_ns) / 1e9
        if tau_sec <= 0.0:
            self.phase = WindowPhase.EXPIRED
            return self._emit_cancel("window_expired", ts_ns, apply_cooldown=False)
        if self.active_order is not None and tau_sec <= self.params.cancel_cutoff_sec + 1e-9:
            return self._emit_cancel("endgame_cutoff", ts_ns, apply_cooldown=False)
        return []

    def on_order_acked(
        self,
        client_order_id: str,
        outcome: Outcome,
        price: float,
        size: float,
        intent: OrderIntent,
        ts_ns: int,
    ) -> None:
        ts_ns = self._monotonic_ts(ts_ns)
        self.active_order = ActiveOrder(
            client_order_id=client_order_id,
            outcome=outcome,
            price=price,
            size=size,
            intent=intent,
            created_ns=ts_ns,
        )
        if self._pending_cancel_id == client_order_id:
            self._pending_cancel_id = None

    def on_order_venue_accepted(self, client_order_id: str, ts_ns: int) -> None:
        ts_ns = self._monotonic_ts(ts_ns)
        if (
            self.active_order is not None
            and self.active_order.client_order_id == client_order_id
            and self.active_order.accepted_ns is None
        ):
            self.active_order.accepted_ns = ts_ns

    def on_taker_submitted(
        self,
        client_order_id: str,
        ts_ns: int,
        shares: float = 0.0,
        intent: OrderIntent | None = None,
    ) -> None:
        _ = (shares, intent)
        ts_ns = self._monotonic_ts(ts_ns)
        self._pending_taker_id = client_order_id
        self._pending_taker_ns = ts_ns

    def clear_pending_cancel(self, client_order_id: str | None = None) -> None:
        if client_order_id is None or self._pending_cancel_id == client_order_id:
            self._pending_cancel_id = None

    def on_order_canceled(self, client_order_id: str | None = None) -> None:
        if self.active_order is not None and (
            client_order_id is None or self.active_order.client_order_id == client_order_id
        ):
            self.active_order = None
        if client_order_id is None or self._pending_cancel_id == client_order_id:
            self._pending_cancel_id = None
        if client_order_id is None or self._pending_taker_id == client_order_id:
            self._pending_taker_id = None

    def on_order_rejected(
        self,
        client_order_id: str | None = None,
        reason: str = "",
        ts_ns: int = 0,
        intent: OrderIntent | None = None,
    ) -> None:
        _ = (reason, intent)
        if ts_ns > 0:
            ts_ns = self._monotonic_ts(ts_ns)
        else:
            ts_ns = self._now_ns
        if (
            client_order_id is not None
            and client_order_id == self._pending_taker_id
            and self.params.taker_retry_cooldown_ms > 0
        ):
            self._taker_cooldown_until_ns = max(
                self._taker_cooldown_until_ns,
                ts_ns + self.params.taker_retry_cooldown_ms * 1_000_000,
            )
        self.on_order_canceled(client_order_id)

    def on_fill(
        self,
        outcome: Outcome,
        qty: float,
        price: float,
        is_taker: bool,
        ts_ns: int,
        fee: float = 0.0,
        client_order_id: str | None = None,
        intent: OrderIntent | None = None,
        order_closed: bool = True,
    ) -> None:
        _ = intent
        if qty <= 0.0:
            return
        self._monotonic_ts(ts_ns)
        prev_side = self.dominant_side
        if outcome == "Up":
            self.up_shares += qty
            self.up_cost += qty * price
        else:
            self.dn_shares += qty
            self.dn_cost += qty * price
        if prev_side is not None and self.dominant_side not in (None, prev_side):
            self.flips += 1
        self.total_fees += max(0.0, fee)
        self.sizing_frozen = True
        self._entry_filled = True
        if is_taker:
            self.taker_fills += 1
        else:
            self.maker_fills += 1

        if self.active_order is not None and (
            client_order_id is None or self.active_order.client_order_id == client_order_id
        ):
            if order_closed or qty >= self.active_order.size - 1e-6:
                self.active_order = None
                if self._pending_cancel_id == client_order_id:
                    self._pending_cancel_id = None
            else:
                self.active_order.size = max(0.0, self.active_order.size - qty)
        if order_closed and client_order_id in (None, self._pending_taker_id):
            self._pending_taker_id = None

    def on_merge_confirmed(self, merged_shares: float) -> None:
        if merged_shares <= 0.0:
            return
        actual = min(merged_shares, self.up_shares, self.dn_shares)
        if actual <= 0.0:
            return
        if self.up_shares > 1e-9:
            self.up_cost *= max(0.0, (self.up_shares - actual) / self.up_shares)
        if self.dn_shares > 1e-9:
            self.dn_cost *= max(0.0, (self.dn_shares - actual) / self.dn_shares)
        self.up_shares = max(0.0, self.up_shares - actual)
        self.dn_shares = max(0.0, self.dn_shares - actual)
        self.merged_shares += actual
        self.pending_merge_shares = max(0.0, self.pending_merge_shares - actual)

    def on_merge_complete(self, merged_shares: float) -> None:
        self.on_merge_confirmed(merged_shares)

    def set_dynamic_order_size(self, order_size: float, max_net_shares: float) -> None:
        self.effective_order_size = max(0.0, float(order_size))
        self.effective_max_net_shares = max(self.effective_order_size, float(max_net_shares))

    def set_unfrozen_sizing(self, decision: Any) -> None:
        if self.sizing_frozen:
            return
        self.sizing_decision = decision
        if decision is not None:
            clip = getattr(decision, "clip_shares", None)
            max_net = getattr(decision, "max_net_shares", None)
            if isinstance(clip, (int, float)) and clip > 0.0:
                self.effective_order_size = float(clip)
            if isinstance(max_net, (int, float)) and max_net > 0.0:
                self.effective_max_net_shares = float(max_net)

    def freeze_sizing(self) -> None:
        self.sizing_frozen = True

    def pricing_snapshot(self) -> dict[str, Any]:
        est = self.last_estimate
        return {
            "phase": self.phase.value,
            "spot_open": self.spot_open,
            "spot_open_clean": self._spot_open_clean,
            "open_twap_coverage_sec": round(self.open_twap_coverage_sec, 2),
            "last_spot": self.last_spot,
            "p_twap_bs_up": self.last_p_twap_bs_up,
            "expected_twap": est.expected_twap if est is not None else None,
            "z_score": round(est.z_score, 4) if est is not None else None,
            "p_true": round(est.p_true, 5) if est is not None else None,
            "pred_side": est.pred_side if est is not None else None,
            "raw_dist_bps": round(est.raw_dist_bps, 2) if est is not None else None,
            "net_dist_bps": round(est.net_dist_bps, 2) if est is not None else None,
            "sigma_1m_bps": (
                round(est.sigma_1s_cons * _SQRT_60 * 1e4, 2) if est is not None else None
            ),
            "up_shares": self.up_shares,
            "dn_shares": self.dn_shares,
        }

    def get_metrics(self) -> dict[str, Any]:
        return {
            "phase": self.phase.value,
            "up_shares": self.up_shares,
            "dn_shares": self.dn_shares,
            "merged_shares": self.merged_shares,
            "maker_fills": self.maker_fills,
            "taker_fills": self.taker_fills,
            "total_fees": self.total_fees,
            "flips": self.flips,
            "tp_cycles": self.tp_cycles,
            "cancels_by_reason": dict(self.cancels_by_reason),
            "blocked_by_reason": dict(self.blocked_by_reason),
        }
