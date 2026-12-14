"""Pure, deterministic, zero-IO Buy-Only Favorite-Side Market Making state machine."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

from btc5m_buyonly.config import StrategyParams
from btc5m_buyonly.entry_trace import EntryTrace
from btc5m_buyonly.ma_regime import MADecision, MARegimeSnapshot, MultiTimeframeMAEngine
from btc5m_buyonly.pricing import (
    RollingSubsampledVolEstimator,
    SpotShockMonitor,
    SpotTwapTracker,
    VolEstimator,
    effective_taker_price,
    round_down_tick,
    round_up_tick,
    twap_binary_delta_cents_per_bp,
    twap_binary_fair_prob_up,
)
from btc5m_buyonly.sizing import SizingDecision

Outcome = Literal["Up", "Down"]


class WindowPhase(StrEnum):
    """Lifecycle phase of a single binary option market window."""

    IDLE = "IDLE"
    BUILDING = "BUILDING"
    TP_LOCKING = "TP_LOCKING"
    SOFT_SL = "SOFT_SL"
    HARD_SL = "HARD_SL"
    COOLDOWN = "COOLDOWN"
    EXPIRED = "EXPIRED"


class OrderIntent(StrEnum):
    """Semantic purpose of every emitted Buy-Only order."""

    BUILD = "BUILD"
    TP_LOCK = "TP_LOCK"
    SOFT_SL = "SOFT_SL"
    HARD_SL = "HARD_SL"


@dataclass(slots=True)
class ActiveOrder:
    """Currently live maker bid tracked by a WindowStateMachine (at most one per window)."""

    client_order_id: str
    outcome: Outcome
    price: float
    size: float
    intent: OrderIntent
    created_ns: int


@dataclass(slots=True)
class BookTop:
    """Top-of-book snapshot for one Polymarket binary outcome."""

    bid: float
    ask: float
    bid_size: float = 0.0
    ask_size: float = 0.0


@dataclass(frozen=True, slots=True)
class CancelOrder:
    """Action requesting cancellation of an active order by ClientOrderId."""

    client_order_id: str
    reason: str


@dataclass(frozen=True, slots=True)
class PlaceMakerBid:
    """Action requesting a post-only GTC BUY limit order on Up or Down."""

    outcome: Outcome
    price: float
    size: float
    intent: OrderIntent


@dataclass(frozen=True, slots=True)
class PlaceTakerBuy:
    """Action requesting an IOC marketable BUY limit order with a strict price cap."""

    outcome: Outcome
    shares: float
    max_price: float
    intent: OrderIntent


@dataclass(frozen=True, slots=True)
class RequestMerge:
    """Action requesting on-chain/relayer merge of matched Up+Down shares into USDC."""

    condition_id: str
    matched_shares: float


Action = CancelOrder | PlaceMakerBid | PlaceTakerBuy | RequestMerge


class WindowStateMachine:
    """Deterministic Buy-Only Favorite-Side MM state machine for one binary market window.

    Enforces:
    - 100% Buy-Only (never emits any SELL action)
    - Zero Pre-Open quoting before `min_open_sec`
    - Single-level best-bid peg (at most 1 active maker order per window)
    - Lazy requote FIFO queue preservation
    - Low-latency Cancel-on-Move anti-toxic guard with cooldown
    - Pyramid Guard blocking negative-EV `add_higher` chasing
    - Buy-Opposite TP_LOCK + automatic RequestMerge
    - Two-Stage Synthetic Stop-Loss (Maker Soft SL -> Taker IOC Hard SL with dynamic Theta fee)
    - Chop, open-cross, and max_flips whipsaw protection
    """

    def __init__(
        self,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
        params: StrategyParams,
        vol_estimator: VolEstimator | None = None,
        shock_monitor: SpotShockMonitor | None = None,
        twap_tracker: SpotTwapTracker | None = None,
        ma_engine: MultiTimeframeMAEngine | None = None,
    ) -> None:
        self.condition_id = condition_id
        self.window_start_ns = window_start_ns
        self.window_end_ns = window_end_ns
        self.params = params
        self.vol_estimator: VolEstimator = (
            vol_estimator
            if vol_estimator is not None
            else RollingSubsampledVolEstimator(
                default_sigma_1m_bps=params.default_sigma_1m_bps,
                lookback_sec=params.vol_lookback_sec,
                sample_sec=params.vol_sample_sec,
                iv_scale=params.vol_iv_scale,
                min_sigma_1m_bps=params.min_sigma_1m_bps,
                max_sigma_1m_bps=params.max_sigma_1m_bps,
            )
        )
        self.shock_monitor = (
            shock_monitor
            if shock_monitor is not None
            else SpotShockMonitor(cross_deadband_bps=params.cross_deadband_bps)
        )
        self.twap_tracker = (
            twap_tracker
            if twap_tracker is not None
            else SpotTwapTracker(window_sec=max(1.0, params.twap_window_sec))
        )
        self.ma_engine: MultiTimeframeMAEngine | None = ma_engine
        self.last_ma_snapshot: MARegimeSnapshot | None = None
        self.last_ma_decision: MADecision | None = None
        self._ma_wall_touched_side: Outcome | None = None
        self.ma_wall_sl_activations: int = 0

        # Per-window effective sizing (equals static params when dynamic_sizing_enabled=False;
        # frozen atomically on first BUILD submission / fill when dynamic_sizing_enabled=True)
        self.effective_clip_shares: float = params.clip_shares
        self.effective_max_net_shares: float = params.max_net_shares
        self.sizing_frozen: bool = False
        self.sizing_decision: SizingDecision | None = None

        self.phase: WindowPhase = WindowPhase.IDLE
        self.spot_open: float | None = None
        self.last_spot: float | None = None
        self.last_spot_ts_ns: int = 0
        self._last_ts_ns: int = 0
        self._last_spot_eval_mid: float | None = None
        self._last_spot_eval_ns: int = 0

        # Inventory & cost basis
        self.up_shares: float = 0.0
        self.up_cost: float = 0.0
        self.dn_shares: float = 0.0
        self.dn_cost: float = 0.0
        self.merged_shares: float = 0.0
        self.pending_merge_shares: float = 0.0
        self.last_merge_req_ns: int = 0

        self._build_candidate: tuple[Outcome, float, int] | None = None
        self._build_attempted = False
        self._ioc_stop_attempted = False
        self._ioc_stop_last_ns = 0

        # Risk & order tracking
        self.sl_exits: int = 0
        self.flips: int = 0
        self.reversals_entered: int = 0
        self.tp_cycles: int = 0
        self.last_add_ns: int = 0
        self.last_soft_sl_ns: int = 0
        self.cancel_cooldown_until_ns: int = 0
        self.active_order: ActiveOrder | None = None
        self._pending_cancel_id: str | None = None
        self._pending_taker_sl_id: str | None = None
        self._pending_taker_sl_ns: int = 0
        self._pending_taker_sl_remaining: float = 0.0
        self._in_stop_loss: bool = False
        # Hard-SL confirmation / latched top-up tracking (opt-in via params)
        self._hard_sl_seen_since_ns: int | None = None
        self._hard_sl_latched: bool = False
        self._hard_sl_topup_attempts: int = 0
        self._last_hard_sl_topup_ns: int = 0
        # Fair-breach cancel confirmation tracking (opt-in via params)
        self._fair_breach_since_ns: int | None = None
        self._fair_breach_cid: str | None = None
        self._peg_breach_since_ns: int | None = None

        # Telemetry counters & latest pricing snapshot
        self.maker_fills: int = 0
        self.taker_fills: int = 0
        self.cancels_by_reason: dict[str, int] = {}
        self.blocked_by_reason: dict[str, int] = {}
        self.merge_requests: int = 0
        self.total_fees: float = 0.0
        self.last_p_twap_bs_up: float | None = None
        self.last_best_bid_peg: float | None = None
        self.last_delta_cents_per_bp: float | None = None
        self.entry_trace = EntryTrace(self) if params.entry_guard else None

    # ------------------------------------------------------------------
    # Derived properties
    # ------------------------------------------------------------------

    @property
    def duration_sec(self) -> float:
        return max(0.0, (self.window_end_ns - self.window_start_ns) / 1e9)

    @property
    def net_shares(self) -> float:
        """Signed inventory: positive = net long Up, negative = net long Down."""
        return self.up_shares - self.dn_shares

    @property
    def abs_net(self) -> float:
        return abs(self.net_shares)

    @property
    def dominant_side(self) -> Outcome | None:
        net = self.net_shares
        if net > self.params.dust_shares:
            return "Up"
        if net < -self.params.dust_shares:
            return "Down"
        return None

    @property
    def opposite_side(self) -> Outcome | None:
        dom = self.dominant_side
        if dom == "Up":
            return "Down"
        if dom == "Down":
            return "Up"
        return None

    @property
    def dominant_vwap(self) -> float:
        dom = self.dominant_side
        if dom == "Up" and self.up_shares > 0.0:
            return self.up_cost / self.up_shares
        if dom == "Down" and self.dn_shares > 0.0:
            return self.dn_cost / self.dn_shares
        return 0.0

    @property
    def matched_shares(self) -> float:
        return min(self.up_shares, self.dn_shares)

    def open_inventory_value_usdc(self) -> float:
        """Continuous liquidation/cost valuation of open shares (matched pairs = $1.00/sh)."""
        matched = self.matched_shares
        rem_up = max(0.0, self.up_shares - matched)
        rem_dn = max(0.0, self.dn_shares - matched)
        rem_up_cost = rem_up * (self.up_cost / self.up_shares) if self.up_shares > 1e-9 else 0.0
        rem_dn_cost = rem_dn * (self.dn_cost / self.dn_shares) if self.dn_shares > 1e-9 else 0.0
        return matched + rem_up_cost + rem_dn_cost

    def set_unfrozen_sizing(self, decision: SizingDecision) -> bool:
        """Refresh per-window sizing while the window is strictly flat and unfrozen."""
        if (
            self.sizing_frozen
            or self.up_shares > 1e-9
            or self.dn_shares > 1e-9
            or self.active_order is not None
            or self.maker_fills > 0
            or self.taker_fills > 0
        ):
            return False
        self.effective_clip_shares = decision.clip_shares
        self.effective_max_net_shares = decision.max_net_shares
        self.sizing_decision = decision
        return True

    def freeze_sizing(self) -> None:
        """Atomically lock effective clip/max_net for the remainder of the window."""
        self.sizing_frozen = True

    def apply_window_sizing(self, decision: SizingDecision) -> bool:
        """Apply and immediately freeze a SizingDecision if the window is still flat."""
        if not self.set_unfrozen_sizing(decision):
            return False
        self.freeze_sizing()
        return True

    def set_spot_open(self, spot_open: float) -> None:
        """Anchor window open reference price (e.g. 60s TWAP ending at window_start)."""
        if spot_open <= 0.0:
            return
        self.spot_open = spot_open
        self.shock_monitor.set_spot_open(spot_open)

    def _anchor_spot_open_if_needed(self, fallback_spot: float, ts_ns: int) -> None:
        if ts_ns < self.window_start_ns or self.spot_open is not None:
            return
        anchor: float | None = None
        if self.params.twap_window_sec > 0.0:
            anchor = self.twap_tracker.twap(
                end_ms=self.window_start_ns // 1_000_000,
                window_sec=self.params.twap_window_sec,
            )
            if anchor is None:
                anchor = self.twap_tracker.twap(window_sec=self.params.twap_window_sec)
        self.set_spot_open(anchor if anchor is not None and anchor > 0.0 else fallback_spot)

    def _twap_locked_stats(self, ts_ns: int) -> tuple[float, float | None, float]:
        tau_sec = (self.window_end_ns - ts_ns) / 1e9
        twap_win = self.params.twap_window_sec
        locked_sum: float | None = None
        locked_sec = 0.0
        if twap_win > 0.0 and 0.0 < tau_sec < twap_win:
            final_start_ms = (self.window_end_ns // 1_000_000) - int(round(twap_win * 1000.0))
            now_ms = ts_ns // 1_000_000
            lsum, lsec = self.twap_tracker.interval_stats(final_start_ms, now_ms)
            if lsec > 0.0:
                locked_sum = lsum
                locked_sec = lsec
        return (tau_sec, locked_sum, locked_sec)

    def _fair_probs(self, ts_ns: int) -> tuple[float, float]:
        if self.last_spot is None or self.spot_open is None:
            return (0.5, 0.5)
        tau_sec, locked_sum, locked_sec = self._twap_locked_stats(ts_ns)
        p_up = twap_binary_fair_prob_up(
            self.last_spot,
            self.spot_open,
            tau_sec,
            self.vol_estimator.sigma_1s,
            twap_window_sec=self.params.twap_window_sec,
            locked_twap_sum=locked_sum,
            locked_twap_sec=locked_sec,
        )
        self.last_p_twap_bs_up = p_up
        return (p_up, 1.0 - p_up)

    def _delta_cents_per_bp(self, ts_ns: int) -> float:
        if self.last_spot is None or self.spot_open is None:
            return 0.0
        tau_sec, locked_sum, locked_sec = self._twap_locked_stats(ts_ns)
        return twap_binary_delta_cents_per_bp(
            self.last_spot,
            self.spot_open,
            tau_sec,
            self.vol_estimator.sigma_1s,
            twap_window_sec=self.params.twap_window_sec,
            locked_twap_sum=locked_sum,
            locked_twap_sec=locked_sec,
        )

    def _effective_max_fair_overpay(self, p_fair: float) -> float:
        if (
            self.params.high_fair_prob_thresh > 0.0
            and p_fair >= self.params.high_fair_prob_thresh - 1e-9
        ):
            return self.params.high_fair_max_overpay
        return self.params.max_fair_overpay

    def _is_taker_sl_inflight(self, ts_ns: int) -> bool:
        return (
            self._pending_taker_sl_id is not None
            and (
                self.params.entry_guard is not None
                or (ts_ns - self._pending_taker_sl_ns) < 5_000_000_000
            )
        )

    def _record_blocked(self, reason: str) -> None:
        self.blocked_by_reason[reason] = self.blocked_by_reason.get(reason, 0) + 1
        if self.entry_trace:
            self.entry_trace.note(self, self._last_ts_ns, reason)

    def _update_ma_wall_touch(self, ts_ns: int) -> None:
        """Track causal HTF opposing wall touch for active dominant inventory (A4b)."""
        dom = self.dominant_side
        if dom is None or (
            self._ma_wall_touched_side is not None and self._ma_wall_touched_side != dom
        ):
            self._ma_wall_touched_side = None
        if (
            not self.params.ma_enabled
            or self.ma_engine is None
            or self.params.ma_wall_sl_tighten <= 0.0
            or self.params.ma_wall_sl_touch_atr <= 0.0
            or dom is None
            or self.last_spot is None
        ):
            return
        ma_snap = self.ma_engine.snapshot(spot=self.last_spot, ts_ns=ts_ns)
        self.last_ma_snapshot = ma_snap
        if not ma_snap.warm:
            return
        opp_atr, _, _, _ = ma_snap.opposing_wall(dom)
        if opp_atr is not None and opp_atr <= self.params.ma_wall_sl_touch_atr + 1e-9:
            if self._ma_wall_touched_side != dom:
                self._ma_wall_touched_side = dom
                self.ma_wall_sl_activations += 1

    def pricing_snapshot(self) -> dict[str, Any]:
        """Return compact per-window pricing and guard telemetry snapshot."""
        snap: dict[str, Any] = {
            "spot_twap_open": round(self.spot_open, 2) if self.spot_open is not None else None,
            "sigma_1m_bps": round(self.vol_estimator.sigma_1m_bps, 2),
            "p_twap_bs_up": (
                round(self.last_p_twap_bs_up, 4) if self.last_p_twap_bs_up is not None else None
            ),
            "best_bid_peg": (
                round(self.last_best_bid_peg, 4) if self.last_best_bid_peg is not None else None
            ),
            "delta_cents_per_bp": (
                round(self.last_delta_cents_per_bp, 4)
                if self.last_delta_cents_per_bp is not None
                else None
            ),
            "open_crosses": self.shock_monitor.open_crosses,
            "flips": self.flips,
            "tp_cycles": self.tp_cycles,
            "ma_regime": (
                self.last_ma_snapshot.format_heartbeat()
                if self.last_ma_snapshot is not None
                else None
            ),
            "ma_wall_sl_active": (
                self.params.ma_enabled
                and self.dominant_side is not None
                and self._ma_wall_touched_side == self.dominant_side
            ),
            "ma_wall_sl_activations": self.ma_wall_sl_activations,
        }
        if self.params.dynamic_sizing_enabled:
            snap["effective_clip_shares"] = round(self.effective_clip_shares, 4)
            snap["effective_max_net_shares"] = round(self.effective_max_net_shares, 4)
            snap["sizing_frozen"] = self.sizing_frozen
            snap["sizing_reason"] = (
                self.sizing_decision.reason if self.sizing_decision is not None else None
            )
        return snap

    def _record_cancel(self, order: ActiveOrder, reason: str) -> CancelOrder:
        self._pending_cancel_id = order.client_order_id
        self.cancels_by_reason[reason] = self.cancels_by_reason.get(reason, 0) + 1
        return CancelOrder(client_order_id=order.client_order_id, reason=reason)

    def _cancel_active(self, reason: str) -> list[Action]:
        order = self.active_order
        if order is None or self._pending_cancel_id == order.client_order_id:
            return []
        return [self._record_cancel(order, reason)]

    def _check_merge(self, ts_ns: int) -> RequestMerge | None:
        matched = self.matched_shares
        if matched < self.params.min_merge_shares:
            return None
        unrequested = matched - self.pending_merge_shares
        poll_ns = int(self.params.merge_poll_sec * 1e9)
        poll_due = self.pending_merge_shares > 0.0 and (ts_ns - self.last_merge_req_ns) >= poll_ns
        coalesce_tail = self.pending_merge_shares > 0.0 and unrequested > 1e-6
        if unrequested >= self.params.min_merge_shares or coalesce_tail or poll_due:
            self.pending_merge_shares = matched
            self.last_merge_req_ns = ts_ns
            self.merge_requests += 1
            return RequestMerge(condition_id=self.condition_id, matched_shares=matched)
        return None

    def _monotonic_ts(self, ts_ns: int) -> int:
        """Defensively enforce non-decreasing timestamps so time can never move backwards."""
        if ts_ns > self._last_ts_ns:
            self._last_ts_ns = ts_ns
        return self._last_ts_ns

    def check_merge(self, ts_ns: int) -> RequestMerge | None:
        """Public helper to check if matched Up+Down inventory is ready for merging."""
        return self._check_merge(self._monotonic_ts(ts_ns))

    # ------------------------------------------------------------------
    # Fast-path Spot Tick Handler (Cancel-on-Move)
    # ------------------------------------------------------------------

    def on_spot_tick(
        self,
        spot_mid: float,
        ts_ns: int,
        book_up: BookTop | None = None,
        book_dn: BookTop | None = None,
    ) -> list[Action]:
        """Process a spot mid-price update.

        FAST PATH: immediately evaluates Cancel-on-Move (500ms shock, 1500ms shock,
        and fair_value_breach) on any resting BUILD bid before doing any heavier work.
        """
        if spot_mid <= 0.0:
            return []

        ts_ns = self._monotonic_ts(ts_ns)
        self.last_spot = spot_mid
        self.last_spot_ts_ns = ts_ns
        ts_ms = ts_ns // 1_000_000

        if self.params.twap_window_sec > 0.0:
            self.twap_tracker.update(spot_mid, ts_ms)

        self._anchor_spot_open_if_needed(spot_mid, ts_ns)

        self.vol_estimator.update(spot_mid, ts_ms)
        if self.ma_engine is not None:
            self.ma_engine.on_spot_tick(spot_mid, ts_ns)
        self._update_ma_wall_touch(ts_ns)
        t_rel = (ts_ns - self.window_start_ns) / 1e9
        self.shock_monitor.update(
            spot_mid,
            ts_ms,
            count_open_crosses=(t_rel >= self.params.min_open_sec),
        )

        # FAST PATH: low-latency Cancel-on-Move for resting BUILD maker bids
        order = self.active_order
        if (
            self.params.cancel_on_move_enabled
            and order is not None
            and order.intent == OrderIntent.BUILD
            and self._pending_cancel_id != order.client_order_id
        ):
            ret_500 = self.shock_monitor.ret_500ms_bps
            ret_1500 = self.shock_monitor.ret_1500ms_bps
            ret_3000 = self.shock_monitor.ret_3000ms_bps
            adverse_500 = -ret_500 if order.outcome == "Up" else ret_500
            adverse_1500 = -ret_1500 if order.outcome == "Up" else ret_1500
            adverse_3000 = -ret_3000 if order.outcome == "Up" else ret_3000

            cancel_reason: str | None = None
            if adverse_500 >= self.params.spot_shock_500ms_bps:
                cancel_reason = "cancel_on_move_500ms"
            elif adverse_1500 >= self.params.spot_shock_1500ms_bps:
                cancel_reason = "cancel_on_move_1500ms"
            elif (
                self.params.spot_shock_3000ms_bps > 0.0
                and adverse_3000 >= self.params.spot_shock_3000ms_bps
            ):
                cancel_reason = "cancel_on_move_3000ms"
            elif (
                self.params.activity_burst_ratio_cap > 0.0
                and self.shock_monitor.activity_burst_ratio >= self.params.activity_burst_ratio_cap
                and max(adverse_1500, adverse_3000) >= self.params.activity_burst_min_adverse_bps
            ):
                cancel_reason = "cancel_on_move_burst"
            elif self.spot_open is not None:
                p_up, p_dn = self._fair_probs(ts_ns)
                p_fair = p_up if order.outcome == "Up" else p_dn
                # Aligned with max_fair_overpay so valid CLOB-anchored bids do not self-cancel:
                # only breach when order.price exceeds p_fair by max_fair_overpay + hysteresis.
                ma_pos_adj = (
                    self.last_ma_decision.overpay_adjust
                    if (
                        self.params.ma_enabled
                        and self.last_ma_decision is not None
                        and self.last_ma_decision.overpay_adjust > 0.0
                    )
                    else 0.0
                )
                breach_buffer = (
                    self._effective_max_fair_overpay(p_fair)
                    + ma_pos_adj
                    + max(
                        self.params.cancel_min_edge,
                        0.02,
                    )
                )
                if order.price - p_fair > breach_buffer + 1e-9:
                    if (
                        self._fair_breach_since_ns is None
                        or self._fair_breach_cid != order.client_order_id
                    ):
                        self._fair_breach_since_ns = ts_ns
                        self._fair_breach_cid = order.client_order_id
                    confirm_ns = int(self.params.fair_breach_confirm_sec * 1e9)
                    if (
                        confirm_ns <= 0
                        or ts_ns - self._fair_breach_since_ns >= confirm_ns
                    ):
                        cancel_reason = "fair_value_breach"
                else:
                    self._fair_breach_since_ns = None
                    self._fair_breach_cid = None

            if cancel_reason is not None:
                self._fair_breach_since_ns = None
                self._fair_breach_cid = None
                self.cancel_cooldown_until_ns = ts_ns + self.params.cancel_cooldown_ms * 1_000_000
                self.phase = WindowPhase.COOLDOWN
                return [self._record_cancel(order, cancel_reason)]

        if book_up is None or book_dn is None:
            return []

        # Throttle redundant on_book_update fan-out when spot hasn't moved and <50ms elapsed
        if (
            ts_ns < self.window_end_ns
            and self._last_spot_eval_mid is not None
            and abs(spot_mid - self._last_spot_eval_mid) < 0.01
            and (ts_ns - self._last_spot_eval_ns) < 50_000_000
        ):
            return []

        self._last_spot_eval_mid = spot_mid
        self._last_spot_eval_ns = ts_ns
        return self.on_book_update(ts_ns, book_up, book_dn)

    # ------------------------------------------------------------------
    # Full Decision Engine (Book & Window Update)
    # ------------------------------------------------------------------

    def on_book_update(
        self,
        ts_ns: int,
        book_up: BookTop,
        book_dn: BookTop,
    ) -> list[Action]:
        """Evaluate window state and return deterministic Buy-Only actions."""
        ts_ns = self._monotonic_ts(ts_ns)
        actions: list[Action] = []

        # Capture spot_open if window has started and we already saw spot
        if self.last_spot is not None:
            self._anchor_spot_open_if_needed(self.last_spot, ts_ns)

        # Always check if matched inventory can be merged into USDC
        merge_action = self._check_merge(ts_ns)
        if merge_action is not None:
            actions.append(merge_action)

        tau_sec = (self.window_end_ns - ts_ns) / 1e9
        t_rel = (ts_ns - self.window_start_ns) / 1e9

        # 1. Expired window
        if tau_sec <= 0.0:
            self.phase = WindowPhase.EXPIRED
            actions.extend(self._cancel_active("window_expired"))
            return actions

        guard = self.params.entry_guard
        if guard and guard.route != "maker" and self._build_attempted:
            if guard.route == "ioc_stop":
                actions.extend(self._one_shot_stop(ts_ns, book_up, book_dn))
            return actions

        # 2. Zero Pre-Open bound
        if t_rel < self.params.min_open_sec:
            self.phase = WindowPhase.IDLE
            self._record_blocked("pre_open")
            actions.extend(self._cancel_active("pre_open"))
            return actions

        # Cannot price without a spot reference
        if self.last_spot is None or self.spot_open is None:
            return actions

        p_up, p_dn = self._fair_probs(ts_ns)
        dom = self.dominant_side
        opp = self.opposite_side
        net_qty = self.abs_net
        dom_vwap = self.dominant_vwap
        tick = self.params.tick_size

        self._update_ma_wall_touch(ts_ns)

        # --------------------------------------------------------------
        # Risk-reducing paths (always evaluated ahead of cooldown/BUILD)
        # --------------------------------------------------------------
        if dom is not None and opp is not None:
            opp_book = book_dn if opp == "Down" else book_up
            opp_fair = p_dn if opp == "Down" else p_up

            sl_tighten = (
                self.params.ma_wall_sl_tighten
                if (self.params.ma_enabled and self._ma_wall_touched_side == dom)
                else 0.0
            )
            if sl_tighten > 0.0:
                eff_hard_sl_opp_price = max(0.50, self.params.hard_sl_opp_price - sl_tighten)
                eff_hard_sl_loss_cents = max(0.05, self.params.hard_sl_loss_cents - sl_tighten)
                eff_soft_sl_opp_price = max(0.50, self.params.soft_sl_opp_price - sl_tighten)
                eff_soft_sl_loss_cents = max(0.05, self.params.soft_sl_loss_cents - sl_tighten)
            else:
                eff_hard_sl_opp_price = self.params.hard_sl_opp_price
                eff_hard_sl_loss_cents = self.params.hard_sl_loss_cents
                eff_soft_sl_opp_price = self.params.soft_sl_opp_price
                eff_soft_sl_loss_cents = self.params.soft_sl_loss_cents

            # Priority A: Stage 2 Hard Stop-Loss (Taker IOC Buy-Opposite 1.00x)
            hard_cond = False
            if opp_book.ask > 0.0:
                eff_opp_ask = effective_taker_price(opp_book.ask, self.params.taker_fee_theta)
                hard_loss = eff_opp_ask + dom_vwap - 1.0
                hard_cond = (
                    hard_loss >= eff_hard_sl_loss_cents - 1e-9
                    and opp_book.ask >= eff_hard_sl_opp_price - 1e-9
                    and opp_fair >= self.params.hard_sl_fair_prob - 1e-9
                )
            # Optional confirmation: conditions must hold continuously for
            # hard_sl_confirm_sec before the first fire (whipsaw-spike guard).
            if hard_cond:
                if self._hard_sl_seen_since_ns is None:
                    self._hard_sl_seen_since_ns = ts_ns
                hard_confirmed = (
                    self.params.hard_sl_confirm_sec <= 0.0
                    or (ts_ns - self._hard_sl_seen_since_ns)
                    >= int(self.params.hard_sl_confirm_sec * 1e9)
                )
            else:
                self._hard_sl_seen_since_ns = None
                hard_confirmed = False
            # Latched top-up: once a hard SL has fired, keep flattening any
            # residual net inventory (partial FAK fills) until flat, even if
            # the trigger conditions have since relaxed.
            topup_due = (
                self.params.hard_sl_topup_enabled
                and self._hard_sl_latched
                and tau_sec > self.params.hard_sl_topup_min_tau_sec
                and (ts_ns - self._last_hard_sl_topup_ns)
                >= int(self.params.hard_sl_topup_retry_sec * 1e9)
            )
            if hard_confirmed or topup_due:
                if hard_confirmed:
                    self._hard_sl_latched = True
                self.phase = WindowPhase.HARD_SL
                self._in_stop_loss = True
                # Reserve any in-flight same-outcome hedge (SOFT_SL/TP_LOCK) size so
                # HARD_SL IOC + a late cancel-window fill cannot overshoot flat 0.
                active = self.active_order
                inflight_same_opp = (
                    active.size
                    if active is not None
                    and active.outcome == opp
                    and active.intent in (OrderIntent.SOFT_SL, OrderIntent.TP_LOCK)
                    else 0.0
                )
                actions.extend(self._cancel_active("hard_sl_override"))

                safe_shares = net_qty - inflight_same_opp
                if safe_shares < self.params.dust_shares:
                    self._hard_sl_latched = False
                elif (
                    not self._is_taker_sl_inflight(ts_ns)
                    and safe_shares >= self.params.dust_shares
                    and opp_book.ask > 0.0
                ):
                    slip_cap = self.params.taker_slip_cap
                    if self._hard_sl_topup_attempts > 0:
                        slip_cap += min(
                            self.params.hard_sl_topup_max_slip_widen,
                            0.02 * self._hard_sl_topup_attempts,
                        )
                    max_px = min(
                        0.99,
                        round_up_tick(opp_book.ask + slip_cap, tick),
                    )
                    actions.append(
                        PlaceTakerBuy(
                            outcome=opp,
                            shares=safe_shares,
                            max_price=max_px,
                            intent=OrderIntent.HARD_SL,
                        )
                    )
                    self._last_hard_sl_topup_ns = ts_ns
                    self._hard_sl_topup_attempts += 1
                return actions

            # Never emit TP_LOCK or SOFT_SL (e.g. after canceling a resting maker order)
            # while a HARD_SL IOC is still in flight.
            if self._is_taker_sl_inflight(ts_ns):
                return actions

            # Priority B0: Notional-Gated IOC Taker Dust TP_LOCK (100% Buy-Only)
            if (
                tau_sec >= self.params.tp_min_tau_sec - 1e-9
                and self.params.tp_taker_max_ask > 0.0
                and opp_book.ask > 0.0
                and opp_book.ask <= self.params.tp_taker_max_ask + 1e-9
            ):
                taker_margin = 1.0 - (dom_vwap + opp_book.ask)
                if (
                    taker_margin >= self.params.tp_dust_min_margin_cents - 1e-9
                    and opp_book.ask * net_qty >= self.params.tp_taker_min_notional_usdc - 1e-9
                ):
                    active = self.active_order
                    inflight_same_opp = (
                        active.size
                        if active is not None
                        and active.outcome == opp
                        and active.intent in (OrderIntent.SOFT_SL, OrderIntent.TP_LOCK)
                        else 0.0
                    )
                    actions.extend(self._cancel_active("tp_taker_lock"))
                    safe_shares = net_qty - inflight_same_opp
                    if (
                        safe_shares >= self.params.dust_shares
                        and opp_book.ask * safe_shares
                        >= self.params.tp_taker_min_notional_usdc - 1e-9
                    ):
                        self.phase = WindowPhase.TP_LOCKING
                        self._in_stop_loss = False
                        actions.append(
                            PlaceTakerBuy(
                                outcome=opp,
                                shares=safe_shares,
                                max_price=min(0.99, round_up_tick(opp_book.ask, tick)),
                                intent=OrderIntent.TP_LOCK,
                            )
                        )
                        return actions
                    if inflight_same_opp > 0.0:
                        self.phase = WindowPhase.TP_LOCKING
                        self._in_stop_loss = False
                        return actions

            # Compute post-only safe best-bid peg on opposite side for TP_LOCK / SOFT_SL
            opp_bid_peg = self._post_only_bid_peg(opp_book)

            # Priority B: Buy-Opposite Take-Profit Lock (TP_LOCK, 100% Buy-Only)
            if opp_bid_peg is not None and tau_sec >= self.params.tp_min_tau_sec - 1e-9:
                locked_margin = 1.0 - (dom_vwap + opp_bid_peg)
                normal_tp = (
                    self.params.tp_max_opp_price > 0.0
                    and opp_bid_peg <= self.params.tp_max_opp_price + 1e-9
                    and locked_margin >= self.params.tp_min_margin_cents - 1e-9
                )
                dust_tp = (
                    opp_bid_peg <= self.params.tp_dust_opp_price + 1e-9
                    and locked_margin >= self.params.tp_dust_min_margin_cents - 1e-9
                )
                if normal_tp or dust_tp:
                    self.phase = WindowPhase.TP_LOCKING
                    self._in_stop_loss = False
                    actions.extend(
                        self._reconcile_maker_order(
                            outcome=opp,
                            price=opp_bid_peg,
                            size=net_qty,
                            intent=OrderIntent.TP_LOCK,
                            ts_ns=ts_ns,
                        )
                    )
                    return actions

            # Priority C: Stage 1 Soft Stop-Loss (Maker Bid on Opposite, gradual clip-by-clip)
            if opp_bid_peg is not None:
                soft_loss = opp_bid_peg + dom_vwap - 1.0
                if (
                    opp_bid_peg >= eff_soft_sl_opp_price - 1e-9
                    and soft_loss >= eff_soft_sl_loss_cents - 1e-9
                    and opp_fair >= self.params.soft_sl_fair_prob - 1e-9
                ):
                    self.phase = WindowPhase.SOFT_SL
                    self._in_stop_loss = True
                    soft_cd_ns = int(self.params.soft_sl_cooldown_sec * 1e9)
                    if (
                        self.last_soft_sl_ns > 0
                        and soft_cd_ns > 0
                        and (ts_ns - self.last_soft_sl_ns) < soft_cd_ns
                    ):
                        self._record_blocked("soft_sl_cooldown")
                        actions.extend(self._cancel_active("soft_sl_cooldown"))
                        return actions

                    clip_cap = self.effective_clip_shares * self.params.soft_sl_clip_multiple
                    min_tail = (
                        max(self.params.dust_shares, self.params.min_order_shares)
                        if self.params.dynamic_sizing_enabled
                        else self.params.dust_shares
                    )
                    if net_qty - clip_cap < min_tail - 1e-9:
                        soft_size = net_qty
                    else:
                        soft_size = min(net_qty, clip_cap)

                    actions.extend(
                        self._reconcile_maker_order(
                            outcome=opp,
                            price=opp_bid_peg,
                            size=soft_size,
                            intent=OrderIntent.SOFT_SL,
                            ts_ns=ts_ns,
                        )
                    )
                    return actions

        # Neither TP_LOCK nor SL triggered; clear stale hedge orders if resting
        if self.active_order is not None and self.active_order.intent in (
            OrderIntent.TP_LOCK,
            OrderIntent.SOFT_SL,
        ):
            self._in_stop_loss = False
            actions.extend(self._cancel_active("hedge_condition_cleared"))
            return actions
        self._in_stop_loss = False

        return self._evaluate_build(
            ts_ns=ts_ns,
            t_rel=t_rel,
            tau_sec=tau_sec,
            p_up=p_up,
            p_dn=p_dn,
            dom=dom,
            net_qty=net_qty,
            dom_vwap=dom_vwap,
            book_up=book_up,
            book_dn=book_dn,
            actions=actions,
        )

    def _evaluate_build(
        self,
        *,
        ts_ns: int,
        t_rel: float,
        tau_sec: float,
        p_up: float,
        p_dn: float,
        dom: Outcome | None,
        net_qty: float,
        dom_vwap: float,
        book_up: BookTop,
        book_dn: BookTop,
        actions: list[Action],
    ) -> list[Action]:
        """Evaluate risk-increasing BUILD guards and CLOB-anchored favorite quoting."""
        tick = self.params.tick_size

        guard = self.params.entry_guard
        previous = self._build_candidate
        self._build_candidate = None  # Any failed gate breaks signal continuity.
        if guard and self._build_attempted and self.active_order is None:
            self._record_blocked("build_attempted")
            return actions

        # Track favorite best-bid peg and analytical binary Delta for telemetry
        side: Outcome = dom if dom is not None else ("Up" if p_up >= p_dn else "Down")
        p_fair = p_up if side == "Up" else p_dn
        side_book = book_up if side == "Up" else book_dn
        if self.entry_trace:
            self.entry_trace.begin(ts_ns, side, side_book)
        best_bid_peg = self._post_only_bid_peg(side_book)
        self.last_best_bid_peg = best_bid_peg
        delta_bp = self._delta_cents_per_bp(ts_ns)
        self.last_delta_cents_per_bp = delta_bp

        if guard:
            reason = self.build_deadline_reason(ts_ns)
            if not reason and (
                any(not (0 < b.bid < b.ask < 1 and b.ask - b.bid <= guard.max_spread + 1e-9)
                    for b in (book_up, book_dn))
                or book_up.bid + book_dn.bid > 1 + 1e-9
                or book_up.ask + book_dn.ask < 1 - 1e-9
            ):
                reason = "invalid_pair"
            if reason:
                self._record_blocked(reason)
                actions.extend(self._cancel_active(reason))
                return actions

        # Session blackout guard (UTC hours; BUILD only — SL/TP/MERGE already ran above)
        if self.params.blocked_utc_hours:
            utc_hour = (ts_ns // 1_000_000_000 // 3600) % 24
            if utc_hour in self.params.blocked_utc_hours:
                self.phase = WindowPhase.IDLE
                self._record_blocked("blocked_utc_hour")
                actions.extend(self._cancel_active("blocked_utc_hour"))
                return actions

        # Cancel-on-Move cooldown guard
        if ts_ns < self.cancel_cooldown_until_ns:
            self.phase = WindowPhase.COOLDOWN
            self._record_blocked("spot_shock_cooldown")
            actions.extend(self._cancel_active("cooldown"))
            return actions

        # Time-normalized entry cutoff guard
        max_entry_t_rel = self.params.max_entry_elapsed_sec(self.duration_sec)
        if t_rel >= max_entry_t_rel or tau_sec <= self.params.entry_cutoff_sec:
            self.phase = WindowPhase.IDLE
            self._record_blocked("entry_cutoff")
            actions.extend(self._cancel_active("entry_cutoff"))
            return actions

        # Max flips (post-SL reversal) guard: max_flips=1 allows 1 reversal after 1st SL
        max_flips_hit = self.params.max_flips >= 0 and (
            self.flips > self.params.max_flips
            or (
                dom is None
                and self.sl_exits > 0
                and self.reversals_entered >= self.params.max_flips
            )
        )
        if max_flips_hit:
            self.phase = WindowPhase.IDLE
            self._record_blocked("max_flips")
            actions.extend(self._cancel_active("max_flips"))
            return actions

        # Post-TP lockout guard
        if dom is None and self.tp_cycles > 0:
            if self.tp_cycles >= self.params.max_tp_cycles:
                self.phase = WindowPhase.IDLE
                self._record_blocked("max_tp_cycles")
                actions.extend(self._cancel_active("max_tp_cycles"))
                return actions
            if tau_sec < self.params.post_tp_min_tau_sec - 1e-9:
                self.phase = WindowPhase.IDLE
                self._record_blocked("post_tp_guard")
                actions.extend(self._cancel_active("post_tp_guard"))
                return actions

        # Max open crosses guard
        if (
            self.params.max_open_crosses >= 0
            and self.shock_monitor.open_crosses >= self.params.max_open_crosses
        ):
            self.phase = WindowPhase.IDLE
            self._record_blocked("max_open_crosses")
            actions.extend(self._cancel_active("max_open_crosses"))
            return actions

        # Dual-EMA chop filter guard (disabled by default)
        if self.params.chop_filter_enabled and self.shock_monitor.is_chop():
            self.phase = WindowPhase.IDLE
            self._record_blocked("chop_filter")
            actions.extend(self._cancel_active("chop_filter"))
            return actions

        # Fair probability conviction floor (stricter after a prior SL exit or early in window)
        if self.sl_exits > 0:
            req_fair = max(self.params.min_fair_prob, self.params.post_flip_min_fair_prob)
            if p_fair < req_fair - 1e-9:
                self.phase = WindowPhase.IDLE
                self._record_blocked("post_flip_fair_low")
                actions.extend(self._cancel_active("post_flip_fair_low"))
                return actions
        else:
            eff_min_fair = self.params.min_fair_prob
            if (
                self.params.early_min_fair_sec > 0.0
                and self.params.early_min_fair_prob > eff_min_fair
                and t_rel < self.params.early_min_fair_sec - 1e-9
            ):
                eff_min_fair = self.params.early_min_fair_prob
            if p_fair < eff_min_fair - 1e-9:
                self.phase = WindowPhase.IDLE
                self._record_blocked(
                    "early_fair_prob_low"
                    if eff_min_fair > self.params.min_fair_prob
                    else "fair_prob_low"
                )
                actions.extend(self._cancel_active("fair_prob_low"))
                return actions

        # Analytical binary Delta cap (blocks high-gamma/high-delta pin-zone exposure)
        if (
            self.params.max_delta_cents_per_bp > 0.0
            and delta_bp > self.params.max_delta_cents_per_bp + 1e-9
        ):
            self.phase = WindowPhase.IDLE
            self._record_blocked("delta_cap")
            actions.extend(self._cancel_active("delta_cap"))
            return actions

        # Pre-submit active spot-shock guard (opt-in, new orders only; stops 0.8ms submit->cancel)
        if (
            self.active_order is None
            and self.params.cancel_on_move_enabled
            and self.params.spot_shock_pre_submit_guard
            and self.last_spot_ts_ns > 0
        ):
            dt_spot_ms = (ts_ns - self.last_spot_ts_ns) / 1e6
            adv_500 = (
                -self.shock_monitor.ret_500ms_bps
                if side == "Up"
                else self.shock_monitor.ret_500ms_bps
            )
            adv_1500 = (
                -self.shock_monitor.ret_1500ms_bps
                if side == "Up"
                else self.shock_monitor.ret_1500ms_bps
            )
            adv_3000 = (
                -self.shock_monitor.ret_3000ms_bps
                if side == "Up"
                else self.shock_monitor.ret_3000ms_bps
            )
            if (
                (dt_spot_ms <= 500.0 and adv_500 >= self.params.spot_shock_500ms_bps)
                or (dt_spot_ms <= 1500.0 and adv_1500 >= self.params.spot_shock_1500ms_bps)
                or (
                    dt_spot_ms <= 1500.0
                    and self.params.spot_shock_3000ms_bps > 0.0
                    and adv_3000 >= self.params.spot_shock_3000ms_bps
                )
            ):
                self.phase = WindowPhase.IDLE
                self._record_blocked("spot_shock_active")
                return actions

        # Anti-falling-knife 30s momentum guard (blocks catching falling knives on 1st/2nd clips)
        resting_same = (
            self.active_order is not None
            and self.active_order.intent == OrderIntent.BUILD
            and self.active_order.outcome == side
        )
        if self.params.entry_min_signed_30s_bps is not None:
            ret_30s = self.shock_monitor.ret_30s_bps
            signed_30s = ret_30s if side == "Up" else -ret_30s
            if resting_same:
                cancel_floor = (
                    self.params.entry_min_signed_30s_bps
                    - self.params.entry_signed_30s_cancel_hyst_bps
                )
                if signed_30s < cancel_floor - 1e-9:
                    self.phase = WindowPhase.IDLE
                    self._record_blocked("anti_falling_knife")
                    actions.extend(self._cancel_active("anti_falling_knife"))
                    return actions
            elif signed_30s < self.params.entry_min_signed_30s_bps - 1e-9:
                self.phase = WindowPhase.IDLE
                self._record_blocked("anti_falling_knife")
                actions.extend(self._cancel_active("anti_falling_knife"))
                return actions

        # Submit-only Clip #2+ 30s momentum confirmation gate (after full Clip #1)
        if (
            self.params.add_min_signed_30s_bps is not None
            and dom is not None
            and net_qty >= self.effective_clip_shares - self.params.dust_shares - 1e-9
            and not resting_same
        ):
            ret_30s = self.shock_monitor.ret_30s_bps
            signed_30s = ret_30s if side == "Up" else -ret_30s
            if signed_30s < self.params.add_min_signed_30s_bps - 1e-9:
                self.phase = WindowPhase.IDLE
                self._record_blocked("add_momentum_low")
                return actions

        # 10s favorable vertical-spike anti-chase guard (block + cancel resting BUILD)
        if self.params.entry_max_fav_10s_bps > 0.0:
            ret_10s = self.shock_monitor.ret_10s_bps
            signed_10s = ret_10s if side == "Up" else -ret_10s
            if signed_10s >= self.params.entry_max_fav_10s_bps - 1e-9:
                self.phase = WindowPhase.IDLE
                self._record_blocked("fav_spike_10s")
                actions.extend(self._cancel_active("fav_spike_10s"))
                return actions

        # Quote-activity burst toxicity guard (only blocks on adverse drift for candidate side)
        if self.params.activity_burst_ratio_cap > 0.0:
            ret_1500 = self.shock_monitor.ret_1500ms_bps
            ret_3000 = self.shock_monitor.ret_3000ms_bps
            adverse_1500_side = -ret_1500 if side == "Up" else ret_1500
            adverse_3000_side = -ret_3000 if side == "Up" else ret_3000
            if (
                self.shock_monitor.activity_burst_ratio >= self.params.activity_burst_ratio_cap
                and max(adverse_1500_side, adverse_3000_side)
                >= self.params.activity_burst_min_adverse_bps
            ):
                self.phase = WindowPhase.IDLE
                self._record_blocked("activity_burst")
                actions.extend(self._cancel_active("activity_burst"))
                return actions

        # Multi-Timeframe Causal MA Regime & Timing Guard (BUILD / ADD only)
        ma_overpay_adjust = 0.0
        ma_cap_single_clip = False
        if self.params.ma_enabled and self.ma_engine is not None:
            ma_snap = self.ma_engine.snapshot(spot=self.last_spot, ts_ns=ts_ns)
            self.last_ma_snapshot = ma_snap
            if (
                self.params.ma_flip_require_open_air
                and dom is None
                and self.sl_exits > 0
                and ma_snap.warm
                and not ma_snap.has_open_air(side, self.params.ma_open_air_atr)
            ):
                self.phase = WindowPhase.IDLE
                self._record_blocked("ma_flip_wall_blocked")
                actions.extend(self._cancel_active("ma_flip_wall_blocked"))
                return actions
            has_full_clip_inv = (
                dom is not None
                and net_qty >= self.effective_clip_shares - self.params.dust_shares - 1e-9
            )
            ma_dec = ma_snap.evaluate_entry(
                favorite=side,
                spot=self.last_spot,
                has_inventory=has_full_clip_inv,
                params=self.params,
                sigma_1m_bps=self.vol_estimator.sigma_1m_bps,
                p_fair=p_fair,
            )
            self.last_ma_decision = ma_dec
            if not ma_dec.allow:
                reason = ma_dec.block_reason or "ma_blocked"
                self.phase = WindowPhase.IDLE
                self._record_blocked(reason)
                actions.extend(self._cancel_active(reason))
                return actions
            ma_overpay_adjust = ma_dec.overpay_adjust
            ma_cap_single_clip = ma_dec.cap_single_clip

        # Early-window time-scaled inventory ramp & max inventory cap
        effective_max_net = self.effective_max_net_shares
        if (
            self.params.early_ramp_sec > 0.0
            and t_rel < self.params.early_ramp_sec
            and p_fair < self.params.early_ramp_override_fair_prob - 1e-9
        ):
            effective_max_net = min(
                self.effective_max_net_shares,
                max(
                    self.effective_clip_shares,
                    self.effective_max_net_shares * self.params.early_ramp_max_inv_pct,
                ),
            )
        ma_capped = False
        if ma_cap_single_clip and self.effective_clip_shares < effective_max_net - 1e-9:
            effective_max_net = self.effective_clip_shares
            ma_capped = True
        remaining_cap = effective_max_net - net_qty
        if remaining_cap < self.params.dust_shares:
            if ma_capped:
                cap_reason = "ma_wall_cap_add"
            elif effective_max_net < self.effective_max_net_shares - 1e-9:
                cap_reason = "early_ramp_cap"
            else:
                cap_reason = "max_inventory"
            self.phase = WindowPhase.IDLE
            self._record_blocked(cap_reason)
            actions.extend(self._cancel_active(cap_reason))
            return actions

        # Pullback add-throttling (pause adding to existing dominant inventory during pullbacks)
        if (
            dom is not None
            and self.params.pullback_throttle_30s_bps > 0.0
            and net_qty
            >= self.effective_max_net_shares * self.params.pullback_throttle_inv_pct - 1e-9
        ):
            ret_30s = self.shock_monitor.ret_30s_bps
            signed_30s = ret_30s if dom == "Up" else -ret_30s
            pullback_hit = signed_30s <= -self.params.pullback_throttle_30s_bps
            if not pullback_hit and self.params.interval_mins >= 15:
                ret_300s = self.shock_monitor.ret_300s_bps
                signed_300s = ret_300s if dom == "Up" else -ret_300s
                pullback_hit = signed_300s <= -self.params.pullback_throttle_30s_bps * 1.5
            if pullback_hit:
                self.phase = WindowPhase.IDLE
                self._record_blocked("pullback_throttle")
                actions.extend(self._cancel_active("pullback_throttle"))
                return actions

        # Add cooldown check when placing a NEW clip on an existing dominant position
        # (do not cancel remaining shares of an already-resting partial BUILD clip)
        resting_same_build = (
            self.active_order is not None
            and self.active_order.intent == OrderIntent.BUILD
            and self.active_order.outcome == side
        )
        if dom is not None and self.last_add_ns > 0 and not resting_same_build:
            add_cd_ns = int(self.params.add_cooldown_sec * 1e9)
            if (ts_ns - self.last_add_ns) < add_cd_ns:
                self._record_blocked("add_cooldown")
                actions.extend(self._cancel_active("add_cooldown"))
                return actions

        # Post-only valid book check
        if best_bid_peg is None:
            self._record_blocked("invalid_book")
            actions.extend(self._cancel_active("invalid_book"))
            return actions

        # Post-TP re-entry price ceiling (for multi-cycle configs like 15m)
        if (
            dom is None
            and self.tp_cycles > 0
            and best_bid_peg > self.params.post_tp_max_price + 1e-9
        ):
            self.phase = WindowPhase.IDLE
            self._record_blocked("post_tp_guard")
            actions.extend(self._cancel_active("post_tp_guard"))
            return actions

        # Favorite-side price band [entry_min_price, entry_max_price]
        if (
            side_book.bid > self.params.entry_max_price + 1e-9
            or best_bid_peg < self.params.entry_min_price - 1e-9
            or best_bid_peg > self.params.entry_max_price + 1e-9
        ):
            self.phase = WindowPhase.IDLE
            self._record_blocked("price_out_of_band")
            actions.extend(self._cancel_active("price_out_of_band"))
            return actions

        # CLOB-anchored best-bid peg with TWAP-BS sanity ceiling (never post dead deep bids)
        max_allowed_bid = round_down_tick(
            p_fair + self._effective_max_fair_overpay(p_fair) + ma_overpay_adjust,
            tick,
        )
        if guard:
            # Delta is cents/bp. Keep one tick after the assumed adverse spot move.
            stressed = p_fair - guard.adverse_bps * delta_bp / 100.0 - tick
            max_allowed_bid = min(max_allowed_bid, round_down_tick(stressed, tick))
            if self.entry_trace:
                self.entry_trace.cap = max_allowed_bid
            active = self.active_order
            if active and (active.outcome != side or active.price > max_allowed_bid + 1e-9):
                actions.extend(self._cancel_active("resting_edge_lost"))
                return actions
        if best_bid_peg > max_allowed_bid + 1e-9:
            if self._peg_breach_since_ns is None:
                self._peg_breach_since_ns = ts_ns
            confirm_ns = int(self.params.fair_breach_confirm_sec * 1e9)
            sustained = (
                confirm_ns <= 0
                or ts_ns - self._peg_breach_since_ns >= confirm_ns
            )
            if self.active_order is None or sustained:
                self.phase = WindowPhase.IDLE
                self._record_blocked("overpriced_vs_fair")
                actions.extend(self._cancel_active("overpriced_vs_fair"))
                return actions
            # Unconfirmed breach with a resting order: keep the order (and its
            # queue position) instead of churn-cancelling on the first tick.
            self.phase = WindowPhase.BUILDING
            return actions
        self._peg_breach_since_ns = None
        target_px = best_bid_peg

        # Pyramid Guard: cap add-higher chasing above dom_vwap + max_pyramid_cents
        if dom is not None and target_px > dom_vwap + self.params.max_pyramid_cents + 1e-9:
            self._record_blocked("pyramid_guard")
            actions.extend(self._cancel_active("pyramid_guard"))
            return actions

        order_size = min(self.effective_clip_shares, remaining_cap)
        if order_size < self.params.dust_shares:
            return actions
        if (
            self.params.dynamic_sizing_enabled
            and self.params.min_order_shares > 0.0
            and not resting_same_build
            and order_size < self.params.min_order_shares - 1e-9
        ):
            self._record_blocked("below_min_order_size")
            return actions

        if guard and self.active_order is None:
            since = ts_ns
            if previous and previous[:2] == (side, target_px):
                since = previous[2]
            self._build_candidate = (side, target_px, since)
            if ts_ns - since < guard.confirm_ms * 1_000_000:
                self._record_blocked("build_confirm")
                return actions

            if self.entry_trace:
                self.entry_trace.confirmed += 1
            if guard.route != "maker":
                limit = self.ioc_entry_limit(target_px, side_book.ask, p_fair)
                if limit is None or side_book.ask_size <= 0:
                    # AB5 consumes the first confirmation. The opt-in paper variant can
                    # re-evaluate an untradeable quote, but needs a fresh confirmation.
                    self._build_attempted = not guard.wait_for_liquidity
                    self.reset_build_confirmation()
                    self._record_blocked("ioc_unmarketable")
                    return actions
                # Latch before handing off to execution. Never retry a rejected/slow IOC.
                self._build_attempted = True
                self.phase = WindowPhase.BUILDING
                actions.append(PlaceTakerBuy(side, order_size, limit, OrderIntent.BUILD))
                return actions

        self.phase = WindowPhase.BUILDING
        actions.extend(
            self._reconcile_maker_order(
                outcome=side,
                price=target_px,
                size=order_size,
                intent=OrderIntent.BUILD,
                ts_ns=ts_ns,
            )
        )
        return actions

    # ------------------------------------------------------------------
    # Single-Level Best-Bid Peg & Lazy Requote Helpers
    # ------------------------------------------------------------------

    def reset_ioc_stop_confirmation(self) -> None:
        if self.params.entry_guard and self.params.entry_guard.route == "ioc_stop":
            self._hard_sl_seen_since_ns = None
            self._ioc_stop_last_ns = 0

    def _one_shot_stop(self, ts_ns: int, up: BookTop, dn: BookTop) -> list[Action]:
        """Paper only. Buy the opposite side once after a sustained loss, without chasing."""
        guard = self.params.entry_guard
        assert guard is not None
        if self._ioc_stop_attempted or self._is_taker_sl_inflight(ts_ns):
            return []
        opp = self.opposite_side
        qty = self.abs_net
        if opp is None or qty < self.params.min_order_shares:
            return []
        book = up if opp == "Up" else dn
        tick = self.params.tick_size
        cap = min(0.99, round_up_tick(book.ask + self.params.taker_slip_cap, tick))
        cost = self.dominant_vwap + self.total_fees / qty
        loss = cost + effective_taker_price(cap, self.params.taker_fee_theta) - 1
        if (
            not self.params.hard_sl_opp_price <= book.ask <= cap
            or book.ask * qty < self.params.tp_taker_min_notional_usdc
            or loss < self.params.hard_sl_loss_cents - 1e-9
        ):
            self.reset_ioc_stop_confirmation()
            return []
        if ts_ns - self._ioc_stop_last_ns > guard.max_feed_age_ms * 1_000_000:
            self.reset_ioc_stop_confirmation()
        self._ioc_stop_last_ns = ts_ns
        if self._hard_sl_seen_since_ns is None:
            self._hard_sl_seen_since_ns = ts_ns
        if ts_ns - self._hard_sl_seen_since_ns < self.params.hard_sl_confirm_sec * 1e9:
            return []
        self.phase = WindowPhase.HARD_SL
        self._ioc_stop_attempted = True
        return [PlaceTakerBuy(opp, qty, cap, OrderIntent.HARD_SL)]

    def ioc_entry_limit(self, bid: float, ask: float, fair: float) -> float | None:
        """Reserve one tick of model edge after fees, even at the limit."""
        tick = self.params.tick_size
        cap = round_down_tick(min(ask + tick, bid + 3 * tick, self.params.entry_max_price), tick)
        while cap >= ask - 1e-9:
            if effective_taker_price(cap, self.params.taker_fee_theta) + tick <= fair + 1e-9:
                return cap
            cap = round_down_tick(cap - tick, tick)
        return None

    def reset_build_confirmation(self) -> None:
        self._build_candidate = None

    def build_deadline_reason(self, ts_ns: int) -> str | None:
        guard = self.params.entry_guard
        if guard is None:
            return None
        if self.active_order and ts_ns - self.active_order.created_ns >= guard.ttl_ms * 1_000_000:
            return "build_ttl"
        # Start withdrawing before the entry cutoff, allowing time for a queued cancel.
        elapsed = self.params.max_entry_elapsed_sec(self.duration_sec)
        cutoff = self.window_start_ns + int(elapsed * 1e9)
        if ts_ns + guard.cancel_ms * 1_000_000 >= cutoff:
            return "build_cutoff_buffer"
        return None

    def _post_only_bid_peg(self, book: BookTop) -> float | None:
        tick = self.params.tick_size
        if book.bid <= 0.0 or book.ask <= tick:
            return None
        bid_px = round_down_tick(book.bid, tick)
        post_only_cap = round_down_tick(book.ask - tick, tick)
        px = min(bid_px, post_only_cap)
        if px < tick:
            return None
        return px

    def _reconcile_maker_order(
        self,
        outcome: Outcome,
        price: float,
        size: float,
        intent: OrderIntent,
        ts_ns: int,
    ) -> list[Action]:
        """Enforce single active maker order + Lazy Requote FIFO protection."""
        active = self.active_order
        if active is None:
            return [PlaceMakerBid(outcome=outcome, price=price, size=size, intent=intent)]

        if self._pending_cancel_id == active.client_order_id:
            return []

        if active.outcome != outcome or active.intent != intent:
            return [self._record_cancel(active, "intent_change")]

        # For hedge orders (TP_LOCK / SOFT_SL), resize if inventory changed materially
        if intent in (OrderIntent.TP_LOCK, OrderIntent.SOFT_SL):
            if abs(size - active.size) >= self.params.dust_shares:
                return [self._record_cancel(active, "hedge_resize")]

        max_drift = self.params.lazy_requote_max_ticks * self.params.tick_size + 1e-9
        age_sec = (ts_ns - active.created_ns) / 1e9

        if (
            abs(price - active.price) <= max_drift
            and age_sec < self.params.lazy_requote_max_age_sec
        ):
            return []

        reason = "stale_order" if age_sec >= self.params.lazy_requote_max_age_sec else "requote"
        return [self._record_cancel(active, reason)]

    # ------------------------------------------------------------------
    # Execution / Fill / Merge Feedback Hooks
    # ------------------------------------------------------------------

    def on_order_acked(
        self,
        client_order_id: str,
        outcome: Outcome,
        price: float,
        size: float,
        intent: OrderIntent,
        ts_ns: int,
    ) -> None:
        """Record an accepted (or submitted in-flight) maker bid."""
        if ts_ns > self._last_ts_ns:
            self._last_ts_ns = ts_ns
        if intent == OrderIntent.BUILD:
            self._build_attempted = True
            self._build_candidate = None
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

    def on_taker_submitted(self, client_order_id: str, ts_ns: int, shares: float = 0.0) -> None:
        """Record an in-flight IOC taker stop-loss order to prevent duplicate bursts."""
        ts_ns = self._monotonic_ts(ts_ns)
        self._pending_taker_sl_id = client_order_id
        self._pending_taker_sl_ns = ts_ns
        self._pending_taker_sl_remaining = max(0.0, shares)

    def clear_pending_cancel(self, client_order_id: str) -> None:
        """Release pending-cancel lock when a non-emergency cancel is deferred pre-accept."""
        if self._pending_cancel_id == client_order_id:
            self._pending_cancel_id = None

    def on_order_canceled(self, client_order_id: str | None = None) -> None:
        """Clear active or in-flight order state after cancel, reject, deny, or expiry."""
        if self.active_order is not None and (
            client_order_id is None or self.active_order.client_order_id == client_order_id
        ):
            self.active_order = None
        if client_order_id is None or self._pending_cancel_id == client_order_id:
            self._pending_cancel_id = None
        if client_order_id is None or self._pending_taker_sl_id == client_order_id:
            self._pending_taker_sl_id = None
            self._pending_taker_sl_remaining = 0.0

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
        """Update inventory, VWAP, fill counters, active order state, and flip count."""
        if qty <= 0.0:
            return

        ts_ns = self._monotonic_ts(ts_ns)
        prev_dom = self.dominant_side

        if outcome == "Up":
            self.up_shares += qty
            self.up_cost += qty * price
        else:
            self.dn_shares += qty
            self.dn_cost += qty * price

        self.freeze_sizing()

        self.total_fees += max(0.0, fee)
        if is_taker:
            self.taker_fills += 1
        else:
            self.maker_fills += 1

        if prev_dom is None or outcome == prev_dom:
            self.last_add_ns = ts_ns

        # Reconcile active maker order remaining quantity
        if self.active_order is not None and (
            client_order_id is None or self.active_order.client_order_id == client_order_id
        ):
            remaining = self.active_order.size - qty
            threshold = 1e-6 if self.params.entry_guard else max(
                1e-6, self.params.dust_shares * 0.1
            )
            if remaining <= threshold or (self.params.entry_guard and order_closed):
                self.active_order = None
                self._pending_cancel_id = None
            else:
                self.active_order.size = remaining

        if (client_order_id is not None and self._pending_taker_sl_id == client_order_id) or (
            is_taker and client_order_id is None
        ):
            had_tracked_shares = self._pending_taker_sl_remaining > 0.0
            if had_tracked_shares:
                self._pending_taker_sl_remaining = max(0.0, self._pending_taker_sl_remaining - qty)
            if order_closed or (
                had_tracked_shares
                and self.params.entry_guard is None
                and self._pending_taker_sl_remaining <= max(1e-6, self.params.dust_shares * 0.1)
            ):
                self._pending_taker_sl_id = None
                self._pending_taker_sl_remaining = 0.0

        # Track opening of a post-SL reversal entry from flat
        if prev_dom is None and self.sl_exits > 0 and self.dominant_side is not None:
            self.reversals_entered += 1

        # Detect completed opposite-side hedge (stop-loss vs take-profit lock)
        if prev_dom is not None and outcome != prev_dom:
            is_sl = (
                self._in_stop_loss
                or intent in (OrderIntent.SOFT_SL, OrderIntent.HARD_SL)
                or self.phase in (WindowPhase.SOFT_SL, WindowPhase.HARD_SL)
            )
            if is_sl and (intent == OrderIntent.SOFT_SL or (intent is None and not is_taker)):
                self.last_soft_sl_ns = ts_ns
            is_tp = (
                not is_sl
                and (
                    intent == OrderIntent.TP_LOCK
                    or self.phase == WindowPhase.TP_LOCKING
                )
            )
            if self.abs_net <= self.params.dust_shares or (
                self.dominant_side is not None and self.dominant_side != prev_dom
            ):
                if is_sl:
                    self.sl_exits += 1
                    self.flips += 1
                    self._in_stop_loss = False
                    self._hard_sl_latched = False
                    self._hard_sl_seen_since_ns = None
                    self._hard_sl_topup_attempts = 0
                elif is_tp:
                    self.tp_cycles += 1
                self.phase = WindowPhase.IDLE

        if self.dominant_side is None or self.dominant_side != self._ma_wall_touched_side:
            self._ma_wall_touched_side = None

    def on_merge_confirmed(self, merged_shares: float) -> None:
        """Confirm on-chain/relayer merge of matched Up+Down shares into USDC."""
        if merged_shares <= 0.0:
            return
        m = min(merged_shares, self.up_shares, self.dn_shares)
        if m <= 0.0:
            return

        up_vwap = self.up_cost / self.up_shares if self.up_shares > 0.0 else 0.0
        dn_vwap = self.dn_cost / self.dn_shares if self.dn_shares > 0.0 else 0.0

        self.up_shares -= m
        self.up_cost = max(0.0, self.up_cost - m * up_vwap)
        if self.up_shares <= 1e-9:
            self.up_shares = 0.0
            self.up_cost = 0.0

        self.dn_shares -= m
        self.dn_cost = max(0.0, self.dn_cost - m * dn_vwap)
        if self.dn_shares <= 1e-9:
            self.dn_shares = 0.0
            self.dn_cost = 0.0

        self.merged_shares += m
        self.pending_merge_shares = max(0.0, self.pending_merge_shares - m)
