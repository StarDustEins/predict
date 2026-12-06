"""Pure, deterministic, zero-IO Dual-Track MTF Trend + Settlement-Countdown Sniper state machine.

Production invariants:
- Strictly causal, zero I/O, 100% Buy-Only (never emits any SELL action).
- Inherits inventory, VWAP, dynamic sizing, and merge accounting from ``WindowStateMachine``.
- Track B (Settlement Countdown & 60s TWAP Lock-In Snipe): exploits lagging Polymarket quotes
  in the final countdown when realized 60s TWAP + trend-adjusted fair value clears dynamic
  Polymarket taker fees or maker EV thresholds.
- Track A (Trend-Aligned Dip Value Snipe): buys undervalued dips on the 15m/1h macro trend
  side during transient 1m/5m pullbacks while filtering out chop, opposing HTF MA walls, and
  toxic SpotShock falling knives.
- Extreme-Tail TP_LOCK + Merge: locks near-$1.00 profit early via notional-gated IOC sweep or
  zero-fee dust maker bid whenever the opposite side collapses to <= ``tp_dust_opp_price``.
"""

from __future__ import annotations

import math
from typing import Any

from poly_mm.config import StrategyParams
from poly_mm.ma_regime import MultiTimeframeMAEngine
from poly_mm.mtf_trend import (
    MultiTimeframeTrendEngine,
    MultiTimeframeTrendSnapshot,
    SettlementTiming,
    evaluate_settlement_timing,
    trend_adjusted_fair_prob_up,
)
from poly_mm.pricing import (
    SpotShockMonitor,
    SpotTwapTracker,
    VolEstimator,
    effective_taker_price,
    round_down_tick,
    round_up_tick,
)
from poly_mm.state_machine import (
    Action,
    BookTop,
    OrderIntent,
    Outcome,
    PlaceTakerBuy,
    WindowPhase,
    WindowStateMachine,
)


class SniperWindowStateMachine(WindowStateMachine):
    """Dual-track Positive-EV Buy-Only Sniper state machine for BTC 15m & 1h markets."""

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
        resolved_ma = (
            ma_engine if ma_engine is not None else MultiTimeframeMAEngine.from_params(params)
        )
        super().__init__(
            condition_id=condition_id,
            window_start_ns=window_start_ns,
            window_end_ns=window_end_ns,
            params=params,
            vol_estimator=vol_estimator,
            shock_monitor=shock_monitor,
            twap_tracker=twap_tracker,
            ma_engine=resolved_ma,
        )
        self.trend_engine = MultiTimeframeTrendEngine(
            ma_engine=resolved_ma,
            tf_weights=params.sniper_tf_weights_1m_5m_15m_1h,
        )

        # Sniper entry tracking & telemetry
        self.entries_filled: int = 0
        self.last_entry_ns: int = 0
        self.last_mtf_snapshot: MultiTimeframeTrendSnapshot | None = None
        self.last_timing: SettlementTiming | None = None
        self.last_p_model_up: float | None = None
        self.last_signal_track: str | None = None
        self.entries_by_track: dict[str, int] = {}

        # Internal order-intent & track attribution (ensures taker BUILD != stop-loss)
        self._active_order_track: str | None = None
        self._pending_taker_intent: OrderIntent | None = None
        self._pending_taker_track: str | None = None
        self._order_tracks: dict[str, str] = {}
        self._counted_entry_order_ids: set[str] = set()

    # ------------------------------------------------------------------
    # Shared Signal, Guard & Sizing Helpers
    # ------------------------------------------------------------------

    def _is_taker_inflight(self, ts_ns: int) -> bool:
        return self._is_taker_sl_inflight(ts_ns)

    def _compute_signals(
        self,
        ts_ns: int,
    ) -> tuple[SettlementTiming, float, float, MultiTimeframeTrendSnapshot]:
        timing = evaluate_settlement_timing(
            ts_ns,
            self.window_start_ns,
            self.window_end_ns,
            twap_window_sec=self.params.twap_window_sec,
        )
        base_p_up, _ = self._fair_probs(ts_ns)
        self.last_delta_cents_per_bp = self._delta_cents_per_bp(ts_ns)
        mtf_snap = self.trend_engine.snapshot(
            spot=self.last_spot,
            ts_ns=ts_ns,
            sigma_1m_bps=self.vol_estimator.sigma_1m_bps,
        )
        effective_macro_score = mtf_snap.macro_score if mtf_snap.macro_ready else 0.0
        p_model_up = trend_adjusted_fair_prob_up(
            base_p_up,
            effective_macro_score,
            timing.tau_sec,
            self.duration_sec,
            twap_window_sec=self.params.twap_window_sec,
            drift_z_scale=self.params.sniper_trend_drift_z_scale,
            max_prob_shift=self.params.sniper_max_trend_prob_shift,
        )
        p_model_dn = 1.0 - p_model_up
        self.last_mtf_snapshot = mtf_snap
        self.last_timing = timing
        self.last_p_model_up = p_model_up
        return (timing, p_model_up, p_model_dn, mtf_snap)

    def _has_adverse_spot_shock(self, outcome: Outcome, ts_ns: int) -> bool:
        if self.last_spot_ts_ns <= 0:
            return False
        dt_spot_ms = max(0.0, (ts_ns - self.last_spot_ts_ns) / 1e6)
        ret_500 = self.shock_monitor.ret_500ms_bps
        ret_1500 = self.shock_monitor.ret_1500ms_bps
        ret_3000 = self.shock_monitor.ret_3000ms_bps
        adverse_500 = -ret_500 if outcome == "Up" else ret_500
        adverse_1500 = -ret_1500 if outcome == "Up" else ret_1500
        adverse_3000 = -ret_3000 if outcome == "Up" else ret_3000

        if dt_spot_ms <= 500.0 and adverse_500 >= self.params.spot_shock_500ms_bps:
            return True
        if dt_spot_ms <= 1500.0 and adverse_1500 >= self.params.spot_shock_1500ms_bps:
            return True
        if (
            dt_spot_ms <= 3000.0
            and self.params.spot_shock_3000ms_bps > 0.0
            and adverse_3000 >= self.params.spot_shock_3000ms_bps
        ):
            return True
        return bool(
            dt_spot_ms <= 3000.0
            and self.params.activity_burst_ratio_cap > 0.0
            and self.shock_monitor.activity_burst_ratio >= self.params.activity_burst_ratio_cap
            and max(adverse_1500, adverse_3000) >= self.params.activity_burst_min_adverse_bps
        )

    def _htf_ev_discount(
        self,
        side: Outcome,
        timing: SettlementTiming,
        mtf_snap: MultiTimeframeTrendSnapshot,
    ) -> float:
        if not mtf_snap.macro_ready or not (timing.aligns_1h_close or timing.aligns_15m_close):
            return 0.0
        aligned = (side == "Up" and mtf_snap.macro_dir == 1) or (
            side == "Down" and mtf_snap.macro_dir == -1
        )
        return self.params.sniper_htf_boundary_ev_discount if aligned else 0.0

    def _compute_sniper_size(self, p_model: float, p_eff: float) -> float:
        """Compute EV-proportional fractional-Kelly clip size within remaining capacity."""
        ev = p_model - p_eff
        if ev <= 0.0 or p_eff >= 1.0 - 1e-9:
            return 0.0

        f_kelly = max(0.0, ev / max(1e-6, 1.0 - p_eff))
        scale = max(
            self.params.sniper_min_clip_scale,
            min(1.0, f_kelly / self.params.sniper_kelly_ref_fraction),
        )
        raw = self.effective_clip_shares * scale
        remaining_cap = max(0.0, self.effective_max_net_shares - self.abs_net)
        min_req = max(self.params.min_order_shares, self.params.dust_shares)
        if remaining_cap < min_req - 1e-9:
            return 0.0

        if self.params.dynamic_sizing_enabled:
            step = self.params.dynamic_share_step
            sized = round(math.floor((raw + 1e-9) / step) * step, 4)
        else:
            sized = round(raw, 2)

        sized = min(sized, remaining_cap)
        if self.params.min_order_shares > 0.0 and sized < self.params.min_order_shares - 1e-9:
            if (
                remaining_cap >= self.params.min_order_shares - 1e-9
                and self.params.min_order_shares <= self.effective_clip_shares + 1e-9
            ):
                sized = self.params.min_order_shares
            else:
                return 0.0

        if sized < self.params.dust_shares - 1e-9 or sized <= 0.0:
            return 0.0
        return round(sized, 2)

    def _valid_taker_ask(self, book: BookTop) -> float | None:
        """Validate book ask/bid finiteness & non-crossedness and return tick-aligned max_price."""
        if (
            not math.isfinite(book.ask)
            or not math.isfinite(book.bid)
            or book.bid < 0.0
            or not (0.0 < book.ask < 1.0)
        ):
            return None
        if book.bid > 0.0 and book.ask <= book.bid:
            return None
        max_px = min(0.99, round_up_tick(book.ask, self.params.tick_size))
        if not (0.0 < max_px < 1.0):
            return None
        return max_px

    def _post_only_target_bid(
        self,
        book: BookTop,
        p_target: float,
        min_price: float,
        max_price: float,
    ) -> float | None:
        tick = self.params.tick_size
        if (
            not math.isfinite(book.bid)
            or not math.isfinite(book.ask)
            or not math.isfinite(p_target)
            or book.bid <= 0.0
            or book.ask <= tick
            or book.ask >= 1.0
            or book.ask <= book.bid
        ):
            return None
        p_bid = min(round_down_tick(book.bid, tick), p_target)
        post_only_cap = round_down_tick(book.ask - tick, tick)
        p_bid = round_down_tick(min(p_bid, post_only_cap), tick)
        if p_bid < tick - 1e-9:
            return None
        if p_bid < min_price - 1e-9 or p_bid > max_price + 1e-9:
            return None
        return p_bid

    def pricing_snapshot(self) -> dict[str, Any]:
        """Return compact per-window pricing, MTF trend, timing, and sniper telemetry."""
        snap = super().pricing_snapshot()
        snap["strategy_type"] = "mtf_sniper"
        snap["p_model_up"] = (
            round(self.last_p_model_up, 4) if self.last_p_model_up is not None else None
        )
        snap["signal_track"] = self.last_signal_track
        snap["entries_filled"] = self.entries_filled
        snap["entries_by_track"] = dict(self.entries_by_track)
        snap["mtf_trend"] = (
            self.last_mtf_snapshot.to_dict() if self.last_mtf_snapshot is not None else None
        )
        snap["settlement_timing"] = (
            self.last_timing.to_dict() if self.last_timing is not None else None
        )
        return snap

    # ------------------------------------------------------------------
    # Spot-Tick Fast Path & Resting Order Protection
    # ------------------------------------------------------------------

    def on_spot_tick(
        self,
        spot_mid: float,
        ts_ns: int,
        book_up: BookTop | None = None,
        book_dn: BookTop | None = None,
    ) -> list[Action]:
        """Process a spot mid-price update with fast resting-order protection and snipe eval."""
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
            # Idempotent for identical (price, ts_ns) when shared with BuyOnlyFavoriteMMStrategy
            self.ma_engine.on_spot_tick(spot_mid, ts_ns)
        if self.params.sniper_enable_stop_loss:
            self._update_ma_wall_touch(ts_ns)
        t_rel = (ts_ns - self.window_start_ns) / 1e9
        self.shock_monitor.update(
            spot_mid,
            ts_ms,
            count_open_crosses=(t_rel >= self.params.min_open_sec),
        )

        timing = evaluate_settlement_timing(
            ts_ns,
            self.window_start_ns,
            self.window_end_ns,
            twap_window_sec=self.params.twap_window_sec,
        )
        self.last_timing = timing

        p_model_up: float | None = None
        p_model_dn: float | None = None
        if self.spot_open is not None:
            timing, p_model_up, p_model_dn, _ = self._compute_signals(ts_ns)

        # Fast-path resting BUILD order protection
        order = self.active_order
        if (
            order is not None
            and order.intent == OrderIntent.BUILD
            and self._pending_cancel_id != order.client_order_id
        ):
            if timing.tau_sec <= 0.0:
                self.phase = WindowPhase.EXPIRED
                return [self._record_cancel(order, "window_expired")]
            if self.params.cancel_on_move_enabled and self._has_adverse_spot_shock(
                order.outcome, ts_ns
            ):
                self.cancel_cooldown_until_ns = ts_ns + self.params.cancel_cooldown_ms * 1_000_000
                self.phase = WindowPhase.COOLDOWN
                return [self._record_cancel(order, "spot_shock_com")]
            if timing.tau_sec < self.params.sniper_settle_maker_min_tau_sec - 1e-9:
                return [self._record_cancel(order, "settlement_cutoff")]
            if p_model_up is not None and p_model_dn is not None:
                p_model_side = p_model_up if order.outcome == "Up" else p_model_dn
                if (p_model_side - order.price) < self.params.cancel_min_edge - 1e-9:
                    return [self._record_cancel(order, "ev_decay")]

        if book_up is None or book_dn is None:
            return []

        # Throttle redundant evaluation only when spot has not moved and <50ms elapsed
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
    # Dual-Track Positive-EV Decision Engine
    # ------------------------------------------------------------------

    def on_book_update(
        self,
        ts_ns: int,
        book_up: BookTop,
        book_dn: BookTop,
    ) -> list[Action]:
        """Evaluate window state and return strictly Buy-Only sniper actions."""
        ts_ns = self._monotonic_ts(ts_ns)
        return self._evaluate_book(ts_ns, book_up, book_dn)

    def _evaluate_tp_lock(
        self,
        *,
        ts_ns: int,
        timing: SettlementTiming,
        dom: Outcome,
        opp: Outcome,
        net_qty: float,
        dom_vwap: float,
        book_up: BookTop,
        book_dn: BookTop,
        actions: list[Action],
    ) -> bool:
        """Evaluate Priority 1 Extreme-Tail TP_LOCK (notional-gated IOC taker or dust maker)."""
        if net_qty <= self.params.dust_shares or timing.tau_sec < self.params.tp_min_tau_sec - 1e-9:
            return False

        opp_book = book_dn if opp == "Down" else book_up

        # 1a. Notional-gated IOC taker sweep (<= tp_taker_max_ask)
        tp_ask = self._valid_taker_ask(opp_book)
        if (
            self.params.tp_taker_max_ask > 0.0
            and tp_ask is not None
            and tp_ask <= self.params.tp_taker_max_ask + 1e-9
        ):
            taker_margin = 1.0 - (dom_vwap + tp_ask)
            if (
                taker_margin >= self.params.tp_dust_min_margin_cents - 1e-9
                and tp_ask * net_qty >= self.params.tp_taker_min_notional_usdc - 1e-9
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
                    not self._is_taker_inflight(ts_ns)
                    and safe_shares >= self.params.dust_shares
                    and tp_ask * safe_shares
                    >= self.params.tp_taker_min_notional_usdc - 1e-9
                ):
                    self.phase = WindowPhase.TP_LOCKING
                    self._in_stop_loss = False
                    self._pending_taker_track = None
                    actions.append(
                        PlaceTakerBuy(
                            outcome=opp,
                            shares=safe_shares,
                            max_price=tp_ask,
                            intent=OrderIntent.TP_LOCK,
                        )
                    )
                    return True
                if inflight_same_opp > 0.0 or self._is_taker_inflight(ts_ns):
                    self.phase = WindowPhase.TP_LOCKING
                    self._in_stop_loss = False
                    return True

        if self._is_taker_inflight(ts_ns):
            return False

        # 1b. Zero-fee Maker TP_LOCK (<= tp_dust_opp_price or <= tp_max_opp_price)
        opp_bid_peg = (
            self._post_only_bid_peg(opp_book)
            if (
                math.isfinite(opp_book.bid)
                and math.isfinite(opp_book.ask)
                and opp_book.ask > opp_book.bid
            )
            else None
        )
        if opp_bid_peg is not None:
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
                self._active_order_track = None
                actions.extend(
                    self._reconcile_maker_order(
                        outcome=opp,
                        price=opp_bid_peg,
                        size=net_qty,
                        intent=OrderIntent.TP_LOCK,
                        ts_ns=ts_ns,
                    )
                )
                return True

        return False

    def _evaluate_opt_in_stop_loss(
        self,
        *,
        ts_ns: int,
        dom: Outcome,
        opp: Outcome,
        net_qty: float,
        dom_vwap: float,
        p_up: float,
        p_dn: float,
        book_up: BookTop,
        book_dn: BookTop,
        actions: list[Action],
    ) -> bool:
        """Evaluate Priority 2 opt-in synthetic stop-loss when ``sniper_enable_stop_loss=True``."""
        if not self.params.sniper_enable_stop_loss:
            return False

        self._update_ma_wall_touch(ts_ns)
        opp_book = book_dn if opp == "Down" else book_up
        opp_fair = p_dn if opp == "Down" else p_up
        tick = self.params.tick_size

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

        # Stage 2 Hard SL (Taker IOC Buy-Opposite)
        if math.isfinite(opp_book.ask) and opp_book.ask > 0.0:
            eff_opp_ask = effective_taker_price(opp_book.ask, self.params.taker_fee_theta)
            hard_loss = eff_opp_ask + dom_vwap - 1.0
            if (
                hard_loss >= eff_hard_sl_loss_cents - 1e-9
                and opp_book.ask >= eff_hard_sl_opp_price - 1e-9
                and opp_fair >= self.params.hard_sl_fair_prob - 1e-9
            ):
                self.phase = WindowPhase.HARD_SL
                self._in_stop_loss = True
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
                if (
                    not self._is_taker_inflight(ts_ns)
                    and safe_shares >= self.params.dust_shares
                ):
                    max_px = min(
                        0.99,
                        round_up_tick(opp_book.ask + self.params.taker_slip_cap, tick),
                    )
                    self._pending_taker_track = None
                    actions.append(
                        PlaceTakerBuy(
                            outcome=opp,
                            shares=safe_shares,
                            max_price=max_px,
                            intent=OrderIntent.HARD_SL,
                        )
                    )
                return True

        if self._is_taker_inflight(ts_ns):
            return False

        # Stage 1 Soft SL (Maker Buy-Opposite)
        opp_bid_peg = (
            self._post_only_bid_peg(opp_book)
            if (
                math.isfinite(opp_book.bid)
                and math.isfinite(opp_book.ask)
                and opp_book.ask > opp_book.bid
            )
            else None
        )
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
                    return True

                clip_cap = self.effective_clip_shares * self.params.soft_sl_clip_multiple
                min_tail = (
                    max(self.params.dust_shares, self.params.min_order_shares)
                    if self.params.dynamic_sizing_enabled
                    else self.params.dust_shares
                )
                soft_size = (
                    net_qty
                    if net_qty - clip_cap < min_tail - 1e-9
                    else min(net_qty, clip_cap)
                )
                self._active_order_track = None
                actions.extend(
                    self._reconcile_maker_order(
                        outcome=opp,
                        price=opp_bid_peg,
                        size=soft_size,
                        intent=OrderIntent.SOFT_SL,
                        ts_ns=ts_ns,
                    )
                )
                return True

        return False

    def _evaluate_track_b_settle(
        self,
        *,
        ts_ns: int,
        timing: SettlementTiming,
        p_model_up: float,
        p_model_dn: float,
        mtf_snap: MultiTimeframeTrendSnapshot,
        dom: Outcome | None,
        book_up: BookTop,
        book_dn: BookTop,
        actions: list[Action],
    ) -> bool:
        """Evaluate Track B: Settlement Countdown & 60s TWAP Lock-In Snipe."""
        if not self.params.sniper_settle_enabled:
            return False
        if not (
            self.params.sniper_settle_min_tau_sec - 1e-9
            <= timing.tau_sec
            <= self.params.sniper_settle_max_tau_sec + 1e-9
        ):
            return False

        side: Outcome = "Up" if p_model_up >= 0.5 else "Down"
        if dom is not None and side != dom:
            self._record_blocked("sniper_no_opposite_build")
            return False

        p_side = p_model_up if side == "Up" else p_model_dn
        if p_side < self.params.sniper_settle_min_fair_prob - 1e-9:
            self._record_blocked("settle_low_fair_prob")
            return False

        signed_1m_bps = (
            mtf_snap.micro_return_1m_bps if side == "Up" else -mtf_snap.micro_return_1m_bps
        )
        if signed_1m_bps < -self.params.sniper_settle_max_adverse_1m_bps - 1e-9:
            self._record_blocked("settle_adverse_1m_mom")
            return False

        if self.params.spot_shock_pre_submit_guard and self._has_adverse_spot_shock(side, ts_ns):
            self._record_blocked("settle_spot_shock")
            return False

        book = book_up if side == "Up" else book_dn
        ev_discount = self._htf_ev_discount(side, timing, mtf_snap)
        eff_max_price = (
            min(self.params.sniper_settle_max_price, self.params.post_tp_max_price)
            if (dom is None and self.tp_cycles > 0)
            else self.params.sniper_settle_max_price
        )

        # Taker IOC first (catches lagging asks in the final countdown & 60s TWAP lock-in)
        taker_px = self._valid_taker_ask(book)
        if (
            self.params.sniper_allow_taker
            and taker_px is not None
            and self.params.sniper_settle_min_price - 1e-9 <= taker_px <= eff_max_price + 1e-9
        ):
            p_eff = effective_taker_price(taker_px, self.params.taker_fee_theta)
            ev_taker = p_side - p_eff
            min_taker_ev = max(0.005, self.params.sniper_settle_min_taker_ev - ev_discount)
            if ev_taker >= min_taker_ev - 1e-9:
                size = self._compute_sniper_size(p_side, p_eff)
                if size > 0.0:
                    if self.active_order is not None:
                        actions.extend(self._cancel_active("settle_taker_override"))
                        return True
                    self.phase = WindowPhase.BUILDING
                    self.last_signal_track = "sniper_settle_taker"
                    self._pending_taker_track = "sniper_settle_taker"
                    self.last_best_bid_peg = taker_px
                    actions.append(
                        PlaceTakerBuy(
                            outcome=side,
                            shares=size,
                            max_price=taker_px,
                            intent=OrderIntent.BUILD,
                        )
                    )
                    return True

        # Maker Post-Only second (only when enough time remains before settlement)
        if (
            self.params.sniper_allow_maker
            and timing.tau_sec >= self.params.sniper_settle_maker_min_tau_sec - 1e-9
        ):
            min_maker_ev = max(0.005, self.params.sniper_settle_min_maker_ev - ev_discount)
            p_target = round_down_tick(p_side - min_maker_ev, self.params.tick_size)
            p_bid = self._post_only_target_bid(
                book,
                p_target,
                self.params.sniper_settle_min_price,
                eff_max_price,
            )
            if p_bid is not None and (p_side - p_bid) >= min_maker_ev - 1e-9:
                size = self._compute_sniper_size(p_side, p_bid)
                if size > 0.0:
                    self.phase = WindowPhase.BUILDING
                    self.last_signal_track = "sniper_settle_maker"
                    self._active_order_track = "sniper_settle_maker"
                    self.last_best_bid_peg = p_bid
                    actions.extend(
                        self._reconcile_maker_order(
                            outcome=side,
                            price=p_bid,
                            size=size,
                            intent=OrderIntent.BUILD,
                            ts_ns=ts_ns,
                        )
                    )
                    return True

        self._record_blocked("settle_insufficient_ev")
        return False

    def _evaluate_track_a_dip(
        self,
        *,
        ts_ns: int,
        timing: SettlementTiming,
        p_model_up: float,
        p_model_dn: float,
        mtf_snap: MultiTimeframeTrendSnapshot,
        dom: Outcome | None,
        book_up: BookTop,
        book_dn: BookTop,
        actions: list[Action],
    ) -> bool:
        """Evaluate Track A: Trend-Aligned Dip Value Snipe."""
        if not self.params.sniper_dip_enabled:
            return False
        if timing.elapsed_sec < self.params.sniper_dip_min_open_sec - 1e-9:
            return False
        if timing.tau_sec < self.params.sniper_dip_min_tau_sec - 1e-9:
            return False

        if not mtf_snap.macro_ready:
            self._record_blocked("dip_macro_not_ready")
            return False
        if mtf_snap.is_chop:
            self._record_blocked("dip_chop")
            return False
        if abs(mtf_snap.macro_score) < self.params.sniper_macro_trend_min - 1e-9:
            self._record_blocked("dip_weak_macro")
            return False
        if mtf_snap.dip_side is None or mtf_snap.dip_z_score < self.params.sniper_dip_min_z - 1e-9:
            self._record_blocked("dip_no_pullback")
            return False

        side: Outcome = mtf_snap.dip_side
        if dom is not None and side != dom:
            self._record_blocked("sniper_no_opposite_build")
            return False

        # Respect opposing HTF MA wall block when configured
        if (
            self.ma_engine is not None
            and self.params.ma_wall_block_atr > 0.0
            and self.last_spot is not None
        ):
            ma_snap = self.ma_engine.snapshot(spot=self.last_spot, ts_ns=ts_ns)
            self.last_ma_snapshot = ma_snap
            if ma_snap.warm:
                opp_atr, _, _, _ = ma_snap.opposing_wall(side)
                if opp_atr is not None and opp_atr <= self.params.ma_wall_block_atr + 1e-9:
                    self._record_blocked("dip_ma_wall_blocked")
                    return False

        # Wait for flash-crash SpotShock to settle before catching a dip
        if self.params.spot_shock_pre_submit_guard and self._has_adverse_spot_shock(side, ts_ns):
            self._record_blocked("dip_spot_shock")
            return False

        p_side = p_model_up if side == "Up" else p_model_dn
        book = book_up if side == "Up" else book_dn
        ev_discount = self._htf_ev_discount(side, timing, mtf_snap)
        eff_max_price = (
            min(self.params.sniper_dip_max_price, self.params.post_tp_max_price)
            if (dom is None and self.tp_cycles > 0)
            else self.params.sniper_dip_max_price
        )

        # Taker IOC for deep panic mispricing
        taker_px = self._valid_taker_ask(book)
        if (
            self.params.sniper_allow_taker
            and taker_px is not None
            and self.params.sniper_dip_min_price - 1e-9 <= taker_px <= eff_max_price + 1e-9
        ):
            p_eff = effective_taker_price(taker_px, self.params.taker_fee_theta)
            ev_taker = p_side - p_eff
            min_taker_ev = max(0.005, self.params.sniper_dip_min_taker_ev - ev_discount)
            if ev_taker >= min_taker_ev - 1e-9:
                size = self._compute_sniper_size(p_side, p_eff)
                if size > 0.0:
                    if self.active_order is not None:
                        actions.extend(self._cancel_active("dip_taker_override"))
                        return True
                    self.phase = WindowPhase.BUILDING
                    self.last_signal_track = "sniper_dip_taker"
                    self._pending_taker_track = "sniper_dip_taker"
                    self.last_best_bid_peg = taker_px
                    actions.append(
                        PlaceTakerBuy(
                            outcome=side,
                            shares=size,
                            max_price=taker_px,
                            intent=OrderIntent.BUILD,
                        )
                    )
                    return True

        # Maker Post-Only passive value bid
        if self.params.sniper_allow_maker:
            min_maker_ev = max(0.005, self.params.sniper_dip_min_maker_ev - ev_discount)
            p_target = round_down_tick(p_side - min_maker_ev, self.params.tick_size)
            p_bid = self._post_only_target_bid(
                book,
                p_target,
                self.params.sniper_dip_min_price,
                eff_max_price,
            )
            if p_bid is not None and (p_side - p_bid) >= min_maker_ev - 1e-9:
                size = self._compute_sniper_size(p_side, p_bid)
                if size > 0.0:
                    self.phase = WindowPhase.BUILDING
                    self.last_signal_track = "sniper_dip_maker"
                    self._active_order_track = "sniper_dip_maker"
                    self.last_best_bid_peg = p_bid
                    actions.extend(
                        self._reconcile_maker_order(
                            outcome=side,
                            price=p_bid,
                            size=size,
                            intent=OrderIntent.BUILD,
                            ts_ns=ts_ns,
                        )
                    )
                    return True

        self._record_blocked("dip_insufficient_ev")
        return False

    def _evaluate_book(
        self,
        ts_ns: int,
        book_up: BookTop,
        book_dn: BookTop,
    ) -> list[Action]:
        actions: list[Action] = []

        if self.last_spot is not None:
            self._anchor_spot_open_if_needed(self.last_spot, ts_ns)

        # Always check if matched inventory can be merged into USDC
        merge_action = self._check_merge(ts_ns)
        if merge_action is not None:
            actions.append(merge_action)

        timing = evaluate_settlement_timing(
            ts_ns,
            self.window_start_ns,
            self.window_end_ns,
            twap_window_sec=self.params.twap_window_sec,
        )
        self.last_timing = timing

        # 1. Expired window
        if timing.tau_sec <= 0.0:
            self.phase = WindowPhase.EXPIRED
            actions.extend(self._cancel_active("window_expired"))
            return actions

        # 2. Pre-window guard
        if ts_ns < self.window_start_ns:
            self.phase = WindowPhase.IDLE
            self._record_blocked("pre_window")
            actions.extend(self._cancel_active("pre_window"))
            return actions

        # Cannot price without spot reference
        if self.last_spot is None or self.spot_open is None:
            return actions

        timing, p_model_up, p_model_dn, mtf_snap = self._compute_signals(ts_ns)
        dom = self.dominant_side
        opp = self.opposite_side
        net_qty = self.abs_net
        dom_vwap = self.dominant_vwap

        # Priority 1: Extreme-Tail TP_LOCK + Merge
        if dom is not None and opp is not None:
            if self._evaluate_tp_lock(
                ts_ns=ts_ns,
                timing=timing,
                dom=dom,
                opp=opp,
                net_qty=net_qty,
                dom_vwap=dom_vwap,
                book_up=book_up,
                book_dn=book_dn,
                actions=actions,
            ):
                return actions

            # Priority 2: Opt-in Synthetic Stop-Loss
            if self._evaluate_opt_in_stop_loss(
                ts_ns=ts_ns,
                dom=dom,
                opp=opp,
                net_qty=net_qty,
                dom_vwap=dom_vwap,
                p_up=p_model_up,
                p_dn=p_model_dn,
                book_up=book_up,
                book_dn=book_dn,
                actions=actions,
            ):
                return actions

        # Clear stale hedge orders if neither TP_LOCK nor SL is active
        if self.active_order is not None and self.active_order.intent in (
            OrderIntent.TP_LOCK,
            OrderIntent.SOFT_SL,
        ):
            self._in_stop_loss = False
            actions.extend(self._cancel_active("hedge_condition_cleared"))
            return actions
        self._in_stop_loss = False

        # Protect resting BUILD maker order on book updates as well
        active = self.active_order
        if (
            active is not None
            and active.intent == OrderIntent.BUILD
            and self._pending_cancel_id != active.client_order_id
        ):
            if timing.tau_sec < self.params.sniper_settle_maker_min_tau_sec - 1e-9:
                actions.extend(self._cancel_active("settlement_cutoff"))
                return actions
            p_model_ord = p_model_up if active.outcome == "Up" else p_model_dn
            if (p_model_ord - active.price) < self.params.cancel_min_edge - 1e-9:
                actions.extend(self._cancel_active("ev_decay"))
                return actions
            if self.params.cancel_on_move_enabled and self._has_adverse_spot_shock(
                active.outcome, ts_ns
            ):
                self.cancel_cooldown_until_ns = ts_ns + self.params.cancel_cooldown_ms * 1_000_000
                self.phase = WindowPhase.COOLDOWN
                actions.extend(self._cancel_active("spot_shock_com"))
                return actions

        # Priority 3: Entry gate checks
        if ts_ns < self.cancel_cooldown_until_ns:
            self.phase = WindowPhase.COOLDOWN
            self._record_blocked("cancel_cooldown")
            actions.extend(self._cancel_active("cancel_cooldown"))
            return actions

        if self._is_taker_inflight(ts_ns):
            self._record_blocked("taker_inflight")
            return actions

        # Post-TP cycle & re-entry discipline (when flat after TP_LOCK + Merge)
        if dom is None and self.tp_cycles > 0:
            if self.tp_cycles >= self.params.max_tp_cycles:
                self.phase = WindowPhase.IDLE
                self._record_blocked("max_tp_cycles")
                actions.extend(self._cancel_active("max_tp_cycles"))
                return actions
            if timing.tau_sec < self.params.post_tp_min_tau_sec - 1e-9:
                self.phase = WindowPhase.IDLE
                self._record_blocked("post_tp_guard")
                actions.extend(self._cancel_active("post_tp_guard"))
                return actions

        resting_partial_build = (
            self.active_order is not None
            and self.active_order.intent == OrderIntent.BUILD
            and self.active_order.client_order_id in self._counted_entry_order_ids
        )

        if self.entries_filled >= self.params.sniper_max_entries_per_window:
            if resting_partial_build:
                return actions
            self.phase = WindowPhase.IDLE
            self._record_blocked("max_entries_reached")
            actions.extend(self._cancel_active("max_entries_reached"))
            return actions

        min_req = max(self.params.min_order_shares, self.params.dust_shares)
        remaining_cap = max(0.0, self.effective_max_net_shares - net_qty)
        if remaining_cap < min_req - 1e-9:
            if resting_partial_build and remaining_cap >= self.params.dust_shares - 1e-9:
                return actions
            self.phase = WindowPhase.IDLE
            self._record_blocked("max_inventory")
            actions.extend(self._cancel_active("max_inventory"))
            return actions

        entry_cd_ns = int(self.params.sniper_entry_cooldown_sec * 1e9)
        if (
            self.last_entry_ns > 0
            and entry_cd_ns > 0
            and (ts_ns - self.last_entry_ns) < entry_cd_ns
        ):
            if resting_partial_build:
                return actions
            self.phase = WindowPhase.IDLE
            self._record_blocked("entry_cooldown")
            actions.extend(self._cancel_active("entry_cooldown"))
            return actions

        # Track B: Settlement Countdown & 60s TWAP Lock-In Snipe
        if self._evaluate_track_b_settle(
            ts_ns=ts_ns,
            timing=timing,
            p_model_up=p_model_up,
            p_model_dn=p_model_dn,
            mtf_snap=mtf_snap,
            dom=dom,
            book_up=book_up,
            book_dn=book_dn,
            actions=actions,
        ):
            return actions

        # Track A: Trend-Aligned Dip Value Snipe
        if self._evaluate_track_a_dip(
            ts_ns=ts_ns,
            timing=timing,
            p_model_up=p_model_up,
            p_model_dn=p_model_dn,
            mtf_snap=mtf_snap,
            dom=dom,
            book_up=book_up,
            book_dn=book_dn,
            actions=actions,
        ):
            return actions

        # Age out stale passive BUILD orders when no track currently re-affirms them
        if (
            self.active_order is not None
            and self.active_order.intent == OrderIntent.BUILD
            and (ts_ns - self.active_order.created_ns) / 1e9 >= self.params.lazy_requote_max_age_sec
        ):
            actions.extend(self._cancel_active("stale_order"))
            return actions

        if self.active_order is None:
            self.phase = WindowPhase.IDLE
        return actions

    # ------------------------------------------------------------------
    # Execution / Fill / Cancel Feedback Overrides (Taker BUILD Safe)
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
        super().on_order_acked(client_order_id, outcome, price, size, intent, ts_ns)
        if intent == OrderIntent.BUILD and self._active_order_track is not None:
            self._order_tracks[client_order_id] = self._active_order_track

    def on_taker_submitted(
        self,
        client_order_id: str,
        ts_ns: int,
        shares: float = 0.0,
        intent: OrderIntent | None = None,
    ) -> None:
        """Record an in-flight IOC taker order without misclassifying BUILD as stop-loss."""
        super().on_taker_submitted(client_order_id, ts_ns, shares=shares, intent=intent)
        self._pending_taker_intent = intent
        if intent == OrderIntent.BUILD and self._pending_taker_track is not None:
            self._order_tracks[client_order_id] = self._pending_taker_track
        if intent in (OrderIntent.BUILD, OrderIntent.TP_LOCK):
            self._in_stop_loss = False

    def on_order_canceled(self, client_order_id: str | None = None) -> None:
        """Clear canceled/rejected/expired order state without incrementing sl_exits."""
        if self.active_order is not None and (
            client_order_id is None or self.active_order.client_order_id == client_order_id
        ):
            self._active_order_track = None
        if client_order_id is None or self._pending_taker_sl_id == client_order_id:
            self._pending_taker_intent = None
            self._pending_taker_track = None
        if client_order_id is not None:
            self._order_tracks.pop(client_order_id, None)
        super().on_order_canceled(client_order_id)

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
        """Update sniper inventory, entry counters, and track telemetry safely."""
        if qty <= 0.0:
            return

        resolved_intent = intent
        if resolved_intent is None:
            if (
                is_taker
                and self._pending_taker_intent is not None
                and (client_order_id is None or self._pending_taker_sl_id == client_order_id)
            ):
                resolved_intent = self._pending_taker_intent
            elif (
                not is_taker
                and self.active_order is not None
                and (
                    client_order_id is None
                    or self.active_order.client_order_id == client_order_id
                )
            ):
                resolved_intent = self.active_order.intent
            elif self.dominant_side is None or outcome == self.dominant_side:
                resolved_intent = OrderIntent.BUILD

        prev_sl_exits = self.sl_exits
        prev_flips = self.flips

        track: str | None = None
        if resolved_intent == OrderIntent.BUILD:
            self._in_stop_loss = False
            if client_order_id is not None:
                track = self._order_tracks.get(client_order_id)
            if track is None:
                track = self._pending_taker_track if is_taker else self._active_order_track
            if track is None:
                track = self.last_signal_track or (
                    "sniper_taker" if is_taker else "sniper_maker"
                )

        super().on_fill(
            outcome=outcome,
            qty=qty,
            price=price,
            is_taker=is_taker,
            ts_ns=ts_ns,
            fee=fee,
            client_order_id=client_order_id,
            intent=resolved_intent,
            order_closed=order_closed,
        )

        if resolved_intent == OrderIntent.BUILD:
            # Guarantee taker/maker BUILD fills NEVER pollute stop-loss counters or state
            self.sl_exits = prev_sl_exits
            self.flips = prev_flips
            self._in_stop_loss = False

            count_entry = (
                client_order_id is None
                or client_order_id not in self._counted_entry_order_ids
            )
            if count_entry:
                if client_order_id is not None:
                    self._counted_entry_order_ids.add(client_order_id)
                self.entries_filled += 1
                if track is not None:
                    self.entries_by_track[track] = self.entries_by_track.get(track, 0) + 1
            self.last_entry_ns = self._monotonic_ts(ts_ns)

        if self._pending_taker_sl_id is None:
            self._pending_taker_intent = None
            self._pending_taker_track = None
        if self.active_order is None:
            self._active_order_track = None
        if client_order_id is not None and order_closed:
            self._order_tracks.pop(client_order_id, None)


__all__ = ["SniperWindowStateMachine"]
