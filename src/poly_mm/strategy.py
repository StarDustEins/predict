"""NautilusTrader 2.0 Buy-Only Favorite-Side Market Making strategy."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from nautilus_trader.adapters.polymarket import POLYMARKET_VENUE
from nautilus_trader.common import TimeEvent
from nautilus_trader.model import (
    BinaryOption,
    ClientOrderId,
    InstrumentClose,
    InstrumentCloseType,
    InstrumentId,
    LiquiditySide,
    OrderCanceled,
    OrderDenied,
    OrderExpired,
    OrderFilled,
    OrderPendingCancel,
    OrderRejected,
    OrderSide,
    Price,
    Quantity,
    QuoteTick,
    TimeInForce,
)
from nautilus_trader.trading import Strategy

from poly_mm.config import BuyOnlyMMConfig, StrategyParams
from poly_mm.pricing import RollingSubsampledVolEstimator, SpotTwapTracker
from poly_mm.state_machine import (
    Action,
    BookTop,
    CancelOrder,
    OrderIntent,
    Outcome,
    PlaceMakerBid,
    PlaceTakerBuy,
    RequestMerge,
    WindowPhase,
    WindowStateMachine,
)

_SYMBOL_ALIASES: dict[str, tuple[str, ...]] = {
    "BTC": ("btc", "bitcoin"),
    "ETH": ("eth", "ethereum"),
    "SOL": ("sol", "solana"),
    "XRP": ("xrp", "ripple"),
    "DOGE": ("doge", "dogecoin"),
}


@dataclass
class _WindowContext:
    """Runtime binding between a Polymarket Up/Down instrument pair and its state machine."""

    condition_id: str
    up_instrument_id: InstrumentId
    down_instrument_id: InstrumentId
    sm: WindowStateMachine
    book_up: BookTop | None = None
    book_dn: BookTop | None = None
    resolved_winner: Outcome | None = None


class BuyOnlyFavoriteMMStrategy(Strategy):
    """NautilusTrader 2.0 Buy-Only Favorite-Side Market Making strategy.

    Subscribes to Binance spot quotes for sub-millisecond Cancel-on-Move protection
    and Polymarket Up/Down BinaryOption quotes for single-level best-bid pegging,
    buy-opposite TP_LOCK, and two-stage synthetic stop-loss. Never submits SELL orders.
    """

    config: BuyOnlyMMConfig

    def __init__(self, config: BuyOnlyMMConfig) -> None:
        super().__init__(config)
        self.params: StrategyParams = config.params
        self._vol_estimator = RollingSubsampledVolEstimator(
            default_sigma_1m_bps=self.params.default_sigma_1m_bps,
            lookback_sec=self.params.vol_lookback_sec,
            sample_sec=self.params.vol_sample_sec,
            iv_scale=self.params.vol_iv_scale,
            min_sigma_1m_bps=self.params.min_sigma_1m_bps,
            max_sigma_1m_bps=self.params.max_sigma_1m_bps,
        )
        self._spot_twap = SpotTwapTracker(window_sec=max(1.0, self.params.twap_window_sec))
        self._windows: dict[str, _WindowContext] = {}
        self._inst_to_window: dict[InstrumentId, tuple[str, Outcome]] = {}
        self._order_to_window: dict[str, tuple[str, OrderIntent]] = {}
        self._pending_cancel_cids: set[str] = set()
        self._cancel_reasons: dict[str, str] = {}
        self._pending_instruments: dict[str, dict[Outcome, BinaryOption]] = {}
        self._last_spot_mid: float | None = None
        self._monotonic_ts_ns: int = 0
        self._orders_submitted: int = 0
        self._rejected_post_only_count: int = 0
        self._stopping: bool = False
        self._archived_maker_fills: int = 0
        self._archived_taker_fills: int = 0
        self._archived_merges_requested: int = 0
        self._archived_merged_shares: float = 0.0
        self._archived_total_fees: float = 0.0
        self._archived_cancels_by_reason: dict[str, int] = {}
        self._archived_blocked_by_reason: dict[str, int] = {}
        self._archived_windows: deque[tuple[str, dict[str, Any]]] = deque(maxlen=32)

    def _update_shared_spot_trackers(self, mid: float, ts_ns: int) -> None:
        """Continuously warm strategy-level 60s TWAP and 15s/15m vol estimators."""
        self._last_spot_mid = mid
        ts_ms = ts_ns // 1_000_000
        if self.params.twap_window_sec > 0.0:
            self._spot_twap.update(mid, ts_ms)
        self._vol_estimator.update(mid, ts_ms)

    def _now_ns(self, fallback_ts_ns: int = 0) -> int:
        """Return a single strictly monotonic timestamp across all venues.

        Uses ``self.clock.timestamp_ns()`` inside ``LiveNode`` and ``BacktestEngine``
        so cross-venue exchange clock skew (Binance vs Polymarket ``ts_event``) can
        never cause time to jump backwards. Falls back to ``fallback_ts_ns`` in
        unregistered unit tests or before the kernel clock advances past 0.
        """
        clock_ts = 0
        if self.is_running or self.is_ready:
            try:
                clock_ts = self.clock.timestamp_ns()
            except RuntimeError:
                clock_ts = 0
        candidate = clock_ts if clock_ts > 0 else fallback_ts_ns
        if candidate > self._monotonic_ts_ns:
            self._monotonic_ts_ns = candidate
        return self._monotonic_ts_ns

    def _safe_unsubscribe_quotes(self, instrument_id: InstrumentId) -> None:
        """Unsubscribe quote stream for expired instruments; ignore unregistered errors."""
        try:
            self.unsubscribe_quotes(instrument_id)
        except RuntimeError:
            pass

    def _safe_subscribe_instrument_close(self, instrument_id: InstrumentId) -> None:
        """Subscribe to native Polymarket resolution events; ignore unregistered errors."""
        try:
            self.subscribe_instrument_close(instrument_id)
        except RuntimeError:
            pass

    def _safe_unsubscribe_instrument_close(self, instrument_id: InstrumentId) -> None:
        """Unsubscribe instrument close stream; ignore unregistered errors."""
        try:
            self.unsubscribe_instrument_close(instrument_id)
        except RuntimeError:
            pass

    def _safe_cancel_all_orders(self, instrument_id: InstrumentId) -> None:
        """Cancel all resting orders on an instrument; ignore unregistered errors."""
        try:
            self.cancel_all_orders(instrument_id)
        except RuntimeError:
            pass

    def _prune_order_map_for_window(self, condition_id: str) -> None:
        stale_cids = [
            cid for cid, meta in self._order_to_window.items() if meta[0] == condition_id
        ]
        for cid in stale_cids:
            self._order_to_window.pop(cid, None)
            self._pending_cancel_cids.discard(cid)
            self._cancel_reasons.pop(cid, None)

    def _prune_pending_instruments(self, now_ns: int) -> None:
        if now_ns <= 0 or not self._pending_instruments:
            return
        stale_conds = [
            cid
            for cid, pair in self._pending_instruments.items()
            if all(inst.expiration_ns <= now_ns for inst in pair.values())
        ]
        for cid in stale_conds:
            self._pending_instruments.pop(cid, None)

    def _summarize_window(self, sm: WindowStateMachine) -> dict[str, Any]:
        snap = sm.pricing_snapshot()
        return {
            "phase": sm.phase.value,
            "up_shares": sm.up_shares,
            "dn_shares": sm.dn_shares,
            "net_shares": sm.net_shares,
            "matched_shares": sm.matched_shares,
            "merged_shares": sm.merged_shares,
            "dominant_side": sm.dominant_side,
            "dominant_vwap": sm.dominant_vwap,
            "flips": sm.flips,
            "tp_cycles": sm.tp_cycles,
            "open_crosses": sm.shock_monitor.open_crosses,
            "maker_fills": sm.maker_fills,
            "taker_fills": sm.taker_fills,
            "merge_requests": sm.merge_requests,
            "total_fees": sm.total_fees,
            "spot_twap_open": snap["spot_twap_open"],
            "sigma_1m_bps": snap["sigma_1m_bps"],
            "p_twap_bs_up": snap["p_twap_bs_up"],
            "best_bid_peg": snap["best_bid_peg"],
            "delta_cents_per_bp": snap["delta_cents_per_bp"],
            "blocked_by_reason": dict(sm.blocked_by_reason),
        }

    def _on_window_expiring(self, ctx: _WindowContext, now_ns: int) -> None:
        """Lifecycle hook called right before an expired window is unsubscribed and pruned."""

    def _prune_expired_windows(self, now_ns: int, *, grace_ns: int = 5_000_000_000) -> None:
        """Unsubscribe and release expired windows to keep 24/7 memory flat."""
        self._prune_pending_instruments(now_ns)
        if now_ns <= 0 or not self._windows:
            return
        expired = [
            ctx
            for ctx in self._windows.values()
            if now_ns >= ctx.sm.window_end_ns + grace_ns
        ]
        for ctx in expired:
            cid = ctx.condition_id
            sm = ctx.sm
            sm.phase = WindowPhase.EXPIRED
            self._on_window_expiring(ctx, now_ns)
            self._safe_cancel_all_orders(ctx.up_instrument_id)
            self._safe_cancel_all_orders(ctx.down_instrument_id)
            self._archived_maker_fills += sm.maker_fills
            self._archived_taker_fills += sm.taker_fills
            self._archived_merges_requested += sm.merge_requests
            self._archived_merged_shares += sm.merged_shares
            self._archived_total_fees += sm.total_fees
            for reason, count in sm.cancels_by_reason.items():
                self._archived_cancels_by_reason[reason] = (
                    self._archived_cancels_by_reason.get(reason, 0) + count
                )
            for reason, count in sm.blocked_by_reason.items():
                self._archived_blocked_by_reason[reason] = (
                    self._archived_blocked_by_reason.get(reason, 0) + count
                )
            self._archived_windows.append((cid, self._summarize_window(sm)))

            self._safe_unsubscribe_quotes(ctx.up_instrument_id)
            self._safe_unsubscribe_quotes(ctx.down_instrument_id)
            self._safe_unsubscribe_instrument_close(ctx.up_instrument_id)
            self._safe_unsubscribe_instrument_close(ctx.down_instrument_id)
            self._windows.pop(cid, None)
            self._inst_to_window.pop(ctx.up_instrument_id, None)
            self._inst_to_window.pop(ctx.down_instrument_id, None)
            self._pending_instruments.pop(cid, None)
            self._prune_order_map_for_window(cid)

    # ------------------------------------------------------------------
    # Lifecycle Hooks
    # ------------------------------------------------------------------

    def on_start(self) -> None:
        """Subscribe to spot feed, native housekeeping timer, and Polymarket windows."""
        self._stopping = False
        self.subscribe_quotes(self.config.spot_instrument_id)
        self.clock.set_timer(
            name="window_housekeeping",
            interval=timedelta(seconds=5),
        )

        if self.config.up_instrument_id is not None and self.config.down_instrument_id is not None:
            up_id = self.config.up_instrument_id
            dn_id = self.config.down_instrument_id
            up_inst = self.cache.instrument(up_id)

            cond_id = self.config.condition_id
            if cond_id is None:
                cond_id = (
                    self._extract_condition_id(up_inst)
                    if isinstance(up_inst, BinaryOption)
                    else f"{up_id.symbol.value}:{dn_id.symbol.value}"
                )

            start_ns, end_ns = self._resolve_window_bounds(up_inst)
            self._register_window(
                condition_id=cond_id,
                up_instrument_id=up_id,
                down_instrument_id=dn_id,
                window_start_ns=start_ns,
                window_end_ns=end_ns,
            )
        else:
            self.subscribe_instruments(POLYMARKET_VENUE)
            for inst in self.cache.instruments(venue=POLYMARKET_VENUE):
                self.on_instrument(inst)

    def on_stop(self) -> None:
        """Cancel all open Polymarket orders cleanly across every active window."""
        self._stopping = True
        for ctx in self._windows.values():
            self._safe_cancel_all_orders(ctx.up_instrument_id)
            self._safe_cancel_all_orders(ctx.down_instrument_id)

    def on_time_event(self, event: TimeEvent) -> None:
        """Handle native NautilusTrader periodic housekeeping timers."""
        if event.name == "window_housekeeping":
            self._prune_expired_windows(self._now_ns(event.ts_event))

    def on_instrument_close(self, close: InstrumentClose) -> None:
        """Consume native Polymarket resolution events (``resolve_poll_enabled=True``)."""
        mapping = self._inst_to_window.get(close.instrument_id)
        if mapping is None:
            return
        cond_id, outcome = mapping
        ctx = self._windows.get(cond_id)
        if ctx is None:
            return
        close_px = close.close_price.as_double()
        if close_px >= 0.5:
            ctx.resolved_winner = outcome
        else:
            ctx.resolved_winner = "Down" if outcome == "Up" else "Up"
        if close.close_type in (
            InstrumentCloseType.CONTRACT_EXPIRED,
            InstrumentCloseType.SETTLEMENT,
        ):
            ctx.sm.phase = WindowPhase.EXPIRED
            self._safe_cancel_all_orders(ctx.up_instrument_id)
            self._safe_cancel_all_orders(ctx.down_instrument_id)

    # ------------------------------------------------------------------
    # Instrument Discovery & Window Registration
    # ------------------------------------------------------------------

    def on_instrument(self, instrument: Any) -> None:
        """Discover and pair rolling Polymarket Up/Down BinaryOption instruments."""
        if not isinstance(instrument, BinaryOption):
            return
        if instrument.id.venue != POLYMARKET_VENUE:
            return
        if not self._matches_symbol(instrument):
            return

        outcome = self._normalize_outcome(instrument.outcome)
        if outcome is None:
            return

        cond_id = self._extract_condition_id(instrument)
        if cond_id in self._windows:
            return

        pair = self._pending_instruments.setdefault(cond_id, {})
        pair[outcome] = instrument

        if "Up" in pair and "Down" in pair:
            up_inst = pair["Up"]
            dn_inst = pair["Down"]
            del self._pending_instruments[cond_id]

            duration_ns = int(self.params.interval_mins * 60 * 1_000_000_000)
            end_ns = up_inst.expiration_ns
            start_ns = max(up_inst.activation_ns, end_ns - duration_ns)

            # Ignore expired or far-future (+24h) markets pushed by subscribe_new_markets
            now_ns = self._now_ns()
            self._prune_pending_instruments(now_ns)
            if now_ns > 0:
                max_horizon_ns = max(3600 * 1_000_000_000, 6 * duration_ns)
                if end_ns <= now_ns or start_ns > now_ns + max_horizon_ns:
                    return

            self._register_window(
                condition_id=cond_id,
                up_instrument_id=up_inst.id,
                down_instrument_id=dn_inst.id,
                window_start_ns=start_ns,
                window_end_ns=end_ns,
            )

    def _register_window(
        self,
        condition_id: str,
        up_instrument_id: InstrumentId,
        down_instrument_id: InstrumentId,
        window_start_ns: int,
        window_end_ns: int,
    ) -> _WindowContext:
        if condition_id in self._windows:
            return self._windows[condition_id]

        sm = WindowStateMachine(
            condition_id=condition_id,
            window_start_ns=window_start_ns,
            window_end_ns=window_end_ns,
            params=self.params,
            vol_estimator=self._vol_estimator,
            twap_tracker=self._spot_twap,
        )
        now_ns = self._now_ns()
        if now_ns >= window_start_ns and self._last_spot_mid is not None:
            anchor: float | None = None
            if self.params.twap_window_sec > 0.0:
                anchor = self._spot_twap.twap(
                    end_ms=window_start_ns // 1_000_000,
                    window_sec=self.params.twap_window_sec,
                )
                if anchor is None:
                    anchor = self._spot_twap.twap(window_sec=self.params.twap_window_sec)
            sm.set_spot_open(anchor if anchor is not None else self._last_spot_mid)
        ctx = _WindowContext(
            condition_id=condition_id,
            up_instrument_id=up_instrument_id,
            down_instrument_id=down_instrument_id,
            sm=sm,
        )
        self._windows[condition_id] = ctx
        self._inst_to_window[up_instrument_id] = (condition_id, "Up")
        self._inst_to_window[down_instrument_id] = (condition_id, "Down")

        self.subscribe_quotes(up_instrument_id)
        self.subscribe_quotes(down_instrument_id)
        self._safe_subscribe_instrument_close(up_instrument_id)
        self._safe_subscribe_instrument_close(down_instrument_id)
        return ctx

    def _resolve_window_bounds(self, inst: Any) -> tuple[int, int]:
        duration_ns = int(self.params.interval_mins * 60 * 1_000_000_000)
        start_ns = self.config.window_start_ns
        end_ns = self.config.window_end_ns

        if isinstance(inst, BinaryOption):
            if end_ns is None:
                end_ns = inst.expiration_ns
            if start_ns is None:
                start_ns = max(inst.activation_ns, end_ns - duration_ns)

        if start_ns is None or end_ns is None:
            now_ns = self._now_ns()
            if start_ns is None:
                start_ns = now_ns
            if end_ns is None:
                end_ns = start_ns + duration_ns

        return (start_ns, end_ns)

    @staticmethod
    def _normalize_outcome(outcome: str | None) -> Outcome | None:
        if not outcome:
            return None
        low = outcome.strip().lower()
        if low == "up":
            return "Up"
        if low == "down":
            return "Down"
        return None

    @staticmethod
    def _extract_condition_id(instrument: BinaryOption) -> str:
        info = instrument.info
        if isinstance(info, dict):
            for key in ("condition_id", "conditionId"):
                val = info.get(key)
                if isinstance(val, str) and val:
                    return val
        sym_val = instrument.id.symbol.value
        if "-" in sym_val:
            return sym_val.split("-", 1)[0]
        return f"{instrument.activation_ns}_{instrument.expiration_ns}"

    def _matches_symbol(self, instrument: BinaryOption) -> bool:
        target = self.params.symbol.upper()
        aliases = _SYMBOL_ALIASES.get(target, (target.lower(),))

        text_parts: list[str] = []
        if instrument.description:
            text_parts.append(instrument.description.lower())
        if isinstance(instrument.info, dict):
            for key in ("question", "market_slug", "slug", "event_slug", "title"):
                val = instrument.info.get(key)
                if isinstance(val, str) and val:
                    text_parts.append(val.lower())

        # If no descriptive metadata is present (e.g., synthetic test instruments), accept
        if not text_parts:
            return True

        haystack = " ".join(text_parts)
        if not any(alias in haystack for alias in aliases):
            return False

        # When slug metadata is present, enforce matching horizon (e.g. -5m-, -15m-, -1h-)
        if isinstance(instrument.info, dict):
            slug = str(
                instrument.info.get("market_slug")
                or instrument.info.get("slug")
                or instrument.info.get("event_slug")
                or ""
            ).lower()
            if slug and "updown-" in slug:
                tf_tag = (
                    f"-{self.params.interval_mins // 60}h-"
                    if self.params.interval_mins >= 60 and self.params.interval_mins % 60 == 0
                    else f"-{self.params.interval_mins}m-"
                )
                if tf_tag not in slug:
                    return False

        return True

    # ------------------------------------------------------------------
    # Market Data Callbacks
    # ------------------------------------------------------------------

    def on_quote(self, quote: QuoteTick) -> None:
        """Route spot ticks (fast Cancel-on-Move path) and Polymarket book quotes."""
        if self._stopping:
            return

        ts_ns = self._now_ns(quote.ts_event)

        if quote.instrument_id == self.config.spot_instrument_id:
            mid = 0.5 * (quote.bid_price.as_double() + quote.ask_price.as_double())
            if mid <= 0.0:
                return
            self._update_shared_spot_trackers(mid, ts_ns)
            for ctx in self._windows.values():
                if ctx.sm.phase == WindowPhase.EXPIRED:
                    continue
                actions = ctx.sm.on_spot_tick(mid, ts_ns, ctx.book_up, ctx.book_dn)
                if actions:
                    self._execute_actions(ctx, actions, ts_ns)
            return

        mapping = self._inst_to_window.get(quote.instrument_id)
        if mapping is None:
            return

        cond_id, outcome = mapping
        ctx = self._windows.get(cond_id)
        if ctx is None:
            return
        top = BookTop(
            bid=quote.bid_price.as_double(),
            ask=quote.ask_price.as_double(),
            bid_size=quote.bid_size.as_double(),
            ask_size=quote.ask_size.as_double(),
        )
        if outcome == "Up":
            ctx.book_up = top
        else:
            ctx.book_dn = top

        if ctx.book_up is not None and ctx.book_dn is not None:
            actions = ctx.sm.on_book_update(ts_ns, ctx.book_up, ctx.book_dn)
            if actions:
                self._execute_actions(ctx, actions, ts_ns)

    # ------------------------------------------------------------------
    # Order Execution
    # ------------------------------------------------------------------

    def _handle_merge_request(
        self,
        condition_id: str,
        matched_shares: float,
        ts_ns: int,
    ) -> None:
        """Dispatch a merge request (overridable for simulated merges in paper mode)."""
        _ = ts_ns
        if self.config.merge_callback is not None:
            self.config.merge_callback(condition_id, matched_shares)

    def _execute_actions(self, ctx: _WindowContext, actions: list[Action], ts_ns: int) -> None:
        for action in actions:
            if isinstance(action, CancelOrder):
                self._pending_cancel_cids.add(action.client_order_id)
                self._cancel_reasons[action.client_order_id] = action.reason
                self.cancel_order(ClientOrderId(action.client_order_id))

            elif isinstance(action, PlaceMakerBid):
                inst_id = (
                    ctx.up_instrument_id if action.outcome == "Up" else ctx.down_instrument_id
                )
                px = self._make_price(inst_id, action.price)
                qty = self._make_qty(inst_id, action.size)
                order = self.order_factory.limit(
                    instrument_id=inst_id,
                    order_side=OrderSide.BUY,
                    quantity=qty,
                    price=px,
                    time_in_force=TimeInForce.GTC,
                    post_only=True,
                    tags=[action.intent.value],
                )
                cid = order.client_order_id.value
                self._order_to_window[cid] = (ctx.condition_id, action.intent)
                ctx.sm.on_order_acked(
                    client_order_id=cid,
                    outcome=action.outcome,
                    price=px.as_double(),
                    size=qty.as_double(),
                    intent=action.intent,
                    ts_ns=ts_ns,
                )
                self._orders_submitted += 1
                self.submit_order(order)

            elif isinstance(action, PlaceTakerBuy):
                inst_id = (
                    ctx.up_instrument_id if action.outcome == "Up" else ctx.down_instrument_id
                )
                px = self._make_price(inst_id, action.max_price)
                qty = self._make_qty(inst_id, action.shares)
                order = self.order_factory.limit(
                    instrument_id=inst_id,
                    order_side=OrderSide.BUY,
                    quantity=qty,
                    price=px,
                    time_in_force=TimeInForce.IOC,
                    post_only=False,
                    tags=[action.intent.value],
                )
                cid = order.client_order_id.value
                self._order_to_window[cid] = (ctx.condition_id, action.intent)
                ctx.sm.on_taker_submitted(cid, ts_ns)
                self._orders_submitted += 1
                self.submit_order(order)

            elif isinstance(action, RequestMerge):
                self._handle_merge_request(action.condition_id, action.matched_shares, ts_ns)

    def _make_price(self, instrument_id: InstrumentId, value: float) -> Price:
        inst = self.cache.instrument(instrument_id)
        if inst is not None:
            return inst.make_price(value)
        return Price(value, 2)

    def _make_qty(self, instrument_id: InstrumentId, value: float) -> Quantity:
        inst = self.cache.instrument(instrument_id)
        if inst is not None:
            return inst.make_qty(value)
        return Quantity(value, 2)

    # ------------------------------------------------------------------
    # Order Event Callbacks
    # ------------------------------------------------------------------

    def on_order_filled(self, event: OrderFilled) -> None:
        """Update window state machine on maker or taker fill and trigger merge if ready."""
        cid = event.client_order_id.value
        order_meta = self._order_to_window.get(cid)
        inst_meta = self._inst_to_window.get(event.instrument_id)

        if inst_meta is None:
            return

        cond_id, outcome = inst_meta
        intent = order_meta[1] if order_meta is not None else None
        ctx = self._windows.get(cond_id)
        if ctx is None:
            return

        is_taker = event.liquidity_side == LiquiditySide.TAKER
        fee = event.commission.as_double() if event.commission is not None else 0.0
        ts_ns = self._now_ns(event.ts_event)

        ctx.sm.on_fill(
            outcome=outcome,
            qty=event.last_qty.as_double(),
            price=event.last_px.as_double(),
            is_taker=is_taker,
            ts_ns=ts_ns,
            fee=fee,
            client_order_id=cid,
            intent=intent,
        )

        # Clean order tracking once active order is fully filled
        if ctx.sm.active_order is None or ctx.sm.active_order.client_order_id != cid:
            self._order_to_window.pop(cid, None)
            self._pending_cancel_cids.discard(cid)
            self._cancel_reasons.pop(cid, None)

        merge_action = ctx.sm.check_merge(ts_ns)
        if merge_action is not None:
            self._execute_actions(ctx, [merge_action], ts_ns)

    def on_order_pending_cancel(self, event: OrderPendingCancel) -> None:
        """Track native in-flight cancel state for adverse-fill telemetry."""
        self._pending_cancel_cids.add(event.client_order_id.value)

    def on_order_canceled(self, event: OrderCanceled) -> None:
        """Clear canceled order state and immediately re-evaluate if not in cooldown."""
        cid = event.client_order_id.value
        ctx = self._clear_order_state(cid, event.instrument_id)
        if (
            ctx is not None
            and not self._stopping
            and ctx.book_up is not None
            and ctx.book_dn is not None
            and ctx.sm.phase not in (WindowPhase.COOLDOWN, WindowPhase.EXPIRED)
        ):
            ts_ns = self._now_ns(event.ts_event)
            actions = ctx.sm.on_book_update(ts_ns, ctx.book_up, ctx.book_dn)
            if actions:
                self._execute_actions(ctx, actions, ts_ns)

    def on_order_rejected(self, event: OrderRejected) -> None:
        """Cleanly clear rejected order (including post-only rejections) without tight-looping."""
        cid = event.client_order_id.value
        if event.due_post_only:
            self._rejected_post_only_count += 1
        self._clear_order_state(cid, event.instrument_id)

    def on_order_expired(self, event: OrderExpired) -> None:
        """Cleanly clear expired order (e.g., unfilled IOC Hard SL)."""
        self._clear_order_state(event.client_order_id.value, event.instrument_id)

    def on_order_denied(self, event: OrderDenied) -> None:
        """Cleanly clear risk-engine denied order."""
        self._clear_order_state(event.client_order_id.value, event.instrument_id)

    def _clear_order_state(
        self,
        client_order_id: str,
        instrument_id: InstrumentId,
    ) -> _WindowContext | None:
        meta = self._order_to_window.pop(client_order_id, None)
        self._pending_cancel_cids.discard(client_order_id)
        self._cancel_reasons.pop(client_order_id, None)
        cond_id = meta[0] if meta is not None else None
        if cond_id is None:
            inst_meta = self._inst_to_window.get(instrument_id)
            if inst_meta is not None:
                cond_id = inst_meta[0]
        if cond_id is None:
            return None
        ctx = self._windows.get(cond_id)
        if ctx is not None:
            ctx.sm.on_order_canceled(client_order_id)
        return ctx

    # ------------------------------------------------------------------
    # Merge Confirmation & Telemetry
    # ------------------------------------------------------------------

    def confirm_merge(self, condition_id: str, merged_shares: float) -> None:
        """Confirm completed on-chain/relayer merge for a window."""
        ctx = self._windows.get(condition_id)
        if ctx is not None:
            ctx.sm.on_merge_confirmed(merged_shares)

    def get_metrics(self) -> dict[str, Any]:
        """Return aggregated execution, cancel, merge, and per-window inventory telemetry."""
        maker_fills = self._archived_maker_fills
        taker_fills = self._archived_taker_fills
        merges_requested = self._archived_merges_requested
        merged_shares = self._archived_merged_shares
        total_fees = self._archived_total_fees
        cancels_by_reason: dict[str, int] = dict(self._archived_cancels_by_reason)
        blocked_by_reason: dict[str, int] = dict(self._archived_blocked_by_reason)
        windows_summary: dict[str, dict[str, Any]] = dict(self._archived_windows)

        for cond_id, ctx in self._windows.items():
            sm = ctx.sm
            maker_fills += sm.maker_fills
            taker_fills += sm.taker_fills
            merges_requested += sm.merge_requests
            merged_shares += sm.merged_shares
            total_fees += sm.total_fees
            for reason, count in sm.cancels_by_reason.items():
                cancels_by_reason[reason] = cancels_by_reason.get(reason, 0) + count
            for reason, count in sm.blocked_by_reason.items():
                blocked_by_reason[reason] = blocked_by_reason.get(reason, 0) + count

            windows_summary[cond_id] = self._summarize_window(sm)

        return {
            "orders_submitted": self._orders_submitted,
            "maker_fills": maker_fills,
            "taker_fills": taker_fills,
            "total_fills": maker_fills + taker_fills,
            "total_fees": total_fees,
            "sigma_1m_bps": round(self._vol_estimator.sigma_1m_bps, 2),
            "cancels_by_reason": cancels_by_reason,
            "blocked_by_reason": blocked_by_reason,
            "merges_requested": merges_requested,
            "merged_shares": merged_shares,
            "rejected_post_only": self._rejected_post_only_count,
            "windows": windows_summary,
        }
