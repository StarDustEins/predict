"""Shared pure-Python base state machine for Buy-Only Polymarket strategies.

Centralizes the duplicated mechanics across strategy state machines:
- Up/Down inventory, cost basis, VWAP, matched shares, and liquidation valuation
- Per-window dynamic sizing & atomic freeze
- Maker + IOC/FAK taker order lifecycle & monotonic timestamp tracking
- Exponential FAK rejection backoff (reset on fill)
- On-chain/relayer merge polling & confirmation accounting
- Blocked-reason telemetry with clean ``mechanism`` vs ``strategy`` (Alpha) separation
- Template hooks (``on_timer``, ``on_book_update``, ``_common_entry_gates``)
"""

from __future__ import annotations

import math
from typing import Any, ClassVar

from poly_mm.state_machine import (
    Action,
    ActiveOrder,
    BookTop,
    CancelOrder,
    OrderIntent,
    Outcome,
    RequestMerge,
    WindowPhase,
)

_NS_PER_MS = 1_000_000
_NS_PER_SEC = 1_000_000_000
_MERGE_POLL_NS = 15 * _NS_PER_SEC
_DEFAULT_TAKER_INFLIGHT_NS = 1_500 * _NS_PER_MS
_FAK_REJECT_KEYS: tuple[str, ...] = (
    "no orders found to match",
    "fak",
    "fok",
    "ioc",
    "no_match",
    "no match",
)


class BaseBuyOnlyStateMachine:
    """Pure-Python Buy-Only window state machine base class.

    Satisfies the full state-machine contract expected by
    ``BuyOnlyFavoriteMMStrategy`` and ``ShadowPaperBuyOnlyMMStrategy`` while
    isolating infrastructure/execution mechanics from Alpha decision logic.
    """

    MECHANISM_BLOCK_REASONS: ClassVar[frozenset[str]] = frozenset(
        {
            # Common entry & lifecycle gates
            "window_expired",
            "max_entries",
            "max_inventory",
            "invalid_book",
            "empty_book",
            "stale_frozen_book",
            "complement_desync",
            "dust_ask",
            # In-flight & backoff gates
            "inflight",
            "taker_inflight",
            "pending_cancel",
            "fak_backoff",
            "reject_backoff",
            "taker_build_backoff",
            "taker_sl_reject_backoff",
            "hard_sl_backoff",
            "cancel_cooldown",
            # Market-data readiness
            "spot_stale",
            "stale_spot",
            "no_spot_tick",
            "spot_open_missing",
            "no_clean_spot_open",
            # Execution / balance / framework circuit-breakers
            "below_min_order_size",
            "insufficient_balance",
            "insufficient_affordable_cash",
            "circuit_breaker_loss",
            "circuit_breaker_dd_stop",
            "circuit_breaker_balance",
            "draining_upgrade",
            "event_loop_lag",
            "session_pause",
        }
    )
    EXTRA_MECHANISM_REASONS: ClassVar[frozenset[str]] = frozenset()

    def __init__(
        self,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
        order_size: float,
        max_net_shares: float,
        min_merge_shares: float = 1.0,
        fak_backoff_ms: tuple[int, ...] = (500, 1000, 2000, 4000, 8000),
        *,
        dust_shares: float = 1.0,
        max_entries_per_window: int | None = None,
    ) -> None:
        self.condition_id: str = condition_id
        self.window_start_ns: int = int(window_start_ns)
        self.window_end_ns: int = int(window_end_ns)
        self.effective_order_size: float = float(order_size)
        self.effective_max_net_shares: float = float(max_net_shares)
        self.min_merge_shares: float = max(0.0, float(min_merge_shares))
        self.fak_backoff_ms: tuple[int, ...] = (
            tuple(int(ms) for ms in fak_backoff_ms)
            if fak_backoff_ms
            else (500, 1000, 2000, 4000, 8000)
        )
        self.dust_shares: float = max(1e-9, float(dust_shares))
        self.max_entries_per_window: int | None = max_entries_per_window

        # Dynamic sizing state
        self.sizing_frozen: bool = False
        self.sizing_decision: Any = None

        # Anchor / pricing telemetry
        self.spot_open: float | None = None
        self.last_mid_up: float | None = None
        self.last_best_bid_peg: float | None = None
        self.last_p_twap_bs_up: float | None = None

        # Inventory & cost basis
        self.phase: WindowPhase = WindowPhase.IDLE
        self.up_shares: float = 0.0
        self.dn_shares: float = 0.0
        self.up_cost: float = 0.0
        self.dn_cost: float = 0.0
        self.merged_shares: float = 0.0
        self.pending_merge_shares: float = 0.0
        self.last_merge_req_ns: int = 0
        self.total_fees: float = 0.0

        # Counters
        self.flips: int = 0
        self.sl_exits: int = 0
        self.tp_cycles: int = 0
        self.maker_fills: int = 0
        self.taker_fills: int = 0
        self.merge_requests: int = 0
        self.entries_count: int = 0
        self._entry_cids: set[str] = set()

        # Order & exponential FAK backoff state
        self.active_order: ActiveOrder | None = None
        self._pending_cancel_id: str | None = None
        self._pending_taker_id: str | None = None
        self._pending_taker_ts_ns: int = 0
        self._pending_taker_intent: OrderIntent | None = None
        self._pending_taker_remaining: float = 0.0
        self._fak_rej_count: int = 0
        self._fak_backoff_until_ns: int = 0
        self._now_ns: int = 0

        # Telemetry & reason classification
        self.cancels_by_reason: dict[str, int] = {}
        self.blocked_by_reason: dict[str, int] = {}
        self._dynamic_mechanism_reasons: set[str] = set()
        self._dynamic_strategy_reasons: set[str] = set()

    # ------------------------------------------------------------------
    # Inventory Ledger Properties & Valuation
    # ------------------------------------------------------------------

    @property
    def duration_sec(self) -> float:
        return max(0.0, (self.window_end_ns - self.window_start_ns) / _NS_PER_SEC)

    @property
    def effective_clip_shares(self) -> float:
        return self.effective_order_size

    @property
    def net_shares(self) -> float:
        """Signed net shares: positive = net Up, negative = net Down."""
        return self.up_shares - self.dn_shares

    @property
    def abs_net(self) -> float:
        return abs(self.net_shares)

    @property
    def matched_shares(self) -> float:
        return min(self.up_shares, self.dn_shares)

    @property
    def dominant_side(self) -> Outcome | None:
        net = self.net_shares
        if net > self.dust_shares:
            return "Up"
        if net < -self.dust_shares:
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
        if dom == "Up" and self.up_shares > 1e-9:
            return self.up_cost / self.up_shares
        if dom == "Down" and self.dn_shares > 1e-9:
            return self.dn_cost / self.dn_shares
        return 0.0

    @property
    def _pending_taker_sl_id(self) -> str | None:
        """Compatibility alias inspected by ``BuyOnlyFavoriteMMStrategy`` fill cleanup."""
        return self._pending_taker_id

    def open_inventory_value_usdc(self) -> float:
        """Continuous liquidation/cost valuation of open shares (matched pairs = $1.00/sh)."""
        matched = self.matched_shares
        rem_up = max(0.0, self.up_shares - matched)
        rem_dn = max(0.0, self.dn_shares - matched)
        rem_up_cost = rem_up * (self.up_cost / self.up_shares) if self.up_shares > 1e-9 else 0.0
        rem_dn_cost = rem_dn * (self.dn_cost / self.dn_shares) if self.dn_shares > 1e-9 else 0.0
        return matched + rem_up_cost + rem_dn_cost

    # ------------------------------------------------------------------
    # Dynamic Sizing & Order Helpers
    # ------------------------------------------------------------------

    def set_dynamic_order_size(self, order_size: float, max_net: float | None = None) -> bool:
        """Update effective sizing while the window is strictly flat and unfrozen."""
        busy = (
            self.sizing_frozen
            or self.active_order is not None
            or self._pending_taker_id is not None
            or self.maker_fills > 0
            or self.taker_fills > 0
            or max(self.up_shares, self.dn_shares) > 1e-9
        )
        if order_size <= 0.0 or busy:
            return False
        self.effective_order_size = float(order_size)
        self.effective_max_net_shares = max(
            self.effective_order_size,
            float(max_net) if max_net is not None else self.effective_max_net_shares,
        )
        return True

    def set_unfrozen_sizing(self, decision: Any) -> bool:
        """Apply a ``SizingDecision`` while the window is unfrozen and flat."""
        if decision is None:
            return False
        clip = getattr(decision, "clip_shares", None)
        max_net = getattr(decision, "max_net_shares", None)
        if not isinstance(clip, (int, float)):
            return False
        ok = self.set_dynamic_order_size(
            float(clip),
            float(max_net) if isinstance(max_net, (int, float)) else None,
        )
        if ok:
            self.sizing_decision = decision
        return ok

    def freeze_sizing(self) -> None:
        """Atomically lock effective sizing for the remainder of the window."""
        self.sizing_frozen = True

    def clear_pending_cancel(self, client_order_id: str | None = None) -> None:
        """Release pending-cancel lock when a cancel is deferred or cleared."""
        if client_order_id is None or self._pending_cancel_id == client_order_id:
            self._pending_cancel_id = None

    def set_spot_open(self, spot_open: float) -> None:
        """Anchor the window's reference spot-open price."""
        if math.isfinite(spot_open) and spot_open > 0.0:
            self.spot_open = float(spot_open)

    # ------------------------------------------------------------------
    # Internal Monotonic Time & Cancel Helpers
    # ------------------------------------------------------------------

    def _monotonic_ts(self, ts_ns: int) -> int:
        if ts_ns > self._now_ns:
            self._now_ns = ts_ns
        return self._now_ns

    def _cancel(self, reason: str) -> list[Action]:
        ao = self.active_order
        if ao is None or self._pending_cancel_id == ao.client_order_id:
            return []
        self._pending_cancel_id = ao.client_order_id
        self.cancels_by_reason[reason] = self.cancels_by_reason.get(reason, 0) + 1
        return [CancelOrder(client_order_id=ao.client_order_id, reason=reason)]

    def _is_taker_inflight(
        self,
        ts_ns: int,
        timeout_ns: int = _DEFAULT_TAKER_INFLIGHT_NS,
    ) -> bool:
        if self._pending_taker_id is None:
            return False
        if ts_ns - self._pending_taker_ts_ns > timeout_ns:
            self._pending_taker_id = None
            self._pending_taker_intent = None
            self._pending_taker_remaining = 0.0
            return False
        return True

    # ------------------------------------------------------------------
    # Blocked-Reason Telemetry (Mechanism vs Strategy Split)
    # ------------------------------------------------------------------

    def record_blocked(self, reason: str, *, mechanism: bool | None = None) -> None:
        """Record a blocked-decision reason and optionally pin its category."""
        self.blocked_by_reason[reason] = self.blocked_by_reason.get(reason, 0) + 1
        if mechanism is True:
            self._dynamic_strategy_reasons.discard(reason)
            self._dynamic_mechanism_reasons.add(reason)
        elif mechanism is False:
            self._dynamic_mechanism_reasons.discard(reason)
            self._dynamic_strategy_reasons.add(reason)

    _record_blocked = record_blocked

    def split_blocked_reasons(self) -> dict[str, dict[str, int]]:
        """Split ``blocked_by_reason`` into ``mechanism`` and ``strategy`` buckets."""
        mech_set = (
            self.MECHANISM_BLOCK_REASONS
            | self.EXTRA_MECHANISM_REASONS
            | self._dynamic_mechanism_reasons
        )
        mechanism: dict[str, int] = {}
        strategy: dict[str, int] = {}
        for reason, count in self.blocked_by_reason.items():
            if count <= 0:
                continue
            if reason in self._dynamic_strategy_reasons:
                strategy[reason] = count
            elif reason in mech_set:
                mechanism[reason] = count
            else:
                strategy[reason] = count
        return {"mechanism": mechanism, "strategy": strategy}

    # ------------------------------------------------------------------
    # Order Lifecycle, Exponential FAK Backoff, Fills & Merge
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
        ts_ns = self._monotonic_ts(ts_ns)
        self._pending_taker_id = client_order_id
        self._pending_taker_ts_ns = ts_ns
        self._pending_taker_intent = intent
        self._pending_taker_remaining = max(0.0, float(shares))

    def on_order_canceled(self, client_order_id: str | None = None) -> None:
        if self.active_order is not None and client_order_id in (
            None,
            self.active_order.client_order_id,
        ):
            self.active_order = None
        if client_order_id in (None, self._pending_cancel_id):
            self._pending_cancel_id = None
        if client_order_id in (None, self._pending_taker_id):
            self._pending_taker_id = None
            self._pending_taker_intent = None
            self._pending_taker_remaining = 0.0

    def on_order_rejected(
        self,
        client_order_id: str | None = None,
        reason: str = "",
        ts_ns: int = 0,
        intent: OrderIntent | None = None,
    ) -> None:
        """Clear rejected order and enforce exponential FAK backoff."""
        _ = intent
        is_active_maker = (
            self.active_order is not None
            and client_order_id is not None
            and client_order_id == self.active_order.client_order_id
        )
        was_tracked_taker = self._pending_taker_id is not None and (
            client_order_id is None or client_order_id == self._pending_taker_id
        )
        low_reason = (reason or "").lower()
        has_fak_reason = any(k in low_reason for k in _FAK_REJECT_KEYS)
        is_fak_reject = (was_tracked_taker and (not low_reason or has_fak_reason)) or (
            not is_active_maker and has_fak_reason
        )

        self.on_order_canceled(client_order_id)

        if is_fak_reject and self.fak_backoff_ms:
            now = self._monotonic_ts(ts_ns) if ts_ns > 0 else self._now_ns
            delay_ms = self.fak_backoff_ms[min(self._fak_rej_count, len(self.fak_backoff_ms) - 1)]
            self._fak_rej_count += 1
            self._fak_backoff_until_ns = max(
                self._fak_backoff_until_ns,
                now + delay_ms * _NS_PER_MS,
            )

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
        """Update inventory, cost basis, fill counters, backoff reset, and order state."""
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
        self.total_fees += max(0.0, float(fee))
        if is_taker:
            self.taker_fills += 1
        else:
            self.maker_fills += 1

        # Reset exponential FAK backoff on any successful fill
        self._fak_rej_count = 0
        self._fak_backoff_until_ns = 0

        eff_intent = intent
        if eff_intent is None:
            if self.active_order is not None and client_order_id in (
                None,
                self.active_order.client_order_id,
            ):
                eff_intent = self.active_order.intent
            elif client_order_id is not None and client_order_id == self._pending_taker_id:
                eff_intent = self._pending_taker_intent

        is_build_fill = eff_intent == OrderIntent.BUILD or (
            eff_intent is None and (prev_dom is None or outcome == prev_dom)
        )
        if is_build_fill:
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
            if order_closed or rem_ao <= max(1e-6, self.dust_shares * 0.1):
                self.active_order = None
                if self._pending_cancel_id in (None, client_order_id):
                    self._pending_cancel_id = None
            else:
                self.active_order.size = rem_ao

        if (client_order_id == self._pending_taker_id) if client_order_id else is_taker:
            if self._pending_taker_remaining > 0.0:
                self._pending_taker_remaining = max(0.0, self._pending_taker_remaining - qty)
            if order_closed or (
                self._pending_taker_remaining > 0.0
                and self._pending_taker_remaining <= max(1e-6, self.dust_shares * 0.1)
            ):
                self._pending_taker_id = None
                self._pending_taker_intent = None
                self._pending_taker_remaining = 0.0

        if prev_dom is not None and outcome != prev_dom and (
            self.abs_net <= self.dust_shares
            or (self.dominant_side is not None and self.dominant_side != prev_dom)
        ):
            if eff_intent in (OrderIntent.SOFT_SL, OrderIntent.HARD_SL) or self.phase in (
                WindowPhase.SOFT_SL,
                WindowPhase.HARD_SL,
            ):
                self.sl_exits += 1
                self.flips += 1
            elif eff_intent == OrderIntent.TP_LOCK or self.phase == WindowPhase.TP_LOCKING:
                self.tp_cycles += 1
            self.phase = WindowPhase.IDLE

    def check_merge(self, ts_ns: int) -> RequestMerge | None:
        """Emit a ``RequestMerge`` when matched Up+Down shares reach ``min_merge_shares``."""
        ts_ns = self._monotonic_ts(ts_ns)
        matched = self.matched_shares
        min_m = max(1e-9, self.min_merge_shares)
        poll = (
            self.pending_merge_shares > 0.0
            and ts_ns - self.last_merge_req_ns >= _MERGE_POLL_NS
        )
        if matched < min_m or (matched - self.pending_merge_shares < min_m and not poll):
            return None
        self.pending_merge_shares = matched
        self.last_merge_req_ns = ts_ns
        self.merge_requests += 1
        return RequestMerge(condition_id=self.condition_id, matched_shares=matched)

    def on_merge_complete(self, merged_shares: float) -> None:
        """Reconcile merged Up+Down shares and preserve remaining cost-basis VWAP."""
        m = min(max(0.0, float(merged_shares)), self.up_shares, self.dn_shares)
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

    # ------------------------------------------------------------------
    # Template Hooks & Common Entry Gates
    # ------------------------------------------------------------------

    def _common_entry_gates(
        self,
        ts_ns: int,
        book_up: BookTop,
        book_dn: BookTop,
        *,
        max_entries_per_window: int | None = None,
        taker_inflight_timeout_ns: int = _DEFAULT_TAKER_INFLIGHT_NS,
        require_both_books: bool = True,
    ) -> tuple[bool, list[Action]]:
        """Evaluate standard mechanism gates before Alpha logic runs.

        Checks in order:
        1. Periodic merge emission
        2. Window expiration (``window_expired``)
        3. Entry count limit (``max_entries``)
        4. Inventory headroom (``max_inventory``)
        5. Book sanity (``invalid_book``) and ``last_mid_up`` update
        6. In-flight IOC taker guard (``taker_inflight``)
        7. Exponential FAK rejection backoff (``fak_backoff``)
        """
        ts_ns = self._monotonic_ts(ts_ns)
        acts: list[Action] = []
        merge_act = self.check_merge(ts_ns)
        if merge_act is not None:
            acts.append(merge_act)

        if ts_ns >= self.window_end_ns:
            self.phase = WindowPhase.EXPIRED
            self.record_blocked("window_expired")
            acts.extend(self._cancel("window_expired"))
            return (False, acts)

        eff_max_entries = (
            max_entries_per_window
            if max_entries_per_window is not None
            else self.max_entries_per_window
        )
        if eff_max_entries is not None and self.entries_count >= eff_max_entries:
            self.record_blocked("max_entries")
            acts.extend(self._cancel("max_entries"))
            return (False, acts)

        if self.effective_max_net_shares - self.abs_net < self.dust_shares:
            self.record_blocked("max_inventory")
            acts.extend(self._cancel("max_inventory"))
            return (False, acts)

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

        if (require_both_books and not (u_ok and d_ok)) or (not u_ok and not d_ok):
            self.record_blocked("invalid_book")
            return (False, acts)

        if self._is_taker_inflight(ts_ns, timeout_ns=taker_inflight_timeout_ns):
            self.record_blocked("taker_inflight")
            return (False, acts)

        if ts_ns < self._fak_backoff_until_ns:
            self.record_blocked("fak_backoff")
            return (False, acts)

        return (True, acts)

    def on_timer(self, ts_ns: int) -> list[Action]:
        """Handle periodic merge checks and window expiry cancellation."""
        ts_ns = self._monotonic_ts(ts_ns)
        acts: list[Action] = []
        merge_act = self.check_merge(ts_ns)
        if merge_act is not None:
            acts.append(merge_act)
        if ts_ns >= self.window_end_ns:
            self.phase = WindowPhase.EXPIRED
            acts.extend(self._cancel("window_expired"))
        return acts

    def on_book_update(
        self,
        ts_ns: int,
        book_up: BookTop,
        book_dn: BookTop,
    ) -> list[Action]:
        """Template hook overridden by subclasses to emit Alpha actions."""
        _, acts = self._common_entry_gates(ts_ns, book_up, book_dn)
        return acts

    def decide(
        self,
        ts_ns: int,
        book_up: BookTop,
        book_dn: BookTop,
    ) -> list[Action]:
        """Alias delegating to :meth:`on_book_update` for replay/backtest callers."""
        return self.on_book_update(ts_ns, book_up, book_dn)

    def on_spot_tick(
        self,
        spot_price: float,
        ts_ns: int,
        book_up: BookTop | None = None,
        book_dn: BookTop | None = None,
    ) -> list[Action]:
        """Optional Binance spot tick hook (no-op by default)."""
        _ = (spot_price, book_up, book_dn)
        self._monotonic_ts(ts_ns)
        return []

    def drain_probes(self) -> list[Any]:
        """Optional telemetry probe drain hook used by ``ShadowPaperBuyOnlyMMStrategy``."""
        return []

    def on_window_settled(
        self,
        *,
        net_pnl: float = 0.0,
        total_cost: float = 0.0,
        winner: str | None = None,
        ts_ns: int = 0,
    ) -> None:
        """Optional post-window settlement notification hook."""
        _ = (net_pnl, total_cost, winner)
        if ts_ns > 0:
            self._monotonic_ts(ts_ns)

    # ------------------------------------------------------------------
    # Telemetry Snapshots
    # ------------------------------------------------------------------

    def pricing_snapshot(self) -> dict[str, Any]:
        return {
            "phase": self.phase.value,
            "spot_open": self.spot_open,
            "p_twap_bs_up": self.last_p_twap_bs_up,
            "mid_up": None if self.last_mid_up is None else round(self.last_mid_up, 4),
            "best_bid_peg": (
                None if self.last_best_bid_peg is None else round(self.last_best_bid_peg, 4)
            ),
            "up_shares": self.up_shares,
            "dn_shares": self.dn_shares,
            "net_shares": self.net_shares,
            "entries_count": self.entries_count,
            "fak_rej_count": self._fak_rej_count,
            "sizing_frozen": self.sizing_frozen,
            "effective_clip_shares": self.effective_clip_shares,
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
        )
        return {k: getattr(self, k) for k in keys} | {
            "phase": self.phase.value,
            "cancels_by_reason": dict(self.cancels_by_reason),
            "blocked_by_reason": dict(self.blocked_by_reason),
            "blocked_split": self.split_blocked_reasons(),
        }


__all__ = ["BaseBuyOnlyStateMachine"]
