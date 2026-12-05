"""Real-time NautilusTrader 2.0 Paper Trading mode against live Binance + Polymarket feeds.

Runs inside a data-only NautilusTrader 2.0 ``LiveNode`` (zero private keys, zero live
execution client) by routing ``BuyOnlyFavoriteMMStrategy`` actions into a realistic
latency-aware local orderbook fill simulator with:
- Honest cancel-latency simulation (adverse fills during in-flight cancel window)
- Exact 2026 dynamic taker fee ``Shares * Theta * p * (1 - p)``
- 5-second post-fill Binance spot markout tracking (live Cancel-on-Move validation)
- Simulated in-window Merge cash recycling & exact window expiry settlement
- Append-only JSONL event log + atomic status JSON snapshot every 60 seconds
"""

from __future__ import annotations

import ctypes
import gc
import json
import os
import resource
import subprocess
import sys
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from nautilus_trader.common import TimeEvent
from nautilus_trader.model import (
    BinaryOption,
    QuoteTick,
)

from poly_mm.config import BuyOnlyMMConfig
from poly_mm.pricing import polymarket_taker_fee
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
)
from poly_mm.strategy import BuyOnlyFavoriteMMStrategy, _WindowContext

_NS_PER_MS = 1_000_000
_NS_PER_SEC = 1_000_000_000


class _DarwinRUsageInfoV2(ctypes.Structure):
    """macOS ``rusage_info_v2`` struct layout for zero-fork memory telemetry."""

    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
        ("ri_child_user_time", ctypes.c_uint64),
        ("ri_child_system_time", ctypes.c_uint64),
        ("ri_child_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_child_interrupt_wkups", ctypes.c_uint64),
        ("ri_child_pageins", ctypes.c_uint64),
        ("ri_child_elapsed_abstime", ctypes.c_uint64),
        ("ri_diskio_bytesread", ctypes.c_uint64),
        ("ri_diskio_byteswritten", ctypes.c_uint64),
    ]


_DARWIN_LIBSYSTEM: Any = None


def _get_process_memory_mb() -> tuple[float, float]:
    """Return ``(rss_mb, phys_footprint_mb)`` without spawning subprocesses on macOS."""
    global _DARWIN_LIBSYSTEM
    if sys.platform == "darwin":
        try:
            if _DARWIN_LIBSYSTEM is None:
                _DARWIN_LIBSYSTEM = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            info = _DarwinRUsageInfoV2()
            if _DARWIN_LIBSYSTEM.proc_pid_rusage(os.getpid(), 2, ctypes.byref(info)) == 0:
                rss = info.ri_resident_size / (1024.0 * 1024.0)
                phys = info.ri_phys_footprint / (1024.0 * 1024.0)
                if rss > 0.0:
                    return (rss, phys if phys > 0.0 else rss)
        except Exception:
            pass
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            stderr=subprocess.DEVNULL,
            timeout=1.0,
        )
        kb = int(out.strip())
        if kb > 0:
            mb = kb / 1024.0
            return (mb, mb)
    except Exception:
        pass
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mb = ru / (1024.0 * 1024.0) if sys.platform == "darwin" else ru / 1024.0
    return (mb, mb)


def _get_process_rss_mb() -> float:
    """Return current process RSS in MiB."""
    return _get_process_memory_mb()[0]


@dataclass
class _PaperRestingOrder:
    """In-flight or resting simulated maker bid."""

    client_order_id: str
    condition_id: str
    outcome: Outcome
    price: float
    size: float
    intent: OrderIntent
    submitted_ns: int
    active_at_ns: int
    cancel_effective_ns: int | None = None
    cancel_reason: str | None = None


@dataclass
class _PendingMerge:
    condition_id: str
    matched_shares: float
    confirm_at_ns: int


@dataclass
class _PendingMarkout:
    condition_id: str
    outcome: Outcome
    is_taker: bool
    fill_price: float
    fill_qty: float
    spot_at_fill: float
    eval_at_ns: int


@dataclass
class _SettledWindowRecord:
    condition_id: str
    winner: Outcome
    spot_open: float | None
    spot_close: float | None
    up_shares: float
    dn_shares: float
    merged_shares: float
    total_cost: float
    total_fees: float
    payout: float
    net_pnl: float
    maker_fills: int
    taker_fills: int
    flips: int
    settled_at: str


@dataclass
class PaperLedger:
    """Cumulative paper-trading statistics across all rolling windows."""

    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    spot_ticks: int = 0
    poly_quotes: int = 0
    windows_discovered: int = 0
    windows_settled: int = 0
    winning_windows: int = 0
    losing_windows: int = 0
    flat_windows: int = 0
    orders_submitted: int = 0
    sell_orders_submitted: int = 0
    maker_fills: int = 0
    taker_fills: int = 0
    adverse_inflight_fills: int = 0
    merges_completed: int = 0
    merged_shares: float = 0.0
    total_fees: float = 0.0
    realized_pnl: float = 0.0
    peak_pnl: float = 0.0
    max_drawdown: float = 0.0
    markout_5s_samples: list[float] = field(default_factory=list)
    cancels_by_reason: dict[str, int] = field(default_factory=dict)
    blocked_by_reason: dict[str, int] = field(default_factory=dict)
    recent_settled: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=20))


class PaperBuyOnlyMMStrategy(BuyOnlyFavoriteMMStrategy):
    """Live-data paper-trading subclass of ``BuyOnlyFavoriteMMStrategy``."""

    def __new__(cls, config: BuyOnlyMMConfig, **_kwargs: Any) -> PaperBuyOnlyMMStrategy:
        return super().__new__(cls, config)

    def __init__(
        self,
        config: BuyOnlyMMConfig,
        *,
        base_latency_ms: int = 120,
        cancel_latency_ms: int = 120,
        merge_delay_sec: float = 15.0,
        data_dir: str | Path = "data/paper",
        heartbeat_sec: int = 60,
    ) -> None:
        super().__init__(config)
        self._base_latency_ns = max(0, int(base_latency_ms)) * _NS_PER_MS
        self._cancel_latency_ns = max(0, int(cancel_latency_ms)) * _NS_PER_MS
        self._merge_delay_ns = max(0, int(merge_delay_sec * _NS_PER_SEC))
        self._heartbeat_sec = max(5, int(heartbeat_sec))
        self._data_dir = Path(data_dir)
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._events_path = self._data_dir / "paper_events.jsonl"
        self._status_path = self._data_dir / "paper_status.json"

        self._order_seq: int = 0
        self._resting: dict[str, _PaperRestingOrder] = {}
        self._pending_merges: list[_PendingMerge] = []
        self._pending_markouts: list[_PendingMarkout] = []
        self._settled_cids: set[str] = set()
        self._window_cost: dict[str, float] = {}
        self._last_ts_ns: int = 0
        self.ledger = PaperLedger()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def on_start(self) -> None:
        super().on_start()
        self.clock.set_timer(
            name="paper_housekeeping",
            interval=timedelta(seconds=5),
        )
        self.clock.set_timer(
            name="paper_heartbeat",
            interval=timedelta(seconds=self._heartbeat_sec),
        )
        self._emit_event(
            "PAPER_STARTED",
            {
                "symbol": self.params.symbol,
                "interval_mins": self.params.interval_mins,
                "clip_shares": self.params.clip_shares,
                "max_net_shares": self.params.max_net_shares,
                "base_latency_ms": self._base_latency_ns // _NS_PER_MS,
                "cancel_latency_ms": self._cancel_latency_ns // _NS_PER_MS,
            },
        )
        self._write_status_snapshot()

    def on_stop(self) -> None:
        self._stopping = True
        self._resting.clear()
        self._write_status_snapshot()
        self._emit_event("PAPER_STOPPED", self.get_paper_summary())

    def on_instrument(self, instrument: Any) -> None:
        before = len(self._windows)
        if isinstance(instrument, BinaryOption):
            now_ns = self._now_ns()
            if now_ns > 0 and instrument.expiration_ns <= now_ns:
                return
            cond_id = self._extract_condition_id(instrument)
            if cond_id in self._settled_cids:
                return
        super().on_instrument(instrument)
        if len(self._windows) > before:
            self.ledger.windows_discovered += len(self._windows) - before
            # Log newly registered window(s)
            for cid, ctx in self._windows.items():
                if cid not in self._window_cost:
                    self._window_cost[cid] = 0.0
                    self._emit_event(
                        "WINDOW_REGISTERED",
                        {
                            "condition_id": cid,
                            "up_id": ctx.up_instrument_id.value,
                            "down_id": ctx.down_instrument_id.value,
                            "window_start_ns": ctx.sm.window_start_ns,
                            "window_end_ns": ctx.sm.window_end_ns,
                        },
                    )

    def on_time_event(self, event: TimeEvent) -> None:
        ts_ns = self._now_ns(event.ts_event)
        self._last_ts_ns = ts_ns
        self._prune_pending_instruments(ts_ns)
        self._process_scheduled(ts_ns)
        if event.name == "paper_heartbeat":
            gc.collect()
            s = self._write_status_snapshot()
            top_block = ""
            if s["blocked_by_reason"]:
                reason, cnt = max(s["blocked_by_reason"].items(), key=lambda kv: kv[1])
                top_block = f" top_block={reason}:{cnt}"
            self.log.info(
                f"[PAPER] spot={s['last_spot_mid']} vol={s['sigma_1m_bps']}bp "
                f"active_win={s['active_windows']} "
                f"settled={s['windows_settled']} ({s['winning_windows']}W/{s['losing_windows']}L) "
                f"fills={s['maker_fills']}M/{s['taker_fills']}T "
                f"merges={s['merged_shares']:.1f}sh "
                f"pnl={s['realized_pnl']:+.2f} dd={s['max_drawdown']:.2f} "
                f"mk5s={s['avg_markout_5s_bps']} rss={s['rss_mb']:.1f}MB "
                f"phys={s['phys_footprint_mb']:.1f}MB{top_block}"
            )

    # ------------------------------------------------------------------
    # Live Quote Routing + Paper Matching
    # ------------------------------------------------------------------

    def on_quote(self, quote: QuoteTick) -> None:
        if self._stopping:
            return
        ts_ns = self._now_ns(quote.ts_event)
        self._last_ts_ns = ts_ns

        if quote.instrument_id == self.config.spot_instrument_id:
            self.ledger.spot_ticks += 1
            mid = 0.5 * (quote.bid_price.as_double() + quote.ask_price.as_double())
            if mid <= 0.0:
                return
            self._update_shared_spot_trackers(mid, ts_ns)
            self._process_scheduled(ts_ns)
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

        self.ledger.poly_quotes += 1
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

        # 1. Process pending cancel expirations & check realistic Maker fills FIRST
        self._process_scheduled(ts_ns)
        self._check_maker_fills(ctx, outcome, top, ts_ns)

        # 2. Run strategy state machine on updated book
        if ctx.book_up is not None and ctx.book_dn is not None:
            actions = ctx.sm.on_book_update(ts_ns, ctx.book_up, ctx.book_dn)
            if actions:
                self._execute_actions(ctx, actions, ts_ns)

    # ------------------------------------------------------------------
    # Simulated Execution Override (Zero Live Orders!)
    # ------------------------------------------------------------------

    def _execute_actions(self, ctx: _WindowContext, actions: list[Action], ts_ns: int) -> None:
        for action in actions:
            if isinstance(action, CancelOrder):
                self.ledger.cancels_by_reason[action.reason] = (
                    self.ledger.cancels_by_reason.get(action.reason, 0) + 1
                )
                order = self._resting.get(action.client_order_id)
                if order is not None and order.cancel_effective_ns is None:
                    order.cancel_effective_ns = ts_ns + self._cancel_latency_ns
                    order.cancel_reason = action.reason
                    if self._cancel_latency_ns == 0:
                        self._finalize_cancel(order, ts_ns)

            elif isinstance(action, PlaceMakerBid):
                self._order_seq += 1
                cid = f"PAPER-M-{self._order_seq}"
                book = ctx.book_up if action.outcome == "Up" else ctx.book_dn
                # Post-only check: reject if price would immediately cross live ask
                if book is not None and book.ask > 0.0 and action.price >= book.ask:
                    self._rejected_post_only_count += 1
                    continue

                order = _PaperRestingOrder(
                    client_order_id=cid,
                    condition_id=ctx.condition_id,
                    outcome=action.outcome,
                    price=action.price,
                    size=action.size,
                    intent=action.intent,
                    submitted_ns=ts_ns,
                    active_at_ns=ts_ns + self._base_latency_ns,
                )
                self._resting[cid] = order
                self._order_to_window[cid] = (ctx.condition_id, action.intent)
                ctx.sm.on_order_acked(
                    client_order_id=cid,
                    outcome=action.outcome,
                    price=action.price,
                    size=action.size,
                    intent=action.intent,
                    ts_ns=ts_ns,
                )
                self._orders_submitted += 1
                self.ledger.orders_submitted += 1

            elif isinstance(action, PlaceTakerBuy):
                self._order_seq += 1
                cid = f"PAPER-T-{self._order_seq}"
                self._orders_submitted += 1
                self.ledger.orders_submitted += 1
                book = ctx.book_up if action.outcome == "Up" else ctx.book_dn
                if book is None or book.ask <= 0.0 or book.ask > action.max_price:
                    # Unfilled IOC
                    ctx.sm.on_taker_submitted(cid, ts_ns)
                    ctx.sm.on_order_canceled(cid)
                    continue

                fill_px = book.ask
                fee = polymarket_taker_fee(action.shares, fill_px, self.params.taker_fee_theta)
                ctx.sm.on_taker_submitted(cid, ts_ns)
                self._apply_paper_fill(
                    ctx=ctx,
                    client_order_id=cid,
                    outcome=action.outcome,
                    qty=action.shares,
                    price=fill_px,
                    is_taker=True,
                    fee=fee,
                    intent=action.intent,
                    ts_ns=ts_ns,
                    adverse_inflight=False,
                )

            elif isinstance(action, RequestMerge):
                if not any(m.condition_id == action.condition_id for m in self._pending_merges):
                    self._pending_merges.append(
                        _PendingMerge(
                            condition_id=action.condition_id,
                            matched_shares=action.matched_shares,
                            confirm_at_ns=ts_ns + self._merge_delay_ns,
                        )
                    )

    # ------------------------------------------------------------------
    # Paper Matching, Merge, Markout & Expiry Settlement
    # ------------------------------------------------------------------

    def _check_maker_fills(
        self,
        ctx: _WindowContext,
        outcome: Outcome,
        top: BookTop,
        ts_ns: int,
    ) -> None:
        if top.ask <= 0.0:
            return
        to_fill: list[_PaperRestingOrder] = []
        for order in list(self._resting.values()):
            if order.condition_id != ctx.condition_id or order.outcome != outcome:
                continue
            if ts_ns < order.active_at_ns:
                continue
            if order.cancel_effective_ns is not None and ts_ns >= order.cancel_effective_ns:
                self._finalize_cancel(order, ts_ns)
                continue
            # Passive fill condition: ask touches/crosses bid OR bid drops strictly below our price
            if top.ask <= order.price + 1e-9 or (top.bid > 0.0 and top.bid < order.price - 1e-9):
                to_fill.append(order)

        for order in to_fill:
            self._resting.pop(order.client_order_id, None)
            self._order_to_window.pop(order.client_order_id, None)
            adverse = order.cancel_effective_ns is not None
            if adverse:
                self.ledger.adverse_inflight_fills += 1
            self._apply_paper_fill(
                ctx=ctx,
                client_order_id=order.client_order_id,
                outcome=order.outcome,
                qty=order.size,
                price=order.price,
                is_taker=False,
                fee=0.0,
                intent=order.intent,
                ts_ns=ts_ns,
                adverse_inflight=adverse,
            )

    def _apply_paper_fill(
        self,
        *,
        ctx: _WindowContext,
        client_order_id: str,
        outcome: Outcome,
        qty: float,
        price: float,
        is_taker: bool,
        fee: float,
        intent: OrderIntent,
        ts_ns: int,
        adverse_inflight: bool,
    ) -> None:
        ctx.sm.on_fill(
            outcome=outcome,
            qty=qty,
            price=price,
            is_taker=is_taker,
            ts_ns=ts_ns,
            fee=fee,
            client_order_id=client_order_id,
            intent=intent,
        )
        self._window_cost[ctx.condition_id] = (
            self._window_cost.get(ctx.condition_id, 0.0) + qty * price + fee
        )
        if is_taker:
            self.ledger.taker_fills += 1
        else:
            self.ledger.maker_fills += 1
        self.ledger.total_fees += fee

        if self._last_spot_mid is not None:
            self._pending_markouts.append(
                _PendingMarkout(
                    condition_id=ctx.condition_id,
                    outcome=outcome,
                    is_taker=is_taker,
                    fill_price=price,
                    fill_qty=qty,
                    spot_at_fill=self._last_spot_mid,
                    eval_at_ns=ts_ns + 5 * _NS_PER_SEC,
                )
            )

        self._emit_event(
            "PAPER_FILL",
            {
                "condition_id": ctx.condition_id,
                "order_id": client_order_id,
                "outcome": outcome,
                "qty": round(qty, 4),
                "price": round(price, 4),
                "fee": round(fee, 6),
                "liquidity": "TAKER" if is_taker else "MAKER",
                "intent": intent.value,
                "adverse_inflight": adverse_inflight,
                "spot_mid": self._last_spot_mid,
            },
        )

        merge_action = ctx.sm.check_merge(ts_ns)
        if merge_action is not None:
            self._execute_actions(ctx, [merge_action], ts_ns)

    def _finalize_cancel(self, order: _PaperRestingOrder, ts_ns: int) -> None:
        self._resting.pop(order.client_order_id, None)
        self._order_to_window.pop(order.client_order_id, None)
        ctx = self._windows.get(order.condition_id)
        if ctx is not None:
            ctx.sm.on_order_canceled(order.client_order_id)
            if (
                not self._stopping
                and ctx.book_up is not None
                and ctx.book_dn is not None
                and ctx.sm.phase not in (WindowPhase.COOLDOWN, WindowPhase.EXPIRED)
            ):
                actions = ctx.sm.on_book_update(ts_ns, ctx.book_up, ctx.book_dn)
                if actions:
                    self._execute_actions(ctx, actions, ts_ns)

    def _process_scheduled(self, ts_ns: int) -> None:
        # 1. Finalize matured cancellations (zero-alloc fast path when none matured)
        if self._resting:
            matured_cancels = [
                order
                for order in self._resting.values()
                if order.cancel_effective_ns is not None and ts_ns >= order.cancel_effective_ns
            ]
            for order in matured_cancels:
                self._finalize_cancel(order, ts_ns)

        # 2. Confirm matured simulated merges
        if self._pending_merges:
            still_merges: list[_PendingMerge] = []
            for pm in self._pending_merges:
                if ts_ns >= pm.confirm_at_ns:
                    ctx = self._windows.get(pm.condition_id)
                    if ctx is not None:
                        actual = min(pm.matched_shares, ctx.sm.matched_shares)
                        if actual > 0.0:
                            ctx.sm.on_merge_confirmed(actual)
                            self.ledger.merges_completed += 1
                            self.ledger.merged_shares += actual
                            self._emit_event(
                                "PAPER_MERGE",
                                {
                                    "condition_id": pm.condition_id,
                                    "merged_shares": round(actual, 4),
                                    "cash_recycled_usdc": round(actual, 4),
                                },
                            )
                else:
                    still_merges.append(pm)
            self._pending_merges = still_merges

        # 3. Evaluate matured 5s spot markouts
        if self._pending_markouts and self._last_spot_mid is not None:
            still_mk: list[_PendingMarkout] = []
            for mk in self._pending_markouts:
                if ts_ns >= mk.eval_at_ns:
                    sign = 1.0 if mk.outcome == "Up" else -1.0
                    ret_bps = (
                        sign * (self._last_spot_mid - mk.spot_at_fill) / mk.spot_at_fill * 10_000.0
                    )
                    self.ledger.markout_5s_samples.append(ret_bps)
                    if len(self.ledger.markout_5s_samples) > 500:
                        self.ledger.markout_5s_samples = self.ledger.markout_5s_samples[-500:]
                else:
                    still_mk.append(mk)
            self._pending_markouts = still_mk

        # 4. Settle expired windows (zero-alloc fast path until a window actually expires)
        if self._windows:
            to_settle: list[_WindowContext] | None = None
            for ctx in self._windows.values():
                if ts_ns >= ctx.sm.window_end_ns + 2 * _NS_PER_SEC:
                    if to_settle is None:
                        to_settle = [ctx]
                    else:
                        to_settle.append(ctx)
            if to_settle is not None:
                for ctx in to_settle:
                    self._settle_window(ctx, ts_ns)

    def _settle_window(self, ctx: _WindowContext, ts_ns: int) -> None:
        cid = ctx.condition_id
        if cid in self._settled_cids:
            return
        self._settled_cids.add(cid)

        ctx.sm.phase = WindowPhase.EXPIRED

        # Cancel any leftover simulated resting orders
        for order in list(self._resting.values()):
            if order.condition_id == cid:
                self._finalize_cancel(order, ts_ns)

        sm = ctx.sm
        spot_open = sm.spot_open
        spot_close: float | None = None
        if self.params.twap_window_sec > 0.0:
            spot_close = self._spot_twap.twap(
                end_ms=sm.window_end_ns // _NS_PER_MS,
                window_sec=self.params.twap_window_sec,
            )
        if spot_close is None:
            spot_close = self._last_spot_mid
        winner: Outcome = "Up"
        if spot_open is not None and spot_close is not None:
            winner = "Up" if spot_close >= spot_open else "Down"
        elif ctx.book_up is not None and ctx.book_dn is not None:
            winner = "Up" if ctx.book_up.bid >= ctx.book_dn.bid else "Down"

        total_cost = self._window_cost.pop(cid, 0.0)
        unmerged_payout = sm.up_shares if winner == "Up" else sm.dn_shares
        total_payout = sm.merged_shares + unmerged_payout
        net_pnl = total_payout - total_cost

        self.ledger.windows_settled += 1
        if total_cost > 0.0 or sm.maker_fills + sm.taker_fills > 0:
            if net_pnl > 1e-6:
                self.ledger.winning_windows += 1
            elif net_pnl < -1e-6:
                self.ledger.losing_windows += 1
            else:
                self.ledger.flat_windows += 1
        else:
            self.ledger.flat_windows += 1

        self.ledger.realized_pnl += net_pnl
        if self.ledger.realized_pnl > self.ledger.peak_pnl:
            self.ledger.peak_pnl = self.ledger.realized_pnl
        dd = self.ledger.peak_pnl - self.ledger.realized_pnl
        if dd > self.ledger.max_drawdown:
            self.ledger.max_drawdown = dd

        for reason, cnt in sm.blocked_by_reason.items():
            self.ledger.blocked_by_reason[reason] = (
                self.ledger.blocked_by_reason.get(reason, 0) + cnt
            )

        rec = _SettledWindowRecord(
            condition_id=cid,
            winner=winner,
            spot_open=spot_open,
            spot_close=spot_close,
            up_shares=round(sm.up_shares, 4),
            dn_shares=round(sm.dn_shares, 4),
            merged_shares=round(sm.merged_shares, 4),
            total_cost=round(total_cost, 4),
            total_fees=round(sm.total_fees, 4),
            payout=round(total_payout, 4),
            net_pnl=round(net_pnl, 4),
            maker_fills=sm.maker_fills,
            taker_fills=sm.taker_fills,
            flips=sm.flips,
            settled_at=datetime.now(UTC).isoformat(),
        )
        rec_dict = rec.__dict__
        self.ledger.recent_settled.append(rec_dict)
        self._emit_event("WINDOW_SETTLED", rec_dict)

        # Unsubscribe expired Polymarket streams and prune all maps to keep 24/7 memory flat
        self._safe_unsubscribe_quotes(ctx.up_instrument_id)
        self._safe_unsubscribe_quotes(ctx.down_instrument_id)
        self._windows.pop(cid, None)
        self._inst_to_window.pop(ctx.up_instrument_id, None)
        self._inst_to_window.pop(ctx.down_instrument_id, None)
        self._pending_instruments.pop(cid, None)
        self._prune_order_map_for_window(cid)
        if self._pending_merges:
            self._pending_merges = [m for m in self._pending_merges if m.condition_id != cid]
        self._prune_pending_instruments(ts_ns)
        self._write_status_snapshot()

    # ------------------------------------------------------------------
    # Telemetry Persistence
    # ------------------------------------------------------------------

    def get_paper_summary(self) -> dict[str, Any]:
        mk = self.ledger.markout_5s_samples
        avg_mk = round(sum(mk) / len(mk), 2) if mk else None
        total_fills = self.ledger.maker_fills + self.ledger.taker_fills
        blocked_by_reason: dict[str, int] = dict(self.ledger.blocked_by_reason)
        active_window_snapshots: dict[str, dict[str, Any]] = {}
        for cid, ctx in self._windows.items():
            for reason, cnt in ctx.sm.blocked_by_reason.items():
                blocked_by_reason[reason] = blocked_by_reason.get(reason, 0) + cnt
            active_window_snapshots[cid] = ctx.sm.pricing_snapshot()

        rss_mb, phys_mb = _get_process_memory_mb()
        return {
            "updated_at": datetime.now(UTC).isoformat(),
            "started_at": self.ledger.started_at,
            "symbol": self.params.symbol,
            "interval_mins": self.params.interval_mins,
            "last_spot_mid": round(self._last_spot_mid, 2) if self._last_spot_mid else None,
            "sigma_1m_bps": round(self._vol_estimator.sigma_1m_bps, 2),
            "spot_ticks": self.ledger.spot_ticks,
            "poly_quotes": self.ledger.poly_quotes,
            "active_windows": len(self._windows),
            "windows_discovered": self.ledger.windows_discovered,
            "windows_settled": self.ledger.windows_settled,
            "winning_windows": self.ledger.winning_windows,
            "losing_windows": self.ledger.losing_windows,
            "flat_windows": self.ledger.flat_windows,
            "orders_submitted": self.ledger.orders_submitted,
            "sell_orders_submitted": self.ledger.sell_orders_submitted,
            "maker_fills": self.ledger.maker_fills,
            "taker_fills": self.ledger.taker_fills,
            "maker_ratio": round(self.ledger.maker_fills / total_fills, 4) if total_fills else 0.0,
            "adverse_inflight_fills": self.ledger.adverse_inflight_fills,
            "merges_completed": self.ledger.merges_completed,
            "merged_shares": round(self.ledger.merged_shares, 2),
            "total_fees": round(self.ledger.total_fees, 4),
            "realized_pnl": round(self.ledger.realized_pnl, 4),
            "max_drawdown": round(self.ledger.max_drawdown, 4),
            "avg_markout_5s_bps": avg_mk,
            "markout_5s_count": len(mk),
            "rss_mb": round(rss_mb, 2),
            "phys_footprint_mb": round(phys_mb, 2),
            "cancels_by_reason": dict(self.ledger.cancels_by_reason),
            "blocked_by_reason": blocked_by_reason,
            "active_window_snapshots": active_window_snapshots,
            "recent_settled": list(self.ledger.recent_settled)[-5:],
        }

    def _emit_event(self, event_type: str, payload: dict[str, Any]) -> None:
        line = json.dumps(
            {
                "ts": datetime.now(UTC).isoformat(),
                "event": event_type,
                **payload,
            },
            separators=(",", ":"),
        )
        with self._events_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def _write_status_snapshot(self) -> dict[str, Any]:
        summary = self.get_paper_summary()
        tmp = self._status_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(summary, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, self._status_path)
        return summary
