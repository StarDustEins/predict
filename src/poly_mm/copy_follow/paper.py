"""Copy-follow runner. Live submission requires an armed gateway and live wallet."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from poly_mm.copy_follow.config import CopyFollowConfig, WalletConfig, load_config
from poly_mm.copy_follow.events import ActivityEvent, route_event
from poly_mm.copy_follow.execution import Intent, clip_live_order, plan_buy, plan_sell
from poly_mm.copy_follow.feed import (
    BookQuote,
    PositionSync,
    activity_url,
    book_url,
    leaderboard_url,
    make_urllib_transport,
    parse_activity_payload,
    parse_book,
    parse_leaderboard_pnl,
    parse_positions_payload,
    positions_url,
)
from poly_mm.copy_follow.fixed import crosses_in_full, fixed_plan, reserved
from poly_mm.copy_follow.ledger import Ledger
from poly_mm.copy_follow.live import CASH_RESERVE_USDC, LiveSubmit
from poly_mm.copy_follow.notify import format_fill, send_telegram
from poly_mm.copy_follow.risk import (
    evaluate_drawdown,
    evaluate_wallet_health,
    next_api_error_state,
    utc_day,
)
from poly_mm.copy_follow.signals import Aggregator, Signal, trade_skip_reason
from poly_mm.copy_follow.sizing import size_buy, size_sell
from poly_mm.ledger_book import BookUpdate, CopyFill, apply_book

DEFAULT_DB = Path("data/paper/copy_follow/copy_follow.sqlite3")
Transport = Any
Clock = Any


@dataclass
class RunSummary:
    text: str
    signals: list[Signal] = field(default_factory=list)
    skip_reasons: list[str] = field(default_factory=list)
    intents: list[Intent] = field(default_factory=list)
    backoff: bool = False
    halt_new_entries: bool = False
    api_errors: int = 0
    last_feed_error: str | None = None
    live_sent: int = 0
    live_notes: list[str] = field(default_factory=list)


class PaperRunner:
    """One-shot paper pass. Transports and the clock are injectable."""

    def __init__(
        self,
        config: CopyFollowConfig,
        db_path: str | Path,
        *,
        clock: Clock | None = None,
        activity_transport: Transport | None = None,
        positions_transport: Transport | None = None,
        book_transport: Transport | None = None,
        leaderboard_transport: Transport | None = None,
        gateway: Any | None = None,
        armed: bool = False,
        notifier: Any | None = None,
        publisher: Any | None = None,
    ) -> None:
        self.config = config
        self.clock = clock or time.time
        self.activity_transport = activity_transport
        self.positions_transport = positions_transport
        self.book_transport = book_transport
        self.leaderboard_transport = leaderboard_transport
        self.gateway = gateway
        self.notifier = notifier
        self.publisher = publisher
        self.armed = armed and config.execution == "live"
        self.started_at = int(self.clock())
        self.ledger = Ledger(db_path)
        self.api_errors = 0
        self.backoff = False
        self.last_feed_error: str | None = None
        self._collateral: float | None = None
        self._collateral_checked = False

    def close(self) -> None:
        self.ledger.close()

    def __enter__(self) -> PaperRunner:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def run_once(self, *, health: bool = False) -> RunSummary:
        """Poll enabled wallets once, update the ledger, and plan intents."""
        self._load_runtime()
        self._collateral = None
        self._collateral_checked = False
        now = int(self.clock())
        self._live_notes = []
        if self.config.fixed_paper_usdc is not None:
            self._poll_paper(now)
        halt = self._apply_drawdown()
        self._live_notes.extend(self._sync_open_fills())
        self._live_notes.extend(self._expire_live(now))
        aggregator = self._load_aggregator()
        signals: list[Signal] = []
        skip_reasons: list[str] = []
        intents: list[Intent] = []

        for wallet in self.config.wallets:
            if not wallet.enabled:
                continue
            sync = self._sync_positions(wallet)
            events = self._sync_activity(wallet)
            fresh = self._new_events(events, now)
            if wallet.fresh_only:
                # Never trade the initial historical page or replay a feed outage.
                observed = int(self.clock())
                fresh = [
                    event for event in fresh
                    if event.timestamp > self.started_at and 0 <= observed - event.timestamp <= 60
                ]
            wallet_signals = self._consume(wallet, fresh, aggregator, skip_reasons, now)
            signals.extend(wallet_signals)
            if health:
                self._apply_health(wallet, now)
            paused = self.ledger.is_paused(wallet.alias)
            for signal in wallet_signals:
                self._plan(
                    wallet,
                    signal,
                    sync,
                    halt=halt,
                    paused=paused,
                    skip_reasons=skip_reasons,
                    intents=intents,
                    now=now,
                )

        self.ledger.set_flag("agg_state", json.dumps(aggregator.dump_state()))
        self._store_runtime()
        collateral = (
            self._collateral_usdc() if self.armed and self.gateway is not None else None
        )
        text = _render_summary(
            signals=signals,
            skip_reasons=skip_reasons,
            intents=intents,
            backoff=self.backoff,
            halt=halt,
            api_errors=self.api_errors,
            last_feed_error=self.last_feed_error,
            armed=self.armed,
            live_sent=sum(1 for note in self._live_notes if note.startswith("LIVE_SUBMIT")),
            live_notes=self._live_notes,
            collateral=collateral,
        )
        return RunSummary(
            text=text,
            signals=signals,
            skip_reasons=skip_reasons,
            live_sent=sum(1 for note in self._live_notes if note.startswith("LIVE_SUBMIT")),
            live_notes=list(self._live_notes),
            intents=intents,
            backoff=self.backoff,
            halt_new_entries=halt,
            api_errors=self.api_errors,
            last_feed_error=self.last_feed_error,
        )

    def _load_runtime(self) -> None:
        raw_errors = self.ledger.get_flag("api_consecutive_errors")
        self.api_errors = int(raw_errors) if raw_errors else 0
        self.backoff = self.ledger.get_flag("api_backoff") == "1"
        self.last_feed_error = self.ledger.get_flag("last_feed_error")

    def _store_runtime(self) -> None:
        self.ledger.set_flag("api_consecutive_errors", str(self.api_errors))
        self.ledger.set_flag("api_backoff", "1" if self.backoff else "0")
        self.ledger.set_flag("last_feed_error", self.last_feed_error or "")

    def _note_feed(self, *, ok: bool, error: str | None = None) -> None:
        self.api_errors, self.backoff = next_api_error_state(
            self.api_errors,
            ok=ok,
            max_errors=self.config.max_consecutive_api_errors,
        )
        if ok:
            self.last_feed_error = None
        elif error:
            self.last_feed_error = error
        self._store_runtime()

    def _fetch(self, transport: Transport | None, url: str) -> tuple[Any | None, str | None]:
        if transport is None:
            self._note_feed(ok=False, error="missing_transport")
            return None, "missing_transport"
        try:
            payload = transport(url)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            self._note_feed(ok=False, error=message)
            return None, message
        self._note_feed(ok=True)
        return payload, None

    def _equity(self) -> float:
        if self.config.fixed_paper_usdc is not None:
            return self.config.total_equity_usdc + self.ledger.realized_total()
        raw = self.ledger.get_flag("paper_equity")
        if raw is None or raw == "":
            return float(self.config.total_equity_usdc)
        return float(raw)

    def _apply_drawdown(self) -> bool:
        day = utc_day(float(self.clock()))
        stored_day = self.ledger.get_flag("day_start_utc")
        raw_start = self.ledger.get_flag("day_start_equity")
        day_start = float(raw_start) if raw_start not in (None, "") else None
        equity = self._equity()
        decision = evaluate_drawdown(
            day_start_equity=day_start,
            equity=equity,
            daily_drawdown_halt=self.config.daily_drawdown_halt,
            same_utc_day=stored_day == day,
        )
        if decision.is_first_observation:
            self.ledger.set_flag("day_start_utc", day)
            self.ledger.set_flag("day_start_equity", f"{equity:.10f}")
            self.ledger.set_flag("HALT_NEW_ENTRIES", "0")
            return False
        self.ledger.set_flag("HALT_NEW_ENTRIES", "1" if decision.halt_new_entries else "0")
        return decision.halt_new_entries

    def _load_aggregator(self) -> Aggregator:
        aggregator = Aggregator(self.config.aggregate_window_sec)
        raw = self.ledger.get_flag("agg_state")
        if raw:
            loaded = json.loads(raw)
            if isinstance(loaded, dict):
                # A new fixed-size session must not aggregate legacy proportional signals.
                fixed = {w.alias for w in self.config.wallets if w.fixed_order_usdc}
                if fixed and isinstance(loaded.get("buckets"), list):
                    for bucket in loaded["buckets"]:
                        if bucket.get("alias") in fixed:
                            bucket["trades"] = [
                                trade for trade in bucket.get("trades", [])
                                if trade.get("timestamp", 0) > self.started_at
                            ]
                aggregator.load_state(loaded)
        return aggregator

    def _sync_positions(self, wallet: WalletConfig) -> PositionSync:
        expanded = wallet.expanded_positions or self.config.execution == "paper"
        limit = 1000 if wallet.expanded_positions else (500 if expanded else 100)
        url = positions_url(wallet.address, limit=limit)
        payload, err = self._fetch(self.positions_transport, url)
        if err or payload is None:
            return PositionSync(ok=False, incomplete=False, value=0.0, tokens={})
        return parse_positions_payload(payload, expanded=expanded)

    def _sync_activity(self, wallet: WalletConfig) -> list[ActivityEvent]:
        payload, err = self._fetch(self.activity_transport, activity_url(wallet.address))
        if err or payload is None:
            return []
        return parse_activity_payload(payload, alias=wallet.alias)

    def _new_events(self, events: list[ActivityEvent], now: int) -> list[ActivityEvent]:
        fresh: list[ActivityEvent] = []
        for event in events:
            if self.ledger.record_event(event, created_at=now):
                fresh.append(event)
        return fresh

    def _consume(
        self,
        wallet: WalletConfig,
        events: list[ActivityEvent],
        aggregator: Aggregator,
        skip_reasons: list[str],
        now: int,
    ) -> list[Signal]:
        tradable: list[ActivityEvent] = []
        for event in events:
            kind = route_event(event)
            if kind == "redeem":
                holds = event.condition_id and self.ledger.holds_condition(
                    wallet.alias,
                    event.condition_id,
                )
                if holds:
                    self.ledger.add_redeem(
                        alias=wallet.alias,
                        condition_id=event.condition_id,
                        token_id=event.token_id,
                        timestamp=event.timestamp,
                        transaction_hash=event.transaction_hash,
                        created_at=now,
                    )
                continue
            if kind != "trade":
                continue
            reason = trade_skip_reason(event, self.config.title_blocklist)
            if reason:
                self._skip(event, reason, skip_reasons, now)
                continue
            tradable.append(event)
        emitted = aggregator.ingest_all(tradable, min_trigger_usd=wallet.min_trigger_usd)
        for signal in emitted:
            self.ledger.add_signal(signal, created_at=now)
        return emitted

    def _apply_health(self, wallet: WalletConfig, now: int) -> None:
        pnls: list[float] = []
        for period in ("WEEK", "MONTH", "ALL"):
            payload, err = self._fetch(
                self.leaderboard_transport,
                leaderboard_url(wallet.address, period),
            )
            if err or payload is None:
                return
            pnl = parse_leaderboard_pnl(payload)
            if pnl is None:
                return
            pnls.append(pnl)
        decision = evaluate_wallet_health(pnls[0], pnls[1], pnls[2])
        self.ledger.save_wallet_health(
            wallet.alias,
            paused=decision.status == "paused",
            reason=decision.reason,
            week_pnl=pnls[0],
            month_pnl=pnls[1],
            all_pnl=pnls[2],
            updated_at=now,
        )

    def _plan(
        self,
        wallet: WalletConfig,
        signal: Signal,
        sync: PositionSync,
        *,
        halt: bool,
        paused: bool,
        skip_reasons: list[str],
        intents: list[Intent],
        now: int,
    ) -> None:
        if self.backoff:
            self._skip_signal(signal, "api_backoff", skip_reasons, now)
            return
        if sync.blocked:
            self._skip_signal(signal, "no_position_baseline", skip_reasons, now)
            return
        if self.config.fixed_paper_usdc is not None or wallet.fixed_order_usdc is not None:
            self._plan_fixed(wallet, signal, skip_reasons, intents, now, halt, paused)
            return
        if signal.side == "BUY":
            self._plan_buy(
                wallet,
                signal,
                sync,
                halt=halt,
                paused=paused,
                skip_reasons=skip_reasons,
                intents=intents,
                now=now,
            )
            return
        if signal.side == "SELL":
            self._plan_sell(wallet, signal, sync, skip_reasons, intents, now)

    def _poll_paper(self, now: int) -> None:
        for row in self.ledger.paper_orders():
            expires = row["created_at"] + row["ttl_sec"]
            if now >= expires:
                self.ledger.finish_paper(row["id"], "paper_expired")
                continue
            payload, err = self._fetch(self.book_transport, book_url(row["token_id"]))
            if err or not crosses_in_full(row, payload):
                continue
            if int(self.clock()) < expires:
                self._apply_fill(row, row["shares"], paper_id=row["id"])

    def _plan_fixed(
        self, wallet: WalletConfig, signal: Signal, reasons: list[str], intents: list[Intent],
        now: int, halt: bool, paused: bool,
    ) -> None:
        def skip(reason: str) -> None:
            self._skip_signal(signal, reason, reasons, now)

        paper = self.config.execution == "paper"
        target = self.config.fixed_paper_usdc if paper else wallet.fixed_order_usdc
        assert target is not None
        if not paper and self.ledger.get_flag(f"unconfirmed:{wallet.alias}"):
            return skip("unconfirmed_submit")
        orders = self.ledger.paper_orders() if paper else self.ledger.open_live_orders()
        if any(row["alias"] == wallet.alias and row["token_id"] == signal.token_id
               for row in orders):
            return skip("open_order")
        held = self.ledger.token_shares(wallet.alias, signal.token_id)
        if signal.side == "BUY":
            if halt or paused:
                return skip("HALT_NEW_ENTRIES" if halt else "paused")
            market = self.ledger.market_exposure(wallet.alias, signal.condition_id)
            market += reserved(orders, wallet.alias, signal.condition_id)
            equity = self.config.total_equity_usdc
            if market + target > equity * wallet.max_market_cap + 1e-9:
                return skip("market_cap")
            used = self.ledger.alias_exposure(wallet.alias) + reserved(orders, wallet.alias)
            budget = wallet.max_exposure_usdc if not paper else self._equity()
            assert budget is not None
            if self.ledger.capital_in_positions() + target > equity * (1 - self.config.cash_buffer):
                return skip("wallet_cap")
            if used + target > budget + 1e-9:
                return skip("wallet_cap")
        elif held <= 0:
            return skip("no_local_position")
        quote = self._quote(signal.token_id)
        if quote is None:
            return skip("book_unavailable")
        plan = fixed_plan(wallet, signal, quote, target=target,
                          min_shares=self.config.min_shares, held=held)
        if not plan.intents:
            return skip(plan.skip_reason or "not_sendable")
        if not paper:
            self._record_plan(wallet, signal, plan, reasons, intents, now)
            return
        intent = replace(plan.intents[0], status="paper_pending")
        if intent.usdc < self.config.min_order_usdc:
            return skip("min_order_usdc")
        self.ledger.add_intent(intent, created_at=now)
        intents.append(intent)

    def _plan_buy(
        self,
        wallet: WalletConfig,
        signal: Signal,
        sync: PositionSync,
        *,
        halt: bool,
        paused: bool,
        skip_reasons: list[str],
        intents: list[Intent],
        now: int,
    ) -> None:
        if halt:
            self._skip_signal(signal, "HALT_NEW_ENTRIES", skip_reasons, now)
            return
        if paused:
            self._skip_signal(signal, "paused", skip_reasons, now)
            return
        if signal.vwap < wallet.min_entry_price or signal.vwap > wallet.max_entry_price:
            self._skip_signal(signal, "price_band", skip_reasons, now)
            return
        baseline = max(sync.value, wallet.reference_equity_usdc)
        decision = size_buy(
            window_buy_usdc=signal.window_usdc,
            baseline=baseline,
            total_equity_usdc=self.config.total_equity_usdc,
            cash_buffer=self.config.cash_buffer,
            weight=wallet.weight,
            max_market_cap=wallet.max_market_cap,
            local_market_exposure=self.ledger.market_exposure(wallet.alias, signal.condition_id),
            capital_in_positions=self.ledger.capital_in_positions(),
            target_price=signal.vwap,
            min_order_usdc=self.config.min_order_usdc,
            min_shares=self.config.min_shares,
        )
        if not decision.ok:
            self._skip_signal(signal, decision.reason or "min_order_usdc", skip_reasons, now)
            return
        quote = self._quote(signal.token_id)
        if quote is None:
            self._skip_signal(signal, "book_unavailable", skip_reasons, now)
            return
        planned = plan_buy(
            alias=wallet.alias,
            condition_id=signal.condition_id,
            token_id=signal.token_id,
            target_price=signal.vwap,
            shares=decision.shares,
            order_usdc=decision.order_usdc,
            min_entry_price=wallet.min_entry_price,
            max_entry_price=wallet.max_entry_price,
            max_slippage=wallet.max_slippage,
            best_bid=quote.best_bid,
            best_ask=quote.best_ask,
            tick=quote.tick,
            tick_source=quote.tick_source,
        )
        self._record_plan(wallet, signal, planned, skip_reasons, intents, now)

    def _plan_sell(
        self,
        wallet: WalletConfig,
        signal: Signal,
        sync: PositionSync,
        skip_reasons: list[str],
        intents: list[Intent],
        now: int,
    ) -> None:
        pre_trade = sync.tokens.get(signal.token_id)
        local_shares = self.ledger.token_shares(wallet.alias, signal.token_id)
        decision = size_sell(
            sell_shares_target=signal.window_size,
            pre_trade_token_shares=pre_trade,
            local_shares=local_shares,
            target_price=signal.vwap,
            min_order_usdc=self.config.min_order_usdc,
            min_shares=self.config.min_shares,
        )
        if not decision.ok:
            self._skip_signal(signal, decision.reason or "no_position_baseline", skip_reasons, now)
            return
        quote = self._quote(signal.token_id)
        if quote is None:
            self._skip_signal(signal, "book_unavailable", skip_reasons, now)
            return
        planned = plan_sell(
            alias=wallet.alias,
            condition_id=signal.condition_id,
            token_id=signal.token_id,
            target_price=signal.vwap,
            shares=decision.shares,
            order_usdc=decision.order_usdc,
            best_bid=quote.best_bid,
            best_ask=quote.best_ask,
            tick=quote.tick,
            tick_source=quote.tick_source,
            remaining_shares=pre_trade,
        )
        self._record_plan(wallet, signal, planned, skip_reasons, intents, now)

    def _quote(self, token_id: str) -> BookQuote | None:
        payload, err = self._fetch(self.book_transport, book_url(token_id))
        if err or payload is None:
            return None
        return parse_book(payload)

    def _record_plan(
        self,
        wallet: WalletConfig,
        signal: Signal,
        planned: Any,
        skip_reasons: list[str],
        intents: list[Intent],
        now: int,
    ) -> None:
        if planned.skip_reason or not planned.intents:
            reason = planned.skip_reason or "post_only_would_cross"
            self._skip_signal(signal, reason, skip_reasons, now)
            return
        for intent in planned.intents:
            intent_id = self.ledger.add_intent(intent, created_at=now)
            intents.append(intent)
            self._maybe_send_live(
                wallet,
                intent_id,
                intent,
                now,
                outcome=signal.outcome,
                title=signal.title,
            )

    def _sync_open_fills(self) -> list[str]:
        """Record new matches on resting orders and notify once per new size."""
        notes: list[str] = []
        if self.gateway is None:
            return notes
        for row in self.ledger.open_live_orders():
            order_id = str(row["order_id"] or "")
            matched = float(row["filled_shares"] or 0)
            if not order_id:
                continue
            try:
                matched = max(matched, float(self.gateway.matched(order_id)))
            except Exception as exc:
                notes.append(f"LIVE_STATUS_FAIL order_id={order_id} {exc}")
                continue
            updated = self._apply_fill(row, matched)
            if updated is None:
                continue
            self.ledger.set_live_status(
                int(row["intent_id"]),
                "filled" if matched >= row["shares"] else "submitted",
                filled_shares=matched,
            )
            self._notify_fill(row, updated, matched, notes)
            notes.append(
                f"LIVE_FILL alias={row['alias']} side={row['side']} "
                f"delta={updated.filled_delta:.2f} matched={matched:.2f} order_id={order_id}"
            )
        return notes

    def _expire_live(self, now: int) -> list[str]:
        notes: list[str] = []
        if self.gateway is None:
            return notes
        for row in self.ledger.due_live_orders(now):
            order_id = str(row["order_id"] or "")
            matched = float(row["filled_shares"] or 0)
            if order_id:
                try:
                    matched = max(matched, float(self.gateway.matched(order_id)))
                except Exception as exc:
                    notes.append(f"LIVE_STATUS_FAIL order_id={order_id} {exc}")
                try:
                    self.gateway.cancel(order_id)
                except Exception as exc:
                    notes.append(f"LIVE_CANCEL_FAIL order_id={order_id} {exc}")
            if any(w.alias == row["alias"] and w.fixed_order_usdc for w in self.config.wallets):
                try:
                    final_size = self.gateway.confirmed_cancel(order_id)
                except Exception:
                    final_size = None
                if final_size is None or final_size < matched:
                    notes.append(f"LIVE_CANCEL_UNCONFIRMED order_id={order_id}")
                    continue
                matched = final_size
            updated = self._apply_fill(row, matched)
            if updated is not None:
                self._notify_fill(row, updated, matched, notes)
            self.ledger.set_live_status(int(row["intent_id"]), "cancelled", filled_shares=matched)
            notes.append(f"LIVE_CANCEL order_id={order_id} filled={matched:.2f}")
        return notes

    def _notify_fill(
        self,
        row: Any,
        updated: BookUpdate,
        matched: float,
        notes: list[str],
    ) -> None:
        outcome = str(row["outcome"] or "") if "outcome" in row.keys() else ""
        title = str(row["title"] or "") if "title" in row.keys() else ""
        fill = CopyFill(
            alias=str(row["alias"]),
            side=str(row["side"]),
            delta=updated.filled_delta,
            price=float(row["limit_price"]),
            matched=matched,
            shares=float(row["shares"]),
            order_id=str(row["order_id"] or ""),
            condition_id=str(row["condition_id"] or ""),
            token_id=str(row["token_id"] or ""),
            outcome=outcome,
            title=title,
            mode="LIVE" if self.armed else "PAPER",
            realized_pnl=updated.realized_pnl,
            realized_delta=updated.realized_delta,
            bought_usdc=updated.bought_usdc,
            position_shares=updated.shares,
        )
        if self.publisher is not None:
            try:
                self.publisher(fill)
            except Exception as exc:
                notes.append(f"LIVE_LEDGER_FAIL order_id={row['order_id']} {exc}")
        if self.notifier is None:
            return
        try:
            self.notifier(format_fill(
                alias=fill.alias,
                side=fill.side,
                delta=fill.delta,
                price=fill.price,
                matched=fill.matched,
                shares=fill.shares,
                order_id=fill.order_id,
                outcome=fill.outcome,
                title=fill.title,
                mode=fill.mode,
            ))
        except Exception as exc:
            notes.append(f"LIVE_TG_FAIL order_id={row['order_id']} {exc}")

    def _maybe_send_live(
        self,
        wallet: WalletConfig,
        intent_id: int,
        intent: Intent,
        now: int,
        outcome: str = "",
        title: str = "",
    ) -> None:
        if not self.armed or not wallet.live or self.gateway is None:
            return
        cap = self.config.max_live_order_usdc
        if cap is None:
            return
        clipped = clip_live_order(
            intent,
            max_usdc=cap,
            min_shares=self.config.min_shares,
            # Fixed orders are floored to 0.01 shares at the actual limit price.
            min_usdc=self.config.min_order_usdc - (0.01 if wallet.fixed_order_usdc else 0),
        )
        if clipped is None:
            self._live_notes.append(
                f"LIVE_SKIP alias={intent.alias} side={intent.side} reason=not_sendable"
            )
            return
        fixed = wallet.fixed_order_usdc
        value = clipped.shares * clipped.limit_price
        if fixed is not None:
            if value > fixed + 1e-9 or value < fixed - 0.01:
                self._live_notes.append(f"LIVE_SKIP alias={wallet.alias} reason=fixed_amount")
                return
            if clipped.side == "BUY":
                used = self.ledger.alias_exposure(wallet.alias)
                used += reserved(self.ledger.open_live_orders(), wallet.alias)
                if used + value > (wallet.max_exposure_usdc or 0) + 1e-9:
                    self._live_notes.append(f"LIVE_SKIP alias={wallet.alias} reason=wallet_cap")
                    return
        if self.ledger.has_open_live(intent.alias, intent.token_id, intent.side):
            self._live_notes.append(
                f"LIVE_SKIP alias={intent.alias} token={intent.token_id} reason=open_order"
            )
            return
        if clipped.side == "BUY":
            pending = sum(
                (row["shares"] - row["filled_shares"]) * row["limit_price"]
                for row in self.ledger.open_live_orders()
                if row["alias"] == wallet.alias
                and row["condition_id"] == clipped.condition_id
                and row["side"] == "BUY"
            )
            held = self.ledger.market_exposure(wallet.alias, clipped.condition_id)
            market_cap = self.config.total_equity_usdc * wallet.max_market_cap
            if held + pending + clipped.shares * clipped.limit_price > market_cap + 1e-9:
                self._live_notes.append(f"LIVE_SKIP alias={wallet.alias} reason=market_cap")
                return
        cash = self._collateral_usdc() if not fixed or clipped.side == "BUY" else 0.0
        if cash is None:
            self._live_notes.append("LIVE_SKIP reason=balance_unknown")
            return
        if (not fixed or clipped.side == "BUY") and cash < clipped.usdc + CASH_RESERVE_USDC:
            self._live_notes.append(
                f"LIVE_SKIP alias={intent.alias} reason=insufficient_cash cash={cash:.2f}"
            )
            return
        pending_key = f"unconfirmed:{wallet.alias}"
        if fixed:
            self.ledger.set_flag(pending_key, str(intent_id))
        try:
            result: LiveSubmit = self.gateway.submit(
                token_id=clipped.token_id,
                side=clipped.side,
                price=clipped.limit_price,
                shares=clipped.shares,
            )
        except Exception as exc:
            self._live_notes.append(f"LIVE_REJECT alias={intent.alias} {exc}")
            print(f"LIVE_REJECT alias={intent.alias} {exc}", flush=True)
            return
        if not result.accepted or not result.order_id:
            if fixed and not result.accepted and not result.order_id:
                self.ledger.set_flag(pending_key, "")
            self._live_notes.append(
                f"LIVE_REJECT alias={intent.alias} side={clipped.side} {result.message}"
            )
            print(
                f"LIVE_REJECT alias={intent.alias} side={clipped.side} {result.message}",
                flush=True,
            )
            return
        self.ledger.insert_live_order(
            intent_id=intent_id,
            order_id=result.order_id,
            status="submitted",
            token_id=clipped.token_id,
            alias=clipped.alias,
            condition_id=clipped.condition_id,
            side=clipped.side,
            limit_price=clipped.limit_price,
            shares=clipped.shares,
            usdc=clipped.usdc,
            expire_at=now + clipped.ttl_sec,
            outcome=outcome,
            title=title,
        )
        if fixed:
            self.ledger.set_flag(pending_key, "")
            if clipped.side == "BUY":
                self._collateral = cash - value
        note = (
            f"LIVE_SUBMIT alias={clipped.alias} side={clipped.side} "
            f"usdc={clipped.usdc:.2f} shares={clipped.shares:.2f} "
            f"px={clipped.limit_price:.4f} order_id={result.order_id}"
        )
        self._live_notes.append(note)
        print(note, flush=True)

    def _collateral_usdc(self) -> float | None:
        if self._collateral_checked:
            return self._collateral
        self._collateral_checked = True
        try:
            self._collateral = float(self.gateway.collateral_usdc())
        except Exception as exc:
            self._collateral = None
            self._live_notes.append(f"LIVE_SKIP reason=balance_unknown {exc}")
        return self._collateral

    def _apply_fill(
        self, row: Any, matched: float, *, paper_id: int | None = None,
    ) -> BookUpdate | None:
        previous = float(row["filled_shares"] or 0)
        delta = matched - previous
        if delta <= 1e-9:
            return None
        alias = str(row["alias"])
        token_id = str(row["token_id"])
        side = str(row["side"]).upper()
        price = float(row["limit_price"])
        held, cost, realized, bought = self.ledger.position_state(alias, token_id)
        updated = apply_book(
            shares=held,
            cost_usdc=cost,
            realized_pnl=realized,
            bought_usdc=bought,
            side=side,
            delta=delta,
            price=price,
        )
        if updated.filled_delta <= 1e-9:
            return None
        outcome = str(row["outcome"] or "") if "outcome" in row.keys() else ""
        self.ledger.set_position(
            alias,
            token_id,
            str(row["condition_id"]),
            outcome,
            updated.shares,
            updated.cost_usdc,
            updated.realized_pnl,
            updated.bought_usdc,
            paper_id=paper_id,
            live_fill=(int(row["intent_id"]), matched) if paper_id is None else None,
        )
        return updated

    def _skip(
        self,
        event: ActivityEvent,
        reason: str,
        skip_reasons: list[str],
        now: int,
    ) -> None:
        skip_reasons.append(reason)
        self.ledger.add_skip(
            alias=event.alias,
            condition_id=event.condition_id,
            outcome=event.outcome,
            side=event.side,
            token_id=event.token_id,
            timestamp=event.timestamp,
            reason=reason,
            created_at=now,
        )

    def _skip_signal(
        self,
        signal: Signal,
        reason: str,
        skip_reasons: list[str],
        now: int,
    ) -> None:
        skip_reasons.append(reason)
        self.ledger.add_skip(
            alias=signal.alias,
            condition_id=signal.condition_id,
            outcome=signal.outcome,
            side=signal.side,
            token_id=signal.token_id,
            timestamp=signal.timestamp,
            reason=reason,
            created_at=now,
        )


def _render_summary(
    *,
    signals: list[Signal],
    skip_reasons: list[str],
    intents: list[Intent],
    backoff: bool,
    halt: bool,
    api_errors: int,
    last_feed_error: str | None,
    armed: bool = False,
    live_sent: int = 0,
    live_notes: list[str] | None = None,
    collateral: float | None = None,
) -> str:
    counts = Counter(skip_reasons)
    skip_text = ",".join(f"{name}:{count}" for name, count in sorted(counts.items())) or "-"
    slips = [intent.slippage for intent in intents]
    slip_avg = sum(slips) / len(slips) if slips else 0.0
    lines = [
        "copy-follow live" if armed else "copy-follow paper",
        (
            f"signals={len(signals)} skips={len(skip_reasons)} ({skip_text}) "
            f"intents={len(intents)} live_sent={live_sent}"
        ),
        f"slippage_avg={slip_avg:.4f}",
        f"api_errors={api_errors} backoff={int(backoff)} halt_new_entries={int(halt)}",
    ]
    if armed:
        cash = "unknown" if collateral is None else f"{collateral:.2f}"
        lines.append(f"collateral_usdc={cash}")
    for note in live_notes or []:
        lines.append(note)
    if backoff:
        detail = last_feed_error or "feed_error"
        lines.append(f"backoff_reason=consecutive_feed_errors:{api_errors} {detail}")
    return "\n".join(lines)


def _health_due(runner: PaperRunner, *, interval_sec: int) -> bool:
    raw = runner.ledger.get_flag("last_health_at")
    if not raw:
        return True
    try:
        last = int(float(raw))
    except ValueError:
        return True
    return int(time.time()) - last >= interval_sec


def main(argv: list[str] | None = None) -> int:
    """CLI entry. Exit 2 on a bad config. A feed error still exits 0."""
    parser = argparse.ArgumentParser(prog="poly_mm.copy_follow.paper")
    parser.add_argument("--config", required=True)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=float, default=8.0)
    parser.add_argument("--health", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--db")
    args = parser.parse_args(argv)
    if not args.once and not args.watch and not args.health:
        return 2
    if args.execute != args.yes:
        return 2
    if args.interval < 5:
        return 2
    try:
        config = load_config(args.config)
    except (OSError, json.JSONDecodeError, ValidationError, ValueError):
        return 2
    if args.execute and config.execution != "live":
        return 2
    gateway = None
    if args.execute:
        try:
            from poly_mm.copy_follow.live import PolymarketGateway

            gateway = PolymarketGateway.from_env(args.env_file)
        except KeyError as exc:
            print(f"missing live credentials: {exc}", flush=True)
            return 2
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    transport = make_urllib_transport(proxy_url=proxy)
    publisher = None
    if args.execute:
        from poly_mm.ledger_book import writer_from_env

        publisher = writer_from_env()
        if publisher is None:
            print("LIVE_LEDGER_SKIP reason=no_pg_dsn", flush=True)
        else:
            print("LIVE_LEDGER_READY", flush=True)
    runner = PaperRunner(
        config,
        args.db or (config.paper_db if config.execution == "paper" else None) or DEFAULT_DB,
        activity_transport=transport,
        positions_transport=transport,
        book_transport=transport,
        leaderboard_transport=transport,
        gateway=gateway,
        armed=args.execute,
        notifier=send_telegram if args.execute else None,
        publisher=publisher,
    )
    try:
        while True:
            health = args.health or _health_due(runner, interval_sec=6 * 3600)
            summary = runner.run_once(health=health)
            if health:
                runner.ledger.set_flag("last_health_at", str(int(time.time())))
            print(summary.text, flush=True)
            if not args.watch:
                return 0
            time.sleep(args.interval)
    finally:
        if gateway is not None:
            gateway.close()
        runner.close()


if __name__ == "__main__":
    raise SystemExit(main())
