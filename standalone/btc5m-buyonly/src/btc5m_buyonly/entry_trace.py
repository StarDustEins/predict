"""Bounded diagnostics for the entry interval. No file I/O on the quote path."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from btc5m_buyonly.state_machine import BookTop, WindowStateMachine


class EntryTrace:
    def __init__(self, sm: WindowStateMachine) -> None:
        guard = sm.params.entry_guard
        assert guard is not None
        self.start = sm.window_start_ns + round(sm.params.min_open_sec * 1e9)
        self.end = (
            sm.window_start_ns
            + round(sm.params.max_entry_elapsed_sec(sm.duration_sec) * 1e9)
            - guard.cancel_ms * 1_000_000
        )
        self.checks = self.fresh = self.evaluations = self.confirmed = 0
        self.max_age_ns = guard.max_feed_age_ms * 1_000_000
        self.stale = {"spot": 0, "up": 0, "down": 0}
        self.first_fresh_ns: int | None = None
        self.registered_ns: int | None = None
        self.blocked: dict[str, int] = {}
        self.samples: dict[str, dict[str, Any]] = {}
        self.submitted_ns: int | None = None
        self.side: str | None = None
        self.book: BookTop | None = None
        self.cap: float | None = None

    def active(self, now: int) -> bool:
        return self.submitted_ns is None and self.start <= now < self.end

    def check_feed(self, now: int, spot: int, up: int, down: int) -> None:
        if not self.active(now):
            return
        self.checks += 1
        fresh = True
        for source, ts in (("spot", spot), ("up", up), ("down", down)):
            if ts <= 0 or now - ts > self.max_age_ns:
                self.stale[source] += 1
                fresh = False
        if fresh:
            self.fresh += 1
            if self.first_fresh_ns is None:
                self.first_fresh_ns = now

    def begin(self, now: int, side: str, book: BookTop) -> None:
        if self.active(now):
            self.evaluations += 1
            self.side, self.book, self.cap = side, book, None

    def note(self, sm: WindowStateMachine, now: int, reason: str) -> None:
        if not self.active(now) or reason == "build_attempted":
            return
        self.blocked[reason] = self.blocked.get(reason, 0) + 1
        if reason in self.samples:
            return
        book = self.book
        self.samples[reason] = {
            "elapsed_ms": (now - sm.window_start_ns) // 1_000_000,
            "spot": sm.last_spot,
            "anchor": sm.spot_open,
            "side": self.side,
            "bid": book.bid if book else None,
            "ask": book.ask if book else None,
            "ask_size": book.ask_size if book else None,
            "fair_up": sm.last_p_twap_bs_up,
            "bid_cap": self.cap,
            "ret_30s_bps": sm.shock_monitor.ret_30s_bps,
            "sigma_1m_bps": sm.vol_estimator.sigma_1m_bps,
        }

    def summary(self, sm: WindowStateMachine, complete: bool) -> dict[str, Any]:
        return {
            "condition_id": sm.condition_id,
            "complete": complete
            and (self.registered_ns is None or self.registered_ns <= self.start),
            "registered_ns": self.registered_ns,
            "eligible_start_ns": self.start,
            "eligible_end_ns": self.end,
            "feed_checks": self.checks,
            "fresh_checks": self.fresh,
            "first_fresh_ns": self.first_fresh_ns,
            "stale_checks": dict(self.stale),
            "evaluations": self.evaluations,
            "confirmations": self.confirmed,
            "submitted_ns": self.submitted_ns,
            "blocked": dict(self.blocked),
            "first_examples": dict(self.samples),
        }
