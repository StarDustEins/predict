"""Wallet health, daily drawdown, and consecutive feed-error backoff."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime


@dataclass(frozen=True, slots=True)
class WalletHealth:
    status: str
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class DrawdownDecision:
    halt_new_entries: bool
    is_first_observation: bool
    day_start_equity: float | None


def evaluate_wallet_health(week_pnl: float, month_pnl: float, all_pnl: float) -> WalletHealth:
    """Return ``ok`` or ``paused`` with the first matching reason.

    A negative week pauses when its absolute value is more than 10% of
    absolute all-time pnl. When all-time pnl is 0, any negative week pauses.
    A negative month pauses. A positive all-time pnl pauses when the month
    is more than 1.2 times that all-time pnl.
    """
    week_limit = abs(all_pnl) * 0.10
    if week_pnl < 0 and abs(week_pnl) > week_limit:
        return WalletHealth("paused", "week_pnl")
    if month_pnl < 0:
        return WalletHealth("paused", "month_pnl")
    if all_pnl > 0 and month_pnl > all_pnl * 1.2:
        return WalletHealth("paused", "month_exceeds_all")
    return WalletHealth("ok", None)


def evaluate_drawdown(
    *,
    day_start_equity: float | None,
    equity: float,
    daily_drawdown_halt: float,
    same_utc_day: bool,
) -> DrawdownDecision:
    """Halt new entries when the stored day-start equity has drawn down enough.

    The first observation of a UTC day stores that equity and does not halt.
    """
    if not same_utc_day or day_start_equity is None:
        return DrawdownDecision(
            halt_new_entries=False,
            is_first_observation=True,
            day_start_equity=equity,
        )
    if day_start_equity <= 0:
        return DrawdownDecision(
            halt_new_entries=False,
            is_first_observation=False,
            day_start_equity=day_start_equity,
        )
    drawdown = (day_start_equity - equity) / day_start_equity
    return DrawdownDecision(
        halt_new_entries=drawdown >= daily_drawdown_halt,
        is_first_observation=False,
        day_start_equity=day_start_equity,
    )


def next_api_error_state(
    consecutive: int,
    *,
    ok: bool,
    max_errors: int,
) -> tuple[int, bool]:
    """Advance the consecutive feed-error counter. A success resets it to zero."""
    if ok:
        return 0, False
    updated = consecutive + 1
    return updated, updated >= max_errors


def utc_day(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=UTC).date().isoformat()
