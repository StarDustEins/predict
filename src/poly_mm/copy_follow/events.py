"""Normalize Polymarket activity rows into frozen events."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

LOG_ONLY_TYPES = frozenset({"SPLIT", "CONVERSION", "MERGE", "REWARD", "YIELD"})

_END_KEYS = (
    "end_timestamp",
    "endtimestamp",
    "end_ts",
    "endts",
    "end_time",
    "endtime",
)


@dataclass(frozen=True, slots=True)
class ActivityEvent:
    """One activity row that survived normalization."""

    event_type: str
    slug: str
    title: str
    timestamp: int
    outcome: str
    price: float
    size: float
    usdc_size: float
    transaction_hash: str
    condition_id: str
    token_id: str
    side: str
    end_ts: int | None
    alias: str = ""

    def idempotency_key(self) -> tuple[str, str, str, int, str, float]:
        """Identity of one fill for one alias. The same chain fill can belong to two wallets."""
        return (
            self.alias,
            self.transaction_hash,
            self.token_id,
            self.timestamp,
            self.side,
            self.size,
        )


def _lower_map(row: dict[str, Any]) -> dict[str, Any]:
    return {str(key).lower(): value for key, value in row.items()}


def _pick(lower: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in lower and lower[key] is not None:
            return lower[key]
    return None


def _as_float(value: Any, default: float | None = None) -> float | None:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _end_ts(lower: dict[str, Any]) -> int | None:
    raw = _pick(lower, *_END_KEYS)
    if raw is None or raw == "":
        return None
    return _as_int(raw)


def normalize_activity_row(row: Any, *, alias: str) -> ActivityEvent | None:
    """Return an event, or None when the row is malformed and must be dropped.

    A TRADE with no side becomes BUY only when both size and usdc size are positive.
    """
    if not isinstance(row, dict):
        return None
    lower = _lower_map(row)
    event_type = str(_pick(lower, "type") or "").strip().upper()
    if not event_type:
        return None

    timestamp = _as_int(_pick(lower, "timestamp"))
    if timestamp is None:
        return None
    size = _as_float(_pick(lower, "size"), 0.0)
    usdc_size = _as_float(_pick(lower, "usdc_size", "usdcsize"), 0.0)
    price = _as_float(_pick(lower, "price"), 0.0)
    if size is None or usdc_size is None or price is None:
        return None

    side_raw = _pick(lower, "side")
    side = "" if side_raw in (None, "") else str(side_raw).strip().upper()
    if event_type == "TRADE" and not side:
        if size > 0 and usdc_size > 0:
            side = "BUY"
        else:
            return None
    if event_type == "TRADE" and side not in {"BUY", "SELL"}:
        return None

    transaction_hash = str(_pick(lower, "transaction_hash", "transactionhash") or "").strip()
    condition_id = str(_pick(lower, "condition_id", "conditionid") or "").strip()
    token_id = str(_pick(lower, "token_id", "tokenid", "asset") or "").strip()
    if event_type == "TRADE" and not (transaction_hash and condition_id and token_id):
        return None
    if event_type == "TRADE" and price <= 0:
        return None

    return ActivityEvent(
        event_type=event_type,
        slug=str(_pick(lower, "slug") or ""),
        title=str(_pick(lower, "title") or ""),
        timestamp=timestamp,
        outcome=str(_pick(lower, "outcome") or ""),
        price=price,
        size=size,
        usdc_size=usdc_size,
        transaction_hash=transaction_hash,
        condition_id=condition_id,
        token_id=token_id,
        side=side,
        end_ts=_end_ts(lower),
        alias=alias,
    )


def route_event(event: ActivityEvent) -> str:
    """Classify an event as ``trade``, ``redeem``, or ``log``."""
    if event.event_type == "TRADE":
        return "trade"
    if event.event_type == "REDEEM":
        return "redeem"
    return "log"


def event_to_dict(event: ActivityEvent) -> dict[str, Any]:
    return asdict(event)


def event_from_dict(payload: dict[str, Any]) -> ActivityEvent:
    return ActivityEvent(**payload)
