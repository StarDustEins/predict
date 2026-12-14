"""Trade filters and per-alias aggregation."""

from __future__ import annotations

from dataclasses import dataclass, field

from poly_mm.copy_follow.events import ActivityEvent, event_from_dict, event_to_dict

_OWN_BOOK = "up or down"
_SPORTS_MARKERS = ("nfl", "nba", "mlb", "nhl", "soccer", "moneyline", "spread")
_NEAR_SETTLEMENT_SEC = 600


@dataclass(frozen=True, slots=True)
class Signal:
    """One aggregated copy signal for a single alias."""

    alias: str
    condition_id: str
    outcome: str
    side: str
    token_id: str
    timestamp: int
    vwap: float
    window_usdc: float
    window_size: float
    title: str
    slug: str


@dataclass
class _Bucket:
    trades: list[ActivityEvent] = field(default_factory=list)
    cooldown_until: int = 0


def trade_skip_reason(event: ActivityEvent, blocklist: list[str]) -> str | None:
    """Return a skip reason, or None when the trade may enter the aggregator.

    Sports markets are skipped only when an end timestamp is present and is
    under 600 seconds after the event time, and the title or slug has a marker.
    A missing end timestamp is never invented and never skips the trade.
    """
    blob = f"{event.title}\n{event.slug}".lower()
    markers = [_OWN_BOOK, *[item for item in blocklist if item]]
    if any(marker.lower() in blob for marker in markers):
        return "title_blocklist"
    if event.end_ts is None:
        return None
    remaining = event.end_ts - event.timestamp
    if remaining < 0 or remaining >= _NEAR_SETTLEMENT_SEC:
        return None
    if any(marker in blob for marker in _SPORTS_MARKERS):
        return "near_settlement"
    return None


class Aggregator:
    """Sliding window per ``(alias, condition, outcome, side)``.

    After a signal, further trades for that key are ignored until
    ``aggregate_window_sec`` after the signal timestamp.
    """

    def __init__(self, window_sec: int) -> None:
        self.window_sec = int(window_sec)
        self._buckets: dict[tuple[str, str, str, str], _Bucket] = {}

    def ingest_all(
        self,
        events: list[ActivityEvent],
        *,
        min_trigger_usd: float,
    ) -> list[Signal]:
        ordered = sorted(
            events,
            key=lambda event: (event.timestamp, event.transaction_hash, event.token_id),
        )
        signals: list[Signal] = []
        index = 0
        while index < len(ordered):
            timestamp = ordered[index].timestamp
            group: list[ActivityEvent] = []
            while index < len(ordered) and ordered[index].timestamp == timestamp:
                group.append(ordered[index])
                index += 1
            signals.extend(self._ingest_timestamp(group, timestamp, min_trigger_usd))
        return signals

    def _ingest_timestamp(
        self,
        group: list[ActivityEvent],
        timestamp: int,
        min_trigger_usd: float,
    ) -> list[Signal]:
        pending: dict[tuple[str, str, str, str], list[ActivityEvent]] = {}
        for event in group:
            key = (event.alias, event.condition_id, event.outcome, event.side.upper())
            bucket = self._buckets.setdefault(key, _Bucket())
            if bucket.cooldown_until and timestamp < bucket.cooldown_until:
                continue
            pending.setdefault(key, []).append(event)

        emitted: list[Signal] = []
        cutoff = timestamp - self.window_sec
        for key, events in pending.items():
            bucket = self._buckets[key]
            bucket.trades = [trade for trade in bucket.trades if trade.timestamp >= cutoff]
            bucket.trades.extend(events)
            window_usdc = sum(trade.usdc_size for trade in bucket.trades)
            if window_usdc < min_trigger_usd:
                continue
            window_size = sum(trade.size for trade in bucket.trades)
            if window_size <= 0:
                continue
            vwap = sum(trade.price * trade.size for trade in bucket.trades) / window_size
            latest = bucket.trades[-1]
            emitted.append(
                Signal(
                    alias=key[0],
                    condition_id=key[1],
                    outcome=key[2],
                    side=key[3],
                    token_id=latest.token_id,
                    timestamp=timestamp,
                    vwap=vwap,
                    window_usdc=window_usdc,
                    window_size=window_size,
                    title=latest.title,
                    slug=latest.slug,
                )
            )
            bucket.trades = []
            bucket.cooldown_until = timestamp + self.window_sec
        return emitted

    def dump_state(self) -> dict[str, object]:
        buckets: list[dict[str, object]] = []
        for key, bucket in self._buckets.items():
            if not bucket.trades and not bucket.cooldown_until:
                continue
            alias, condition_id, outcome, side = key
            buckets.append(
                {
                    "alias": alias,
                    "condition_id": condition_id,
                    "outcome": outcome,
                    "side": side,
                    "cooldown_until": bucket.cooldown_until,
                    "trades": [event_to_dict(trade) for trade in bucket.trades],
                }
            )
        return {"window_sec": self.window_sec, "buckets": buckets}

    def load_state(self, raw: dict[str, object]) -> None:
        if int(raw.get("window_sec", self.window_sec)) != self.window_sec:
            return
        items = raw.get("buckets")
        if not isinstance(items, list):
            return
        for item in items:
            if not isinstance(item, dict):
                continue
            key = (
                str(item.get("alias") or ""),
                str(item.get("condition_id") or ""),
                str(item.get("outcome") or ""),
                str(item.get("side") or ""),
            )
            trades_raw = item.get("trades")
            trades: list[ActivityEvent] = []
            if isinstance(trades_raw, list):
                for payload in trades_raw:
                    if isinstance(payload, dict):
                        trades.append(event_from_dict(payload))
            self._buckets[key] = _Bucket(
                trades=trades,
                cooldown_until=int(item.get("cooldown_until") or 0),
            )
