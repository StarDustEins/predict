"""Read-only Polymarket data and book fetches. One page, GET only."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

from poly_mm.copy_follow.events import ActivityEvent, normalize_activity_row

DATA_API = "https://data-api.polymarket.com"
CLOB_API = "https://clob.polymarket.com"
_USER_AGENT = "poly-mm-copy-follow/1.0"
_PAGE_LIMIT = 100


def activity_url(address: str) -> str:
    query = urllib.parse.urlencode({"user": address, "limit": str(_PAGE_LIMIT)})
    return f"{DATA_API}/v2/activity?{query}"


def positions_url(address: str, *, limit: int = _PAGE_LIMIT) -> str:
    query = urllib.parse.urlencode({"user": address, "limit": str(limit)})
    return f"{DATA_API}/v2/positions?{query}"


def leaderboard_url(address: str, time_period: str) -> str:
    query = urllib.parse.urlencode({"user": address, "timePeriod": time_period})
    return f"{DATA_API}/v2/leaderboard?{query}"


def book_url(token_id: str) -> str:
    query = urllib.parse.urlencode({"token_id": token_id})
    return f"{CLOB_API}/book?{query}"


def make_urllib_transport(
    opener: urllib.request.OpenerDirector | None = None,
    timeout: float = 10.0,
    proxy_url: str | None = None,
) -> Any:
    """GET JSON with a short User-Agent. Pass an opener in tests; the CLI uses the default."""
    if opener is None:
        if proxy_url:
            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url})
            )
        else:
            opener = urllib.request.build_opener()

    def _get(url: str) -> Any:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": _USER_AGENT, "Accept": "application/json"},
        )
        with opener.open(request, timeout=timeout) as response:
            body = response.read().decode("utf-8", errors="ignore")
        return json.loads(body)

    return _get


def _rows(payload: Any) -> list[Any]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        lower = {str(key).lower(): value for key, value in payload.items()}
        for key in ("data", "activities", "activity", "positions", "history", "results"):
            value = lower.get(key)
            if isinstance(value, list):
                return value
        if "type" in lower or "timestamp" in lower or "bids" in lower:
            return [payload]
    return []


def parse_activity_payload(payload: Any, *, alias: str) -> list[ActivityEvent]:
    events: list[ActivityEvent] = []
    for row in _rows(payload):
        event = normalize_activity_row(row, alias=alias)
        if event is not None:
            events.append(event)
    return events


@dataclass(frozen=True, slots=True)
class PositionSync:
    ok: bool
    incomplete: bool
    value: float
    tokens: dict[str, float]

    @property
    def blocked(self) -> bool:
        return (not self.ok) or self.incomplete


def _lower(row: dict[str, Any]) -> dict[str, Any]:
    return {str(key).lower(): value for key, value in row.items()}


def _position_value(row: dict[str, Any]) -> float:
    lower = _lower(row)
    if "currentvalue" in lower and lower["currentvalue"] is not None:
        return float(lower["currentvalue"])
    if "current_value" in lower and lower["current_value"] is not None:
        return float(lower["current_value"])
    size = float(lower.get("size") or 0.0)
    raw_price = lower.get("curprice", lower.get("cur_price", 0.0))
    price = float(raw_price or 0.0)
    return size * price


def _token_size(row: dict[str, Any]) -> tuple[str, float | None]:
    lower = _lower(row)
    token_id = ""
    for key in ("token_id", "tokenid", "asset"):
        raw = lower.get(key)
        if raw not in (None, ""):
            token_id = str(raw)
            break
    if "size" not in lower or lower["size"] is None:
        return token_id, None
    try:
        return token_id, float(lower["size"])
    except (TypeError, ValueError):
        return token_id, None


def parse_positions_payload(payload: Any, *, expanded: bool = False) -> PositionSync:
    """Require explicit end-of-page evidence for larger snapshots."""
    rows = [row for row in _rows(payload) if isinstance(row, dict)]
    incomplete = len(rows) >= _PAGE_LIMIT
    pagination = payload.get("pagination") if isinstance(payload, dict) else None
    if expanded and isinstance(pagination, dict):
        incomplete = (
            pagination.get("has_more") is not False
            or bool(pagination.get("next_cursor"))
            or pagination.get("offset", 0) != 0
        )
    value = 0.0
    tokens: dict[str, float] = {}
    for row in rows:
        try:
            value += _position_value(row)
        except (TypeError, ValueError):
            continue
        if expanded and "current_size" in row:
            row = {**row, "size": row["current_size"]}
        token_id, size = _token_size(row)
        if token_id and size is not None:
            tokens[token_id] = tokens.get(token_id, 0.0) + size
    return PositionSync(ok=True, incomplete=incomplete, value=value, tokens=tokens)


def parse_leaderboard_pnl(payload: Any) -> float | None:
    """Read ``pnl``, ``realizedPnl``, or ``profit`` from one leaderboard payload."""
    candidates: list[dict[str, Any]] = []
    if isinstance(payload, dict):
        candidates.append(payload)
    for row in _rows(payload):
        if isinstance(row, dict) and row not in candidates:
            candidates.append(row)
    for row in candidates:
        lower = {str(key).lower(): value for key, value in row.items()}
        for key in ("pnl", "realizedpnl", "profit"):
            if key not in lower or lower[key] in (None, ""):
                continue
            try:
                return float(lower[key])
            except (TypeError, ValueError):
                continue
    return None


@dataclass(frozen=True, slots=True)
class BookQuote:
    best_bid: float
    best_ask: float
    tick: float
    tick_source: str


def _level_prices(levels: Any) -> list[float]:
    prices: list[float] = []
    if not isinstance(levels, list):
        return prices
    for level in levels:
        raw: Any
        if isinstance(level, dict):
            lower = {str(key).lower(): value for key, value in level.items()}
            raw = lower.get("price")
        elif isinstance(level, (list, tuple)) and level:
            raw = level[0]
        else:
            continue
        try:
            prices.append(float(raw))
        except (TypeError, ValueError):
            continue
    return prices


def parse_book(payload: Any) -> BookQuote | None:
    """Best bid, best ask, and the tick size actually used."""
    if not isinstance(payload, dict):
        return None
    lower = {str(key).lower(): value for key, value in payload.items()}
    bids = _level_prices(lower.get("bids"))
    asks = _level_prices(lower.get("asks"))
    if not bids or not asks:
        return None
    tick_raw = lower.get("tick_size", lower.get("ticksize"))
    tick_source = "default"
    tick = 0.01
    if tick_raw not in (None, ""):
        try:
            parsed = float(tick_raw)
        except (TypeError, ValueError):
            parsed = 0.0
        if parsed > 0:
            tick = parsed
            tick_source = "payload"
    return BookQuote(
        best_bid=max(bids),
        best_ask=min(asks),
        tick=tick,
        tick_source=tick_source,
    )
