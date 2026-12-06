"""Fail-safe Binance Spot REST ``/api/v3/klines`` historical warmup for MA regime engine.

- Uses already-installed ``httpx`` (zero new dependencies).
- Automatically falls back from ``api.binance.com`` to ``data-api.binance.vision`` on
  HTTP 451 / regional blocks or transient connection errors.
- Strictly drops the still-forming final candle (``close_ms > now_ms`` or
  ``close_time_ms >= now_ms``) to guarantee 100% causal bar seeding.
- Never raises to callers; logs at most one warning on degraded warmup.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from poly_mm.chop_regime import ChopRegimeMonitor
from poly_mm.ma_regime import (
    ALL_TIMEFRAMES,
    NS_PER_MS,
    TF_DURATION_NS,
    MultiTimeframeMAEngine,
    OHLCBar,
    Timeframe,
)

DEFAULT_BINANCE_REST_BASES: tuple[str, ...] = (
    "https://api.binance.com",
    "https://data-api.binance.vision",
)


@dataclass(frozen=True, slots=True)
class WarmupReport:
    """Outcome summary of startup Binance REST kline warmup."""

    symbol: str
    seeded_counts: dict[str, int]
    errors: dict[str, str]
    elapsed_ms: float
    warm: bool

    @property
    def ok(self) -> bool:
        return not self.errors and bool(self.seeded_counts) and all(
            c > 0 for c in self.seeded_counts.values()
        )


def _normalize_binance_symbol(symbol: str) -> str:
    clean = symbol.strip().upper().replace("-", "").replace("/", "")
    if clean.endswith("USDT") or clean.endswith("USDC") or clean.endswith("FDUSD"):
        return clean
    return f"{clean}USDT"


def _emit_warning(logger: Any | None, msg: str) -> None:
    if logger is None:
        return
    if hasattr(logger, "warning"):
        logger.warning(msg)
    elif hasattr(logger, "print"):
        logger.print(f"[yellow]WARNING:[/yellow] {msg}")


def parse_binance_klines(
    raw_klines: Sequence[Sequence[Any]],
    tf: Timeframe,
    *,
    now_ms: int,
) -> list[OHLCBar]:
    """Pure parser converting Binance REST JSON kline rows into strictly closed ``OHLCBar``s."""
    tf_ms = TF_DURATION_NS[tf] // NS_PER_MS
    bars: list[OHLCBar] = []
    for row in raw_klines:
        if len(row) < 5:
            continue
        try:
            open_ms = int(row[0])
            open_px = float(row[1])
            high_px = float(row[2])
            low_px = float(row[3])
            close_px = float(row[4])
            raw_close_ms = int(row[6]) if len(row) > 6 else (open_ms + tf_ms - 1)
        except (TypeError, ValueError):
            continue

        close_ms = open_ms + tf_ms
        # Strictly drop any still-open or future bar
        if close_ms > now_ms or raw_close_ms >= now_ms:
            continue
        if open_ms % tf_ms != 0:
            continue
        if not (
            math.isfinite(open_px)
            and math.isfinite(high_px)
            and math.isfinite(low_px)
            and math.isfinite(close_px)
            and open_px > 0.0
            and high_px > 0.0
            and low_px > 0.0
            and close_px > 0.0
        ):
            continue
        if low_px > min(open_px, close_px) + 1e-12 or high_px < max(open_px, close_px) - 1e-12:
            continue

        bars.append(
            OHLCBar(
                open_ns=open_ms * NS_PER_MS,
                close_ns=close_ms * NS_PER_MS,
                open=open_px,
                high=high_px,
                low=low_px,
                close=close_px,
            )
        )

    bars.sort(key=lambda b: b.open_ns)
    # Deduplicate by open_ns preserving chronological order
    deduped: list[OHLCBar] = []
    last_open = -1
    for b in bars:
        if b.open_ns > last_open:
            deduped.append(b)
            last_open = b.open_ns
    return deduped


def fetch_binance_klines_sync(
    symbol: str,
    timeframes: Sequence[Timeframe] = ALL_TIMEFRAMES,
    *,
    limit: int = 300,
    proxy_url: str | None = None,
    timeout_sec: float = 5.0,
    now_ms: int | None = None,
    base_urls: Sequence[str] = DEFAULT_BINANCE_REST_BASES,
) -> tuple[dict[Timeframe, list[OHLCBar]], dict[Timeframe, str]]:
    """Synchronously fetch strictly closed Binance klines with host fallback; never raises."""
    rest_symbol = _normalize_binance_symbol(symbol)
    eff_now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
    clamped_limit = max(1, min(1000, int(limit)))
    results: dict[Timeframe, list[OHLCBar]] = {}
    errors: dict[Timeframe, str] = {}

    try:
        with httpx.Client(proxy=proxy_url, timeout=timeout_sec) as client:
            for tf in timeframes:
                last_err: str | None = None
                for base in base_urls:
                    url = f"{base.rstrip('/')}/api/v3/klines"
                    try:
                        resp = client.get(
                            url,
                            params={
                                "symbol": rest_symbol,
                                "interval": tf,
                                "limit": clamped_limit,
                            },
                        )
                        if resp.status_code != 200:
                            last_err = f"{base} HTTP {resp.status_code}"
                            continue
                        payload = resp.json()
                        if not isinstance(payload, list):
                            last_err = f"{base} non-list payload"
                            continue
                        results[tf] = parse_binance_klines(payload, tf, now_ms=eff_now_ms)
                        last_err = None
                        break
                    except Exception as exc:
                        last_err = f"{base} {type(exc).__name__}: {exc}"
                if last_err is not None:
                    errors[tf] = last_err
    except Exception as exc:
        err_msg = f"client_init {type(exc).__name__}: {exc}"
        for tf in timeframes:
            if tf not in results:
                errors.setdefault(tf, err_msg)

    return results, errors


async def fetch_binance_klines_async(
    symbol: str,
    timeframes: Sequence[Timeframe] = ALL_TIMEFRAMES,
    *,
    limit: int = 300,
    proxy_url: str | None = None,
    timeout_sec: float = 5.0,
    now_ms: int | None = None,
    base_urls: Sequence[str] = DEFAULT_BINANCE_REST_BASES,
) -> tuple[dict[Timeframe, list[OHLCBar]], dict[Timeframe, str]]:
    """Concurrently fetch strictly closed Binance klines across timeframes; never raises."""
    rest_symbol = _normalize_binance_symbol(symbol)
    eff_now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
    clamped_limit = max(1, min(1000, int(limit)))
    results: dict[Timeframe, list[OHLCBar]] = {}
    errors: dict[Timeframe, str] = {}

    async def _fetch_one(
        client: httpx.AsyncClient,
        tf: Timeframe,
    ) -> tuple[Timeframe, list[OHLCBar] | None, str | None]:
        last_err: str | None = None
        for base in base_urls:
            url = f"{base.rstrip('/')}/api/v3/klines"
            try:
                resp = await client.get(
                    url,
                    params={
                        "symbol": rest_symbol,
                        "interval": tf,
                        "limit": clamped_limit,
                    },
                )
                if resp.status_code != 200:
                    last_err = f"{base} HTTP {resp.status_code}"
                    continue
                payload = resp.json()
                if not isinstance(payload, list):
                    last_err = f"{base} non-list payload"
                    continue
                return tf, parse_binance_klines(payload, tf, now_ms=eff_now_ms), None
            except Exception as exc:
                last_err = f"{base} {type(exc).__name__}: {exc}"
        return tf, None, last_err or "unknown error"

    try:
        async with httpx.AsyncClient(proxy=proxy_url, timeout=timeout_sec) as client:
            outcomes = await asyncio.gather(*(_fetch_one(client, tf) for tf in timeframes))
            for tf, bars, err in outcomes:
                if err is None and bars is not None:
                    results[tf] = bars
                else:
                    errors[tf] = err or "unknown error"
    except Exception as exc:
        err_msg = f"client_init {type(exc).__name__}: {exc}"
        for tf in timeframes:
            if tf not in results:
                errors.setdefault(tf, err_msg)

    return results, errors


def _seed_engine_from_fetched(
    engine: MultiTimeframeMAEngine,
    fetched: dict[Timeframe, list[OHLCBar]],
    *,
    now_ns: int,
    chop_monitor: ChopRegimeMonitor | None = None,
) -> dict[str, int]:
    seeded_counts: dict[str, int] = {}
    for tf in ALL_TIMEFRAMES:
        bars = fetched.get(tf)
        if bars:
            seeded_counts[tf] = engine.seed_klines(tf, bars, now_ns=now_ns)
        else:
            seeded_counts[tf] = 0
    if seeded_counts.get("1m", 0) > 0:
        engine.seed_partial_htf_from_1m(now_ns)
    if chop_monitor is not None and fetched.get("1m"):
        chop_monitor.seed_bars(fetched["1m"])
    return seeded_counts


def warmup_ma_engine_sync(
    engine: MultiTimeframeMAEngine,
    symbol: str,
    *,
    limit: int = 300,
    proxy_url: str | None = None,
    timeout_sec: float = 5.0,
    now_ns: int | None = None,
    logger: Any | None = None,
    base_urls: Sequence[str] = DEFAULT_BINANCE_REST_BASES,
    chop_monitor: ChopRegimeMonitor | None = None,
) -> WarmupReport:
    """Fail-safe synchronous REST warmup into ``engine``; logs at most one warning."""
    t0 = time.monotonic()
    eff_now_ns = now_ns if now_ns is not None else time.time_ns()
    eff_now_ms = eff_now_ns // NS_PER_MS
    rest_symbol = _normalize_binance_symbol(symbol)

    fetched, errors = fetch_binance_klines_sync(
        rest_symbol,
        ALL_TIMEFRAMES,
        limit=limit,
        proxy_url=proxy_url,
        timeout_sec=timeout_sec,
        now_ms=eff_now_ms,
        base_urls=base_urls,
    )
    seeded_counts = _seed_engine_from_fetched(
        engine, fetched, now_ns=eff_now_ns, chop_monitor=chop_monitor
    )
    warm = engine.snapshot().warm
    elapsed_ms = (time.monotonic() - t0) * 1000.0

    if errors:
        failed_str = ", ".join(f"{tf}({err})" for tf, err in errors.items())
        _emit_warning(
            logger,
            f"MA REST warmup degraded for {rest_symbol} (warm={warm}): {failed_str}",
        )

    return WarmupReport(
        symbol=rest_symbol,
        seeded_counts=seeded_counts,
        errors=dict(errors),
        elapsed_ms=round(elapsed_ms, 2),
        warm=warm,
    )


async def warmup_ma_engine_async(
    engine: MultiTimeframeMAEngine,
    symbol: str,
    *,
    limit: int = 300,
    proxy_url: str | None = None,
    timeout_sec: float = 5.0,
    now_ns: int | None = None,
    logger: Any | None = None,
    base_urls: Sequence[str] = DEFAULT_BINANCE_REST_BASES,
    chop_monitor: ChopRegimeMonitor | None = None,
) -> WarmupReport:
    """Fail-safe asynchronous REST warmup into ``engine``; logs at most one warning."""
    t0 = time.monotonic()
    eff_now_ns = now_ns if now_ns is not None else time.time_ns()
    eff_now_ms = eff_now_ns // NS_PER_MS
    rest_symbol = _normalize_binance_symbol(symbol)

    fetched, errors = await fetch_binance_klines_async(
        rest_symbol,
        ALL_TIMEFRAMES,
        limit=limit,
        proxy_url=proxy_url,
        timeout_sec=timeout_sec,
        now_ms=eff_now_ms,
        base_urls=base_urls,
    )
    seeded_counts = _seed_engine_from_fetched(
        engine, fetched, now_ns=eff_now_ns, chop_monitor=chop_monitor
    )
    warm = engine.snapshot().warm
    elapsed_ms = (time.monotonic() - t0) * 1000.0

    if errors:
        failed_str = ", ".join(f"{tf}({err})" for tf, err in errors.items())
        _emit_warning(
            logger,
            f"MA REST warmup degraded for {rest_symbol} (warm={warm}): {failed_str}",
        )

    return WarmupReport(
        symbol=rest_symbol,
        seeded_counts=seeded_counts,
        errors=dict(errors),
        elapsed_ms=round(elapsed_ms, 2),
        warm=warm,
    )


def warmup_chop_monitor_sync(
    monitor: ChopRegimeMonitor,
    symbol: str,
    *,
    limit: int = 60,
    proxy_url: str | None = None,
    timeout_sec: float = 5.0,
    now_ns: int | None = None,
    logger: Any | None = None,
    base_urls: Sequence[str] = DEFAULT_BINANCE_REST_BASES,
) -> WarmupReport:
    """Fail-safe synchronous 1m REST warmup for standalone ``ChopRegimeMonitor``."""
    t0 = time.monotonic()
    eff_now_ns = now_ns if now_ns is not None else time.time_ns()
    eff_now_ms = eff_now_ns // NS_PER_MS
    rest_symbol = _normalize_binance_symbol(symbol)

    fetched, errors = fetch_binance_klines_sync(
        rest_symbol,
        ("1m",),
        limit=limit,
        proxy_url=proxy_url,
        timeout_sec=timeout_sec,
        now_ms=eff_now_ms,
        base_urls=base_urls,
    )
    seeded = monitor.seed_bars(fetched.get("1m", []))
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    if errors:
        failed_str = ", ".join(f"{tf}({err})" for tf, err in errors.items())
        _emit_warning(
            logger,
            f"Chop 1m REST warmup degraded for {rest_symbol} (warm={monitor.warm}): {failed_str}",
        )
    return WarmupReport(
        symbol=rest_symbol,
        seeded_counts={"1m": seeded},
        errors=dict(errors),
        elapsed_ms=round(elapsed_ms, 2),
        warm=monitor.warm,
    )


async def warmup_chop_monitor_async(
    monitor: ChopRegimeMonitor,
    symbol: str,
    *,
    limit: int = 60,
    proxy_url: str | None = None,
    timeout_sec: float = 5.0,
    now_ns: int | None = None,
    logger: Any | None = None,
    base_urls: Sequence[str] = DEFAULT_BINANCE_REST_BASES,
) -> WarmupReport:
    """Fail-safe asynchronous 1m REST warmup for standalone ``ChopRegimeMonitor``."""
    t0 = time.monotonic()
    eff_now_ns = now_ns if now_ns is not None else time.time_ns()
    eff_now_ms = eff_now_ns // NS_PER_MS
    rest_symbol = _normalize_binance_symbol(symbol)

    fetched, errors = await fetch_binance_klines_async(
        rest_symbol,
        ("1m",),
        limit=limit,
        proxy_url=proxy_url,
        timeout_sec=timeout_sec,
        now_ms=eff_now_ms,
        base_urls=base_urls,
    )
    seeded = monitor.seed_bars(fetched.get("1m", []))
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    if errors:
        failed_str = ", ".join(f"{tf}({err})" for tf, err in errors.items())
        _emit_warning(
            logger,
            f"Chop 1m REST warmup degraded for {rest_symbol} (warm={monitor.warm}): {failed_str}",
        )
    return WarmupReport(
        symbol=rest_symbol,
        seeded_counts={"1m": seeded},
        errors=dict(errors),
        elapsed_ms=round(elapsed_ms, 2),
        warm=monitor.warm,
    )


__all__ = [
    "DEFAULT_BINANCE_REST_BASES",
    "WarmupReport",
    "fetch_binance_klines_async",
    "fetch_binance_klines_sync",
    "parse_binance_klines",
    "warmup_chop_monitor_async",
    "warmup_chop_monitor_sync",
    "warmup_ma_engine_async",
    "warmup_ma_engine_sync",
]
