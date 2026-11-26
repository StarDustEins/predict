"""Incremental Binance Spot & USD-M Perp 1m K-line downloader and Parquet coverage checks."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

import httpx
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

SPOT_KLINES_URL = "https://api.binance.com/api/v3/klines"
PERP_KLINES_URL = "https://fapi.binance.com/fapi/v1/klines"

KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trades",
    "taker_buy_base",
    "taker_buy_quote",
]

MarketKind = Literal["spot", "perp"]


@dataclass(frozen=True)
class SyncResult:
    symbol: str
    market: MarketKind
    path: Path
    rows_before: int
    rows_added: int
    rows_after: int
    min_ts: str | None
    max_ts: str | None


def parquet_path_for(symbol: str, market: MarketKind, data_dir: Path = DATA_DIR) -> Path:
    sym = symbol.lower()
    if market == "perp":
        return data_dir / f"{sym}_perp_1m.parquet"
    return data_dir / f"{sym}_1m.parquet"


def normalize_klines_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce canonical 11-column UTC schema, sort ascending, and deduplicate by open_time."""
    if df.empty:
        return pd.DataFrame(columns=KLINE_COLUMNS)
    out = df.loc[:, KLINE_COLUMNS].copy()
    out["open_time"] = pd.to_datetime(out["open_time"], utc=True).dt.as_unit("ns")
    out["close_time"] = pd.to_datetime(out["close_time"], utc=True).dt.as_unit("us")
    for col in (
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "taker_buy_base",
        "taker_buy_quote",
    ):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    out["trades"] = pd.to_numeric(out["trades"], errors="coerce").fillna(0).astype("int64")
    out = out.dropna(subset=["open_time", "open", "high", "low", "close"])
    out = out.drop_duplicates(subset=["open_time"], keep="last")
    out = out.sort_values("open_time").reset_index(drop=True)
    return out


def _rows_to_frame(raw_rows: list[list[object]]) -> pd.DataFrame:
    if not raw_rows:
        return pd.DataFrame(columns=KLINE_COLUMNS)
    records = [
        {
            "open_time": pd.to_datetime(int(r[0]), unit="ms", utc=True),
            "open": float(r[1]),
            "high": float(r[2]),
            "low": float(r[3]),
            "close": float(r[4]),
            "volume": float(r[5]),
            "close_time": pd.to_datetime(int(r[6]), unit="ms", utc=True),
            "quote_volume": float(r[7]),
            "trades": int(r[8]),
            "taker_buy_base": float(r[9]),
            "taker_buy_quote": float(r[10]),
        }
        for r in raw_rows
    ]
    return normalize_klines_frame(pd.DataFrame(records))


def sync_binance_1m(
    symbol: str,
    *,
    market: MarketKind = "spot",
    data_dir: Path = DATA_DIR,
    days: int = 365,
    client: httpx.Client | None = None,
) -> SyncResult:
    """Incrementally fetch missing closed 1m Binance Spot or USD-M Perp K-lines into Parquet."""
    sym = symbol.upper()
    pair = f"{sym}USDT"
    url = PERP_KLINES_URL if market == "perp" else SPOT_KLINES_URL
    path = parquet_path_for(sym, market, data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)

    now_utc = datetime.now(tz=UTC)
    # Last fully closed 1m bar open_time is current minute - 1m
    last_closed_open = now_utc.replace(second=0, microsecond=0) - timedelta(minutes=1)
    end_ms = int(last_closed_open.timestamp() * 1000)

    existing = pd.DataFrame(columns=KLINE_COLUMNS)
    rows_before = 0
    if path.exists():
        existing = normalize_klines_frame(pd.read_parquet(path))
        rows_before = len(existing)
        if rows_before > 0:
            last_open_ms = int(existing["open_time"].iloc[-1].value // 1_000_000)
            start_ms = last_open_ms + 60_000
        else:
            start_ms = int((last_closed_open - timedelta(days=days)).timestamp() * 1000)
    else:
        start_ms = int((last_closed_open - timedelta(days=days)).timestamp() * 1000)

    fetched_chunks: list[pd.DataFrame] = []
    owns_client = client is None
    http = client or httpx.Client(timeout=15.0, headers={"User-Agent": "predict-train-sync/1.0"})
    try:
        cursor = start_ms
        while cursor <= end_ms:
            params = {
                "symbol": pair,
                "interval": "1m",
                "startTime": cursor,
                "endTime": end_ms,
                "limit": 1000,
            }
            resp = None
            for attempt in range(4):
                try:
                    resp = http.get(url, params=params)
                    if resp.status_code == 200:
                        break
                    if resp.status_code in (418, 429, 500, 502, 503):
                        time.sleep(1.0 * (attempt + 1))
                        continue
                    resp.raise_for_status()
                except httpx.HTTPError:
                    if attempt == 3:
                        raise
                    time.sleep(1.0 * (attempt + 1))
            assert resp is not None
            raw = resp.json()
            if not raw:
                break
            chunk = _rows_to_frame(raw)
            if chunk.empty:
                break
            fetched_chunks.append(chunk)
            next_cursor = int(chunk["open_time"].iloc[-1].value // 1_000_000) + 60_000
            if next_cursor <= cursor:
                break
            cursor = next_cursor
            if len(raw) < 1000:
                break
            time.sleep(0.08)
    finally:
        if owns_client:
            http.close()

    if fetched_chunks:
        parts = [existing, *fetched_chunks] if rows_before > 0 else fetched_chunks
        merged = normalize_klines_frame(pd.concat(parts, ignore_index=True))
        tmp = path.with_suffix(".parquet.tmp")
        merged.to_parquet(tmp, index=False)
        tmp.replace(path)
    else:
        merged = existing

    rows_after = len(merged)
    min_ts = merged["open_time"].iloc[0].isoformat() if rows_after > 0 else None
    max_ts = merged["open_time"].iloc[-1].isoformat() if rows_after > 0 else None
    return SyncResult(
        symbol=sym,
        market=market,
        path=path,
        rows_before=rows_before,
        rows_added=max(rows_after - rows_before, 0),
        rows_after=rows_after,
        min_ts=min_ts,
        max_ts=max_ts,
    )


def sync_all_market_data(
    symbols: list[str] | tuple[str, ...] = ("ETH", "BTC"),
    *,
    data_dir: Path = DATA_DIR,
    days: int = 365,
) -> list[SyncResult]:
    """Sync Spot and USD-M Perp 1m Parquet files for all requested symbols."""
    results: list[SyncResult] = []
    with httpx.Client(timeout=15.0, headers={"User-Agent": "predict-train-sync/1.0"}) as http:
        for sym in symbols:
            for market in ("spot", "perp"):
                results.append(
                    sync_binance_1m(
                        sym,
                        market=market,
                        data_dir=data_dir,
                        days=days,
                        client=http,
                    )
                )
    return results


def inspect_parquet_coverage(
    symbols: list[str] | tuple[str, ...] = ("ETH", "BTC"),
    *,
    data_dir: Path = DATA_DIR,
) -> list[dict[str, object]]:
    """Summarize row counts, date span, missing-minute gaps, and staleness for each Parquet."""
    now_utc = pd.Timestamp.now(tz="UTC")
    rows: list[dict[str, object]] = []
    for sym in [s.upper() for s in symbols]:
        for market in ("spot", "perp"):
            path = parquet_path_for(sym, market, data_dir)
            if not path.exists():
                rows.append(
                    {
                        "symbol": sym,
                        "market": market,
                        "file": path.name,
                        "exists": False,
                        "rows": 0,
                        "min_ts": None,
                        "max_ts": None,
                        "stale_hours": None,
                        "gap_minutes": None,
                    }
                )
                continue
            df = pd.read_parquet(path, columns=["open_time"])
            ts = pd.to_datetime(df["open_time"], utc=True).sort_values()
            n = len(ts)
            min_ts = ts.iloc[0] if n else None
            max_ts = ts.iloc[-1] if n else None
            stale_h = round((now_utc - max_ts).total_seconds() / 3600.0, 2) if max_ts else None
            diffs = ts.diff().dt.total_seconds().dropna()
            gap_mins = int(((diffs[diffs > 60.0] - 60.0) / 60.0).sum()) if len(diffs) else 0
            rows.append(
                {
                    "symbol": sym,
                    "market": market,
                    "file": path.name,
                    "exists": True,
                    "rows": n,
                    "min_ts": min_ts.isoformat() if min_ts is not None else None,
                    "max_ts": max_ts.isoformat() if max_ts is not None else None,
                    "stale_hours": stale_h,
                    "gap_minutes": gap_mins,
                }
            )
    return rows
