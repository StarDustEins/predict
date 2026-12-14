#!/usr/bin/env python3
"""Offline BTC 15m replication of learnabc's observed 44-cent maker buys.

The fetch stage reads only last_trade_price events from the public PendulumFlow
archive. The replay treats same-token taker sells and complementary opposite-token
taker buys as eligible volume for a resting bid. It never submits orders.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import io
import json
import math
import subprocess
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

HF_BASE = (
    "https://huggingface.co/datasets/chitoyuuri/polymarket-l2-v3-1-archive/"
    "resolve/main/v3.1"
)
LEADS_SEC = (600, 300, 180, 120, 60, 30)
QUEUES = (0.0, 100.0, 500.0)
LIMIT = 0.44
SHARES = 10.0


@dataclass(frozen=True, slots=True)
class Market:
    condition_id: str
    slug: str
    ws: int
    winner: str
    up_token: str
    down_token: str


@dataclass(frozen=True, slots=True)
class Print:
    ts_ms: int
    row_ordinal: int
    asset: str
    price: float
    size: float
    side: str


@dataclass(frozen=True, slots=True)
class Fill:
    lead_sec: int
    queue_ahead: float
    ws: int
    condition_id: str
    side: str
    ts_ms: int
    price: float
    shares: float
    outcome: float
    pnl: float


def _duckdb_rows(sql: str, *, attempts: int = 4) -> list[dict[str, str]]:
    for attempt in range(attempts):
        result = subprocess.run(
            ["duckdb", "-csv", "-c", sql], capture_output=True, text=True, timeout=180
        )
        if result.returncode == 0:
            return list(csv.DictReader(io.StringIO(result.stdout)))
        if attempt + 1 < attempts:
            time.sleep(2**attempt)
            continue
        raise RuntimeError(result.stderr.strip())
    raise AssertionError("unreachable")


def load_markets(catalog: Path, start: str, end: str) -> list[Market]:
    start_ts = int(datetime.fromisoformat(start).replace(tzinfo=UTC).timestamp())
    end_ts = int(datetime.fromisoformat(end).replace(tzinfo=UTC).timestamp()) + 86400
    sql = f"""
        SELECT condition_id,slug,window_start_sec,official_winner,up_token_hex,dn_token_hex
        FROM read_parquet('{catalog.resolve()}')
        WHERE slug LIKE 'btc-updown-15m-%'
          AND window_start_sec >= {start_ts} AND window_start_sec < {end_ts}
          AND official_winner IN ('Up','Down')
        ORDER BY window_start_sec
    """
    rows = _duckdb_rows(sql)
    return [
        Market(
            condition_id=row["condition_id"],
            slug=row["slug"],
            ws=int(row["window_start_sec"]),
            winner=row["official_winner"],
            up_token=row["up_token_hex"],
            down_token=row["dn_token_hex"],
        )
        for row in rows
    ]


def _archive_url(day: datetime, hour: int, *, alternate: bool = False) -> str:
    current = day + timedelta(hours=hour)
    ds = current.strftime("%Y-%m-%d")
    hh = f"{current.hour:02d}"
    primary_bitcoin = ds >= "2026-11-22"
    bitcoin = not primary_bitcoin if alternate else primary_bitcoin
    suffix = "crypto.bitcoin" if bitcoin else "crypto"
    return f"{HF_BASE}/{ds}/{hh}/{ds}T{hh}.{suffix}.parquet"


def _print_query(urls: list[str], cids: list[str]) -> str:
    sources = ", ".join(f"'{url}'" for url in urls)
    conditions = ", ".join(f"'{cid}'" for cid in cids)
    return f"""
        SELECT lower('0x' || hex(market)) AS condition_id,
               lower('0x' || hex(asset_id)) AS asset,
               epoch_ms(timestamp) AS ts_ms, row_ordinal,
               CAST(price AS DOUBLE) AS price, CAST(size AS DOUBLE) AS size, side
        FROM read_parquet([{sources}])
        WHERE lower('0x' || hex(market)) IN ({conditions})
          AND event_type = 'last_trade_price'
          AND COALESCE(mirror_dropped, false) = false
        ORDER BY timestamp, row_ordinal
    """


def _fetch_chunk(markets: list[Market], day: datetime, hour: int, out_dir: Path) -> str:
    chunk_id = f"{day:%Y-%m-%d}_{hour:02d}"
    chunk_dir = out_dir / "raw" / chunk_id
    output = chunk_dir / "prints.csv"
    metadata = chunk_dir / "metadata.json"
    if output.exists() and metadata.exists():
        if not json.loads(metadata.read_text()).get("missing_urls"):
            return f"{chunk_id}: cached"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    cids = [market.condition_id for market in markets]
    urls = [_archive_url(day, hour + offset) for offset in range(-1, 6)]
    missing: list[str] = []
    try:
        rows = _duckdb_rows(_print_query(urls, cids))
    except RuntimeError:
        rows = []
        for offset in range(-1, 6):
            url = _archive_url(day, hour + offset)
            try:
                rows.extend(_duckdb_rows(_print_query([url], cids)))
                continue
            except RuntimeError:
                pass
            alternate = _archive_url(day, hour + offset, alternate=True)
            try:
                rows.extend(_duckdb_rows(_print_query([alternate], cids)))
            except RuntimeError:
                missing.append(url)
    by_cid = {market.condition_id: market for market in markets}
    fields = ["condition_id", "asset", "ts_ms", "row_ordinal", "price", "size", "side"]
    kept = 0
    temporary = output.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in sorted(rows, key=lambda item: (int(item["ts_ms"]), int(item["row_ordinal"]))):
            market = by_cid[row["condition_id"]]
            age_ms = market.ws * 1000 - int(row["ts_ms"])
            if 0 < age_ms <= 3_700_000:
                writer.writerow({field: row[field] for field in fields})
                kept += 1
    temporary.replace(output)
    temporary_metadata = metadata.with_suffix(".json.tmp")
    temporary_metadata.write_text(
        json.dumps({"rows": kept, "missing_urls": missing}, indent=2) + "\n"
    )
    temporary_metadata.replace(metadata)
    return f"{chunk_id}: {kept} prints, {len(missing)} missing hours"


def fetch(catalog: Path, out_dir: Path, start: str, end: str, workers: int) -> None:
    markets = load_markets(catalog, start, end)
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = list(Market.__dataclass_fields__)
    with (out_dir / "markets.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(asdict(market) for market in markets)
    by_chunk: dict[tuple[str, int], list[Market]] = defaultdict(list)
    for market in markets:
        dt = datetime.fromtimestamp(market.ws, UTC)
        by_chunk[(dt.strftime("%Y-%m-%d"), dt.hour // 6 * 6)].append(market)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = []
        for (ds, hour), chunk_markets in sorted(by_chunk.items()):
            day = datetime.fromisoformat(ds).replace(tzinfo=UTC)
            futures.append(pool.submit(_fetch_chunk, chunk_markets, day, hour, out_dir))
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            print(f"[{index}/{len(futures)}] {future.result()}", flush=True)


def _read_markets(path: Path) -> list[Market]:
    with path.open(newline="") as handle:
        return [
            Market(
                condition_id=row["condition_id"],
                slug=row["slug"],
                ws=int(row["ws"]),
                winner=row["winner"],
                up_token=row["up_token"],
                down_token=row["down_token"],
            )
            for row in csv.DictReader(handle)
        ]


def _read_prints(out_dir: Path) -> dict[str, list[Print]]:
    by_cid: dict[str, list[Print]] = defaultdict(list)
    for path in sorted((out_dir / "raw").glob("*/prints.csv")):
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                by_cid[row["condition_id"]].append(
                    Print(
                        ts_ms=int(row["ts_ms"]),
                        row_ordinal=int(row["row_ordinal"]),
                        asset=row["asset"],
                        price=float(row["price"]),
                        size=float(row["size"]),
                        side=row["side"],
                    )
                )
    for prints in by_cid.values():
        prints.sort(key=lambda row: (row.ts_ms, row.row_ordinal))
    return by_cid


def eligible_bid_side(market: Market, row: Print, limit: float = LIMIT) -> str | None:
    """Return which resting 44-cent bid an incoming trade can execute against."""
    if row.asset == market.up_token:
        if row.side == "SELL" and row.price <= limit + 1e-9:
            return "Up"
        if row.side == "BUY" and row.price >= 1.0 - limit - 1e-9:
            return "Down"
    elif row.asset == market.down_token:
        if row.side == "SELL" and row.price <= limit + 1e-9:
            return "Down"
        if row.side == "BUY" and row.price >= 1.0 - limit - 1e-9:
            return "Up"
    return None


def replay_market(
    market: Market,
    prints: list[Print],
    *,
    lead_sec: int,
    queue_ahead: float,
    limit: float = LIMIT,
    shares: float = SHARES,
) -> Fill | None:
    arrival_ms = (market.ws - lead_sec) * 1000
    target = queue_ahead + shares
    cumulative = {"Up": 0.0, "Down": 0.0}
    for row in prints:
        if row.ts_ms < arrival_ms or row.ts_ms >= market.ws * 1000:
            continue
        side = eligible_bid_side(market, row, limit)
        if side is None:
            continue
        cumulative[side] += row.size
        if cumulative[side] + 1e-9 >= target:
            outcome = float(side == market.winner)
            return Fill(
                lead_sec=lead_sec,
                queue_ahead=queue_ahead,
                ws=market.ws,
                condition_id=market.condition_id,
                side=side,
                ts_ms=row.ts_ms,
                price=limit,
                shares=shares,
                outcome=outcome,
                pnl=shares * outcome - shares * limit,
            )
    return None


def _metrics(rows: list[Fill], markets: int) -> dict[str, float | int]:
    pnl = math.fsum(row.pnl for row in rows)
    cost = math.fsum(row.shares * row.price for row in rows)
    daily: dict[int, float] = defaultdict(float)
    for row in rows:
        daily[row.ws // 86400] += row.pnl
    return {
        "markets": markets,
        "fills": len(rows),
        "fill_rate_pct": round(100 * len(rows) / markets, 3) if markets else 0.0,
        "win_rate_pct": round(100 * math.fsum(row.outcome for row in rows) / len(rows), 3)
        if rows
        else 0.0,
        "cost_usdc": round(cost, 6),
        "pnl_usdc": round(pnl, 6),
        "roi_pct": round(100 * pnl / cost, 4) if cost else 0.0,
        "pnl_ex_best_day_usdc": round(pnl - max(daily.values(), default=0.0), 6),
    }


def _actual_fills(
    activity: Path | None,
    markets: list[Market],
    *,
    price: float | None = None,
    max_lead_sec: int | None = None,
    exact_shares: float | None = None,
) -> dict[int, dict[str, Any]]:
    if activity is None:
        return {}
    by_ws = {market.ws: market for market in markets}
    payload = json.loads(activity.read_text())
    grouped: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in payload:
        if row.get("type") != "TRADE" or row.get("side") != "BUY":
            continue
        slug = str(row.get("slug", ""))
        if not slug.startswith("btc-updown-15m-"):
            continue
        ws = int(slug.rsplit("-", 1)[1])
        if ws not in by_ws:
            continue
        if price is not None and not math.isclose(float(row["price"]), price, abs_tol=1e-9):
            continue
        if max_lead_sec is not None and not 0 < ws - int(row["timestamp"]) <= max_lead_sec:
            continue
        grouped[(ws, str(row["outcome"]))].append(row)
    actual: dict[int, dict[str, Any]] = {}
    for (ws, side), rows in grouped.items():
        market = by_ws[ws]
        shares = math.fsum(float(row["size"]) for row in rows)
        if exact_shares is not None and not math.isclose(shares, exact_shares, abs_tol=1e-9):
            continue
        cost = math.fsum(float(row["usdc_size"]) for row in rows)
        timestamps = [int(row["timestamp"]) for row in rows]
        if ws not in actual:
            actual[ws] = {
                "ws": ws,
                "sides": set(),
                "shares": 0.0,
                "cost": 0.0,
                "pnl": 0.0,
                "first_ts": min(timestamps),
                "last_ts": max(timestamps),
            }
        actual[ws]["sides"].add(side)
        actual[ws]["shares"] += shares
        actual[ws]["cost"] += cost
        actual[ws]["pnl"] += shares * float(side == market.winner) - cost
        actual[ws]["first_ts"] = min(actual[ws]["first_ts"], min(timestamps))
        actual[ws]["last_ts"] = max(actual[ws]["last_ts"], max(timestamps))
    return actual


def _actual_summary(actual: dict[int, dict[str, Any]]) -> dict[str, Any]:
    rows = list(actual.values())
    cost = math.fsum(row["cost"] for row in rows)
    pnl = math.fsum(row["pnl"] for row in rows)
    first_ts = min((row["first_ts"] for row in rows), default=None)
    last_ts = max((row["last_ts"] for row in rows), default=None)
    return {
        "markets": len(rows),
        "directions": sum(len(row["sides"]) for row in rows),
        "cost_usdc": round(cost, 6),
        "pnl_usdc": round(pnl, 6),
        "roi_pct": round(100 * pnl / cost, 4) if cost else 0.0,
        "first_trade_utc": datetime.fromtimestamp(first_ts, UTC).isoformat() if first_ts else None,
        "last_trade_utc": datetime.fromtimestamp(last_ts, UTC).isoformat() if last_ts else None,
    }


def _validate_archive(out_dir: Path, markets: list[Market]) -> dict[str, int]:
    expected = set()
    for market in markets:
        dt = datetime.fromtimestamp(market.ws, UTC)
        expected.add(f"{dt:%Y-%m-%d}_{dt.hour // 6 * 6:02d}")
    found = {path.parent.name for path in (out_dir / "raw").glob("*/prints.csv")}
    if expected - found:
        raise RuntimeError(f"missing archive chunks: {sorted(expected - found)}")
    incomplete = []
    rows = 0
    for chunk in sorted(expected):
        metadata = json.loads((out_dir / "raw" / chunk / "metadata.json").read_text())
        if metadata.get("missing_urls"):
            incomplete.append(chunk)
        rows += int(metadata["rows"])
    if incomplete:
        raise RuntimeError(f"incomplete archive chunks; rerun fetch: {incomplete}")
    return {"chunks": len(expected), "prints": rows}


def replay(out_dir: Path, activity: Path | None) -> dict[str, Any]:
    markets = _read_markets(out_dir / "markets.csv")
    archive = _validate_archive(out_dir, markets)
    prints = _read_prints(out_dir)
    actual = _actual_fills(
        activity, markets, price=LIMIT, max_lead_sec=max(LEADS_SEC), exact_shares=SHARES
    )
    actual_44c = _actual_fills(activity, markets, price=LIMIT, max_lead_sec=max(LEADS_SEC))
    actual_all = _actual_fills(activity, markets)
    boundaries = {
        "validation": markets[len(markets) * 3 // 5].ws,
        "test": markets[len(markets) * 4 // 5].ws,
    }
    fills: list[Fill] = []
    summary: list[dict[str, Any]] = []
    for lead in LEADS_SEC:
        for queue in QUEUES:
            rows = [
                fill
                for market in markets
                if (
                    fill := replay_market(
                        market,
                        prints.get(market.condition_id, []),
                        lead_sec=lead,
                        queue_ahead=queue,
                    )
                )
                is not None
            ]
            fills.extend(rows)
            for split in ("train", "validation", "test"):
                if split == "train":
                    selected = [row for row in rows if row.ws < boundaries["validation"]]
                    split_markets = [m for m in markets if m.ws < boundaries["validation"]]
                elif split == "validation":
                    selected = [
                        row
                        for row in rows
                        if boundaries["validation"] <= row.ws < boundaries["test"]
                    ]
                    split_markets = [
                        m for m in markets if boundaries["validation"] <= m.ws < boundaries["test"]
                    ]
                else:
                    selected = [row for row in rows if row.ws >= boundaries["test"]]
                    split_markets = [m for m in markets if m.ws >= boundaries["test"]]
                split_ws = {market.ws for market in split_markets}
                actual_directions = sum(
                    len(actual[ws]["sides"]) for ws in split_ws if ws in actual
                )
                same_actual = sum(
                    row.ws in actual and row.side in actual[row.ws]["sides"] for row in selected
                )
                extra = [
                    row
                    for row in selected
                    if row.ws not in actual or row.side not in actual[row.ws]["sides"]
                ]
                summary.append(
                    {
                        "lead_sec": lead,
                        "queue_ahead": queue,
                        "split": split,
                        **_metrics(selected, len(split_markets)),
                        "actual_same_side_fills": same_actual,
                        "extra_fills": len(extra),
                        "extra_fill_pnl_usdc": round(math.fsum(row.pnl for row in extra), 6),
                        "actual_directions": actual_directions,
                        "actual_recall_pct": round(100 * same_actual / actual_directions, 3)
                        if actual_directions
                        else 0.0,
                        "simulated_precision_pct": round(100 * same_actual / len(selected), 3)
                        if selected
                        else 0.0,
                    }
                )
    fields = list(Fill.__dataclass_fields__)
    with (out_dir / "fills.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(asdict(row) for row in fills)
    report = {
        "method": {
            "markets": len(markets),
            "range": [markets[0].slug, markets[-1].slug],
            "limit": LIMIT,
            "shares": SHARES,
            "leads_sec": LEADS_SEC,
            "queues": QUEUES,
            "archive": archive,
            "split_boundaries": boundaries,
            "fill_model": (
                "one resting bid per market; same-token sells plus complementary opposite-token "
                "buys; fill after queue_ahead + 10 shares; hold to official settlement"
            ),
        },
        "actual": _actual_summary(actual),
        "actual_44c_preopen_600s": _actual_summary(actual_44c),
        "actual_all_btc15m_buys": _actual_summary(actual_all),
        "summary": summary,
    }
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--activity", type=Path)
    parser.add_argument("--start", default="2026-09-14")
    parser.add_argument("--end", default="2026-12-09")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--replay-only", action="store_true")
    args = parser.parse_args()
    if not args.replay_only:
        fetch(args.catalog, args.out_dir, args.start, args.end, args.workers)
    report = replay(args.out_dir, args.activity)
    print(json.dumps(report["actual"], indent=2))
    for row in report["summary"]:
        if row["split"] == "test":
            print(json.dumps(row))


if __name__ == "__main__":
    main()
