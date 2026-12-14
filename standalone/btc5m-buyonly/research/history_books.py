"""Collapse PendulumFlow BTC 5m events into causal paired L1 snapshots."""

import csv
import gzip
import io
import json
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from itertools import repeat
from pathlib import Path


def sql_csv(sql):
    result = subprocess.run(
        ["duckdb", "-csv", "-noheader", "-c", "SET threads=3; " + sql],
        check=True,
        capture_output=True,
        text=True,
    )
    return csv.reader(io.StringIO(result.stdout))


def extract(path, markets, step_ms, *, venue_time=False):
    # Each price change in these files carries both best prices. Only the last
    # write at each level and the last full book per sample can affect its L1.
    values = []
    for start, (cid, _, up, dn) in markets.items():
        if not all(re.fullmatch("[a-fA-F0-9]{64}", v) for v in (cid[2:], up, dn)):
            raise ValueError("Invalid market identifier")
        values.append(f"({int(start)},from_hex('{cid[2:]}'),from_hex('{up}'),from_hex('{dn}'))")
    raw = str(path.resolve()).replace("'", "''")
    delay = "0" if venue_time else "recv_lag_ms::BIGINT"
    return sql_csv(f"""
    WITH keys AS (FROM (VALUES {",".join(values)}) AS t(start_s,cid,up,dn)),
    events AS (
        SELECT start_s, epoch_ms(timestamp) + {delay} AS arrival,
            (arrival+{step_ms - 1})//{step_ms} AS sample, row_ordinal, asset_id=up AS is_up,
            event_type AS kind,side,price,size,best_bid,best_ask,bids,asks
        FROM '{raw}' JOIN keys ON market=cid
        WHERE event_type IN ('book','price_change','best_bid_ask')
        AND (asset_id=up OR (asset_id=dn AND mirror_dropped))
        AND arrival BETWEEN start_s::BIGINT*1000 AND (start_s::BIGINT+300)*1000-{step_ms}
    ),
    reduced AS (
        SELECT start_s,sample,arrival,row_ordinal,is_up,kind,side,price,size,best_bid,best_ask,
          CASE WHEN kind='book' THEN to_json(bids) END AS buys,
          CASE WHEN kind='book' THEN to_json(asks) END AS sells
        FROM events WHERE kind != 'price_change'
        QUALIFY row_number() over (partition by start_s,sample,kind
            order by arrival desc,row_ordinal desc)=1
        UNION ALL
        SELECT start_s,sample,last(arrival ORDER BY arrival,row_ordinal),
            last(row_ordinal ORDER BY arrival,row_ordinal),is_up,'price_change',side,price,
            last(size ORDER BY arrival,row_ordinal),last(best_bid ORDER BY arrival,row_ordinal),
            last(best_ask ORDER BY arrival,row_ordinal),NULL,NULL
        FROM events WHERE kind='price_change'
        GROUP BY start_s,sample,is_up,side,price
    )
    SELECT * FROM reduced ORDER BY start_s,sample,arrival,row_ordinal
    """)


def ticks(events):
    levels = {}
    previous = None
    top = None
    for start, sample, arrival, _, up, kind, side, price, size, bb, ba, buys, sells in events:
        key = (int(start), int(sample))
        if previous != key and previous is not None:
            yield previous, top
        if not previous or previous[0] != key[0]:
            levels = {}
        previous = key
        reverse = up == "false"
        if kind == "book":
            levels = {}
            for is_bid, rows in [(True, buys), (False, sells)]:
                for r in json.loads(rows or "[]") or []:
                    px = round(r["price"] * 10000)
                    levels[is_bid != reverse, 10000 - px if reverse else px] = r["size"]
            bid = max((p for (b, p), q in levels.items() if b and q > 0), default=0)
            ask = min((p for (b, p), q in levels.items() if not b and q > 0), default=10000)
        else:
            if not bb or not ba:
                raise ValueError("BBO missing")
            bid, ask = round(float(bb) * 10000), round(float(ba) * 10000)
            if reverse:
                bid, ask = 10000 - ask, 10000 - bid
            if kind == "price_change":
                px = round(float(price) * 10000)
                levels[(side == "BUY") != reverse, 10000 - px if reverse else px] = float(size)
        top = (int(arrival), bid, ask, levels.get((True, bid), 0), levels.get((False, ask), 0))
    if previous:
        yield previous, top


def build(path, catalog, step_ms=1000, *, venue_time=False):
    if step_ms not in (100, 1000):
        raise ValueError("Select 100 or 1000 ms")
    scale = 1000 // step_ms
    out = path.with_suffix(".csv.gz" if scale == 1 else ".l1.gz")
    if venue_time:
        out = path.with_suffix(f".venue{step_ms}.gz")
    if out.exists():
        return
    hour = int(datetime.strptime(path.stem, "%Y-%m-%dT%H").replace(tzinfo=UTC).timestamp())
    subset = {s: catalog[str(s)] for s in range(hour, hour + 3600, 300)}
    rows = dict(ticks(extract(path, subset, step_ms, venue_time=venue_time)))
    tmp = out.with_suffix(".part")
    with gzip.open(tmp, "wt") as f:
        writer = csv.writer(f)
        for start in subset:
            last = None
            for sample in range(start * scale, (start + 300) * scale):
                last = rows.get((start, sample), last)
                if last:
                    writer.writerow([sample, *last])
    tmp.replace(out)
    print(path.stem, len(rows), flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    catalog = json.loads((root / "catalog.json").read_text())
    step_ms = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(build, sorted(root.glob("2026-*.parquet")), repeat(catalog), repeat(step_ms)))
