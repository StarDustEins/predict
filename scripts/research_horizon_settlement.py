"""Compare the local replay labels with Polymarket's final condition payouts."""

import argparse
import csv
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from poly_mm.db import connect as pg_connect
from poly_mm.db import resolve_dsn


def fetch(url, params):
    request = Request(
        f"{url}?{urlencode(params, doseq=True)}",
        headers={"User-Agent": "curl/8.7.1", "Accept": "application/json"},
    )
    with urlopen(request, timeout=15) as response:
        return json.load(response)


def settlements(condition_ids):
    for start in range(0, len(condition_ids), 20):
        batch = condition_ids[start : start + 20]
        rows = fetch(
            "https://data-api.polymarket.com/v2/resolutions", {"condition": ",".join(batch)}
        )["data"]
        markets = fetch(
            "https://gamma-api.polymarket.com/markets",
            {"condition_ids": batch, "closed": "true", "limit": len(batch)},
        )
        outcomes = {row["conditionId"]: json.loads(row["outcomes"]) for row in markets}
        for row in rows:
            cid = row["condition_id"]
            payout = row.get("payouts")
            sides = outcomes.get(cid, [])
            if row["status"] != "resolved" or len(sides) != 2:
                continue
            # 只接受确认为单边全额派彩的市场，平局与未确认结果不参与回放。
            if payout in ([1000000, 0], [0, 1000000]):
                yield cid, sides[payout.index(1000000)], row["resolved_at"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dsn",
        nargs="?",
        default=None,
        help="Ledger DSN (default: POLY_MM_PG_DSN or local dev PostgreSQL)",
    )
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    db = pg_connect(resolve_dsn(args.dsn))
    try:
        conditions = db.execute(
            """SELECT DISTINCT condition_id, interval_mins FROM window_results
               WHERE symbol='BTC' AND interval_mins IN (15, 60, 240)
               ORDER BY interval_mins, condition_id"""
        ).fetchall()
    finally:
        db.close()
    intervals = dict(conditions)
    resolved = list(settlements(list(intervals)))
    with args.output_csv.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("condition_id", "interval_mins", "winner", "resolved_at_utc"))
        writer.writerows((cid, intervals[cid], winner, ts) for cid, winner, ts in resolved)
    for minutes in (15, 60, 240):
        eligible = sum(interval == minutes for interval in intervals.values())
        count = sum(intervals[cid] == minutes for cid, _, _ in resolved)
        print(f"{minutes}m confirmed {count}/{eligible}")
    report_pnl(args.dsn, resolved)


def report_pnl(dsn: str | None, resolved):
    db = pg_connect(resolve_dsn(dsn))
    try:
        db.execute(
            "CREATE TEMP TABLE official ("
            "condition_id TEXT PRIMARY KEY, winner TEXT, resolved_at TEXT)"
        )
        with db.cursor() as cur:
            cur.executemany("INSERT INTO official VALUES (%s, %s, %s)", resolved)
        rows = db.execute(
            """WITH scored AS (
              SELECT w.strategy_id, w.mode, w.total_cost, w.net_pnl,
                w.merged_shares + CASE o.winner WHEN 'Up' THEN w.up_shares ELSE w.dn_shares END
                  - w.total_cost AS official_pnl
              FROM window_results w JOIN official o USING (condition_id)
              WHERE w.strategy_id IN ('POLY-LIVE-CREV15M', 'POLY-PURE-BTC15M',
                                      'POLY-HAR-BTC60M', 'POLY-HAR-BTC4H')
            )
            SELECT strategy_id, mode, count(*), sum((total_cost>0)::int),
                   sum((total_cost>0 AND official_pnl>1e-6)::int), round(sum(total_cost), 4),
                   round(sum(net_pnl), 4), round(sum(official_pnl), 4),
                   round(100.0*sum(official_pnl)/nullif(sum(total_cost), 0), 2)
            FROM scored GROUP BY strategy_id, mode"""
        ).fetchall()
    finally:
        db.close()
    print("strategy, mode, windows, trades, wins, cost, local net, official net, ROI %")
    for row in rows:
        print(*row, sep=", " )


if __name__ == "__main__":
    main()
