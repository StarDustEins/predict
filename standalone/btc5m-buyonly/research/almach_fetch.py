"""Read-only, bounded public activity, taker and settlement snapshot for BTC 5m."""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

WALLET = "0x3725d52f3c252e8374999cc8617292ea2608ad88"
START = 1796515200  # 2026-12-06 00:00 UTC
END = 1797056400
PREFIX = "btc-updown-5m-"


def get(client, url, params):
    for retry in range(5):
        try:
            r = client.get(url, params=params)
            r.raise_for_status()
            return r.json()
        except httpx.HTTPError, ValueError:
            if retry == 4:
                raise
            time.sleep(2**retry)


def segment(client, route, start, end):
    # Query overlapping boundaries, then enforce half-open ownership locally.
    params = dict(user=WALLET, start=start - 1, end=end, limit=500)
    if route == "trades":
        params["takerOnly"] = "true"
    page = get(client, "https://data-api.polymarket.com/v2/" + route, params)
    if page["pagination"]["has_more"] or len(page["data"]) >= 500:
        if end - start <= 1:
            raise ValueError("Saturated second")
        mid = (start + end) // 2
        return segment(client, route, start, mid) + segment(client, route, mid, end)
    rows = page["data"]
    if any(
        x["proxy_wallet"].lower() != WALLET or not start - 1 <= x["timestamp"] <= end for x in rows
    ):
        raise ValueError("Unexpected public feed")
    return [x for x in rows if start <= x["timestamp"] < end]


def fetch(path, end, start=START):
    if end % 300 or end <= start or start % 300 or end + 90 > time.time():
        raise ValueError("Require a completed 5m boundary")
    path.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=30) as client, ThreadPoolExecutor(6) as pool:

        def chunk(job):
            route, lo, hi = job
            target = path / f"{route}-{lo}-{hi}.json"
            if target.exists():
                return json.loads(target.read_text())
            if route == "markets":
                slugs = [PREFIX + str(i) for i in range(lo, hi, 300)]
                rows = get(
                    client,
                    "https://gamma-api.polymarket.com/markets",
                    dict(slug=slugs, limit=100, closed="true"),
                )
                if any(m["slug"] not in slugs for m in rows):
                    raise ValueError("Unexpected Gamma market")
                rows = [
                    {
                        k: m[k]
                        for k in ("conditionId", "slug", "closed", "outcomes", "outcomePrices")
                    }
                    for m in rows
                ]
            else:
                rows = segment(client, route, lo, hi)
            if route != "markets" or len(rows) == len(slugs):
                tmp = target.with_suffix(".tmp")
                tmp.write_text(json.dumps(rows))
                tmp.replace(target)
            return rows

        for route, step in [("activity", 3600), ("trades", 43200), ("markets", 15000)]:
            begin = start if route == "markets" else start - 3600
            # Allow post-close transaction timestamps without changing market boundaries.
            stop = end if route == "markets" else end + 90
            jobs = [(route, t, min(t + step, stop)) for t in range(begin, stop, step)]
            rows = [x for batch in pool.map(chunk, jobs) for x in batch]
            print(route, len(rows), flush=True)
            (path / f"{route}.json").write_text(json.dumps(rows))
        (path / "snapshot.json").write_text(json.dumps(dict(wallet=WALLET, start=start, end=end)))


if __name__ == "__main__":
    fetch(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else END)
