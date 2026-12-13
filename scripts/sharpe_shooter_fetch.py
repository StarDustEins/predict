"""Download complete public Polymarket Data API v2 history for @sharpe-shooter."""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

WALLET = "0xa7349eac1895b021443ce742e1bd4586d3b081fd"
START_TS = 1794512400  # 2026-11-12 19:40:00 UTC (before first split at 1794513432)
DATA_API = "https://data-api.polymarket.com/v2"
GAMMA_API = "https://gamma-api.polymarket.com"


def get_json(client: httpx.Client, url: str, params: dict | None = None):
    for attempt in range(6):
        try:
            r = client.get(url, params=params)
            if r.status_code == 429:
                time.sleep(min(2**attempt, 16))
                continue
            r.raise_for_status()
            return r.json()
        except (httpx.HTTPError, ValueError):
            if attempt == 5:
                raise
            time.sleep(min(2**attempt, 16))


def fetch_segment(client: httpx.Client, route: str, start: int, end: int, extra: dict | None = None) -> list[dict]:
    params = {"user": WALLET, "start": start - 1, "end": end, "limit": 500}
    if extra:
        params.update(extra)
    page = get_json(client, f"{DATA_API}/{route}", params)
    rows = page.get("data", [])
    has_more = page.get("pagination", {}).get("has_more", False)
    if has_more or len(rows) >= 500:
        if end - start <= 1:
            # Fallback to cursor pagination inside this 1-second window
            all_rows = list(rows)
            cursor = page.get("pagination", {}).get("next_cursor")
            while cursor:
                p2 = dict(params, cursor=cursor)
                pg = get_json(client, f"{DATA_API}/{route}", p2)
                all_rows.extend(pg.get("data", []))
                cursor = pg.get("pagination", {}).get("next_cursor") if pg.get("pagination", {}).get("has_more") else None
            return [x for x in all_rows if start <= x["timestamp"] < end]
        mid = (start + end) // 2
        return fetch_segment(client, route, start, mid, extra) + fetch_segment(client, route, mid, end, extra)
    return [x for x in rows if start <= x["timestamp"] < end]


def fetch_open_positions(client: httpx.Client) -> list[dict]:
    out = []
    cursor = None
    while True:
        params = {"user": WALLET, "limit": 500, "status": "OPEN"}
        if cursor:
            params["cursor"] = cursor
        page = get_json(client, f"{DATA_API}/positions", params)
        out.extend(page.get("data", []))
        pag = page.get("pagination", {})
        if not pag.get("has_more") or not pag.get("next_cursor"):
            break
        cursor = pag["next_cursor"]
    return out


def fetch_resolutions(client: httpx.Client, condition_ids: list[str]) -> dict[str, dict]:
    res = {}
    batches = [condition_ids[i : i + 15] for i in range(0, len(condition_ids), 15)]

    def _one(batch):
        data = get_json(client, f"{DATA_API}/resolutions", {"condition": ",".join(batch)})
        return data.get("data", []) if isinstance(data, dict) else data

    with ThreadPoolExecutor(6) as pool:
        for rows in pool.map(_one, batches):
            if isinstance(rows, list):
                for r in rows:
                    cid = r.get("condition_id") or r.get("conditionId")
                    if cid:
                        res[cid] = r
    return res


def fetch_gamma_markets(client: httpx.Client, slugs: list[str]) -> dict[str, dict]:
    out = {}
    batches = [slugs[i : i + 40] for i in range(0, len(slugs), 40)]

    def _one(batch):
        return get_json(client, f"{GAMMA_API}/markets", {"slug": batch, "limit": 100})

    with ThreadPoolExecutor(6) as pool:
        for rows in pool.map(_one, batches):
            if isinstance(rows, list):
                for m in rows:
                    slug = m.get("slug")
                    if slug:
                        out[slug] = {
                            "slug": slug,
                            "conditionId": m.get("conditionId"),
                            "closed": m.get("closed"),
                            "outcomes": m.get("outcomes"),
                            "outcomePrices": m.get("outcomePrices"),
                            "endDate": m.get("endDate"),
                            "volumeNum": m.get("volumeNum"),
                            "feeSchedule": m.get("feeSchedule"),
                            "makerBaseFee": m.get("makerBaseFee"),
                            "takerBaseFee": m.get("takerBaseFee"),
                            "clobTokenIds": m.get("clobTokenIds"),
                        }
    return out


def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/research/sharpe_shooter")
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir = out_dir / "chunks"
    chunks_dir.mkdir(exist_ok=True)

    end_ts = ((int(time.time()) - 90) // 300) * 300
    print(f"Downloading @sharpe-shooter ({WALLET}) from {START_TS} to {end_ts} ({(end_ts - START_TS)/86400:.2f} days)", flush=True)

    with httpx.Client(timeout=30, headers={"User-Agent": "poly-research/1.0"}) as client:
        # 1. Activity in 2-hour chunks (auto-bisects if >=500)
        step = 7200
        jobs = [(t, min(t + step, end_ts)) for t in range(START_TS, end_ts, step)]

        def do_act(job):
            lo, hi = job
            p = chunks_dir / f"act-{lo}-{hi}.json"
            if p.exists():
                return json.loads(p.read_text())
            rows = fetch_segment(client, "activity", lo, hi)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(rows))
            tmp.replace(p)
            return rows

        all_activity = []
        done = 0
        with ThreadPoolExecutor(8) as pool:
            for rows in pool.map(do_act, jobs):
                all_activity.extend(rows)
                done += 1
                if done % 60 == 0 or done == len(jobs):
                    print(f"  activity chunks {done}/{len(jobs)} -> {len(all_activity)} rows", flush=True)

        (out_dir / "activity.json").write_text(json.dumps(all_activity))
        print(f"Saved activity.json: {len(all_activity)} rows", flush=True)

        # 2. Taker-only trades across full span (in 1-day chunks)
        t_jobs = [(t, min(t + 86400, end_ts)) for t in range(START_TS, end_ts, 86400)]

        def do_taker(job):
            lo, hi = job
            p = chunks_dir / f"taker-{lo}-{hi}.json"
            if p.exists():
                return json.loads(p.read_text())
            rows = fetch_segment(client, "trades", lo, hi, {"takerOnly": "true"})
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(rows))
            tmp.replace(p)
            return rows

        all_taker = []
        with ThreadPoolExecutor(6) as pool:
            for rows in pool.map(do_taker, t_jobs):
                all_taker.extend(rows)
        (out_dir / "taker_trades.json").write_text(json.dumps(all_taker))
        print(f"Saved taker_trades.json: {len(all_taker)} rows", flush=True)

        # 3. Open positions + profile + leaderboard snapshot
        positions = fetch_open_positions(client)
        (out_dir / "open_positions.json").write_text(json.dumps(positions, indent=2))
        print(f"Saved open_positions.json: {len(positions)} rows", flush=True)

        meta = {
            "wallet": WALLET,
            "start_ts": START_TS,
            "end_ts": end_ts,
            "fetched_at": int(time.time()),
            "profile": get_json(client, f"{GAMMA_API}/public-profile", {"address": WALLET}),
            "value": get_json(client, f"{DATA_API}/value", {"user": WALLET}),
            "leaderboard_all": get_json(client, f"{DATA_API}/leaderboard", {"user": WALLET, "timePeriod": "all"}),
            "leaderboard_month": get_json(client, f"{DATA_API}/leaderboard", {"user": WALLET, "timePeriod": "month"}),
            "leaderboard_week": get_json(client, f"{DATA_API}/leaderboard", {"user": WALLET, "timePeriod": "week"}),
            "leaderboard_day": get_json(client, f"{DATA_API}/leaderboard", {"user": WALLET, "timePeriod": "day"}),
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

        # 4. Gamma markets for all unique slugs
        slugs = sorted({r["slug"] for r in all_activity if r.get("slug")})
        print(f"Fetching Gamma metadata for {len(slugs)} unique slugs...", flush=True)
        markets = fetch_gamma_markets(client, slugs)
        (out_dir / "markets.json").write_text(json.dumps(markets))
        print(f"Saved markets.json: {len(markets)} markets", flush=True)

        # 5. Resolutions for all unique condition_ids
        cids = sorted({r["condition_id"] for r in all_activity if r.get("condition_id")})
        print(f"Fetching resolutions for {len(cids)} unique condition_ids...", flush=True)
        resolutions = fetch_resolutions(client, cids)
        (out_dir / "resolutions.json").write_text(json.dumps(resolutions))
        print(f"Saved resolutions.json: {len(resolutions)} resolutions", flush=True)


if __name__ == "__main__":
    main()
