"""Fetch comprehensive Polymarket Data API v2 + Gamma data for @almach.

Wallet: 0x3725d52f3c252e8374999cc8617292ea2608ad88
Outputs saved under research/almach/data/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

ADDR = "0x3725d52f3c252e8374999cc8617292ea2608ad88"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; AlmachResearch/1.0)"}


def get_json(client: httpx.Client, url: str, params: dict[str, Any] | None = None, retries: int = 5) -> Any:
    for attempt in range(retries):
        try:
            r = client.get(url, params=params)
            if r.status_code == 429 or r.status_code >= 500:
                wait = min(2.0 ** attempt, 15.0)
                print(f"  [retry {attempt+1}] {r.status_code} on {url}, sleeping {wait}s", flush=True)
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r.json()
        except (httpx.HTTPError, httpx.TimeoutException) as e:
            if attempt == retries - 1:
                raise
            wait = min(2.0 ** attempt, 15.0)
            print(f"  [retry {attempt+1}] {e}, sleeping {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Failed after {retries} retries: {url}")


def paginate_cursor(
    client: httpx.Client,
    url: str,
    base_params: dict[str, Any],
    out_path: Path,
    limit: int = 500,
    max_pages: int | None = None,
    min_timestamp: int | None = None,
    label: str = "",
) -> int:
    """Cursor-paginate a Data API v2 endpoint and write JSONL."""
    total = 0
    page = 0
    cursor: str | None = None
    t0 = time.time()

    with out_path.open("w", encoding="utf-8") as f:
        while True:
            params = dict(base_params)
            params["limit"] = limit
            if cursor:
                params["cursor"] = cursor
            resp = get_json(client, url, params=params)
            rows = resp.get("data") or []
            if not rows:
                break

            stop_ts = False
            for row in rows:
                if min_timestamp is not None and row.get("timestamp", 10**18) < min_timestamp:
                    stop_ts = True
                    break
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                total += 1

            page += 1
            if page % 10 == 0:
                ts_info = ""
                if "timestamp" in rows[-1]:
                    ts_info = f" last_ts={rows[-1]['timestamp']}"
                elif "first_entry_at" in rows[-1]:
                    ts_info = f" last_pnl={rows[-1].get('realized_pnl')}"
                print(
                    f"  [{label}] page={page} rows={total}{ts_info} elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

            if stop_ts:
                print(f"  [{label}] reached min_timestamp={min_timestamp} at page={page}, total={total}", flush=True)
                break
            if max_pages is not None and page >= max_pages:
                print(f"  [{label}] reached max_pages={max_pages}, total={total}", flush=True)
                break

            pag = resp.get("pagination") or {}
            if not pag.get("has_more") or not pag.get("next_cursor"):
                break
            cursor = pag["next_cursor"]

    print(f"[DONE {label}] {total} records across {page} pages in {time.time()-t0:.1f}s -> {out_path.name}", flush=True)
    return total


def main() -> None:
    with httpx.Client(timeout=30.0, follow_redirects=True, headers=HEADERS) as client:
        # 1. Profile, Value, Leaderboard
        print("=== 1. Fetching profile, value, leaderboard ===", flush=True)
        profile = get_json(client, "https://gamma-api.polymarket.com/public-profile", {"address": ADDR})
        (DATA_DIR / "profile.json").write_text(json.dumps(profile, indent=2, ensure_ascii=False))

        value = get_json(client, "https://data-api.polymarket.com/v2/value", {"user": ADDR})
        (DATA_DIR / "value.json").write_text(json.dumps(value, indent=2, ensure_ascii=False))

        lb = {}
        for period in ["ALL", "MONTH", "WEEK", "DAY"]:
            lb[period] = get_json(
                client,
                "https://data-api.polymarket.com/v2/leaderboard",
                {"user": ADDR, "timePeriod": period},
            )
        (DATA_DIR / "leaderboard.json").write_text(json.dumps(lb, indent=2, ensure_ascii=False))

        # 2. Full hourly user PnL curve
        print("=== 2. Fetching full user-pnl curve ===", flush=True)
        pnl_all = get_json(
            client,
            "https://data-api.polymarket.com/v2/user-pnl",
            {"user": ADDR, "interval": "all"},
        )
        pts = pnl_all.get("data", {}).get("points", [])
        (DATA_DIR / "user_pnl_all.json").write_text(json.dumps(pnl_all, ensure_ascii=False))
        print(f"  user_pnl_all points: {len(pts)}", flush=True)

        # Verify takerOnly behavior on v2/trades
        t_def = get_json(client, "https://data-api.polymarket.com/v2/trades", {"user": ADDR, "limit": 5})
        t_false = get_json(
            client,
            "https://data-api.polymarket.com/v2/trades",
            {"user": ADDR, "limit": 5, "takerOnly": "false"},
        )
        print(
            f"  v2/trades default ts={[x['timestamp'] for x in t_def.get('data', [])]} "
            f"| takerOnly=false ts={[x['timestamp'] for x in t_false.get('data', [])]}",
            flush=True,
        )

        # 3. Open & Closed Positions (ALL history, limit=1000)
        print("=== 3. Fetching open & closed positions ===", flush=True)
        paginate_cursor(
            client,
            "https://data-api.polymarket.com/v2/positions",
            {"user": ADDR, "status": "open"},
            DATA_DIR / "positions_open.jsonl",
            limit=1000,
            label="positions_open",
        )
        paginate_cursor(
            client,
            "https://data-api.polymarket.com/v2/positions",
            {"user": ADDR, "status": "closed"},
            DATA_DIR / "positions_closed.jsonl",
            limit=1000,
            label="positions_closed",
        )

        # 4. ALL Taker trades (v2/trades default)
        print("=== 4. Fetching all v2/trades (taker) ===", flush=True)
        # Check whether v2/trades supports limit=1000
        try:
            test_tr = get_json(client, "https://data-api.polymarket.com/v2/trades", {"user": ADDR, "limit": 1000})
            tr_lim = 1000 if len(test_tr.get("data", [])) > 500 else 500
        except Exception:
            tr_lim = 500
        print(f"  v2/trades using limit={tr_lim}", flush=True)
        paginate_cursor(
            client,
            "https://data-api.polymarket.com/v2/trades",
            {"user": ADDR},
            DATA_DIR / "trades_taker.jsonl",
            limit=tr_lim,
            label="trades_taker",
        )

        # 5. Non-trade Activity (ALL history)
        print("=== 5. Fetching non-trade activities (MERGE, REDEEM, REWARD, MAKER_REBATE, SPLIT, CONVERSION) ===", flush=True)
        try:
            test_ac = get_json(client, "https://data-api.polymarket.com/v2/activity", {"user": ADDR, "type": "MERGE", "limit": 1000})
            ac_lim = 1000 if len(test_ac.get("data", [])) > 500 else 500
        except Exception:
            ac_lim = 500
        print(f"  v2/activity using limit={ac_lim}", flush=True)

        for act_type in ["MERGE", "REDEEM", "REWARD", "MAKER_REBATE", "SPLIT", "CONVERSION"]:
            try:
                paginate_cursor(
                    client,
                    "https://data-api.polymarket.com/v2/activity",
                    {"user": ADDR, "type": act_type},
                    DATA_DIR / f"activity_{act_type.lower()}.jsonl",
                    limit=ac_lim,
                    label=f"activity_{act_type}",
                )
            except Exception as e:
                print(f"  [WARN] activity type {act_type} failed: {e}", flush=True)

        # 6. Recent TRADE Activity (last 14 days full Maker+Taker fills, capped at 300 pages = 150k-300k rows)
        print("=== 6. Fetching recent 14 days of activity TRADE (Maker + Taker) ===", flush=True)
        now_ts = int(time.time())
        # Use latest activity ts as reference in case system clock differs
        latest_act = get_json(client, "https://data-api.polymarket.com/v2/activity", {"user": ADDR, "type": "TRADE", "limit": 1})
        ref_ts = latest_act["data"][0]["timestamp"] if latest_act.get("data") else now_ts
        min_ts_14d = ref_ts - 14 * 86400
        print(f"  ref_ts={ref_ts}, min_ts_14d={min_ts_14d}", flush=True)
        paginate_cursor(
            client,
            "https://data-api.polymarket.com/v2/activity",
            {"user": ADDR, "type": "TRADE"},
            DATA_DIR / "activity_trade_14d.jsonl",
            limit=ac_lim,
            max_pages=300,
            min_timestamp=min_ts_14d,
            label="activity_trade_14d",
        )


if __name__ == "__main__":
    main()
