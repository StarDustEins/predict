"""GET-only CLOB reconciliation. Return only trades matching known, hashed venue IDs."""

import csv
import json
import sys
from collections import defaultdict

import httpx
from live_account import read
from live_probe import short


def inspect(orders):
    keyed = {o["venue_hash"]: o for o in orders if o.get("venue_hash")}
    params = {"after": min(int(o["submit_ns"]) for o in orders) // 10**9 - 60}
    trades = defaultdict(list)
    seen = set()
    with httpx.Client(timeout=15, trust_env=False) as client:
        for _ in range(50):
            page = read(client, "https://clob.polymarket.com", "/data/trades", params, auth=True)
            for trade in page["data"]:
                candidates = [(trade["taker_order_id"], trade["size"], trade["price"], "TAKER")]
                for leg in trade["maker_orders"]:
                    candidates.append(
                        (leg["order_id"], leg["matched_amount"], leg["price"], "MAKER")
                    )
                for venue, qty, px, side in candidates:
                    o = keyed.get(short(venue))
                    if o is None or (venue, trade["id"]) in seen:
                        continue
                    seen.add((venue, trade["id"]))
                    trades[o["order_id"]].append(
                        dict(
                            status=trade["status"],
                            trade_hash=short(trade["id"]),
                            qty=float(qty),
                            px=float(px),
                            liquidity=side,
                            match_time=trade["match_time"],
                            last_update=trade["last_update"],
                        )
                    )
            if page["next_cursor"] == "LTE=":
                break
            params["next_cursor"] = page["next_cursor"]
        else:
            raise ValueError("History incomplete")
    comparison = []
    for o in orders:
        legs = trades.get(o["order_id"], [])
        if not legs and not float(o["filled"]):
            continue
        qty = sum(x["qty"] for x in legs if x["status"] == "CONFIRMED")
        comparison.append(
            dict(
                order_id=o["order_id"],
                intent=o["intent"],
                tif=o["tif"],
                request=float(o["qty"]),
                local_fill=float(o["filled"]),
                confirmed=round(qty, 8),
                different=abs(qty - float(o["filled"])) > 1e-6,
                legs=legs,
            )
        )
    return comparison


if __name__ == "__main__":
    print(json.dumps(inspect(list(csv.DictReader(sys.stdin)))))
