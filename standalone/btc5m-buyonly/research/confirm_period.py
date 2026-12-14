"""GET-only audit for BTC 5m windows. Output no account identifiers or unowned trades."""

import json
import os
import sys

import httpx
from live_account import headers, read
from live_probe import short


def query(markets):
    wallet = os.getenv("POLYMARKET_FUNDER") or os.getenv("POLYMARKET_DEPOSIT_WALLET")
    wallet = (wallet or headers("/data/trades")["POLY_ADDRESS"]).lower()
    allowed = {v[0] for v in markets.values()}
    params = {"after": min(map(int, markets)) - 30, "before": max(map(int, markets)) + 360}
    rows = []
    seen = set()
    with httpx.Client(timeout=15, trust_env=False) as client:
        for _ in range(60):
            page = read(client, "https://clob.polymarket.com", "/data/trades", params, auth=True)
            for t in page["data"]:
                if t["market"] not in allowed:
                    continue
                taker = t["trader_side"] == "TAKER"
                for leg in [t] if taker else t["maker_orders"]:
                    if not taker and leg["maker_address"].lower() != wallet:
                        continue
                    venue = leg["taker_order_id"] if taker else leg["order_id"]
                    key = t["id"], venue
                    if key in seen:
                        continue
                    seen.add(key)
                    tx = t.get("transaction_hash")
                    # A taker can match multiple prices on the same trade.
                    cuts = []
                    if taker:
                        for maker in t["maker_orders"]:
                            px = float(maker["price"])
                            if maker["outcome"] != leg["outcome"]:
                                px = 1 - px
                            cuts.append([float(maker["matched_amount"]), px])
                    rows.append(
                        dict(
                            cuts=cuts,
                            cid=t["market"],
                            order=short(venue),
                            trade=short(t["id"]),
                            tx=short(tx.lower()) if tx else None,
                            matched=int(t["match_time"]),
                            status=t["status"],
                            liquidity=t["trader_side"],
                            side=leg["side"],
                            qty=float(leg["size"] if taker else leg["matched_amount"]),
                            price=float(leg["price"]),
                            outcome=leg["outcome"],
                        )
                    )
            if page["next_cursor"] == "LTE=":
                return rows
            params["next_cursor"] = page["next_cursor"]
    raise RuntimeError("Incomplete history")


if __name__ == "__main__":
    print(json.dumps(query(json.load(sys.stdin))))
