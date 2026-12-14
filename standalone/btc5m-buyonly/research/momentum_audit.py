"""Read-only reconciliation for the isolated 12 December minimum-size BTC 5m test."""

import hashlib
import json
import os
import time
from decimal import Decimal
from pathlib import Path

import httpx
from live_account import read

ROOT = Path("/var/lib/btc5m-momentum-once-1212")
CLOB = "https://clob.polymarket.com"
DATA = "https://data-api.polymarket.com"


def final_winner(client, condition, slug):
    resolved = read(client, DATA, "/v2/resolutions", dict(condition=condition))["data"]
    rows = [r for r in resolved if r["condition_id"] == condition and r["status"] == "resolved"]
    if not rows:
        return None
    prices = list(map(Decimal, map(str, rows[0]["payouts"])))
    if sorted(prices) != [0, 1]:
        return None
    matches = read(
        client, "https://gamma-api.polymarket.com", "/markets", dict(slug=slug, closed="true")
    )
    if not matches:
        return None
    (m,) = matches
    if m["conditionId"] != condition or prices != list(
        map(Decimal, json.loads(m["outcomePrices"]))
    ):
        raise ValueError("Resolution mismatch")
    return json.loads(m["outcomes"])[prices.index(1)]


def inspect(client, root):
    def load(name):
        f = root / (name + ".json")
        return json.loads(f.read_text()) if f.exists() else {}

    reservation = load("BUILD")
    receipt = load("result")
    report = dict(
        checked=int(time.time()),
        signal=bool(load("signal")),
        reserved=bool(reservation),
        reply=receipt.get("state"),
        armed=bool(load("started")),
    )
    orders = read(client, CLOB, "/data/orders", auth=True)
    report.update(open_count=len(orders["data"]), open_complete=orders["next_cursor"] == "LTE=")
    if not reservation:
        return report
    condition = reservation["condition"]
    order_id = receipt.get("order_id")
    side = "Up" if reservation["signal"]["up"] else "Down"
    slug = "btc-updown-5m-" + str(reservation["s"])
    report.update(slug=slug, side=side, limit=reservation["signal"]["limit"])
    if order_id:
        report["order_hash"] = hashlib.sha256(order_id.encode()).hexdigest()[:16]
    if "sent" in receipt:
        report["rtt_ms"] = receipt["ack"] - receipt["sent"]
        report["decision_to_send_ms"] = (
            receipt["sent"] - reservation["s"] * 1000 - reservation["signal"]["tick"] * 100
        )
    params = {"after": reservation["at"] // 1000 - 10, "market": condition}
    found = {}
    for _ in range(15):
        page = read(client, CLOB, "/data/trades", params, auth=True)
        for t in page["data"]:
            if t["market"] == condition and t["asset_id"] == reservation["token"]:
                found[t["id"]] = t
        if page["next_cursor"] == "LTE=":
            break
        params["next_cursor"] = page["next_cursor"]
    else:
        raise ValueError("Truncated fills")
    own = [t for t in found.values() if order_id and t["taker_order_id"] == order_id]
    confirmed = [t for t in own if t["status"] == "CONFIRMED"]
    report.update(related=len(found), matched=len(own), confirmed=len(confirmed))
    if not confirmed:
        return report
    hashes = {t["transaction_hash"].lower() for t in confirmed}
    qty = sum(Decimal(str(t["size"])) for t in confirmed)
    report.update(confirmed_qty=str(qty))
    params = dict(
        user=os.environ["POLYMARKET_FUNDER"],
        start=reservation["s"] - 2,
        end=reservation["s"] + 390,
        limit=500,
    )
    page = read(client, DATA, "/v2/activity", params)
    if page["pagination"]["has_more"]:
        raise ValueError("Truncated activity")
    fills = [
        x
        for x in page["data"]
        if x["type"] == "TRADE"
        and x["side"] == "BUY"
        and x["condition_id"] == condition
        and x["outcome"] == side
        and x["transaction_hash"].lower() in hashes
    ]
    if not fills:
        return report
    total = sum(Decimal(str(x["size"])) for x in fills)
    cost = sum(Decimal(str(x["usdc_size"])) for x in fills)
    report.update(
        activity_qty=str(total),
        cost=str(cost),
        within_budget=0 < cost <= Decimal("1.05"),
        reconciled=abs(qty - total) <= Decimal(".000001") and len(confirmed) == len(own),
    )
    winner = final_winner(client, condition, slug)
    report["winner"] = winner
    if winner and report["reconciled"]:
        report["net"] = str(total * (side == winner) - cost)
    return report


if __name__ == "__main__":
    try:
        with httpx.Client(timeout=10, trust_env=False) as client:
            print(json.dumps(inspect(client, ROOT)))
    except Exception as exc:
        print(json.dumps(dict(incomplete=True, reason=type(exc).__name__)))
        raise SystemExit(1) from None
