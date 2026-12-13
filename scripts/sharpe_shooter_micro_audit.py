"""Offline 2026-12-13 micro trial audit with public activity and system journal snapshots."""

import json
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path("data/research/ss_micro")
WINDOWS = range(1797132300, 1797134100, 300)


def read_activity(name):
    page = json.loads((ROOT / name).read_text())
    if page["pagination"]["has_more"]:
        raise ValueError("Truncated wallet snapshot")
    return page["data"]


def reconcile(rows, winner):
    sales = [r for r in rows if r["type"] == "TRADE"]
    assert all(r["side"] == "SELL" for r in sales)
    cash = sum(r["usdc_size"] for r in sales)
    redeemed = sum(r["usdc_size"] for r in rows if r["type"] == "REDEEM")
    split = sum(r["usdc_size"] for r in rows if r["type"] == "SPLIT")
    paid = sum(r["size"] for r in sales if r["outcome"] == winner)
    return cash - paid, cash + redeemed - split, redeemed


def gate(r):
    if r["paused"] or r["halted"]:
        return "pause"
    if r["fair"] is None or r["spot_age"] > 2:
        return "spot"
    labels = []
    for i, b in enumerate(r["books"]):
        if not b or b[2] > 2 or not 0 < b[0] < b[1] <= b[0] + 0.0400001:
            continue
        if not 0.95 <= b[1] <= 0.99:
            labels.append(1)
        elif b[1] - (r["fair"] if i == 0 else 1 - r["fair"]) < 0.029999:
            labels.append(2)
        else:
            labels.append(3)
    return ("book", "price", "edge", "candidate")[max(labels, default=0)]


def audit():
    events = [
        json.loads(x) for x in (ROOT / "trial.log").read_text().splitlines() if x.startswith("{")
    ]
    us = read_activity("trial_cash.json")
    target = read_activity("target.json")
    totals = []
    reference = Counter()
    reference_windows = 0
    verified_split = 0.0
    verified_redeem = 0.0
    for ws in WINDOWS:
        slug = f"btc-updown-5m-{ws}"
        local = [e for e in events if e.get("slug") == slug]
        rows = [e for e in us if e["slug"] == slug]
        bench = [e for e in target if e["slug"] == slug]
        clock = (datetime.fromtimestamp(ws, UTC) + timedelta(hours=8)).strftime("%H:%M")
        if not local:
            continue
        samples = [e for e in local if e["event"] == "micro_sample"]
        band = [e for e in samples if e["funded"] and 5 <= e["dt"] < 150]
        max_ask = max(
            (b[1] for e in band for b in e["books"] if b and b[0] > 0 and b[2] <= 2), default=None
        )
        premiums = [
            100 * (b[1] - (r["fair"] if i == 0 else 1 - r["fair"]))
            for r in band
            if gate(r) in ("candidate", "edge")
            for i, b in enumerate(r["books"])
            if b and b[2] <= 2 and 0 < b[0] < b[1] <= b[0] + 0.0400001 and 0.95 <= b[1] <= 0.99
        ]
        tail = sum(gate(r) == "candidate" for r in samples if r["dt"] >= 150)
        counts = Counter(e["event"] for e in local)
        print(
            clock,
            "first",
            band[0]["dt"] if band else None,
            "max",
            max_ask,
            "best_edge",
            round(max(premiums), 4) if premiums else None,
            dict(Counter(map(gate, band))),
            "late",
            tail,
            "intent/order/trades",
            counts["micro_order_intent"],
            counts["place_sell"],
            sum(r["type"] == "TRADE" for r in rows),
        )
        assert (
            counts["micro_order_intent"] <= 1 and counts["split"] <= 1 and counts["place_sell"] <= 1
        )
        for x in local:
            if x["event"] == "place_sell":
                assert 0.95 <= x["price"] <= 0.99 and x["size"] == 5 and not x.get("dry", False)
        settled = [e for e in local if e["event"] == "window_settled"]
        if not settled:
            continue
        assert len(settled) == 1
        close = settled[0]
        winner = close["winner"]
        assert all(e["condition_id"] == close["condition_id"] for e in rows + bench)
        split = [r for r in rows if r["type"] == "SPLIT"]
        assert len(split) == 1 and split[0]["usdc_size"] == 5
        assert split[0]["transaction_hash"] == next(
            e["tx_hash"] for e in local if e["event"] == "split"
        )
        sales = [r for r in rows if r["type"] == "TRADE"]
        assert all(r["price"] >= 0.95 - 1e-6 for r in sales)
        assert sum(r["size"] for r in sales) <= 5.000001
        pnl, flow, ret = reconcile(rows, winner)
        assert pnl >= -0.250001 and abs(pnl - close["pnl_usdc"]) < 1e-5
        assert abs(flow - pnl) < 1e-5, (flow, pnl)
        if close["redeem_tx"] and close["redeem_tx"].startswith("0x"):
            assert any(
                x["transaction_hash"] == close["redeem_tx"] and x["type"] == "REDEEM" for x in rows
            )
        verified_split += split[0]["usdc_size"]
        verified_redeem += ret
        totals.append(pnl)
        t, tc, _ = reconcile(bench, winner)
        parts = Counter()
        for e in bench:
            if e["type"] != "TRADE":
                continue
            dt = e["timestamp"] - ws
            k = "pre" if dt < 0 else "early" if dt < 150 else "late"
            parts[k] += e["usdc_size"] - e["size"] * (e["outcome"] == winner)
        valid = any(e["type"] == "SPLIT" for e in bench) and abs(tc - t) < 0.01
        if valid:
            reference_windows += 1
            reference.update(parts)
            reference["total"] += t
            for e in bench:
                if e["type"] != "TRADE" or e["timestamp"] < ws:
                    continue
                p = round(e["price"], 3)
                key = "low" if p < 0.30 else "high" if p >= 0.95 else "mid"
                reference[key] += e["usdc_size"] - e["size"] * (e["outcome"] == winner)
        print(
            winner,
            "redeem",
            ret,
            "pnl",
            round(pnl, 5),
            "target",
            valid,
            round(t, 4),
            {k: round(v, 3) for k, v in parts.items()},
        )
    print("cash split/redeem", verified_split, verified_redeem)
    print("benchmark", reference_windows, {k: round(v, 5) for k, v in reference.items()})
    print("reconciled", len(totals), "pnl", round(sum(totals), 6))
    for event in events:
        if event["event"] in ("micro_stop", "micro_review_required"):
            print(event)


if __name__ == "__main__":
    audit()
