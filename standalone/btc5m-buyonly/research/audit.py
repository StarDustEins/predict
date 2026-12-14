"""Offline analysis of standalone SQLite exports and Nautilus journal excerpt."""

import json
import math
import re
import sqlite3
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


def audit(name, ledger, labels, start, end):
    rows = sorted(
        (
            w
            for w in ledger["window_results"]
            if start <= w["settled_at_bj"] < end and w["total_cost"] > 0
        ),
        key=lambda w: w["settled_at_bj"],
    )
    settled = {(w["mode"], w["condition_id"]) for w in ledger["window_results"]}
    orphaned = [
        f
        for f in ledger["fills"]
        if start <= f["ts_bj"] < end and (f["mode"], f["condition_id"]) not in settled
    ]
    if orphaned:
        print(
            name,
            "WARNING: fills without a settlement row excluded from this table",
            len(orphaned),
            "spend",
            round(sum(f["notional"] for f in orphaned), 6),
        )
    stats = defaultdict(Counter)
    cash = peak = dd = 0
    for w in rows:
        cid = w["condition_id"]
        fills = [f for f in ledger["fills"] if f["condition_id"] == cid and f["mode"] == w["mode"]]
        if cid not in labels:
            raise ValueError(f"Missing final result {cid}")
        side = labels[cid]
        pnl = sum(f["qty"] * (f["outcome"] == side) - f["notional"] for f in fills)
        cost = sum(f["notional"] for f in fills)
        if abs(cost - w["total_cost"]) > 1e-4:
            raise ValueError(f"Cost mismatch {cid}: {cost} vs {w['total_cost']}")
        cash += pnl
        peak = max(peak, cash)
        dd = max(dd, peak - cash)
        adv = any(f["adverse_inflight"] and f["intent"] == "BUILD" for f in fills)
        for key in ("all", "adverse" if adv else "other"):
            stats[key].update(
                n=1,
                wins=int(pnl > 1e-6),
                diff=int(w["winner"] != side),
                cost=cost,
                book=w["net_pnl"],
                pnl=pnl,
            )
        for f in fills:
            stats[f["intent"]].update(
                qty=f["qty"],
                win_qty=f["qty"] * (f["outcome"] == side),
                cost=f["notional"],
                pnl=f["qty"] * (f["outcome"] == side) - f["notional"],
            )
    print(name, "peak", round(peak, 3), "DD", round(dd, 3))
    for key, v in stats.items():
        print(key, {k: round(x, 4) for k, x in v.items()})


def timings(log, ledger):
    tags = (
        "SubmitOrder(",
        "Queued pre-accept cancel",
        "CancelOrder(",
        "OrderAccepted(",
        "OrderCanceled(",
        "OrderRejected(",
        "OrderFilled(",
        "OrderCancelRejected(",
    )
    orders = defaultdict(dict)
    for line in log.splitlines():
        match = re.search(r"(?:client_order_id|cid)=(O-[\w-]+)", line)
        if not match:
            continue
        cid = match[1]
        for tag in tags:
            if tag in line:
                orders[cid].setdefault(
                    tag.rstrip("("), datetime.fromisoformat(line.split()[0]).timestamp()
                )
    takers = {f["order_id"] for f in ledger["fills"] if f["liquidity"] == "TAKER"}
    for date in ("20261211", "20261212"):
        batch = [
            o
            for cid, o in orders.items()
            if cid.startswith("O-" + date) and "SubmitOrder" in o and cid not in takers
        ]
        for o in batch:
            intent = o.get("Queued pre-accept cancel", o.get("CancelOrder"))
            if intent:
                o["intent"] = intent
        print(
            date,
            Counter(k for o in batch for k in o),
            "fills after intent",
            sum("intent" in o and o.get("OrderFilled", 0) >= o["intent"] for o in batch),
        )
        for a, b in [
            ("SubmitOrder", "OrderAccepted"),
            ("CancelOrder", "OrderCanceled"),
            ("intent", "OrderCanceled"),
            ("Queued pre-accept cancel", "OrderCanceled"),
            ("SubmitOrder", "Queued pre-accept cancel"),
        ]:
            xs = sorted((o[b] - o[a]) * 1000 for o in batch if a in o and b in o)
            if xs:
                print(
                    a,
                    b,
                    len(xs),
                    [round(xs[math.ceil(len(xs) * p) - 1]) for p in (0.5, 0.9, 0.95, 0.99, 1)],
                )
    for adverse in (0, 1):
        ids = {
            f["order_id"]
            for f in ledger["fills"]
            if f["ts_bj"].startswith("2026-12-11")
            and f["intent"] == "BUILD"
            and f["adverse_inflight"] == adverse
        }
        if not ids:
            continue
        lag = statistics.median(
            1000 * (orders[i]["OrderAccepted"] - orders[i]["SubmitOrder"]) for i in ids
        )
        queued = sum("Queued pre-accept cancel" in orders[i] for i in ids)
        print(
            "BUILD adverse, orders, pre-accept cancels, median acceptance ms",
            adverse,
            len(ids),
            queued,
            round(lag),
        )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    data = json.loads((root / "ledger.json").read_text())
    labels = json.loads((root / "gamma.json").read_text())
    live = data["btc5m-buyonly-opt-live"]
    for name, ledger in data.items():
        for a, b in (("11 14:10", "11 17:48"), ("11 17:48", "12 08:49"), ("12 08:49", "12 10:16")):
            audit(name + " " + a, ledger, labels, "2026-12-" + a, "2026-12-" + b)
    if len(sys.argv) > 2:
        con = sqlite3.connect(Path(sys.argv[2]).resolve().as_uri() + "?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        dec = {
            t: [dict(r) for r in con.execute("select * from " + t)]
            for t in ("window_results", "fills")
        }
        audit("dec6 peak", dec, labels, "2026-12-06 11:45", "2026-12-06 15:00")
        audit("dec6 next", dec, labels, "2026-12-06 15:00", "2026-12-06 15:56")
    timings((root / "orders.log").read_text(), live)
