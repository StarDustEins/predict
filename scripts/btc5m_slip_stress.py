"""BTC 5m sensitivity on previously filled signals, not a strategy backtest.

Run from the repo root. Only signals using their entire recorded allowance
can benefit from increasing it. Without the model probability we cannot tell
which of those would pass the additional EV/price guard at a higher price.
"""

import csv
import gzip
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path("data/research")
AUDIT = ROOT / "btc5m_review_20261212"
HISTORY = ROOT / "btc5_dec11"
CAP = {"RGMM5M": 2, "CREV5M": 4}


def read(name):
    with (AUDIT / name).open() as f:
        yield from csv.DictReader(f)


def key(row):
    return row["strategy_id"].split("-")[-1], row["condition_id"]


def signals():
    times = {key(r): r for r in read("timing.csv")}
    for r in read("audited_fills.csv"):
        if r["mode"] != "PAPER" or not r["pnl_at_cutoff"] or key(r) not in times:
            continue
        sid, cid = key(r)
        t = times[sid, cid]
        start = round(
            datetime.fromisoformat(t["ts_utc"]).timestamp() * 1000 - float(t["submit_to_fill_ms"])
        )
        yield (
            (sid, cid),
            dict(
                start=start,
                up=r["outcome"] == "Up",
                win=r["outcome"] == r["official_winner"],
                qty=float(r["qty"]),
                ask=round(float(t["signal_ask"]) * 100),
                limit=round(float(t["limit_price"]) * 100),
                winner=r["official_winner"],
            ),
        )


def replay_books(orders):
    # The file's first column is the end of each 100 ms bin in deciseconds.
    catalog = json.loads((HISTORY / "catalog.json").read_text())
    lookup = {v[0]: (int(k) * 1000, v[1]) for k, v in catalog.items()}
    book = {}
    for path in sorted(HISTORY.glob("*.l1.gz")):
        with gzip.open(path, "rt") as f:
            for tick, arrived, bid, ask, bidsz, asksz in csv.reader(f):
                stamp = int(tick) * 100
                assert int(arrived) <= stamp
                book[stamp] = (
                    int(arrived),
                    int(bid) / 100,
                    int(ask) / 100,
                    float(bidsz),
                    float(asksz),
                )
    for k, o in orders.items():
        if k[1] not in lookup:
            continue
        start, winner = lookup[k[1]]
        assert winner == o["winner"]

        def quote(t, start=start, up=o["up"]):
            tick = t // 100 * 100
            if not start <= tick < start + 300000 or tick not in book:
                return None
            arrived, bid, ask, bidsz, asksz = book[tick]
            px, sz = (ask, asksz) if up else (100 - bid, bidsz)
            if 0 < px < 100 and sz > 0 and t - arrived <= 500:
                return px, sz
            return None

        base = quote(o["start"])
        if not base:
            continue
        aligned = abs(base[0] - o["ask"]) <= 1.000001
        scenarios = {d: quote(o["start"] + d) for d in (300, 400, 600, 1000, 2000)}
        if not all(scenarios.values()):
            continue
        for d, (price, size) in scenarios.items():
            yield "100ms", k, d, price, size
            if aligned:
                yield "aligned", k, d, price, size
    for r in read("stress_details.csv"):
        if int(r["delay_ms"]) in (2000, 3000):
            yield "1s", key(r), int(r["delay_ms"]), float(r["px"]) * 100, float(r["sz"])


def economics(q, p, won):
    cost = q * p * (1 + 0.05 * (1 - p))
    return cost, q * int(won) - cost


def evaluate(orders, records):
    groups = defaultdict(list)
    for sample, k, d, px, sz in records:
        o = orders[k]
        sid = k[0]
        full = o["limit"] - o["ask"] == CAP[sid]
        for extra in (0, 1, 2, 3):
            limit = o["limit"] + extra * full
            ok = px <= limit + 1e-7 and sz > 0
            qty = min(sz, o["qty"]) if ok else 0
            cost, pnl = economics(qty, px / 100, o["win"])
            # Alternative: buy as many shares as the original order amount
            # permits, without increasing its principal when raising the cap.
            fixed = min(sz, o["qty"] * o["limit"] / px) if ok else 0
            _, fixed_pnl = economics(fixed, px / 100, o["win"])
            # If principal tracks the new limit, old fills change size too.
            raised = min(sz, o["qty"] * limit / px) if ok else 0
            raised_cost, raised_pnl = economics(raised, px / 100, o["win"])
            # Counterfactual only. This ignores the existing EV/price gates.
            blind = min(sz, o["qty"]) if px <= o["limit"] + extra + 1e-7 else 0
            _, blind_pnl = economics(blind, px / 100, o["win"])
            groups[sample, sid, d, extra].append(
                (
                    int(ok),
                    int(ok and o["win"]),
                    cost,
                    pnl,
                    fixed_pnl,
                    raised_cost,
                    raised_pnl,
                    blind_pnl,
                    int(blind > 0),
                )
            )
    for (sample, sid, d, extra), values in sorted(groups.items()):
        n, w, c, p, f, rc, rp, bp, bn = map(sum, zip(*values, strict=True))
        if not extra:
            baseline = n, w, c, p, f, rc, rp
        yield dict(
            sample=sample,
            strategy=sid,
            delay=d,
            extra=extra,
            signals=len(values),
            fills=n,
            wins=w,
            cost=round(c, 3),
            net=round(p, 3),
            new=n - baseline[0],
            new_wins=w - baseline[1],
            added_cost=round(c - baseline[2], 3),
            added_net=round(p - baseline[3], 3),
            fixed_budget_delta=round(f - baseline[4], 3),
            raised_budget_cost_delta=round(rc - baseline[5], 3),
            raised_budget_net_delta=round(rp - baseline[6], 3),
            blind_net_delta=round(bp - baseline[3], 3),
            blind_new=bn - baseline[0],
        )


if __name__ == "__main__":
    orders = dict(signals())
    result = list(evaluate(orders, replay_books(orders)))
    with (AUDIT / "cap_stress.csv").open("w") as out:
        writer = csv.DictWriter(out, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
