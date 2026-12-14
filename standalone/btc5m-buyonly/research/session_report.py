"""Clock-based policy selection, paper logs and the AB3 live pause audit. Offline only."""

import csv
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

from compare_report import stats
from session_replay import BANDS, LAGS, NS, SETS, Gate, band, simulate

BJ = timezone(timedelta(hours=8))
SLOTS = tuple(f"{a:02}-{b:02}" for a, b in BANDS)
POLICIES = ("original", "ab3")


def pick(weeks):
    """Select on three early weeks only. Positive total and at least two positive weeks."""
    eligible = {}
    for name, nets in weeks.items():
        if len(nets) != 3:
            raise ValueError("Expected three development weeks")
        if sum(nets) > 0 and sum(n > 0 for n in nets) >= 2:
            eligible[name] = sum(nets)
    return max(eligible, key=eligible.get, default="off")


def paper(root):
    """Attribute entire settled positions by first BUILD. Never discard individual exits."""
    data = root / "buyonly1212"
    labels = json.loads((data / "gamma.json").read_text())
    ledger = json.loads((data / "ledger.json").read_text())
    table = []
    for name in ("btc5m-buyonly", "btc5m-buyonly-opt"):
        groups = defaultdict(list)
        for fill in ledger[name]["fills"]:
            if fill["mode"] == "PAPER":
                groups[fill["condition_id"]].append(fill)
        rows = []
        for cid, fills in groups.items():
            start = min(f["ts_bj"] for f in fills if f["intent"] == "BUILD")
            if not "2026-12-11 17:48" <= start < "2026-12-12 08:49":
                continue
            s = int(datetime.fromisoformat(start).replace(tzinfo=BJ).timestamp())
            slot = band(s)
            if slot == "off":
                slot = "05-08" if 5 <= int(start[11:13]) < 8 else "21-01"
            pnl = sum(f["qty"] * (f["outcome"] == labels[cid]) - f["notional"] for f in fills)
            rows.append((slot, pnl))
        for slot in ("16-21", "21-01", "01-05", "05-08", "08-12"):
            values = [n for k, n in rows if k == slot]
            table.append(
                dict(policy=name, slot=slot, trades=len(values), net=round(sum(values), 6))
            )
    return table


def order_audit(root):
    """Time order of observations matters. No post-fill labels are used in the gate."""
    events = []
    with (root / "ab5_execution_1212/orders.csv").open() as stream:
        for r in csv.DictReader(stream):
            if not r["order_id"].startswith("O-20261212-"):
                continue
            if r["intent"] == "BUILD":
                events.append((int(r["submit_ns"]), "build", 0))
            for typ, end, begin in [
                ("accept", "accepted_ns", "submit_ns"),
                ("cancel", "canceled_ns", "cancel_ns"),
            ]:
                if r[end] and r[begin]:
                    events.append((int(r[end]), typ, (int(r[end]) - int(r[begin])) / 1e6))
    gate = Gate()
    trips, builds, during = [], 0, 0
    for ts, typ, ms in sorted(events):
        if typ == "build":
            builds += 1
            during += int(gate.blocked(ts))
        elif gate.observe(ts, ms):
            trips.append(datetime.fromtimestamp(ts / NS, BJ).strftime("%H:%M:%S"))
    logged = []
    for line in (root / "buyonly1212/orders.log").read_text().splitlines():
        if "[RTT-GUARD] Tripped" in line:
            logged.append(
                datetime.fromisoformat(line.split()[0]).astimezone(BJ).strftime("%H:%M:%S")
            )
    return dict(builds=builds, during=during, reconstructed=trips, logged=logged)


def dump(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def report(root):
    base = root / "sessions"
    dump(base / "paper.csv", paper(root))
    print(order_audit(root))
    batches = {}
    seen = set()
    for d in SETS:
        for mode in LAGS:
            group = {p: json.loads((base / f"{d}.{p}.{mode}.json").read_text()) for p in POLICIES}
            keys = [(r["s"], r["winner"]) for r in group["original"]]
            if keys != [(r["s"], r["winner"]) for r in group["ab3"]]:
                raise ValueError("Mismatched sample")
            if mode == "normal":
                if seen.intersection(s for s, _ in keys):
                    raise ValueError("Duplicate window")
                seen.update(s for s, _ in keys)
            batches[d, mode] = group
    train_end = max(r["s"] for d in SETS[:3] for r in batches[d, "normal"]["ab3"])
    if train_end >= min(r["s"] for d in SETS[3:] for r in batches[d, "normal"]["ab3"]):
        raise ValueError("Time leak")
    choices = {}
    for slot in SLOTS:
        weeks = {
            p: [
                stats([r for r in batches[d, "normal"][p] if band(r["s"]) == slot])["after_cent"]
                for d in SETS[:3]
            ]
            for p in POLICIES
        }
        choices[slot] = pick(weeks)
        print(slot, weeks, choices[slot])
    # Run the chosen functions chronologically with a shared pause, including
    # cooldowns spanning a change of session. No scoring on unobserved orders.
    with ProcessPoolExecutor(5) as pool:
        for d, runs in pool.map(simulate, [(root, d, "composite", choices) for d in SETS]):
            for mode, rows in runs.items():
                baseline = batches[d, mode]["ab3"]
                if [(r["s"], r["winner"]) for r in rows] != [
                    (r["s"], r["winner"]) for r in baseline
                ]:
                    raise ValueError("Composite coverage mismatch")
                batches[d, mode]["composite"] = rows
    table = []
    for (d, mode), group in batches.items():
        for policy, rows in group.items():
            for slot in (*SLOTS, "all"):
                part = [r for r in rows if slot == "all" or band(r["s"]) == slot]
                if not part:
                    continue
                summary = stats(part)
                table.append(
                    dict(
                        sample=d,
                        mode=mode,
                        policy=policy,
                        slot=slot,
                        trips=sum(r["trips"] for r in part),
                        **summary,
                    )
                )
    dump(base / "summary.csv", table)
    (base / "audit.json").write_text(
        json.dumps(dict(rtt=order_audit(root), choices=choices), indent=2)
    )


if __name__ == "__main__":
    report(Path(sys.argv[1]))
