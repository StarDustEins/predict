"""Score one isolated AB5 or AB6 paper run with closed labels and fee-inclusive costs."""

import json
import math
import sqlite3
import sys
from collections import defaultdict
from contextlib import closing
from datetime import datetime
from pathlib import Path

from gamma_labels import closed_labels


def summarize(fills, labels, starts):
    grouped = defaultdict(list)
    for row in fills:
        if row["intent"] not in ("BUILD", "HARD_SL") or row["side"] != "BUY":
            raise ValueError("Use an isolated AB5 or AB6 database")
        if not math.isclose(row["qty"] * row["price"] + row["fee"], row["notional"], abs_tol=1e-6):
            raise ValueError("Inconsistent fill cost")
        grouped[row["condition_id"]].append(row)
    n = wins = net = peak = dd = shares = hold = 0
    for cid in sorted(grouped, key=starts.__getitem__):
        if cid not in labels:
            continue
        pnl = 0
        for r in grouped[cid]:
            change = r["qty"] * (r["outcome"] == labels[cid]) - r["notional"]
            pnl += change
            shares += r["qty"]
            if r["intent"] == "BUILD":
                hold += change
        n += 1
        wins += pnl > 0
        net += pnl
        peak = max(peak, net)
        dd = max(dd, peak - net)
    return dict(
        closed_filled_windows=n,
        pending_filled_windows=len(grouped) - n,
        profitable_windows=wins,
        net=round(net, 4),
        hold=round(hold, 4),
        stop_contribution=round(net - hold, 4),
        stress=round(net - shares * 0.01, 4),
        drawdown=round(dd, 4),
    )


def timing(terminal):
    stats = dict(build_terminals=len(terminal), timeouts=sum(t["timed_out"] for t in terminal))
    for field in ("accept", "first_fill_event", "first_fill_received", "terminal"):
        key = field + "_ms"
        values = sorted(t[key] for t in terminal if t.get(key) is not None)
        stats[field + "_n"] = len(values)
        stats[field + "_p95_ms"] = values[math.ceil(len(values) * 0.95) - 1] if values else None
    return stats


def entry_windows(traces, registered=None):
    # A late start or early shutdown cannot be credited as a no-signal market.
    complete = []
    for t in traces:
        if not (t["complete"] and t["feed_checks"]):
            continue
        start = t.get("registered_ns")
        if start is None and registered is not None:
            start = registered.get(t["condition_id"])
        if start is not None and start > t["eligible_start_ns"]:
            continue
        complete.append(t)
    reasons = defaultdict(int)
    for t in complete:
        for reason in t["blocked"]:
            reasons[reason] += 1
    return dict(
        observed_windows=len(complete),
        incomplete_or_unobserved=len(traces) - len(complete),
        no_fresh_sample=sum(not t["fresh_checks"] for t in complete),
        feed_checks=sum(t["feed_checks"] for t in complete),
        fresh_checks=sum(t["fresh_checks"] for t in complete),
        stale_checks={
            source: sum(t["stale_checks"][source] for t in complete)
            for source in ("spot", "up", "down")
        }
        if complete and all("stale_checks" in t for t in complete)
        else None,
        evaluated=sum(t["evaluations"] > 0 for t in complete),
        confirmed=sum(t["confirmations"] > 0 for t in complete),
        submitted=sum(t["submitted_ns"] is not None for t in complete),
        windows_by_blocker=dict(reasons),
    )


def main(events, db):
    starts, terminal = {}, []
    registered = {}
    traces = []
    with events.open() as f:
        for line in f:
            event = json.loads(line)
            if event["event"] == "WINDOW_REGISTERED":
                starts[event["condition_id"]] = event["window_start_ns"] // 10**9
                if "ts" in event:
                    registered[event["condition_id"]] = round(
                        datetime.fromisoformat(event["ts"]).timestamp() * 1e9
                    )
            elif event["event"] == "BUILD_TERMINAL":
                terminal.append(event)
            elif event["event"] == "ENTRY_DIAGNOSTICS":
                traces.append(event)
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        con.row_factory = sqlite3.Row
        fills = con.execute(
            "SELECT * FROM fills WHERE mode='PAPER' AND symbol='BTC' AND interval_mins=5"
        ).fetchall()
    targets = sorted({starts[r["condition_id"]] for r in fills})
    report = summarize(fills, closed_labels(targets) if targets else {}, starts)
    report.update(timing(terminal))
    report["entry_diagnostics"] = entry_windows(traces, registered)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
