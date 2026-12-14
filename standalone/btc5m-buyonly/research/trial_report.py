"""Combine journal, adapter callbacks, private user stream and confirmed CLOB history."""

import csv
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

from live_probe import dump


def percentile(values):
    return sorted(values)[math.ceil(len(values) * 0.95) - 1] if values else None


def summarize(root):

    def load(name):
        path = root / name
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    stream = load("user_stream.jsonl")
    events = load("execution.jsonl")
    diagnostics = [e for e in events if e["kind"] == "entry_diagnostics"]
    execution = [e for e in events if e["kind"] != "entry_diagnostics"]
    pings = [e["rtt_ms"] for e in stream if e.get("kind") == "pong"]
    evidence = None
    if (root / "orders.csv").exists():
        with (root / "orders.csv").open() as f:
            orders = list(csv.DictReader(f))
        if not orders:
            raise ValueError("Empty order export")
        checks = {row["order_id"]: row for row in json.loads((root / "account.json").read_text())}
    else:
        evidence = json.loads((root / "closed_trial.json").read_text())
        if (
            not evidence["closed"]
            or evidence["submissions"] != 0
            or evidence["fills"] != 0
            or evidence["spend"] != 0
            or evidence["reserved"]
            or any(d["submitted_ns"] is not None for d in diagnostics)
            or [e["kind"] for e in execution] != ["armed", "halt"]
            or execution[-1]["reason"] != "deadline"
            or execution[-1]["local_ns"] < execution[0]["until_ns"]
            or any(e["kind"] not in {"connect", "disconnect", "pong"} for e in stream)
        ):
            raise ValueError("No-order trial could not be established")
        orders, checks = [], {}
    report = []
    for order in orders:
        cid = order["order_id"]
        found = checks.get(cid)
        callbacks = [e for e in execution if e.get("cid") == cid]
        updates = [
            e for e in stream if e.get("venue_hash") and e["venue_hash"] == order.get("venue_hash")
        ]
        t = int(order["submit_ns"])

        def lag(ns, t=t):
            return round((int(ns) - t) / 1e6, 3) if ns else None

        def first(kind, key, callbacks=callbacks):
            return next((e[key] for e in callbacks if e["kind"] == kind), None)

        report.append(
            dict(
                order_id=cid,
                submit_utc=datetime.fromtimestamp(t / 1e9, UTC).isoformat(),
                tif=order["tif"],
                intent=order["intent"],
                qty=float(order["qty"]),
                price_limit=float(order["limit"]),
                journal_status=order["status"],
                local_filled=float(order["filled"]),
                fee=float(order["fees"]),
                spend=round(float(order["cost"]) + float(order["fees"]), 6),
                matched_confirmed=found["confirmed"] if found else None,
                confirmed_qty_differs=found["different"] if found else None,
                seconds_from_venue=[int(leg["match_time"]) for leg in found["legs"]]
                if found
                else [],
                signal_to_command_ms=-lag(first("submit", "signal_ns"))
                if first("submit", "signal_ns")
                else None,
                accept_receipt_ms=lag(order.get("accepted_ns")),
                cancel_intent_ms=lag(order.get("cancel_intent_ns")),
                cancel_send_ms=lag(order.get("cancel_ns")),
                cancel_confirm_ms=lag(order.get("canceled_ns")),
                first_fill_report_ms=lag(order.get("first_fill_ns")),
                last_fill_report_ms=lag(order.get("last_fill_ns")),
                first_fill_callback_ms=lag(first("fill", "callback_ns")),
                terminal_ms=lag(order.get("terminal_ns")),
                terminal_callback_ms=lag(first("terminal", "callback_ns")),
                user_events=[
                    dict(
                        status=e["status"],
                        type=e["event_type"],
                        venue_timestamp_ms=e["timestamp"],
                        match_time_seconds=e["match_time"],
                        submit_to_ws_ms=lag(e["received_ns"]),
                    )
                    for e in updates
                ],
            )
        )
    return dict(
        orders=report,
        entry_diagnostics=diagnostics,
        no_order_evidence=evidence,
        heartbeat_count=len(pings),
        heartbeat_median_ms=median(pings) if pings else None,
        heartbeat_p95_ms=percentile(pings),
        disconnects=sum(e.get("kind") == "disconnect" for e in stream),
        total_spend=round(sum(r["spend"] for r in report), 6),
    )


if __name__ == "__main__":
    path = Path(sys.argv[1])
    dump(path, "execution_summary.json", summarize(path))
