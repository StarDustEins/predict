"""Read-only, order-level trace from the existing LIVE unit. No trading dependencies."""

import argparse
import calendar
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

UNIT = "btc5m-buyonly-opt-live.service"
NS = 1_000_000_000
ANSI = re.compile(r"\x1b\[[0-9;]*[mK]")
PREFIX = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)\.(\d+)Z ")
KINDS = re.compile(r"(?:\[EVT\]|\[CMD\]-->) (SubmitOrder|CancelOrder|Order\w+)\(")
FIELDS = re.compile(r"(\w+)=([^, )]+)")
TERMINALS = {"OrderRejected", "OrderCanceled", "OrderDenied", "OrderExpired"}
TAGS = {
    "SubmitOrder": "submit",
    "OrderSubmitted": "submitted",
    "OrderAccepted": "accepted",
    "OrderPendingCancel": "cancel_intent",
    "CancelOrder": "cancel",
    "OrderCanceled": "canceled",
    "OrderCancelRejected": "cancel_rejected",
    "OrderRejected": "rejected",
    "OrderExpired": "expired",
    "OrderDenied": "denied",
}
DELAYS = {
    "submit_to_submitted": ("submit", "submitted"),
    "submit_to_accept": ("submit", "accepted"),
    "submit_to_cancel_intent": ("submit", "cancel_intent"),
    "intent_to_cancel_send": ("cancel_intent", "cancel"),
    "cancel_send_to_confirm": ("cancel", "canceled"),
    "intent_to_cancel_confirm": ("cancel_intent", "canceled"),
    "submit_to_first_fill": ("submit", "first_fill"),
    "submit_to_last_fill": ("submit", "last_fill"),
    "submit_to_terminal": ("submit", "terminal"),
}


def short(key):
    return hashlib.sha256(key.encode()).hexdigest()[:20]


def parse(lines):
    """Use nanosecond journal payload timestamps for latency. Do not mix clock domains."""
    orders, fills, seen = {}, [], set()
    for raw in lines:
        line = ANSI.sub("", raw)
        stamp = PREFIX.match(line)
        if not stamp or not ("POLY-MM-BTC5M" in line or "POLY-AB5-BTC5M" in line):
            continue
        msg = KINDS.search(line)
        if msg:
            kind = msg[1]
        elif "Queued pre-accept cancel cid=" in line:
            kind = "queued"
        else:
            continue
        fields = dict(FIELDS.findall(line))
        cid = fields.get("client_order_id") or fields.get("cid")
        if not cid or not cid.startswith("O-"):
            continue
        ts = calendar.timegm(time.strptime(stamp[1], "%Y-%m-%dT%H:%M:%S")) * NS + int(
            stamp[2].ljust(9, "0")[:9]
        )
        if kind == "OrderInitialized":
            if fields.get("side") != "BUY":
                continue
            orders[cid] = dict(
                order_id=cid,
                condition=fields["instrument_id"].split("-")[0],
                intent=fields.get("tags", "UNKNOWN"),
                tif=fields["time_in_force"],
                qty=float(fields["quantity"]),
                limit=float(fields["price"]),
                filled=0.0,
                cost=0.0,
                fees=0.0,
                parts=0,
                duplicate_fills=0,
                after_intent=0.0,
                after_cancel_send=0.0,
            )
        o = orders.get(cid)
        if o is None:
            continue
        if kind in TAGS:
            o.setdefault(TAGS[kind] + "_ns", ts)
        if kind == "queued":
            o.setdefault("cancel_intent_ns", ts)
            o["queued"] = True
            o.setdefault("cancel_reason", fields.get("reason"))
        if kind == "CancelOrder":
            o.setdefault("cancel_intent_ns", ts)
        if kind == "OrderAccepted":
            o["venue_hash"] = short(fields["venue_order_id"])
        if kind == "OrderUpdated" and fields.get("quantity") not in (None, "None"):
            o["updated_qty"] = float(fields["quantity"])
            o.setdefault("first_update_ns", ts)
            o["last_update_ns"] = ts
            if o["filled"] > 0 and abs(o["filled"] - o["updated_qty"]) < 1e-7:
                if "status" not in o:
                    o.update(status="ClosedByRevisedQty", terminal_ns=ts)
        if kind in TERMINALS:
            o["status"] = kind[5:]
            o["terminal_ns"] = ts
        if kind != "OrderFilled":
            continue
        key = (cid, fields["trade_id"])
        if key in seen:
            o["duplicate_fills"] += 1
            continue
        seen.add(key)
        q, px, fee = map(float, (fields["last_qty"], fields["last_px"], fields["commission"]))
        event = int(fields["ts_event"])
        o.setdefault("first_fill_ns", ts)
        o["last_fill_ns"] = ts
        o["parts"] += 1
        o["filled"] += q
        o["cost"] += px * q
        o["fees"] += fee
        if o.get("cancel_intent_ns"):
            o["after_intent"] += q
        if o.get("cancel_ns"):
            o["after_cancel_send"] += q
        if o["filled"] >= o.get("updated_qty", o["qty"]) - 1e-7 and "status" not in o:
            o.update(status="FilledByQty", terminal_ns=ts)
        fills.append(
            dict(
                order_id=cid,
                trade_hash=short(fields["trade_id"]),
                received_ns=ts,
                event_ns=event,
                whole_second=event % NS == 0,
                qty=q,
                price=px,
                fee=fee,
                liquidity=fields["liquidity_side"],
                intent=o["intent"],
                post_intent_report="cancel_intent_ns" in o,
                post_send_report="cancel_ns" in o,
                submit_to_fill_ms=round((ts - o["submit_ns"]) / 1e6, 3)
                if "submit_ns" in o
                else None,
                event_to_report_ms=round((ts - event) / 1e6, 3),
            )
        )
    rows = []
    for o in orders.values():
        if "submit_ns" not in o:
            continue
        o.setdefault("status", "NoTerminalObserved")
        for key, (a, b) in DELAYS.items():
            if a + "_ns" in o and b + "_ns" in o:
                o[key + "_ms"] = round((o[b + "_ns"] - o[a + "_ns"]) / 1e6, 3)
        if o["filled"]:
            o["vwap"] = round(o["cost"] / o["filled"], 8)
            o["delta_qty"] = round(o["filled"] - o["qty"], 6)
        rows.append(o)
    return rows, fills


def stats(rows):
    delays = {}
    for k in DELAYS:
        v = sorted(r[k + "_ms"] for r in rows if k + "_ms" in r)
        if v:
            delays[k + "_ms"] = dict(
                n=len(v),
                p50=v[math.ceil(len(v) * 0.5) - 1],
                p95=v[math.ceil(len(v) * 0.95) - 1],
                maximum=max(v),
            )
    return dict(
        orders=len(rows),
        filled_orders=sum(bool(r["filled"]) for r in rows),
        parts=sum(r["parts"] for r in rows),
        queued=sum(bool(r.get("queued")) for r in rows),
        fill_report_after_intent=sum(r["after_intent"] > 0 for r in rows),
        fill_report_after_cancel_send=sum(r["after_cancel_send"] > 0 for r in rows),
        exceeded_qty=sum(r["filled"] > r["qty"] + 1e-6 for r in rows),
        unresolved=sum(r["status"] == "NoTerminalObserved" for r in rows),
        delays=delays,
    )


def dump(folder, name, data):
    target = folder / name
    tmp = folder / (name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        if name.endswith(".csv"):
            columns = list(dict.fromkeys(k for r in data for k in r))
            w = csv.DictWriter(f, fieldnames=columns)
            w.writeheader()
            w.writerows(data)
        else:
            json.dump(data, f, indent=2)
    tmp.replace(target)


def collect(folder, since, cutoff, unit=UNIT):
    output = subprocess.run(
        [
            "journalctl",
            "--no-pager",
            "--unit",
            unit,
            "--output",
            "cat",
            "--since",
            since,
            "--grep",
            "Order[A-Za-z]+\\(|Queued pre-accept cancel|SubmitOrder\\(|CancelOrder\\(",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=45,
    )
    orders, fills = parse(output.stdout.splitlines())
    if not orders:
        raise RuntimeError("No order history, refusing to replace existing evidence")
    report = {"asof": datetime.now(UTC).isoformat(), "unit": unit, "since": since}
    for name, rows in [
        ("all", orders),
        ("current", [o for o in orders if o["submit_ns"] >= cutoff]),
    ]:
        for tif in ("GTC", "IOC"):
            for intent in ("all", "BUILD", "HARD_SL"):
                part = [
                    o
                    for o in rows
                    if o["tif"] == tif and (intent == "all" or o["intent"] == intent)
                ]
                if part:
                    report[f"{name}_{tif}_{intent}"] = stats(part)
    dump(folder, "orders.csv", orders)
    dump(folder, "fills.csv", fills)
    dump(folder, "summary.json", report)
    print(report["asof"], len(orders), "orders", len(fills), "fills", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--since", default="2026-12-11 06:00:00 UTC")
    parser.add_argument("--current", default="2026-12-12T00:49:10+00:00")
    parser.add_argument("--unit", choices=(UNIT, "btc5m-ab5-once-1212.service"), default=UNIT)
    parser.add_argument("--seconds", default=0, type=int)
    args = parser.parse_args()
    os.umask(0o077)
    args.folder.mkdir(parents=True, exist_ok=True)
    stop = time.monotonic() + args.seconds
    while True:
        collect(
            args.folder,
            args.since,
            int(datetime.fromisoformat(args.current).timestamp()) * NS,
            args.unit,
        )
        remaining = stop - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(60, remaining))
