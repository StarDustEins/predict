"""Offline timing of BTC 5m LIVE IOC events. No exchange client or order submission.

Read journalctl -o cat output. Optional TCP metadata only suggests a link with a
TLS flow. It cannot identify an HTTP request, a retry or the instant of matching.
"""

from __future__ import annotations

import argparse
import csv
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import NamedTuple

BJ = timezone(timedelta(hours=8))
STAMP = re.compile(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)\.(\d{1,9})Z")
EVENT = re.compile(r"POLY-LIVE-(RGMM5M|CREV5M) <--\[EVT\] Order(\w+)\(.*?client_order_id=([^, )]+)")
QUERY = re.compile(r"\bQuery (O-[\w-]+)")
TS = re.compile(r"\bts_event=(\d+)")


def parse_orders(lines):
    orders = {}
    for line in lines:
        stamp = STAMP.search(line)
        if not stamp:
            continue
        sec = datetime.fromisoformat(stamp[1]).replace(tzinfo=UTC)
        wall = int(sec.timestamp()) * 10**9 + int(stamp[2].ljust(9, "0"))
        if q := QUERY.search(line):
            if q[1] in orders:
                orders[q[1]].setdefault("Query", wall)
            continue
        m = EVENT.search(line)
        if not m:
            continue
        strategy, kind, key = m.groups()
        order = orders.setdefault(key, {"strategy": strategy, "id": key})
        if asset := re.search(r"instrument_id=([^., ]+)", line):
            order["instrument"] = asset[1]
        if kind == "Initialized" and (price := re.search(r"\bprice=([\d.]+)", line)):
            order["limit"] = float(price[1])
        order.setdefault(kind, wall)
        if kind in ("Submitted", "Accepted", "Rejected") and (t := TS.search(line)):
            order.setdefault(kind + "_ns", int(t[1]))
        if kind == "Rejected":
            order["reason"] = "FAK_NO_MATCH" if "no orders found to match" in line else "OTHER"
    return [o for o in orders.values() if "Submitted_ns" in o]


class Packet(NamedTuple):
    ns: int
    direction: str
    port: int
    flags: str
    seq_end: int | None
    ack: int | None
    size: int


def packets(lines, ports):
    for line in lines:
        parts = line.replace(",", "").split()
        if len(parts) != 9 or parts[1] not in ("In", "Out"):
            continue
        stamp, direction, port, flags, k1, v1, k2, v2, size = parts
        if not port.isdigit() or int(port) not in ports or not size.isdigit():
            continue
        s, us = stamp.split(".")
        fields = {k1: v1, k2: v2}
        seq = fields.get("seq", "")
        yield Packet(
            int(s) * 10**9 + int(us.ljust(9, "0")),
            direction,
            int(port),
            flags,
            int(seq.split(":")[-1]) if seq else None,
            int(fields["ack"]) if "ack" in fields else None,
            int(size),
        )


def ms(end, start):
    return round((end - start) / 1e6, 3) if end is not None and start is not None else None


def correlate(window, start, end):
    """Only suggest a flow for a unique, clean exchange on a warm connection."""
    flows = defaultdict(list)
    for p in window:
        flows[p.port].append(p)
    candidates = []
    for flow in flows.values():
        # Require an observed earlier use and no handshake/close during the exchange.
        if not any(p.ns < start and p.size for p in flow):
            continue
        span = [p for p in flow if start <= p.ns <= end]
        if any(set("SFR").intersection(p.flags) for p in span):
            continue
        sent = [p for p in span if p.direction == "Out" and p.size]
        received = [p for p in span if p.direction == "In" and p.size]
        if not sent or not received or received[0].ns < sent[-1].ns:
            continue
        # Skip concurrent traffic, repeated segments, and late unrelated responses.
        if (
            sent[-1].ns - sent[0].ns > 5_000_000
            or received[-1].ns - received[0].ns > 20_000_000
            or end - received[-1].ns > 20_000_000
        ):
            continue
        if len({p.seq_end for p in sent}) != len(sent) or sent[-1].seq_end is None:
            continue
        ack = next(
            (
                p
                for p in span
                if p.direction == "In" and p.ns >= sent[-1].ns and p.ack == sent[-1].seq_end
            ),
            None,
        )
        if not ack or ack.ns > received[0].ns:
            continue
        candidates.append(
            {
                "to_tx_ms": ms(sent[0].ns, start),
                "tx_to_ack_ms": ms(ack.ns, sent[-1].ns),
                "tx_to_rx_ms": ms(received[0].ns, sent[-1].ns),
                "rx_to_event_ms": ms(end, received[-1].ns),
            }
        )
    return candidates[0] if len(candidates) == 1 else {}


def quote_changes(quotes, start, end, limit):
    """Use local receipt time, never backfill from a future tick."""
    if not quotes or not end or not limit:
        return {}
    left = bisect_right(quotes, start, key=lambda q: q[0])
    right = bisect_right(quotes, end, key=lambda q: q[0])
    if not left or right == len(quotes):
        return {}
    before, after = quotes[left - 1], quotes[right - 1]
    if max(start - before[0], end - after[0]) > 1_000_000_000:
        return {}
    cross = next((t for t, ask in quotes[left - 1 : right] if ask and ask > limit), None)
    return {
        "ask_submit": before[1],
        "ask_response": after[1],
        "above_limit_ms": ms(max(start, cross), start) if cross else None,
    }


def rows(orders, trace, quotes=None):
    trace = sorted(trace, key=lambda p: p.ns)
    times = [p.ns for p in trace]
    for order in orders:
        start = order["Submitted_ns"]
        result = "Rejected" if "Rejected" in order else "Accepted"
        end = order.get(result + "_ns")
        state = next(
            (
                k
                for k in ("Filled", "Rejected", "Canceled", "Expired", "Denied", "Accepted")
                if k in order
            ),
            "Pending",
        )
        # Accepted may have an exchange timestamp. Never substitute a rounded
        # venue fill timestamp for the local strategy's first fill observation.
        if end is not None and not start <= end <= order[result]:
            end = None
        match = {}
        if end and trace and times[0] < start and times[-1] >= end:
            subset = trace[bisect_left(times, start - 90_000_000_000) : bisect_right(times, end)]
            match = correlate(subset, start, end)
        changes = quote_changes(
            (quotes or {}).get(order.get("instrument")), start, end, order.get("limit")
        )
        yield {
            "bj": datetime.fromtimestamp(start / 1e9, BJ).isoformat(timespec="milliseconds"),
            "strategy": order["strategy"],
            "id": order["id"],
            "status": state,
            "reason": order.get("reason", ""),
            "init_log_to_submit_ms": ms(start, order.get("Initialized")),
            "accepted_ms": ms(end, start) if result == "Accepted" else None,
            "rejected_ms": ms(end, start) if result == "Rejected" else None,
            "dispatch_ms": ms(order.get(result), end),
            "first_fill_log_ms": ms(order.get("Filled"), start),
            "query_ms": ms(order.get("Query"), start),
            "limit": order.get("limit"),
            "ask_submit": changes.get("ask_submit"),
            "ask_response": changes.get("ask_response"),
            "above_limit_ms": changes.get("above_limit_ms"),
            **{
                k: match.get(k)
                for k in ("to_tx_ms", "tx_to_ack_ms", "tx_to_rx_ms", "rx_to_event_ms")
            },
        }


def percentiles(values):
    xs = sorted(values)
    if not xs:
        return []

    def quantile(q):
        pos = (len(xs) - 1) * q
        i = int(pos)
        return round(xs[i] + (pos - i) * (xs[min(i + 1, len(xs) - 1)] - xs[i]), 3)

    return [quantile(q) for q in (0.5, 0.9, 0.95, 0.99, 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journal", type=Path)
    parser.add_argument("--tcp", type=Path)
    parser.add_argument("--quotes", type=Path, help="CSV from btc5m_public_quotes.py")
    parser.add_argument(
        "--port", type=int, action="append", help="verified service TCP source port"
    )
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    with args.journal.open() as f:
        orders = parse_orders(f)
    trace = []
    if args.tcp:
        if not args.port:
            parser.error("--tcp requires at least one verified --port")
        with args.tcp.open() as f:
            trace = list(packets(f, args.port))
    quotes = defaultdict(list)
    if args.quotes:
        with args.quotes.open() as f:
            for row in csv.DictReader(f):
                instrument = row["condition_id"] + "-" + row["asset_id"]
                quotes[instrument].append(
                    (int(row["receive_ns"]), float(row["ask"]) if row["ask"] else None)
                )
        for group in quotes.values():
            group.sort(key=lambda v: v[0])
    data = list(rows(orders, trace, quotes))
    if not data:
        raise SystemExit("No submitted live BTC 5m orders found")
    if args.csv:
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    print("strategy metric n p50 p90 p95 p99 max (milliseconds)")
    for strategy in ("ALL", "CREV5M", "RGMM5M"):
        group = [r for r in data if strategy in ("ALL", r["strategy"])]
        for col in data[0]:
            if col.endswith("_ms"):
                values = [r[col] for r in group if r[col] is not None]
                if values:
                    print(strategy, col, len(values), *percentiles(values))


if __name__ == "__main__":
    main()
