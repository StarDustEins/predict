"""Public-print queue approximation. Frozen signals never see future prints or wallet data."""

import json
import sys
from collections import defaultdict
from pathlib import Path

from almach_orders import OUT
from almach_paths import sequence
from almach_prints import read
from momentum_follow import BLOCKED, DATASETS, metrics
from profit_lab import archive
from venue_clock import books


def match(prints, book, up, bid, at, through, size_cap=5.0):
    """Post-only at arrival. Consume displayed queue before same-price fills."""
    if not book or not 0 < book.bid < book.ask or book.ask <= bid:
        return [], "unavailable" if not book else "crossed"
    ahead = 0.0
    if through or book.bid > bid or (book.bid == bid and not book.bid_size > 0):
        ahead = float("inf")
    elif book.bid == bid:
        ahead = book.bid_size
    remaining = size_cap
    fills = []
    for ms, side, p, size in prints:
        if ms <= at or ms >= at + 2000 or side != up or p > bid or not size > 0:
            continue
        if p == bid:
            used = min(ahead, size)
            ahead -= used
            size -= used
        else:
            # A strictly worse print clears the bid queue. Only count its printed size.
            if not through:
                ahead = 0
        take = min(remaining, size)
        if take > 0:
            fills.append((ms, take, p < bid))
            remaining -= take
            if remaining <= 1e-8:
                break
    return fills, "posted"


def clip(policy, tick):
    # Independent paper comparison with the same prices, lifetime and first fill stop.
    if policy == "late5" and 1800 <= tick < 2500:
        return 5.0
    return 25.0 if policy in ("flat25", "late5") else 5.0


def simulate(sample, events, venue, stamps, signals, lag, through, policy):
    s, _, winner, rows, _ = sample
    trades = []
    attempts = posted = 0
    next_tick = 0
    for sig in signals:
        if sig.tick < next_tick:
            continue
        if policy == "first" and attempts:
            break
        if policy in ("one", "flat25", "late5") and trades:
            break
        if policy == "add" and trades and sig.up != trades[0]["up"]:
            continue
        if attempts >= 4:
            break
        attempts += 1
        next_tick = sig.tick + 40
        i = s * 10 + sig.tick + lag
        side = int(not sig.up)
        bid = rows[sig.tick][3 + side].bid
        snap = venue.get(i)
        b = snap[side] if snap and 0 <= i * 100 - stamps[i] <= 300 else None
        matches, status = match(
            events, b, int(sig.up), bid, (sig.tick + lag) * 100, through, clip(policy, sig.tick)
        )
        posted += status == "posted"
        for ms, qty, worse in matches:
            j = s * 10 + ms // 100 + 20
            book = venue.get(j)
            mid = None
            if book and 0 <= j * 100 - stamps[j] <= 300:
                mid = (book[side].bid + book[side].ask) / 2
            trades.append(
                dict(
                    up=sig.up,
                    q=qty,
                    p=bid,
                    ms=ms,
                    worse=worse,
                    mark=None if mid is None else mid - bid,
                )
            )
    qty = sum(t["q"] for t in trades)
    cost = sum(t["q"] * t["p"] for t in trades)
    pnl = sum(t["q"] for t in trades if t["up"] == (winner == "Up")) - cost
    known = [t for t in trades if t["mark"] is not None]
    return dict(
        s=s,
        qty=qty,
        cost=cost,
        net=pnl,
        attempts=attempts,
        posted=posted,
        marked=sum(t["q"] for t in known),
        mark=sum(t["q"] * t["mark"] for t in known),
        equal=sum(t["q"] for t in trades if not t["worse"]),
        dual=len({t["up"] for t in trades}) == 2,
    )


def evaluate(root, name):
    path = root / name
    events = defaultdict(list)
    for s, ms, _, _, side, p, q in read(path):
        events[s].append((ms, side, p, q))
    stamps = {}
    venue = dict(books(path, stamps=stamps))
    for sample in archive(path, 10):
        s, _, _, rows, warm = sample
        if s // 3600 % 24 in BLOCKED:
            continue
        if not events[s]:
            raise ValueError("Missing prints")
        signals = list(sequence(rows, warm, 3, 0))
        for lag in (5, 10):
            for through in (False, True):
                for policy in ("first", "one", "add", "both", "flat25", "late5"):
                    key = f"{lag * 100}_{'through' if through else 'queue'}_{policy}"
                    yield (
                        key,
                        simulate(sample, events[s], venue, stamps, signals, lag, through, policy),
                    )


def run(root, *, october=False):
    results = defaultdict(list)
    for name in ("almach_oct",) if october else DATASETS:
        for k, row in evaluate(root, name):
            results[k].append(row)
        print(name, flush=True)
    if october:
        catalog = json.loads((root / "almach_oct/catalog.json").read_text())
        ids = {int(s) for s in catalog if int(s) // 3600 % 24 not in BLOCKED}
        signals = {r["s"] for r in results["500_queue_first"] if r["attempts"]}
    else:
        reference = json.loads((root / "momentum_follow_1212" / "rows.json").read_text())["500"]
        ids = {x[0] for x in reference}
        signals = {x[0] for x in reference if x[3]}
    if len(ids) != (360 if october else 900):
        raise ValueError("Coverage")
    report = {}
    for key, rows in results.items():
        if {r["s"] for r in rows if r["attempts"]} != signals:
            raise ValueError("Intent mismatch")
        values = metrics(
            [
                [x["s"], key, 0, x["attempts"], x["qty"], x["cost"], x["net"], x["net"]]
                for x in rows
            ],
            ids,
        )
        values.pop("worst_cap")
        for col in ("equal", "posted", "dual", "marked"):
            values[col] = sum(r[col] for r in rows)
        values["mark_cents"] = (
            100 * sum(r["mark"] for r in rows) / values["marked"] if values["marked"] else None
        )
        report[key] = values
        print(key, values["n"], values["net"], values["dd"], values["mark_cents"])
    prefix = "october" if october else "queue"
    (root / OUT / f"{prefix}_rows.json").write_text(json.dumps(results))
    (root / OUT / f"{prefix}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]), october="--october" in sys.argv)
