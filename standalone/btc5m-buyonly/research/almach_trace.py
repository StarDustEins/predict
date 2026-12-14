"""Stress a frozen signal using one public capture's decision gaps and quote ages."""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from almach_score import score
from almach_signal import Context, decide, settle
from profit_lab import archive
from venue_clock import SAMPLES, books

OFFSETS = range(0, 258, 37)


def first(candidates, venue, s, trace, offset, stamps):
    for sec, tick, prob, move in candidates:
        ages = trace[(sec - 12 + offset) % len(trace)]
        if ages is None:
            continue
        delay = ages[int(move < 0)]
        i = s * 10 + tick - math.ceil(delay / 100)
        snap = venue.get(i)
        if snap and (s * 10 + tick) * 100 - stamps[i] <= 1500:
            order = decide(tick, prob, move, *snap)
            if order:
                return order
    return None


def simulate(path, trace):
    if len(trace) != 258 or any(
        v is not None and (len(v) != 2 or min(v) < 0 or max(v) > 1500) for v in trace
    ):
        raise ValueError("Invalid 300ms capture")
    stamps = {}
    venue = dict(books(path, stamps=stamps))
    result = defaultdict(list)
    for s, _, winner, rows, warm in archive(path, 10):
        closes = [r[1] for r in rows[::10]]
        ctx = Context.at_open([v for _, v in warm] + closes[:1])
        candidates = []
        for t in range(12, 270):
            move = math.log(closes[t] / closes[t - 3]) * 1e4
            if abs(move) >= 2:
                candidates.append((t, 10 * t + 3, ctx.fair(closes[: t + 1], t + 0.3), move))
        for offset in OFFSETS:
            order = first(candidates, venue, s, trace, offset, stamps)
            for lag in (5, 10):
                q = c = gain = 0.0
                if order:
                    snap = venue.get(s * 10 + order.tick + lag)
                    if snap:
                        q, c = settle(snap[int(not order.up)], order)
                        gain = q * (order.up == (winner == "Up")) - c
                result[f"{lag}_{offset}"].append(
                    [s, offset, lag, int(order is not None), q, c, gain]
                )
    return result


def combine(parts):
    return {k: score([row for block in parts for row in block[k]]) for k in parts[0]}


if __name__ == "__main__":
    root = Path(sys.argv[1])
    capture = root / sys.argv[2]
    trace = json.loads((capture / "trace_300.json").read_text())
    parts = {name: simulate(root / name, trace) for name in SAMPLES}
    report = {k: combine([v]) for k, v in parts.items()}
    report["dec"] = combine([parts[name] for name in SAMPLES[:4]])
    (capture / "trace_stress.json").write_text(json.dumps(report, indent=2))
    for name in ("dec", "almach_reserve", "almach_oct"):
        for lag in (5, 10):
            print(
                name,
                lag,
                [
                    (x["n"], round(x["net"], 2))
                    for k, x in report[name].items()
                    if k.startswith(f"{lag}_")
                ],
            )
