"""Additional same-side IOC after a price rise. Settle both legs by venue time."""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from almach_paths import CLOCKS, sequence
from almach_signal import Context, priced, settle
from profit_lab import archive
from venue_clock import SAMPLES, books


def adds(rows, warm, entry, spot, book):
    closes = [r[1] for r in rows[::10]]
    ctx = Context.at_open([v for _, v in warm] + closes[:1])
    seen = set()
    for sec in range(entry.tick // 10 + 10, 270):
        tick = sec * 10 + spot
        m = math.log(closes[sec] / closes[sec - 3]) * 1e4
        if abs(m) < 2:
            key = "quiet"
        elif (m > 0) == entry.up:
            key = "momentum"
        else:
            continue
        if key in seen:
            continue
        prob = ctx.fair(closes[: sec + 1], tick / 10)
        order = priced(tick, prob, m, *rows[tick - book][3:5], entry.up)
        if order and order.limit >= entry.limit + 0.01 - 1e-9:
            seen.add(key)
            yield key, order
            if len(seen) == 2:
                return


def run(path):
    venue = dict(books(path))
    results = []
    for s, _, winner, rows, warm in archive(path, 10):
        for clock, (spot, book) in CLOCKS.items():
            entry = next(sequence(rows, warm, spot, book), None)
            if not entry:
                continue
            candidates = dict(adds(rows, warm, entry, spot, book))
            for lag in (5, 10, 20):

                def take(order, s=s, lag=lag):
                    b = venue.get(s * 10 + order.tick + lag)
                    if not b:
                        return 0.0, 0.0, True
                    return *settle(b[1 - int(order.up)], order), False

                if take(entry)[0] < 5:
                    continue
                for name, order in candidates.items():
                    q, c, miss = take(order)
                    results.append(
                        [s, clock, lag, name, q, c, q * (order.up == (winner == "Up")) - c, miss]
                    )
    return results


def stats(parts):
    groups = defaultdict(list)
    for rows in parts:
        for r in rows:
            groups[f"{r[1]}_{r[2]}_{r[3]}"].append(r)
    out = {}
    for k, rs in groups.items():
        if len(rs) != len({r[0] for r in rs}):
            raise ValueError("Duplicate market")
        p = sorted(r[6] for r in rs)
        out[k] = dict(
            attempts=len(rs),
            fills=sum(r[4] > 0 for r in rs),
            cost=round(sum(r[5] for r in rs), 3),
            increment=round(sum(p), 3),
            ex_top5=round(sum(x for x in p if x < 0) + sum([x for x in p if x > 0][:-5]), 3),
            missing=sum(r[7] for r in rs),
        )
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1])
    target = root / "almach_1212"
    paths = {}
    for ds in SAMPLES:
        paths[ds] = run(root / ds)
        print(ds, len(paths[ds]), flush=True)
    report = {k: stats([v]) for k, v in paths.items()}
    report["dec"] = stats([paths[k] for k in SAMPLES[:4]])
    (target / "pause_summary.json").write_text(json.dumps(report, indent=2))
    (target / "pause_detail.json").write_text(json.dumps(paths))
