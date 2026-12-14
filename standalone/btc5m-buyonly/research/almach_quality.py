"""Execution sensitivity for the already frozen favorite IOC, using the same intent times."""

import csv
import gzip
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from almach_quotes import SETS
from almach_response import intents
from almach_ticks import values
from profit_lab import archive


def run(job):
    root, ds = job
    path = root / ds
    ages = defaultdict(dict)
    for file in path.glob("2026-*.l1.gz"):
        with gzip.open(file, "rt") as stream:
            for ts, arrival, *_ in csv.reader(stream):
                tick = int(ts)
                ages[(tick // 3000) * 300][tick % 3000] = tick * 100 - int(arrival)
    out = []
    for sample in archive(path, 10):
        s, _, winner, rows, _ = sample
        model = values(sample, 0.9)
        sig = next((a for a in intents(rows, model) if a[0] == "fav"), None)
        if not sig:
            continue
        _, i, u, cap = sig
        for lag in (5, 10, 20):
            at = i + lag
            for label, extra in (("fresh", 0), ("persist", 2)):
                if ages[s].get(i, 9999) > 300:
                    continue
                depth = 5.0
                for j in range(at, at + extra + 1):
                    b = rows[j][4 - u]
                    if ages[s].get(j, 9999) > 300 or not 0 < b.ask <= cap + 1e-9:
                        depth = 0.0
                        break
                    depth = min(depth, b.ask_size)
                cost = depth * (cap + 0.05 * cap * (1 - cap))
                pnl = depth * (u == int(winner == "Up")) - cost
                out.append([s, label, str(lag), 1, depth, cost, pnl])
    (root / "almach_1212" / f"quality_{ds}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(run, [(Path(sys.argv[1]), d) for d in sys.argv[2:] or SETS]))
