"""Crossed feed delays and paired, mutually exclusive inventory experiments."""

import json
import math
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from almach_quotes import SETS
from almach_score import score
from almach_signal import Context, decide, settle
from profit_lab import archive

# 100ms ticks, spot decision delay and additional market-data delay.
CLOCKS = {"fast": (1, 0), "spot": (3, 0), "local": (3, 6), "tail": (5, 14)}
POLICIES = ("single", "raise", "dip", "cover", "reverse")


def sequence(rows, warm, spot, book):
    closes = [r[1] for r in rows[::10]]
    ctx = Context.at_open([r[1] for r in warm] + [closes[0]])
    for sec in range(12, 270):
        i = 10 * sec + spot
        if i < book:
            continue
        m3 = math.log(closes[sec] / closes[sec - 3]) * 1e4
        if abs(m3) < 2:
            continue
        fair = ctx.fair(closes[: sec + 1], i / 10)
        order = decide(i, fair, m3, *rows[i - book][3:5])
        if order:
            yield order


def buy(rows, intent, lag, qty=5.0):
    return settle(rows[intent.tick + lag][4 - int(intent.up)], intent, qty)


def branches(rows, signals, lag):
    """A failed first attempt never retries. Only a full first fill can start a second leg."""
    if not signals:
        return {name: [] for name in POLICIES}
    entry = signals[0]
    qty, cost = buy(rows, entry, lag)
    paths = {name: [(entry, qty, cost)] for name in POLICIES}
    if qty < 5:
        return paths
    # Use the original limit as the observable reference, never the final window VWAP.
    for order in signals[1:]:
        if order.tick < entry.tick + 100:
            continue
        if order.up != entry.up:
            candidates = ["cover", "reverse"]
        elif order.limit >= entry.limit + 0.01 - 1e-9:
            candidates = ["raise"]
        elif order.limit <= entry.limit - 0.01 + 1e-9:
            candidates = ["dip"]
        else:
            continue
        for name in candidates:
            if len(paths[name]) == 1:
                paths[name].append(
                    (order, *buy(rows, order, lag, 10.0 if name == "reverse" else 5.0))
                )
    return paths


def evaluate(sample):
    s, _, winner, rows, warm = sample
    for clock, (spot, book) in CLOCKS.items():
        signals = list(sequence(rows, warm, spot, book))
        for lag in (5, 10, 20):
            for name, path in branches(rows, signals, lag).items():
                q = sum(x[1] for x in path)
                c = sum(x[2] for x in path)
                pnl = sum(qty * (intent.up == (winner == "Up")) for intent, qty, _ in path) - c
                yield [
                    s,
                    clock,
                    lag,
                    name,
                    len(path),
                    q,
                    c,
                    pnl,
                    int(len(path) > 1 and path[-1][1] > 0),
                ]


def run(job):
    root, ds = job
    data = [r for sample in archive(root / ds, 10) for r in evaluate(sample)]
    expected = set(map(int, json.loads((root / ds / "catalog.json").read_text())))
    if {r[0] for r in data} != expected or len(data) != len(expected) * len(CLOCKS) * 3 * len(
        POLICIES
    ):
        raise ValueError("Incomplete replay")
    target = root / "almach_1212"
    reference = {
        (r[0], int(r[2])): r
        for r in json.loads((target / f"checks_{ds}.json").read_text())
        if r[1] == "1"
    }
    for s, clock, lag, name, n, q, c, pnl, _ in data:
        if clock == "fast" and name == "single":
            ref = reference[s, lag]
            if any(abs(x - y) > 1e-7 for x, y in zip([n, q, c, pnl], ref[3:7], strict=True)):
                raise ValueError(f"Frozen reference mismatch {ds} {s} {lag}")
    (target / f"paths_{ds}.json").write_text(json.dumps(data))
    print(ds, len(expected), flush=True)


def combine(root, datasets):
    groups = defaultdict(list)
    fills = defaultdict(int)
    for ds in datasets:
        rows = json.loads((root / "almach_1212" / f"paths_{ds}.json").read_text())
        for s, clock, lag, name, n, q, c, pnl, extra in rows:
            key = f"{clock}_{lag}_{name}"
            groups[key].append([s, clock, lag, n, q, c, pnl])
            fills[key] += extra
    results = {}
    for k, rows in groups.items():
        baseline = groups[k.rsplit("_", 1)[0] + "_single"]
        if len({r[0] for r in rows}) != len(rows) or [r[0] for r in rows] != [
            r[0] for r in baseline
        ]:
            raise ValueError("Unpaired windows")
        diff = [r[6] - b[6] for r, b in zip(rows, baseline, strict=True)]
        results[k] = dict(
            **score(rows),
            second_fills=fills[k],
            increment=round(sum(diff), 5),
            increment_ex_top5=round(sum(sorted(diff)[:-5]), 5),
        )
    return results


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if sys.argv[2:] == ["score"]:
        sets = {"development": SETS, "reserve": ["almach_reserve"], "oct": ["almach_oct"]}
        report = {k: combine(root, v) for k, v in sets.items()}
        (root / "almach_1212/path_report.json").write_text(json.dumps(report, indent=2))
    else:
        with ProcessPoolExecutor(5) as pool:
            list(pool.map(run, [(root, ds) for ds in sys.argv[2:] or (*SETS, "almach_reserve")]))
