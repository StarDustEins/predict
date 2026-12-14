"""A separate high-price control and two causal final-minute rules. Research only."""

import json
import math
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from almach_prints import read
from almach_quotes import SETS, fill
from profit_lab import archive


def close_signals(rows, warm):
    spot = [v for _, v in warm] + [r[1] for r in rows[::10]]
    anchor = rows[0][2]
    vol = math.sqrt(sum(math.log(spot[j] / spot[j - 15]) ** 2 for j in range(15, 901, 15)) / 15)
    vol = max(0.001, vol)
    for sec in range(180, 295):
        j = 899 + sec
        n = max(0, sec - 241)
        remaining = 60 - n
        # Last complete second. Settlement average proxy, with a 3bp basis reserve.
        projection = (sum(spot[1141 : j + 1]) + remaining * spot[j]) / 60
        margin = abs(projection / anchor - 1)
        u = int(projection >= anchor)
        std = vol * math.sqrt(remaining**3 / (3 * 60**3))
        confident = sec >= 241 and margin >= 0.0003 + 2.33 * std
        b = rows[sec * 10][4 - u]
        if not b.ask or not b.bid:
            continue
        bid = math.floor(100 * b.bid + 1e-6)
        if 95 <= bid <= 99:
            yield "high", sec * 10, u, bid
            if confident:
                yield "buffer", sec * 10, u, bid
        if confident and 0.95 <= b.ask <= 0.99:
            yield "ioc", sec * 10, u, b.ask


def simulate(orders, rows, tape, scenario):
    busy = -1
    attempts = 0
    for name, t, u, price in orders:
        if t <= busy:
            continue
        busy = t + 29
        attempts += 1
        if name == "ioc":
            book = rows[t + (5 if scenario == "normal" else 10)][4 - u]
            p = book.ask
            if 0 < p <= price and book.ask_size > 0:
                q = min(5.0, book.ask_size)
                if q > 0:
                    return attempts, u, q, q * (p + 0.05 * p * (1 - p))
        else:
            q = fill(rows, tape, (t, u, price), scenario)
            if q:
                return attempts, u, q, q * price / 100
    return attempts, None, 0.0, 0.0


def run(job):
    root, dataset = job
    path = root / dataset
    tape = defaultdict(lambda: defaultdict(list))
    if (path / "prints.csv.gz").exists():
        for s, t, _, _, u, p, q in read(path):
            tape[s][t // 100].append((u, p, q))
    results = []
    for s, _, winner, rows, warm in archive(path, 10):
        signals = list(close_signals(rows, warm))
        for name in ("high", "buffer", "ioc"):
            a = [x for x in signals if x[0] == name]
            modes = ["normal", "slow"]
            if name != "ioc":
                modes += ["cross"] + (["prints"] if tape else [])
            for scenario in modes:
                attempts, u, q, cost = simulate(a, rows, tape.get(s, {}), scenario)
                pnl = q * (u == int(winner == "Up")) - cost
                results.append([s, name, scenario, attempts, q, cost, pnl])
    if len({x[0] for x in results}) != len(json.loads((path / "catalog.json").read_text())):
        raise ValueError("Missing sample")
    (root / "almach_1212" / f"close_{dataset}.json").write_text(json.dumps(results))
    print(dataset, len(results), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(run, [(Path(sys.argv[1]), d) for d in sys.argv[2:] or SETS]))
