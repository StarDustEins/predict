"""One capped IOC on spot recovery. Do not use any later wallet, trade or book event as a signal."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from almach_quotes import SETS
from almach_ticks import values
from profit_lab import archive


def intents(rows, model, delay=1):
    seen = set()
    for sec in range(12, 270):
        i = sec * 10 + delay  # 100 ms ticks after the last complete spot second
        fair, m3, m10, _ = model[sec + 1]
        if abs(m3) < 2:
            continue
        u = int(m3 > 0)
        b = rows[i][4 - u]
        if not b.bid or b.ask_size <= 0 or not 0.20 <= b.ask <= 0.82 or b.ask - b.bid > 0.030001:
            continue
        prob = fair if u else 1 - fair
        if prob - b.ask < 0.05:
            continue
        branch = "cheap" if b.ask < 0.4 else "middle" if b.ask < 0.53 else "fav"
        for name in (branch, "either", "turn" if (2 * u - 1) * m10 < 0 else "trend"):
            if name in seen:
                continue
            seen.add(name)
            yield name, i, u, b.ask


def take(rows, i, u, cap, lag):
    b = rows[i + lag][4 - u]
    if not 0 < b.ask <= cap + 1e-9 or b.ask_size <= 0:
        return 0.0, 0.0
    qty = min(5.0, b.ask_size)
    return qty, qty * (b.ask + 0.05 * b.ask * (1 - b.ask))


def run(job):
    root, dataset = job
    out = []
    checks = []
    starts = set()
    for sample in archive(root / dataset, 10):
        s, _, winner, rows, _ = sample
        starts.add(s)
        for delay in (1, 3, 6):
            # The initial exploratory model used a full second of time decay.
            # Reprice for the actual decision time, with the same completed spot values.
            model = values(sample, 1 - delay / 10)
            candidate = next((a for a in intents(rows, model, delay) if a[0] == "fav"), None)
            for lag in (5, 10, 20):
                q = cost = pnl = worst = 0.0
                if candidate:
                    _, i, u, cap = candidate
                    q, cost = take(rows, i, u, cap, lag)
                    payout = q * (u == int(winner == "Up"))
                    pnl = payout - cost
                    worst = payout - q * (cap + 0.05 * cap * (1 - cap))
                checks.append([s, str(delay), str(lag), int(bool(candidate)), q, cost, pnl, worst])
        for name, i, u, cap in intents(rows, values(sample)):
            for lag in (5, 10, 20):
                q, cost = take(rows, i, u, cap, lag)
                out.append([s, name, str(lag), 1, q, cost, q * (u == int(winner == "Up")) - cost])
    if starts != set(map(int, json.loads((root / dataset / "catalog.json").read_text()))):
        raise ValueError("Incomplete replay")
    (root / "almach_1212" / f"checks_{dataset}.json").write_text(json.dumps(checks))
    (root / "almach_1212" / f"response_{dataset}.json").write_text(json.dumps(out))
    print(dataset, len(out), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(run, [(Path(sys.argv[1]), d) for d in sys.argv[2:] or SETS]))
