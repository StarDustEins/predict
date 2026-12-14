"""Test if price concessions seen in the public wallet can be captured before a fill."""

import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from almach_prints import read
from almach_ticks import values
from profit_lab import archive

POLICIES = ("touch", "back3", "cheap", "impulse", "late")
LAGS = {"normal": (5, 5), "slow": (8, 4), "cross": (5, 5), "prints": (5, 5)}
SETS = (
    "btc5_hist",
    "btc5_confirm",
    "btc5_prior",
    "btc5_ab6_holdout",
    "btc5_late_holdout",
    "almach_books",
    "btc5_dec11",
    "almach_check",
)


def signals(rows, model):
    out = defaultdict(list)
    # Work one side at a time. Re-evaluate every 3s, cancel intent at +2s.
    for sec in range(12, 294, 3):
        i = sec * 10
        fair, m3, _, _ = model[sec]
        up, dn = rows[i][3:5]
        if not up.bid or not dn.bid:
            continue
        for u, b, prob, momentum in ((1, up, fair, m3), (0, dn, 1 - fair, -m3)):
            bid = int(b.bid * 100 + 1e-7)
            px = bid - 3
            if 10 <= bid < 90 and prob >= bid / 100 + 0.02:
                out["touch"].append((i, u, bid))
            if 10 <= px < 90 and prob >= px / 100 + 0.02:
                out["back3"].append((i, u, px))
                if px < 40:
                    out["cheap"].append((i, u, px))
                if momentum >= 2:
                    out["impulse"].append((i, u, px))
            if sec >= 180 and 95 <= bid <= 98 and prob >= bid / 100 + 0.02:
                out["late"].append((i, u, bid))
    return out


def fill(rows, tape, order, scenario):
    sent, u, cents = order
    px = cents / 100
    lag, wait = LAGS[scenario]
    arrival = sent + lag
    expiry = sent + 20 + wait
    book = rows[arrival][4 - u]
    if not book.ask or book.ask <= px + 1e-8:
        return 0.0
    q = 0.0
    for j in range(arrival + 1, expiry):
        if scenario == "prints":
            # Strictly worse passive print only. No hypothetical same-price priority.
            for side, p, size in tape.get(j, ()):
                if side == u and p < px - 1e-8:
                    q += size
        else:
            b = rows[j][4 - u]
            if 0 < b.ask <= px - 0.01 * (scenario == "cross") + 1e-8:
                q += max(0.0, b.ask_size - (book.ask_size if book.ask == b.ask else 0.0))
            book = b
        if q >= 5:
            return 5.0
    return q


def run(job):
    root, dataset = job
    path = root / dataset
    prints = defaultdict(lambda: defaultdict(list))
    if (path / "prints.csv.gz").exists():
        for s, t, _, _, u, p, q in read(path):
            prints[s][t // 100].append((u, p, q))
    results = []
    for sample in archive(path, 10):
        s, _, winner, rows, _ = sample
        choices = signals(rows, values(sample))
        for name in POLICIES:
            for scenario in LAGS:
                if scenario == "prints" and not prints:
                    continue
                pnl = cost = qty = attempts = 0
                busy = -1
                for order in choices[name]:
                    if order[0] <= busy:
                        continue
                    busy = order[0] + 29
                    attempts += 1
                    qty = fill(rows, prints.get(s, {}), order, scenario)
                    if qty:
                        cost = qty * order[2] / 100
                        pnl = qty * (order[1] == int(winner == "Up")) - cost
                        break
                results.append([s, name, scenario, attempts, qty, cost, pnl])
    count = len(json.loads((path / "catalog.json").read_text()))
    if len({r[0] for r in results}) != count:
        raise ValueError("Missing markets")
    (root / "almach_1212" / f"quotes_{dataset}.json").write_text(json.dumps(results))
    print(dataset, len(results), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(run, [(Path(sys.argv[1]), d) for d in sys.argv[2:] or SETS]))
