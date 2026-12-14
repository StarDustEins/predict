"""Cheap-first hypothesis. Fixed public-book policy with no access to wallet or labels."""

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from almach_replay import SCENARIOS
from almach_review import split, summary
from original_compare import END, START
from profit_lab import archive


def rest(rows, side, bid, sent, lag, cancel, strict):
    """One five-share post-only bid. Reject crosses, count fresh displayed depth only."""
    at = sent + lag
    if at >= min(cancel, len(rows)) or not rows[at][side].ask or rows[at][side].ask <= bid + 1e-9:
        return []
    prev = rows[at][side]
    remaining = 5.0
    fills = []
    for i in range(at + 1, min(cancel, len(rows))):
        book = rows[i][side]
        if 0 < book.ask <= bid - 0.01 * strict + 1e-9:
            size = book.ask_size - (prev.ask_size if prev.ask == book.ask else 0.0)
            if size > 0:
                q = min(remaining, size)
                fills.append(
                    dict(
                        side="Up" if side == 3 else "Down",
                        qty=q,
                        price=bid,
                        cost=q * bid,
                        elapsed=i / 10,
                    )
                )
                remaining -= q
                if remaining < 1e-8:
                    break
        prev = book
    return fills


def passive(rows, scenario):
    lag, cancel, strict, _ = SCENARIOS[scenario]
    # The first decision is at +45 seconds. A stale/missing/tied quote skips the window.
    up, dn = rows[450][3:5]
    if min(up.bid, dn.bid) <= 0 or up.bid == dn.bid:
        return [], []
    side = 3 if up.bid < dn.bid else 4
    price = min(0.29, math.floor(min(up.bid, dn.bid) * 100 + 1e-8) / 100)
    if price < 0.01:
        return [], []
    first = rest(rows, side, price, 450, lag, 1800 + cancel, strict)
    if sum(x["qty"] for x in first) < 5 - 1e-8:
        return first, []
    sent = round(first[-1]["elapsed"] * 10) + lag
    if sent >= 2900:
        return first, []
    hedge = rest(rows, 7 - side, round(0.9 - price, 2), sent, lag, 2900 + cancel, strict)
    return first, hedge


def run(job):
    root, dataset = job
    out = {k: [] for k in SCENARIOS}
    for s, _, winner, rows, _ in archive(root / dataset, 10):
        if dataset == "btc5_dec6" and not START <= s < END:
            continue
        for scenario in out:
            first, hedge = passive(rows, scenario)
            z = split(dict(s=s, winner=winner, fills=first + hedge))
            z["hold"] = split(dict(s=s, winner=winner, fills=first))["net"]
            z["shares"] = sum(f["qty"] for f in first + hedge)
            out[scenario].append(z)
    for scenario, items in out.items():
        target = root / "almach_1212" / f"{dataset}.{scenario}.passive.json"
        target.write_text(json.dumps(items))
        print(
            dataset,
            scenario,
            len(items),
            summary(items)["net"],
            sum(x["hold"] for x in items),
            flush=True,
        )


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(run, [(Path(sys.argv[1]), d) for d in sys.argv[2:]]))
