"""Ex-post execution attribution. Keep one observed wallet action per window and group."""

import json
import sys
from collections import defaultdict
from pathlib import Path

from almach_print_path import SAMPLES
from venue_clock import books


def classes(x):
    if x["route"] != "maker":
        return []
    if x["kind"] == "initial":
        return ["initial", "initial_with"] if x["move"] >= 2 else ["initial"]
    if x["gap"] is None or x["gap"] < 10000:
        return []
    if x["kind"] == "add_up" and abs(x["move"]) < 2:
        return ["quiet_raise"]
    if x["kind"] == "loss" and x["move"] >= 2:
        return ["cover_with"]
    return []


def analyze(root):
    first = {}
    for x in json.loads((root / "almach_1212/print_steps.json").read_text()):
        for group in classes(x):
            first.setdefault((group, x["s"]), x)
    paired = defaultdict(list)
    daily = defaultdict(lambda: defaultdict(float))
    for name in SAMPLES:
        path = root / name
        ids = json.loads((path / "catalog.json").read_text())
        venue = dict(books(path))
        for (group, s), x in first.items():
            if str(s) not in ids:
                continue
            payout = float(ids[str(s)][1] == x["side"])
            for delay in (500, 1000, 2000):
                idx = (x["ms"] + delay + 99) // 100
                if idx >= 3000:
                    continue
                snap = venue.get(s * 10 + idx)
                if not snap:
                    continue
                b = snap[int(x["side"] == "Down")]
                if b.ask_size < 5:
                    continue
                daily[group, delay][s // 86400] += 5 * (payout - b.ask - 0.05 * b.ask * (1 - b.ask))
                paired[group, delay].append(
                    [
                        5 * (payout - x["price"]),
                        5 * (payout - b.ask),
                        5 * 0.05 * b.ask * (1 - b.ask),
                    ]
                )
    out = {}
    for (group, delay), pairs in paired.items():
        wallet, ask, fee = map(sum, zip(*pairs, strict=True))
        out[f"{group}_{delay}"] = dict(
            windows=sum(k == group for k, _ in first),
            quoted=len(pairs),
            positive_days=sum(v > 0 for v in daily[group, delay].values()),
            days=len(daily[group, delay]),
            no_best_day=round(ask - fee - max(daily[group, delay].values()), 3),
            passive=round(wallet, 3),
            at_ask=round(ask, 3),
            fee=round(fee, 3),
            net=round(ask - fee, 3),
        )
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1])
    result = analyze(root)
    print(json.dumps(result, indent=2))
    (root / "almach_1212/reprice.json").write_text(json.dumps(result, indent=2))
