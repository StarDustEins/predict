"""Reconstruct wallet inventory in exchange print order. No imputation for unmatched prints."""

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from almach_inventory import actions, metrics
from almach_prints import read
from almach_review import account, split
from profit_lab import archive

SAMPLES = ("almach_books", "btc5_dec11", "almach_check", "almach_reserve")


def match(row, stamps):
    mapped = []
    for fill in row["fills"]:
        times = stamps.get(fill["tx"], set())
        if len(times) != 1:
            return None
        mapped.append(dict(fill, elapsed=next(iter(times))))
    return dict(row, fills=sorted(mapped, key=lambda x: x["elapsed"]))


def study(path, ledger):
    hashes = {s: {f["tx"] for f in row["fills"]} for s, row in ledger.items()}
    times = defaultdict(lambda: defaultdict(set))
    for s, t, _lag, h, *_ in read(path):
        if h in hashes[s]:
            times[s][h].add(t)
    counts = Counter()
    out = []
    for s, _, winner, rows, warm in archive(path, 10):
        raw = ledger[s]
        if raw["winner"] != winner:
            raise ValueError("Outcome mismatch")
        counts["windows"] += 1
        if not raw["fills"]:
            continue
        counts["active"] += 1
        counts["fills"] += len(raw["fills"])
        row = match(raw, times[s])
        if row is None:
            continue
        counts["used"] += 1
        counts["matched"] += len(row["fills"])
        prices = [v for _, v in warm] + [x[1] for x in rows[::10]]
        steps = list(actions(row))
        if abs(sum(x["net"] for x in steps) - split(row)["net"]) > 1e-6:
            raise ValueError("Bad allocation")
        prev = None
        last = None
        for x in steps:
            t = x["t"]
            if t != last:
                prev, last = last, t
            i = (t - 600) // 100
            # Leave a full extra second for publication after the last close.
            j = 899 + i // 10
            if not 3 <= j < len(prices):
                continue
            sign = 1 if x["side"] == "Up" else -1
            m = sign * math.log(prices[j] / prices[j - 3]) * 1e4
            b = rows[i][3 if sign == 1 else 4] if 0 <= i < len(rows) else None
            dist = (b.bid - x["price"]) * 100 if b and b.bid else None
            out.append(
                dict(
                    x,
                    t=t / 1000,
                    ms=t,
                    move=m,
                    distance=dist,
                    gap=t - prev if prev is not None else None,
                )
            )

    return dict(counts), out


def describe(rows):
    def stats(xs):
        r = metrics(xs)
        if xs:
            first = {}
            for x in xs:
                first.setdefault(x["s"], x)
            r["equal_first_per100"] = round(
                100 * sum(x["net"] / x["qty"] for x in first.values()) / len(first), 3
            )
        gaps = [x["gap"] for x in xs if x["gap"] is not None]
        if gaps:
            r["median_gap_ms"] = median(gaps)
            r["sub_second"] = sum(g < 1000 for g in gaps)
            r["below10s"] = sum(g < 10000 for g in gaps)
        return r

    result = {}
    for kind in ("initial", "add_up", "add_down", "flat_add", "lock", "loss", "flip"):
        xs = [x for x in rows if x["route"] == "maker" and x["kind"] == kind]
        result[kind] = dict(
            all=stats(xs),
            with_move=stats([x for x in xs if x["move"] >= 2]),
            against=stats([x for x in xs if x["move"] <= -2]),
            quiet=stats([x for x in xs if abs(x["move"]) < 2]),
            fast=stats([x for x in xs if x["gap"] is not None and x["gap"] < 1000]),
            later_quiet=stats(
                [x for x in xs if x["gap"] is not None and x["gap"] >= 10000 and abs(x["move"]) < 2]
            ),
            later_with=stats(
                [x for x in xs if x["gap"] is not None and x["gap"] >= 10000 and x["move"] >= 2]
            ),
            later=stats([x for x in xs if x["gap"] is not None and x["gap"] >= 10000]),
        )
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1])
    base = root / "almach_1212"
    ledger = {r["s"]: r for r in account(base, include_hash=True)}
    coverage = {}
    samples = {}
    for name in SAMPLES:
        coverage[name], samples[name] = study(root / name, ledger)
        print(name, coverage[name], flush=True)
    all_rows = sum(samples.values(), [])
    result = {k: describe(v) for k, v in samples.items()}
    result["all"] = describe(all_rows)
    (base / "print_steps.json").write_text(json.dumps(all_rows))
    (base / "print_path.json").write_text(
        json.dumps(dict(coverage=coverage, groups=result), indent=2)
    )
