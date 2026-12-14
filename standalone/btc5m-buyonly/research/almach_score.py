"""Audit fixed-rule portfolio scores, loss concentration and session sensitivity."""

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from almach_quotes import SETS


def score(rows):
    daily = Counter()
    peak = dd = total = qty = cost = n = attempts = wins = cap = 0
    for s, _, _, tries, q, c, pnl, *worst in sorted(rows):
        attempts += tries
        qty += q
        cost += c
        n += q > 0
        wins += pnl > 0
        total += pnl
        cap += worst[0] if worst else pnl
        peak = max(total, peak)
        dd = max(dd, peak - total)
        daily[s // 86400] += pnl
    result = dict(
        attempts=attempts,
        n=n,
        wins=wins,
        cost=cost,
        net=total,
        dd=dd,
        extra=total - 0.01 * qty,
        worst_cap=cap,
        without3=sum(sorted(daily.values())[:-3]),
        positive_days=sum(x > 0 for x in daily.values()),
    )
    if rows and len(rows[0]) > 7:
        days = list(daily.values())
        rng = random.Random(617)
        samples = sorted(sum(rng.choices(days, k=len(days))) for _ in range(5000))
        result.update(lo=samples[125], hi=samples[4874])
    return {k: round(v, 5) for k, v in result.items()}


def combine(root, datasets, prefix):
    groups = defaultdict(list)
    covered = set()
    for ds in datasets:
        ids = set(json.loads((root / ds / "catalog.json").read_text()))
        if covered & ids:
            raise ValueError("Duplicate market")
        covered.update(ids)
        data = json.loads((root / "almach_1212" / f"{prefix}_{ds}.json").read_text())
        for x in data:
            groups[x[1] + "_" + x[2]].append(x)
    if prefix == "checks" and (
        len(groups) != 9
        or any({str(r[0]) for r in v} != covered or len(v) != len(covered) for v in groups.values())
    ):
        raise ValueError("Missing stress scenario")
    return {k: score(v) for k, v in groups.items()}


def main(root):
    groups = {"all": SETS, "nov": SETS[:5], "dec": SETS[5:], "reserve": ("almach_reserve",)}
    report = {}
    for name, datasets in groups.items():
        if name == "reserve" and not (root / "almach_1212/checks_almach_reserve.json").exists():
            continue
        report[name] = {}
        for prefix in ("checks", "quotes", "close", "response", "quality"):
            report[name][prefix] = combine(root, datasets, prefix)
        print(name, report[name]["checks"]["1_5"])
    (root / "almach_1212/score.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
