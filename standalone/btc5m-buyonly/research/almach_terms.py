"""Verify settlement labels and published fee schedules for each archived market."""

import json
import math
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from almach_fetch import PREFIX, get
from almach_quotes import SETS
from almach_score import score


def load(root):
    target = root / "almach_1212/terms"
    target.mkdir(exist_ok=True)

    def run(name):
        source = json.loads((root / name / "catalog.json").read_text())
        cache = target / f"{name}.json"
        if cache.exists():
            result = json.loads(cache.read_text())
        else:
            result = {}
            with httpx.Client(timeout=25) as client:
                for i in range(0, len(source), 50):
                    keys = list(source)[i : i + 50]
                    markets = get(
                        client,
                        "https://gamma-api.polymarket.com/markets",
                        dict(slug=[PREFIX + k for k in keys], closed="true", limit=100),
                    )
                    for m in markets:
                        s = m["slug"].removeprefix(PREFIX)
                        prices = list(map(float, json.loads(m["outcomePrices"])))
                        if s not in keys or not m["closed"] or sorted(prices) != [0, 1]:
                            raise ValueError("Unresolved label")
                        win = json.loads(m["outcomes"])[prices.index(1)]
                        if [m["conditionId"], win] != source[s][:2]:
                            raise ValueError("Label mismatch")
                        result[s] = [m["feeSchedule"], m["description"]]
        if set(source) != set(result):
            raise ValueError("Missing market terms")
        cache.write_text(json.dumps(result))
        print(
            name,
            Counter(v[0]["rate"] for v in result.values()),
            len({v[1] for v in result.values()}),
            flush=True,
        )
        return result

    with ThreadPoolExecutor(4) as pool:
        out = {}
        for values in pool.map(run, (*SETS, "almach_reserve", "almach_oct")):
            if out.keys() & values.keys():
                raise ValueError("Duplicate market")
            out.update(values)
    return out


def historical(row, fee):
    # One limit IOC can only fill one level here. Solve c/q=p+0.05*p*(1-p).
    s, a, b, n, q, c, pnl = row[:7]
    if not q:
        return row[:7]
    if fee["exponent"] != 1 or not fee["takerOnly"]:
        raise ValueError("Unexpected fee formula")
    p = 2 * (c / q) / (1.05 + math.sqrt(1.05**2 - 0.2 * c / q))
    if not 0 < p < 1 or abs(p - round(p, 4)) > 1e-7:
        raise ValueError("Not a single level")
    cost = q * (p + fee["rate"] * p * (1 - p))
    return [s, a, b, n, q, cost, pnl + c - cost]


def main(root):
    terms = load(root)
    base = root / "almach_1212"
    tail = json.loads((base / "tail_rows.json").read_text())
    out = {}
    for name, rows in tail.items():
        venue = json.loads((base / f"venue_{name}.json").read_text())
        for group, values in (("venue", venue), ("tail", rows)):
            for a, b in sorted({(r[1], r[2]) for r in values}):
                data = [historical(r, terms[str(r[0])][0]) for r in values if r[1:3] == [a, b]]
                out[f"{name}_{group}_{a}_{b}"] = score(data)
    (base / "historical_fees.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
