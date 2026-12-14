"""Paired UTC day bootstrap. Run after btc5m_first_side.sql."""

import csv
import random
from collections import defaultdict
from pathlib import Path


def interval(deltas):
    rng = random.Random(20261212)
    values = sorted(sum(rng.choices(deltas, k=len(deltas))) for _ in range(5000))
    return round(values[125], 2), round(values[4874], 2)


def main():
    out = Path(__file__).resolve().parents[1] / "data/research/first_side_1212"
    data = defaultdict(list)
    with (out / "daily.csv").open() as src:
        for r in csv.DictReader(src):
            if r["delay"] == "400" and r["reply"] == "900" and r["ds"] in ("all", "venue_all"):
                data[r["ds"], r["strategy"], r["policy"]].append((int(r["day"]), float(r["delta"])))
    with (out / "intervals.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(["ds", "strategy", "policy", "signal_days", "delta", "low", "high"])
        for key, daily in sorted(data.items()):
            changes = [v for _, v in sorted(daily)]
            writer.writerow([*key, len(changes), round(sum(changes), 2), *interval(changes)])


if __name__ == "__main__":
    main()
