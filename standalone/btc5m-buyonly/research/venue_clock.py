"""Replay immutable IOC signals against venue timestamps instead of feed receipt snapshots."""

import csv
import gzip
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from almach_paths import CLOCKS, sequence
from almach_score import score
from almach_signal import settle
from history_books import build
from profit_lab import archive

from btc5m_buyonly.state_machine import BookTop

SAMPLES = ("almach_books", "btc5_dec11", "almach_check", "almach_reserve", "almach_oct")


def make(path):
    ids = json.loads((path / "catalog.json").read_text())
    files = sorted(path.glob("2026-*.parquet"))
    if len(files) * 12 != len(ids):
        raise ValueError("Incomplete raw feed")
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(partial(build, catalog=ids, step_ms=100, venue_time=True), files))


def books(path, *, stamps=None):
    for file in sorted(path.glob("2026-*.venue100.gz")):
        with gzip.open(file, "rt") as f:
            for tick, stamp, b, a, bq, aq in csv.reader(f):
                i = int(tick)
                if not 0 <= 100 * i - int(stamp) <= 1500:
                    continue
                b, a = int(b), int(a)
                if 0 < b < a < 10000:
                    if stamps is not None:
                        stamps[i] = int(stamp)
                    yield (
                        i,
                        (
                            BookTop(b / 1e4, a / 1e4, float(bq), float(aq)),
                            BookTop((10000 - a) / 1e4, (10000 - b) / 1e4, float(aq), float(bq)),
                        ),
                    )


def evaluate(path):
    # Only the scoring step sees venue data. Quotes are selected from the receipt stream.
    venue = dict(books(path))
    results = []
    for s, _, winner, rows, warm in archive(path, 10):
        for clock, (spot, book) in CLOCKS.items():
            sig = next(sequence(rows, warm, spot, book), None)
            for lag in (5, 10, 20):
                qty = cost = pnl = old = 0.0
                missing = False
                if sig:
                    i = sig.tick + lag
                    old, _ = settle(rows[i][4 - int(sig.up)], sig)
                    snapshot = venue.get(s * 10 + i)
                    if snapshot:
                        qty, cost = settle(snapshot[1 - int(sig.up)], sig)
                        pnl = qty * (sig.up == (winner == "Up")) - cost
                    else:
                        missing = True
                results.append([s, clock, lag, int(bool(sig)), qty, cost, pnl, old, missing])
    return results


def summary(parts):
    groups = defaultdict(list)
    for values in parts:
        for row in values:
            groups[f"{row[1]}_{row[2]}"].append(row)
    result = {}
    for k, v in groups.items():
        if len({r[0] for r in v}) != len(v):
            raise ValueError("Duplicate markets")
        result[k] = dict(
            **score([r[:7] for r in v]),
            missing=sum(r[8] for r in v),
            lost=sum(r[7] > 0 and not r[4] for r in v),
            added=sum(r[4] > 0 and not r[7] for r in v),
        )
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1])
    target = root / "almach_1212"
    for ds in sys.argv[2:] or SAMPLES:
        make(root / ds)
        data = evaluate(root / ds)
        if len(data) != len(json.loads((root / ds / "catalog.json").read_text())) * 12:
            raise ValueError("Missing rows")
        (target / f"venue_{ds}.json").write_text(json.dumps(data))
        print(ds, summary([data])["fast_5"], flush=True)
    if all((target / f"venue_{ds}.json").is_file() for ds in SAMPLES):
        report = summary([json.loads((target / f"venue_{ds}.json").read_text()) for ds in SAMPLES])
        (target / "venue_summary.json").write_text(json.dumps(report, indent=2))
