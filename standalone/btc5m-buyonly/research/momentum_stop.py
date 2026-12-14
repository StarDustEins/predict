"""Offline check: stop new original BUILD bids from the first observable momentum signal."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ab6 import preopen
from almach_paths import sequence
from almach_replay import SCENARIOS
from almach_review import split, summary
from momentum_follow import BLOCKED, DATASETS, OUT
from original_compare import FIXED, NS, bars, machine, maker_window, seed
from profit_lab import archive


class StopNew:
    def __init__(self, s, signal):
        self.when = s * NS + signal.tick * (NS // 10) if signal else None

    def blocked(self, ts):
        return self.when is not None and ts >= self.when

    def observe(self, ts, latency):
        return False  # Existing orders and normal cancel/exit handling are unchanged.


def evaluate(job):
    root, name = job
    frames = bars(root)
    results = []
    prior = None
    reference = {
        r["s"]: r
        for r in json.loads((root / "almach_1212" / f"{name}.touch.base.json").read_text())
    }
    for sample in archive(root / name, 10):
        s, _, _, rows, warm = sample
        if s // 3600 % 24 in BLOCKED:
            continue
        if not prior or s != prior + 300 or s % 3600 == 0:
            engines = {k: seed(frames, s, FIXED) for k in ("touch", "cross", "stop", "stop_cross")}
        prior = s
        sig = next(sequence(rows, warm, 3, 0), None)
        gate = StopNew(s, sig)
        row = dict(s=s, tick=sig.tick if sig else None)
        for key, ma in engines.items():
            m = machine(sample, FIXED, ma, 100, 100)
            preopen(m, warm)
            args = SCENARIOS["cross" if "cross" in key else "touch"]
            result = maker_window(sample, m, *args, gate=gate if key.startswith("stop") else None)
            row[key] = split(result)
        if abs(row["touch"]["net"] - reference[s]["net"]) > 1e-6:
            raise ValueError(f"Base mismatch {s}")
        if not sig and (row["touch"] != row["stop"] or row["cross"] != row["stop_cross"]):
            raise ValueError(f"Unexpected change without signal {s}")
        results.append(row)
    return results


def run(root):
    with ProcessPoolExecutor(4) as pool:
        batches = pool.map(evaluate, [(root, name) for name in DATASETS])
        rows = sorted([r for batch in batches for r in batch], key=lambda r: r["s"])
    if len(rows) != 900 or len({r["s"] for r in rows}) != 900:
        raise ValueError("Expected 900 distinct markets")
    out = {}
    for before, after in (("touch", "stop"), ("cross", "stop_cross")):
        for name, group in (
            ("all", rows),
            ("with_signal", [r for r in rows if r["tick"]]),
            ("without_signal", [r for r in rows if not r["tick"]]),
        ):
            diff = [r[after]["net"] - r[before]["net"] for r in group]
            values = dict(
                base=summary([r[before] for r in group]),
                stopped=summary([r[after] for r in group]),
                better=sum(x > 1e-6 for x in diff),
                worse=sum(x < -1e-6 for x in diff),
                change=round(sum(diff), 6),
            )
            out[before + "_" + name] = values
            print(
                before,
                name,
                values["base"]["net"],
                values["stopped"]["net"],
                values["better"],
                values["worse"],
            )
    (root / OUT / "stop.json").write_text(json.dumps(out, indent=2))
    (root / OUT / "stop_rows.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
