"""Research-only Maker comparisons with AB3's clocks and a causal execution pause."""

import json
import statistics
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ab6 import preopen
from original_compare import FIXED, bars, engine, machine, maker_window, seed
from profit_lab import archive
from replay import NS, ROOT

from btc5m_buyonly import state_machine
from btc5m_buyonly.config import load_params

RISK = load_params(ROOT / "configs/btc_5m_dec6am_v42_clean_ab3.json")
SETS = (
    "btc5_late_holdout",
    "btc5_ab6_holdout",
    "btc5_prior",
    "btc5_hist",
    "btc5_confirm",
    "btc5_dec11",
)
# All times are Beijing time. Never select a policy inside an AB3 blackout.
BANDS = ((1, 5), (8, 12), (12, 16), (16, 21))
LAGS = {"normal": (3, 3), "slow": (8, 4)}


def band(s):
    h = (s // 3600 + 8) % 24
    return next((f"{a:02}-{b:02}" for a, b in BANDS if a <= h < b), "off")


class Gate:
    def __init__(self):
        self.samples = deque(maxlen=RISK.rtt_guard_window)
        self.until = 0
        self.trips = 0

    def observe(self, ts, ms):
        if ts < self.until or not 0 <= ms <= 60000:
            return False
        self.samples.append(ms)
        if len(self.samples) < self.samples.maxlen:
            return False
        if statistics.median(self.samples) <= RISK.rtt_guard_max_median_ms:
            return False
        self.trips += 1
        self.until = ts + round(RISK.rtt_guard_pause_sec * NS)
        self.samples.clear()
        return True

    def blocked(self, ts):
        return ts < self.until or ts // NS // 3600 % 24 in RISK.blocked_utc_hours


def simulate(job):
    root, dataset, policy, choices = job
    frames = bars(root) if policy != "ab3" else None
    runs = {k: [] for k in LAGS}
    prev = None
    for sample in archive(root / dataset, 10):
        s = sample[0]
        branch = choices.get(band(s), "off") if choices is not None else policy
        ref = branch == "original"
        model, params = (engine, FIXED) if ref else (state_machine, RISK)
        if prev is None or s != prev + 300:
            # Independent history blocks have no intervening RTT observations.
            gates = {k: Gate() for k in LAGS}
        if prev is None or s != prev + 300 or s % 3600 == 0:
            mas = {k: seed(frames, s, params) if ref else None for k in LAGS}
        prev = s
        for tag, (lag, cancel_lag) in LAGS.items():
            if branch == "off":
                runs[tag].append(
                    dict(
                        s=s,
                        winner=sample[2],
                        traded=0,
                        pnl=0,
                        cost=0,
                        qty=0,
                        attempts=0,
                        trips=0,
                        rejects=0,
                    )
                )
                continue
            gate = gates[tag]
            before = gate.trips
            sm = machine(sample, params, mas[tag], 100, 100, model=model)
            preopen(sm, sample[-1])
            row = maker_window(sample, sm, lag, cancel_lag, model=model, gate=gate)
            row["trips"] = gate.trips - before
            row["qty"] = sum(f["qty"] for f in row.pop("fills"))
            if band(s) == "off" and row["attempts"]:
                raise ValueError("Blackout violation")
            runs[tag].append(row)
    expected = set(map(int, json.loads((root / dataset / "catalog.json").read_text())))
    for tag, rows in runs.items():
        if len(rows) != len(expected) or {r["s"] for r in rows} != expected:
            raise ValueError("Incomplete run")
        (root / "sessions" / f"{dataset}.{policy}.{tag}.json").write_text(json.dumps(rows))
    print(dataset, policy, "ok", flush=True)
    return dataset, runs


if __name__ == "__main__":
    root = Path(sys.argv[1])
    (root / "sessions").mkdir(exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(simulate, [(root, d, p, None) for d in SETS for p in ("original", "ab3")]))
