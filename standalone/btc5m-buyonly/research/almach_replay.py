"""Isolated archived-engine experiments. No node or live configuration is loaded."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ab6 import preopen
from almach_review import split, summary
from original_compare import END, FIXED, START, bars, engine, machine, maker_window, seed
from profit_lab import archive

# The cheapest allowed initial bid is .53. With ten cents of margin,
# .37 is the highest possible opposite price. Keep dust and stops unchanged.
POLICIES = {
    "base": {},
    "fair90": dict(tp_min_margin_cents=0.10, tp_max_opp_price=0.37),
    "pair90": dict(tp_min_margin_cents=0.10, tp_max_opp_price=0.37),
    "pair90_late": dict(tp_min_margin_cents=0.10, tp_max_opp_price=0.37, tp_min_tau_sec=10.0),
}
SCENARIOS = {"touch": (5, 5, False, 5), "slow": (8, 4, False, 8), "cross": (5, 5, True, 5)}


def opposite_cap(fair, edge):
    return max(0.0, min(0.37, fair - edge))


class FairPair(engine.WindowStateMachine):
    """Only quote normal TP when the opposite leg has independent model edge."""

    def on_book_update(self, ts_ns, book_up, book_dn):
        side = self.opposite_side
        if side is None:
            return super().on_book_update(ts_ns, book_up, book_dn)
        probs = self._fair_probs(ts_ns)
        fair = probs[0 if side == "Up" else 1]
        old = self.params.tp_max_opp_price
        try:
            self.params.tp_max_opp_price = opposite_cap(fair, -self.params.max_fair_overpay)
            return super().on_book_update(ts_ns, book_up, book_dn)
        finally:
            self.params.tp_max_opp_price = old


class FairModel:
    WindowStateMachine = FairPair


def policy(name):
    return type(FIXED).model_validate({**FIXED.model_dump(), **POLICIES[name]})


def run(job):
    root, dataset, scenario, name = job
    p = policy(name)
    frames = bars(root)
    last = None
    rows = []
    path = root / dataset
    for sample in archive(path, 10):
        s = sample[0]
        if dataset == "btc5_dec6" and not START <= s < END:
            continue
        if last is None or s != last + 300 or s % 3600 == 0:
            ma = seed(frames, s, p)
        last = s
        m = machine(sample, p, ma, 100, 100, model=FairModel if name == "fair90" else engine)
        preopen(m, sample[-1])
        r = maker_window(sample, m, *SCENARIOS[scenario])
        z = split(r)
        z["shares"] = sum(f["qty"] for f in r["fills"])
        z["tp"] = int(any(f["intent"] == "TP_LOCK" for f in r["fills"]))
        rows.append(z)
    expected = set(map(int, json.loads((path / "catalog.json").read_text())))
    if dataset == "btc5_dec6":
        expected = set(range(START, END, 300))
    if len(rows) != len(expected) or {x["s"] for x in rows} != expected:
        raise ValueError("Coverage gap")
    target = root / "almach_1212" / f"{dataset}.{scenario}.{name}.json"
    target.write_text(json.dumps(rows))
    stats = summary(rows)
    print(dataset, scenario, name, stats["traded"], stats["net"], stats["dd"], flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for dataset in sys.argv[2:]:
        next(archive(root / dataset, 10))  # Seed the shared spot cache before workers start.
    jobs = [
        (root, d, scenario, name)
        for d in sys.argv[2:]
        for scenario in SCENARIOS
        for name in POLICIES
    ]
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(run, jobs))
