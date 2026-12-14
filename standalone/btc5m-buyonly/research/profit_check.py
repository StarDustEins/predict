"""Predefined remaining December hours. No credentials or live orders."""

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from almach_paths import sequence
from almach_review import account, split
from almach_score import score
from almach_signal import settle
from almach_trace import simulate
from history_books import build
from profit_lab import archive
from sample_history import catalog, download
from venue_clock import books

NAME = "profit_check_1212"
HOURS = {
    6: (0, 10, 17, 20),
    7: (1, 4, 5, 8, 11, 12, 19),
    8: (1, 2, 5, 6, 9, 10, 17, 18),
    9: (1, 2, 5, 6, 9, 10, 17, 18),
    10: (1, 2, 5, 6, 9, 10, 17, 18),
}
# Predeclare the reference clock and execution stresses before inspecting outcomes.
CLOCKS = {"fast": (1, 0), "reference": (3, 0), "stale": (3, 6)}
DELAYS = (5, 10, 20)


def prepare(root):
    path = root / NAME
    path.mkdir(exist_ok=True)
    hours = [datetime(2026, 12, d, h, tzinfo=UTC) for d, hs in HOURS.items() for h in hs]
    catalog(path, hours)
    ids = json.loads((path / "catalog.json").read_text())

    def collect(hour):
        download(path, hour)
        file = path / (hour.strftime("%Y-%m-%dT%H") + ".parquet")
        for venue in (False, True):
            build(file, ids, 100, venue_time=venue)

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(collect, hours))


def selected(root):
    path = root / NAME
    ids = set(json.loads((path / "catalog.json").read_text()))
    expected = {
        str(int(datetime(2026, 12, d, h, tzinfo=UTC).timestamp()) + i * 300)
        for d, hs in HOURS.items()
        for h in hs
        for i in range(12)
    }
    if ids != expected or len(ids) != 420:
        raise ValueError("Wrong hours or window count")
    previous = (
        "btc5_hist",
        "btc5_confirm",
        "btc5_dec6",
        "btc5_dec11",
        "almach_books",
        "almach_extra",
        "almach_check",
        "almach_reserve",
        "btc5_prior",
        "almach_oct",
        "btc5_ab6_holdout",
        "btc5_late_holdout",
    )
    for other in previous:
        file = root / other / "catalog.json"
        if file.exists() and ids.intersection(json.loads(file.read_text())):
            raise ValueError(f"Reused prior window from {other}")
    stems = {f"2026-12-{d:02}T{h:02}" for d, hs in HOURS.items() for h in hs}
    for suffix in (".l1.gz", ".venue100.gz"):
        if {f.name.removesuffix(suffix) for f in path.glob("2026-*" + suffix)} != stems:
            raise ValueError("Incomplete depth")
    return {int(x) for x in ids}


def fill(venue, stamps, start, signal, lag, strict):
    if signal is None:
        return 0.0, 0.0, False
    i = start * 10 + signal.tick + lag
    size = 5.0
    for tick in range(i, i + (3 if strict else 1)):
        snap = venue.get(tick)
        if not snap or (strict and tick * 100 - stamps[tick] > 300):
            return 0.0, 0.0, True
        qty, cost = settle(snap[int(not signal.up)], signal)
        if not strict:
            return qty, cost, False
        size = min(size, qty)
    cap = signal.limit
    return size, size * (cap + 0.05 * cap * (1 - cap)), False


def ioc(path):
    stamps = {}
    venue = dict(books(path, stamps=stamps))
    data = defaultdict(list)
    diag = defaultdict(Counter)
    for s, _, winner, rows, warm in archive(path, 10):
        for name, (spot, book) in CLOCKS.items():
            sig = next(sequence(rows, warm, spot, book), None)
            right = sig is not None and sig.up == (winner == "Up")
            for lag in DELAYS:
                for strict in (False, True):
                    k = f"{name}_{100 * lag}" + ("_persist" if strict else "")
                    qty, cost, missing = fill(venue, stamps, s, sig, lag, strict)
                    pnl = qty * right - cost
                    worst = (
                        qty * (right - sig.limit - 0.05 * sig.limit * (1 - sig.limit))
                        if sig
                        else 0.0
                    )
                    data[k].append([s, name, lag, int(sig is not None), qty, cost, pnl, worst])
                    if sig:
                        diag[k].update(
                            right=int(right),
                            missed_right=int(right and qty == 0),
                            no_quote=int(missing),
                            partial=int(0 < qty < 5),
                            expiry_value_at_limit=5
                            * (right - sig.limit - 0.05 * sig.limit * (1 - sig.limit)),
                        )
    return data, diag


def metrics(rows, expected):
    if len(rows) != len(expected) or {r[0] for r in rows} != expected:
        raise ValueError("Unpaired windows")
    by_day = Counter()
    stressed = Counter()
    for s, _, _, _, qty, _, pnl, *_ in rows:
        day = datetime.fromtimestamp(s, UTC).date().isoformat()
        by_day[day] += pnl
        stressed[day] += pnl - 0.01 * qty
    result = score(rows)
    q = sum(r[4] for r in rows)
    return dict(
        result,
        cost_per_share=round(sum(r[5] for r in rows) / q, 5) if q else None,
        payout_per_share=round(sum(r[5] + r[6] for r in rows) / q, 5) if q else None,
        shares=round(q, 4),
        net_per_share=round(result["net"] / q, 5) if q else None,
        extra_no_best_day=round(sum(stressed.values()) - max(stressed.values()), 5),
        no_best_day=round(sum(by_day.values()) - max(by_day.values()), 5),
        day={day: round(v, 4) for day, v in sorted(by_day.items())},
    )


def compare(root):
    path = root / NAME
    ids = selected(root)
    data, diag = ioc(path)
    for scenario in ("touch", "cross"):
        file = root / "almach_1212" / f"{NAME}.{scenario}.base.json"
        base = json.loads(file.read_text())
        data[f"original_{scenario}"] = [
            [x["s"], scenario, 0, 0, x["shares"], x["cost"], x["net"]] for x in base
        ]
    reference = [
        dict(split(r), shares=sum(x["qty"] for x in r["fills"]))
        for r in account(root / "almach_1212")
        if r["s"] in ids
    ]
    markets = json.loads((path / "catalog.json").read_text())
    if any(x["winner"] != markets[str(x["s"])][1] for x in reference):
        raise ValueError("Unexpected wallet settlement label")
    data["almach"] = [[x["s"], "wallet", 0, 0, x["shares"], x["cost"], x["net"]] for x in reference]
    trace = json.loads((root / "almach_shadow_0700/trace_300.json").read_text())
    for key, values in simulate(path, trace).items():
        data["trace_" + key] = values
    report = {}
    for k, v in data.items():
        result = metrics(v, ids)
        if k.startswith("original") or k == "almach":
            result["attempts"] = None
        if k.startswith("trace") or k.startswith("original") or k == "almach":
            result.pop("worst_cap", None)
        if k in diag:
            result.update(diag[k])
        report[k] = result
        if not k.startswith("trace"):
            print(
                k,
                result["attempts"],
                result["n"],
                result["wins"],
                result["net"],
                result["extra"],
                result["no_best_day"],
            )
    (path / "audit.json").write_text(json.dumps(report, indent=2))
    (path / "rows.json").write_text(json.dumps(data))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if sys.argv[2] == "prepare":
        prepare(root)
    elif sys.argv[2] == "original":
        from almach_replay import run

        selected(root)
        for scenario in ("touch", "cross"):
            run((root, NAME, scenario, "base"))
    elif sys.argv[2] == "compare":
        compare(root)
    else:
        raise ValueError("Choose prepare, original or compare")
