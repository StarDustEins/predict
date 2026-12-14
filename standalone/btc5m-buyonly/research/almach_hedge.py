"""Replace all exits after a full original entry, with a one-leg control and one IOC."""

import json
import math
import sys
from pathlib import Path

from almach_score import score
from almach_signal import Context, Intent, settle
from profit_lab import archive
from venue_clock import SAMPLES, books


def signals(entry, rows, warm, book_lag):
    # No terminal PnL, wallet information, or future fills are used.
    if entry["initial_qty"] != 5 or entry["side"] is None:
        return
    closes = [r[1] for r in rows[::10]]
    ctx = Context.at_open([v for _, v in warm] + closes[:1])
    up = entry["side"] == "Down"
    seen = set()
    for sec in range(12, 270):
        t = 10 * sec + 3
        if t < round(entry["elapsed"] * 10) + 100:
            continue
        move = math.log(closes[sec] / closes[sec - 3]) * 1e4
        if (move if up else -move) < 2:
            continue
        b = rows[t - book_lag][3 if up else 4]
        if not (0 < b.bid < b.ask < 1 and b.ask_size > 0 and b.ask - b.bid <= 0.030001):
            continue
        if entry["price"] + b.ask <= 1 + 1e-9:
            continue
        prob = ctx.fair(closes[: sec + 1], t / 10)
        fair = prob if up else 1 - prob
        for name in ("move", "edge"):
            if name in seen or (name == "edge" and fair - b.ask < 0.05):
                continue
            seen.add(name)
            yield name, Intent(t, up, b.ask, fair, move)
        if len(seen) == 2:
            return


def simulate(root, name):
    original = json.loads((root / "almach_1212" / f"{name}.touch.base.json").read_text())
    entries = {x["s"]: x for x in original}
    if len(entries) != len(original) or set(entries) != set(
        map(int, json.loads((root / name / "catalog.json").read_text()))
    ):
        raise ValueError("Baseline coverage mismatch")
    venue = dict(books(root / name))
    results = []
    for s, _, winner, rows, warm in archive(root / name, 10):
        entry = entries[s]
        if entry["winner"] != winner:
            raise ValueError("Winner mismatch")
        if entry["initial_qty"] != 5 or entry["side"] is None:
            continue
        cost = entry["price"] * 5
        pnl = 5 * (winner == entry["side"]) - cost
        results.append([s, "base", 0, 1, entry["shares"], entry["cost"], entry["net"]])
        results.append([s, "hold", 0, 1, 5, cost, pnl])
        for lag in (0, 6):
            candidates = dict(signals(entry, rows, warm, lag))
            for rule in ("move", "edge"):
                sig = candidates.get(rule)
                for delay in (5, 10):
                    q = c = inc = 0.0
                    if sig:
                        snap = venue.get(s * 10 + sig.tick + delay)
                        if snap:
                            q, c = settle(snap[int(not sig.up)], sig)
                            inc = q * (sig.up == (winner == "Up")) - c
                    results.append(
                        [
                            s,
                            f"{rule}_{lag}_{delay}",
                            0,
                            1 + int(bool(sig)),
                            5 + q,
                            cost + c,
                            pnl + inc,
                        ]
                    )
    return results


def summary(results):
    groups = {}
    for r in results:
        groups.setdefault(r[1], []).append(r)
    out = {}
    for k, rows in groups.items():
        if [r[0] for r in rows] != [r[0] for r in groups["base"]]:
            raise ValueError("Unpaired")
        diff = [r[6] - h[6] for r, h in zip(rows, groups["hold"], strict=True)]
        out[k] = dict(
            **{k: v for k, v in score(rows).items() if k != "attempts"},
            exit_attempts=None if k == "base" else sum(r[3] - 1 for r in rows),
            fills2=sum(r[4] > 5 for r in rows),
            vs_hold=round(sum(diff), 3),
            ex_top5=round(sum(sorted(diff)[:-5]), 3),
        )
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1])
    data = {ds: simulate(root, ds) for ds in SAMPLES}
    out = {k: summary(v) for k, v in data.items()}
    out["dec"] = summary(sum([data[k] for k in SAMPLES[:4]], []))
    for ds in ("dec", "almach_oct", "almach_reserve"):
        print(
            ds,
            [
                (k, x["n"], x["fills2"], round(x["net"], 2), round(x["dd"], 2), x["vs_hold"])
                for k, x in out[ds].items()
            ],
        )
    (root / "almach_1212/hedge_summary.json").write_text(json.dumps(out, indent=2))
    (root / "almach_1212/hedge_detail.json").write_text(json.dumps(data))
