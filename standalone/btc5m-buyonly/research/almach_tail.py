"""Evaluate 99-cent fills by exposure and test one fixed-size, independent late IOC."""

import json
import sys
from collections import Counter
from itertools import groupby
from pathlib import Path
from statistics import median

from almach_review import account, split
from almach_score import score
from almach_signal import Context, Intent, settle
from profit_lab import archive
from venue_clock import SAMPLES, books


def wallet(rows):
    totals = Counter()
    times = []
    active = set()
    profit = Counter()
    for r in rows:
        pos = 0.0
        for t, group in groupby(r["fills"], key=lambda x: x["elapsed"]):
            fs = list(group)
            for x in fs:
                if x["price"] < 0.99:
                    continue
                s = r["s"]
                active.add(s)
                times.append(t)
                q = x["qty"]
                win = x["side"] == r["winner"]
                net = q * win - x["cost"]
                profit[s] += net
                totals.update(
                    n=1, qty=q, cost=x["cost"], net=net, losses=int(not win), taker=int(x["taker"])
                )
                sign = 1 if x["side"] == "Up" else -1
                # Compare to signed inventory at the end of the previous timestamp.
                key = "opposite" if sign * pos < -1e-6 else "same" if sign * pos > 1e-6 else "flat"
                totals[key] += q
                totals[key + "_n"] += 1
                if t >= 240:
                    totals["last_minute"] += q
            pos += sum(x["qty"] * (1 if x["side"] == "Up" else -1) for x in fs)
    cash = [split(r) for r in rows]
    return dict(
        totals,
        windows=len(active),
        median_second=median(times) if times else None,
        entire_net=sum(x["net"] for x in cash if x["s"] in active),
        entire_wins=sum(x["net"] > 0 for x in cash if x["s"] in active),
        max_payout=max((v for v in profit.values()), default=0),
        sample_net=sum(x["net"] for x in cash),
        sample_cost=sum(x["cost"] for x in cash),
        sample_fills=sum(len(r["fills"]) for r in rows),
        traded=sum(bool(r["fills"]) for r in rows),
        sample_windows=len(rows),
    )


def test_path(path):
    venue = dict(books(path))
    out = []
    for s, _, winner, rows, warm in archive(path, 10):
        closes = [r[1] for r in rows[::10]]
        ctx = Context.at_open([v for _, v in warm] + closes[:1])
        for key, delay, threshold in (("raw", 0, 0), ("model", 0, 0.999), ("slower", 6, 0.999)):
            q = c = pnl = attempt = 0
            for sec in range(180, 291):
                tick = sec * 10 + 3
                books_now = rows[tick - delay][3:5]
                price = max(b.ask for b in books_now)
                if not 0.99 <= price <= 0.999:
                    continue
                side = books_now[0].ask == price
                b = books_now[int(not side)]
                if not b.ask_size or b.ask - b.bid > 0.030001:
                    continue
                fair = ctx.fair(closes[: sec + 1], tick / 10)
                fair = fair if side else 1 - fair
                if fair < threshold:
                    continue
                attempt = 1
                snap = venue.get(s * 10 + tick + 5)
                if snap:
                    q, c = settle(snap[int(not side)], Intent(tick, side, price, fair, 0))
                    pnl = q * (side == (winner == "Up")) - c
                break
            out.append([s, key, 5, attempt, q, c, pnl])
    return out


def main(root):
    recent = account(root / "almach_1212")
    latest = account(root / "almach_0705")
    prior = account(root / "almach_prior")
    rows = prior + recent + latest
    if any(b["s"] - a["s"] != 300 for a, b in zip(rows, rows[1:], strict=False)):
        raise ValueError("Noncontiguous ledgers")
    result = {
        k: wallet(v)
        for k, v in dict(prior=prior, latest=latest, dec=recent + latest, all=rows).items()
    }
    parts = {name: test_path(root / name) for name in SAMPLES}
    parts["dec"] = sum([parts[name] for name in SAMPLES[:4]], [])
    result["simulation"] = {
        n: {k: score([r for r in v if r[1] == k]) for k in ("raw", "model", "slower")}
        for n, v in parts.items()
    }
    (root / "almach_1212/tail_summary.json").write_text(json.dumps(result, indent=2))
    (root / "almach_1212/tail_rows.json").write_text(
        json.dumps({k: v for k, v in parts.items() if k != "dec"})
    )
    print(result["all"])
    for name in ("dec", "almach_oct"):
        print(name, result["simulation"][name])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
