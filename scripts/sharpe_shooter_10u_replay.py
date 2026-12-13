"""Compare bounded 5-share maker legs using lagged quotes and historical prints."""

import json
from collections import defaultdict
from pathlib import Path

from sharpe_shooter_book_sim import load_print_l1_windows


def reference():
    root = Path("data/research/sharpe_shooter")
    res = json.loads((root / "resolutions.json").read_text())
    by_window = defaultdict(list)
    for e in json.loads((root / "activity.json").read_text()):
        if e["side"] == "SELL" and e["slug"].startswith("btc-updown-5m-"):
            r = res.get(e["condition_id"], {})
            if r.get("status") == "resolved":
                by_window[int(e["slug"].split("-")[-1])].append(
                    (e["timestamp"], e["price"], e["size"], r["payouts"][e["outcome_index"]] > 0)
                )
    groups = defaultdict(list)
    for ws, trades in by_window.items():
        for t, p, q, won in trades:
            g = "pre" if t < ws else "low" if p < 0.30 else "high" if p >= 0.95 else "mid"
            groups[g].append((q, q * (p - won)))
    print(len(by_window), {k: (len(v), round(sum(x[1] for x in v), 2)) for k, v in groups.items()})


def replay(w, lag, through, floor, edge, cutoff, start=5, *, fills=None):
    # One order per side. Stop adding risk even on partial matches.
    legs = []
    for ms, up, px, qty in w["prints"]:
        d = ms - lag
        if not start * 1000 <= d < cutoff * 1000 or qty <= 0:
            continue
        if legs and (up == legs[0][0] or d <= legs[0][3] or d >= 210000):
            continue

        def quote(at, up=up):
            sec, ds = at // 1000 - 1, at // 100 - 1
            b, a = w["ub"][ds], w["ua"][ds]
            ask = round(a if up else 1 - b, 2)
            prob = w["fair_up"][sec]
            fair = prob if up else 1 - prob
            s = w["spot"]
            move = (1 if up else -1) * (s[sec] / s[sec - 2] - 1) * 10000
            if (
                at < start * 1000
                or (legs and at <= legs[0][3])
                or move >= 2
                or not 0 < a - b <= 0.04 + 1e-8
            ):
                return None
            if legs:
                if ask > 0.30 or ask + legs[0][1] < 1.02 - 1e-8 or ask < fair + 0.05:
                    return None
            elif not floor <= ask <= 0.99 or ask < fair + edge:
                return None
            return ask

        ask = quote(d)
        if ask is None or px < ask - 1e-8:
            continue
        crosses = px >= ask + 0.0099
        if not crosses and (through or d < 6000 or quote(d - 1000) != ask):
            continue
        size = min(5, qty if crosses else qty * 0.35)
        legs.append((up, ask, size, ms))
        if size < 5 or len(legs) == 2:
            break
    pnl = sum(q * (p - (up == w["w_up"])) for up, p, q, _ in legs)
    assert pnl >= -1.500001
    if fills is not None:
        fills.extend(legs)
    return len(legs), pnl


if __name__ == "__main__":
    reference()
    windows = sorted(load_print_l1_windows(), key=lambda w: w["ws"])
    print("windows", len(windows))
    for floor, edge, cutoff, start in [
        (0.70, 0.05, 210, 5),
        (0.95, 0.01, 290, 5),
        (0.95, 0.03, 270, 5),
        (0.95, 0.03, 210, 5),
        (0.95, 0.03, 270, 210),
        (0.95, 0.05, 210, 5),
        (0.95, 0.05, 270, 210),
    ]:
        for lag in (100, 350, 500):
            for through in (False, True):
                rows = [replay(w, lag, through, floor, edge, cutoff, start) for w in windows]
                print(
                    floor,
                    edge,
                    start,
                    cutoff,
                    lag,
                    through,
                    sum(n > 0 for n, _ in rows),
                    sum(n == 2 for n, _ in rows),
                    round(sum(p for _, p in rows), 3),
                    round(sum(p for _, p in rows[len(rows) * 2 // 3 :]), 3),
                )
