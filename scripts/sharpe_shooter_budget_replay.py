"""Offline print stress test with identical price signals across budgets."""

import csv
from collections import Counter

from sharpe_shooter_book_sim import load_print_l1_windows
from sharpe_shooter_inventory_study import OUT


def candidates(w, lag):
    # No interpolation into future seconds. Use preceding completed price buckets.
    def signal(d, up):
        if not 5000 <= d < 270000:
            return None
        sec = d // 1000 - 1
        i = d // 100 - 1
        b, a = w["ub"][i], w["ua"][i]
        if not 0 < b < a < 1 or a - b > 0.040001:
            return None
        px = round(a if up else 1 - b, 2)
        if not 0.01 <= px <= 0.99 or 0.30 < px < 0.70:
            return None
        fair = w["fair_up"][sec]
        fv = fair if up else 1 - fair
        s = w["spot"]
        jump = (1 if up else -1) * (s[sec] / s[sec - 2] - 1) * 10000
        if jump >= 2 or px - fv < (0.03 if px >= 0.95 else 0.05):
            return None
        return px

    for ms, up, px, q in w["prints"]:
        d = ms - lag
        if q <= 0:
            continue
        price = signal(d, up)
        if price is None or px < price - 1e-8:
            continue
        cross = px >= price + 0.0099
        if not cross and signal(d - 1000, up) != price:
            continue
        yield d, ms, int(up), price, min(5, q if cross else 0.35 * q), cross


def simulate(events, winner, capital, through, cutoff=270, high_only=False):
    units = [0.0, 0.0]
    cash = 0.0
    free_at = -1
    n = 0
    low = 0.0
    for d, ms, side, p, q, cross in events:
        if d < free_at or (through and not cross) or d >= 1000 * cutoff:
            continue
        if high_only and 0.30 < p < 0.95:
            continue
        if units[side] + 5 > capital + 1e-9:
            continue
        if units[side] - cash + 5 * (1 - p) > 0.15 * capital + 1e-9:
            continue
        # Conservative submit capacity for one whole lot. Approximate remainder as canceled.
        free_at = ms + 1000
        cash += q * p
        units[side] += q
        n += 1
        if p <= 0.30:
            low += q * (p - (side == winner))
        assert max(units) - cash <= 0.15 * capital + 1e-8
    return n, cash - units[winner], low


def main():
    rows = sorted(load_print_l1_windows(), key=lambda w: w["ws"])
    with (OUT / "budget.csv").open("w") as file:
        csvout = csv.writer(file)
        csvout.writerow(
            [
                "lag",
                "strict",
                "capital",
                "cutoff",
                "high_only",
                "n_windows",
                "traded",
                "fills",
                "total",
                "last_third",
                "low_component",
                "min",
                "max",
                "ex_best_day",
            ]
        )
        for lag in (100, 350, 500):
            events = [list(candidates(w, lag)) for w in rows]
            for c, end, high in [
                (10, 270, True),
                (10, 270, False),
                (10, 210, False),
                (10, 150, False),
                (35, 210, False),
                (35, 270, False),
            ]:
                for strict in (False, True):
                    stats = [
                        simulate(e, w["w_up"], c, strict, end, high)
                        for e, w in zip(events, rows, strict=True)
                    ]
                    n, p, low = zip(*stats, strict=True)
                    days = Counter()
                    for w, x in zip(rows, p, strict=True):
                        days[w["ws"] // 86400] += x
                    row = [
                        lag,
                        int(strict),
                        c,
                        end,
                        int(high),
                        len(rows),
                        sum(x > 0 for x in n),
                        sum(n),
                        *[
                            round(v, 3)
                            for v in (
                                sum(p),
                                sum(p[len(rows) * 2 // 3 :]),
                                sum(low),
                                min(p),
                                max(p),
                                sum(p) - max(days.values()),
                            )
                        ],
                    ]
                    print(*row, flush=True)
                    csvout.writerow(row)


if __name__ == "__main__":
    main()
