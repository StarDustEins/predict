"""Historical reference fills as a conditional sequence, not executable quotes."""

from collections import Counter, defaultdict
from statistics import median

from sharpe_shooter_inventory_study import band, load


def analyze():
    outcomes = defaultdict(list)
    stats = defaultdict(list)
    daily = defaultdict(Counter)
    for ws, c, w, fs, *_ in load():
        if c != 5000:
            continue
        modes = [
            "original",
            "cap5",
            "first5",
            "first5_intra",
            "first5_low",
            "first5_high",
            "first5_low_150",
            "first5_low_210",
            "paired10",
            "risk10",
            "risk35",
            "risk100",
            "risk5000",
        ]
        for mode in modes:
            pnl = 0.0
            sold = [0.0, 0.0]
            cash = 0.0
            n = 0
            for t, i, p, q, usd, _tx in fs:
                act = "pre" if t < 0 else band(p)
                if mode == "original":
                    stats[act].append((p, q, usd - q * (w == i)))
                    daily[act][ws // 86400] += usd - q * (w == i)
                if mode == "cap5":
                    q = min(q, 5)
                if mode.startswith("first5"):
                    if n:
                        break
                    if mode != "first5" and not 5 <= t < 270:
                        continue
                    if "low" in mode and (
                        act != "low" or t >= int(mode.split("_")[-1] if mode[-1].isdigit() else 270)
                    ):
                        continue
                    if "high" in mode and act != "high":
                        continue
                    q = min(q, 5)
                if mode.startswith("risk") or mode == "paired10":
                    if not 5 <= t < 270:
                        continue
                    cap = 10 if mode == "paired10" else float(mode[4:])
                    if mode == "paired10":
                        if sold[i] > 0:
                            continue
                        if not n and act != "high":
                            continue
                        if n and (
                            act != "low" or t >= 210 or sold[1 - i] < 5 or cash / 5 + p < 1.02
                        ):
                            continue
                    if sold[i] + 5 > cap or sold[i] - cash + (1 - p) * 5 > 0.15 * cap + 1e-8:
                        continue
                    q = min(q, 5)
                sold[i] += q
                cash += q * p if mode != "original" else usd
                n += 1
            pnl = cash - sold[w]
            outcomes[mode].append((ws, n, pnl))
    for b, rows in stats.items():
        print(
            b,
            "n",
            len(rows),
            "median",
            median(q for p, q, r in rows),
            "actual",
            round(sum(r for p, q, r in rows), 2),
            "clip5",
            round(sum(r * min(q, 5) / q for p, q, r in rows), 2),
            "positive days",
            sum(v > 0 for v in daily[b].values()),
            len(daily[b]),
        )
    for mode, rows in outcomes.items():
        active = sum(n > 0 for _, n, p in rows)
        by_day = Counter()
        for ws, _, p in rows:
            by_day[ws // 86400] += p
        print(
            mode,
            active,
            sum(n for _, n, p in rows),
            round(sum(p for _, n, p in rows), 3),
            round(sum(p for _, n, p in rows[len(rows) * 2 // 3 :]), 3),
            round(min(p for _, n, p in rows), 3),
            sum(p > 0 for p in by_day.values()),
            round(sum(p for _, _, p in rows) - max(by_day.values()), 2),
        )


if __name__ == "__main__":
    analyze()
