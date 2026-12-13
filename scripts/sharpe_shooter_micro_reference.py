"""First public high sale per window, preserving inventory before that second."""

from collections import Counter, defaultdict

from sharpe_shooter_inventory_study import load


def study():
    data = defaultdict(list)
    all_windows = 0
    for ws, capital, winner, sales, *_ in load():
        if capital != 5000:
            continue
        all_windows += 1
        high = [f for f in sales if 5 <= f[0] < 300 and 0.95 <= f[2] <= 0.99]
        if not high:
            continue
        t = high[0][0]
        batch = [f for f in high if f[0] == t]
        sides = {f[1] for f in batch}
        if len(sides) != 1:
            raise ValueError("Ambiguous side")
        side = batch[0][1]
        before = [f for f in sales if f[0] < t]
        imbalance = sum(q if i == side else -q for _, i, _, q, *_ in before)
        q = sum(f[3] for f in batch)
        proceeds = sum(f[4] for f in batch)
        contribution = proceeds - q * (side == winner)
        clipped = contribution * min(1, 5 / q)
        label = (
            "fresh"
            if not before
            else "flat"
            if abs(imbalance) < 0.01
            else "opposite"
            if imbalance < 0
            else "same"
        )
        time = "early" if t < 150 else "mid" if t < 210 else "late"
        for key in ((time, label), (time, "all"), ("all", "all")):
            data[key].append(
                (
                    ws,
                    contribution,
                    clipped,
                    abs(imbalance + q) < abs(imbalance) - 1e-8,
                    any(f[0] < 0 for f in before),
                )
            )
    print("all windows", all_windows)
    print("time prior n reduce pre raw clipped clipped_losses clipped_ex_best_day")
    for key, rows in sorted(data.items()):
        days = Counter()
        for ws, _, value, *_ in rows:
            days[ws // 86400] += value
        print(
            *key,
            len(rows),
            sum(x[3] for x in rows),
            sum(x[4] for x in rows),
            round(sum(x[1] for x in rows), 3),
            round(sum(days.values()), 3),
            sum(x[2] < 0 for x in rows),
            round(sum(days.values()) - max(days.values()), 3),
        )


if __name__ == "__main__":
    study()
