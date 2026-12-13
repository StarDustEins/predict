"""First execution time and post-fill inventory marks, independently of order inactivity."""

from collections import defaultdict

from sharpe_shooter_10u_replay import load_print_l1_windows, replay


def mark(w, fills, second):
    i = second * 10 - 1
    mid = (w["ub"][i] + w["ua"][i]) / 2
    return sum(q * (px - (mid if up else 1 - mid)) for up, px, q, _ in fills)


def check(windows, lag, through):
    groups = defaultdict(list)
    for w in windows:
        fills = []
        _, pnl = replay(w, lag, through, 0.95, 0.03, 270, fills=fills)
        if not fills:
            groups["idle"].append((0, 0, 0, pnl))
            continue
        early = [f for f in fills if f[3] < 150000]
        group = "early" if early else "late"
        frozen = sum(q * (px - (up == w["w_up"])) for up, px, q, _ in early)
        metrics = (mark(w, early, 150), mark(w, early, 240), frozen, pnl)
        groups[group].append(metrics)
        if not early:
            first_ms = fills[0][3]
            band = "150-210" if first_ms < 210000 else "210-240" if first_ms < 240000 else "240+"
            groups[band].append(metrics)
    for k, rows in sorted(groups.items()):
        print(
            lag,
            through,
            k,
            len(rows),
            *[round(sum(col), 4) for col in zip(*rows, strict=True)],
            sum(row[-1] < 0 for row in rows),
            flush=True,
        )


if __name__ == "__main__":
    data = load_print_l1_windows()
    print("lag through first_fill windows mark150 mark240 frozen_at_settlement pnl losses")
    for delay in (350, 100, 500):
        for strict in (False, True):
            check(data, delay, strict)
