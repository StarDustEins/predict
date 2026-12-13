"""First-leg execution stress test for the 5 USDC micro trial."""

from collections import Counter

from sharpe_shooter_10u_replay import load_print_l1_windows, replay


def analyze():
    rows = sorted(load_print_l1_windows(), key=lambda w: w["ws"])
    print("lag through edge start end active losing pnl last_third ex_best_day")
    for lag in (350, 100, 500):
        for through in (False, True):
            for edge in (0.03, 0.01, 0.05):
                group = []
                for w in rows:
                    f = []
                    replay(w, lag, through, 0.95, edge, 270, fills=f)
                    if f:
                        u, p, q, ms = f[0]
                        group.append(((ms - lag) / 1000, w["ws"], q * (p - (u == w["w_up"]))))
                for lo, hi in [(5, 150), (150, 210), (210, 240), (240, 270), (5, 210)]:
                    selected = [(ws, pnl) for d, ws, pnl in group if lo <= d < hi]
                    days = Counter()
                    for ws, value in selected:
                        days[ws // 86400] += value
                    total = sum(days.values())
                    last = sum(
                        value for ws, value in selected if ws >= rows[len(rows) * 2 // 3]["ws"]
                    )
                    print(
                        lag,
                        int(through),
                        edge,
                        lo,
                        hi,
                        len(selected),
                        sum(pnl < 0 for _, pnl in selected),
                        round(total, 3),
                        round(last, 3),
                        round(total - max(days.values(), default=0), 3),
                        flush=True,
                    )


if __name__ == "__main__":
    analyze()
