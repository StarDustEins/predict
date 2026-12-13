"""Ablation of the opposite-side trade on the same eligible first maker fill."""

from collections import Counter

from sharpe_shooter_10u_replay import load_print_l1_windows, replay


def main():
    windows = sorted(load_print_l1_windows(), key=lambda w: w["ws"])
    print("lag strict cutoff active paired total first_only first_recent first_ex_best_day")
    for lag in (350, 100, 500):
        for strict in (False, True):
            rows = []
            for w in windows:
                fills = []
                n, pnl = replay(w, lag, strict, 0.95, 0.03, 270, fills=fills)
                if not n:
                    rows.append((0, 0, 0, 0))
                    continue
                u, p, q, ms = fills[0]
                rows.append((ms - lag, n, pnl, q * (p - (u == w["w_up"]))))
            for end in (150, 210, 240, 270):
                first = [r[-1] if r[0] < end * 1000 else 0 for r in rows]
                eligible = [r for r in rows if r[1] and r[0] < end * 1000]
                daily = Counter()
                for w, x in zip(windows, first, strict=True):
                    daily[w["ws"] // 86400] += x
                print(
                    lag,
                    int(strict),
                    end,
                    len(eligible),
                    sum(r[1] > 1 for r in eligible),
                    *[
                        round(v, 4)
                        for v in (
                            sum(r[2] for r in eligible),
                            sum(first),
                            sum(first[len(first) * 2 // 3 :]),
                            sum(first) - max(daily.values()),
                        )
                    ],
                    flush=True,
                )


if __name__ == "__main__":
    main()
