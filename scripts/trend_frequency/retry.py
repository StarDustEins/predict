"""BTC 15m supplementary comparison with the previous low-price reversal signals."""

import pandas as pd
from evaluate import ci, daily
from frequency import DATA, DAY, SPLIT, START, fill, stats


def limit(o, extra):
    cap = o.cap.copy()
    if extra:
        for tick in (5, 6):
            price = o.a0 + tick / 100
            valid = price + 0.05 * price * (1 - price) <= o.fair - 0.03005
            cap = cap.where(~valid, price)
    return cap


def retry(o, w, delay, second):
    g = fill(o, w, 15, delay)
    g["attempt"] = 1
    if second:
        px, qty = o[f"a{delay}"], o[f"q{delay}"]
        known_miss = px.gt(0) & (px.gt(o.cap + 1e-8) | qty.eq(0))
        missed = o[~o.ws.isin(g.ws) & known_miss]
        # A confirmed zero fill may be retried once, three seconds later, same cap.
        again = fill(missed, w, 15, delay + 3)
        again["attempt"] = 2
        g = pd.concat([g, again]).sort_values("ws")
    assert g.ws.is_unique
    return g


def main():
    w = pd.read_csv(DATA / "windows.csv")
    w = w[w.iv.eq(15)]
    s = pd.read_csv(DATA.parent / "horizons_1544/signal.csv")
    s = s[(s.iv == 15) & s.age.between(0, 1000) & (s.b0 < s.a0) & s.sigma.between(6, 10)].copy()
    s["up"] = s.up.astype(bool)
    rows = []
    for (lag, dev), o in s.groupby(["lag", s.ws < START + DAY * SPLIT]):
        n, offset = (60, 0) if dev else (30, 60)
        for extra in (False, True):
            orders = o.assign(cap=limit(o, extra))
            for second in (False, True):
                for delay in (1, 2, 5):
                    g = retry(orders, w, delay, second)
                    low, high = ci(daily(g, n, offset))
                    rows.append(
                        dict(
                            dev=dev,
                            lag=lag,
                            cap=6 if extra else 4,
                            second=second,
                            delay=delay,
                            triggers=len(orders),
                            extra_fills=sum(g.attempt == 2),
                            low=low,
                            high=high,
                            **stats(g, n, offset),
                        )
                    )
                    if not dev and not lag and delay == 2:
                        g.to_csv(DATA / f"rev_{6 if extra else 4}_{int(second)}.csv", index=False)
    r = pd.DataFrame(rows)
    r.to_csv(DATA / "rev_analysis.csv", index=False)
    print(
        r[(r.delay == 2) & r.lag.eq(0)][
            [
                "dev",
                "cap",
                "second",
                "triggers",
                "extra_fills",
                "n",
                "daily",
                "wr",
                "pnl",
                "dd",
                "stress",
                "best3out",
                "low",
                "high",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
