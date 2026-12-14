"""Second development pass for BTC 15m, before accessing final 30 days."""

from itertools import product

import pandas as pd
from frequency import DATA, FLOOR, SPLIT, features, fill, load, orders, stats


def candidates():
    w, x = load(15, True)
    s = features(x[x.t < 600])
    rows = []
    for start, stop, rv_min, rv_max, rising in product(
        [150, 300], [480, 600], [0, 2], [8, 10], [False, True]
    ):
        t = s[(s.t < stop) & s.rv.between(rv_min, rv_max)].copy()
        if rising:
            t = t[(t.r30 * t.distance) > 0]
        o = orders(t, "momentum", 1, 0.8, 0, start / 900)
        g = fill(o, w, 15)
        r = stats(g, SPLIT, 0)
        worst = min(fill(o, w, 15, d).pnl.sum() for d in (1, 2, 5))
        r.update(
            start=start,
            stop=stop,
            rv_min=rv_min,
            rv_max=rv_max,
            rising=rising,
            signals=len(o),
            worst=worst,
        )
        rows.append(r)
    table = pd.DataFrame(rows)
    table["frequent"] = (table.daily >= FLOOR[15]) & (table.active >= 54)
    table["qualifies"] = (
        table.frequent
        & (table.wr >= 85)
        & (table.weak >= 0)
        & (table.worst > 0)
        & (table.stress > 0)
    )
    table["score"] = table[["worst", "stress"]].min(axis=1) - table.dd * 0.5
    table = table.sort_values(["qualifies", "frequent", "score", "wr"], ascending=False)
    table.to_csv(DATA / "early15.csv", index=False)
    print(
        table[
            [
                "start",
                "stop",
                "rv_min",
                "rv_max",
                "rising",
                "daily",
                "wr",
                "pnl",
                "weak",
                "stress",
                "dd",
                "worst",
                "score",
                "qualifies",
            ]
        ]
        .head(10)
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    candidates()
