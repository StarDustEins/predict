"""Check if high participation survives execution changes and which markets drive the lift."""

import numpy as np
import pandas as pd

from .strategy import cost
from .stress import confidence
from .t60_entry import DEST, H, Panel, build, gates, stats
from .t60_timing import compare, run

MAIN = ("now", "again", "wait_weak", "repeat", "weak_repeat")


def audit(p, g, period, size, baseline, rule):
    a = run(p, g, baseline, size)
    b = run(p, g, rule, size)
    i = np.arange(len(p.m))
    j = a.initial_j.values
    weak = (j >= 0) & ~g["project_either"][i, j]
    assert np.all(a.pnl[~weak] == b.pnl[~weak])
    d = b.pnl - a.pnl
    day = d.groupby(a.ws // 86400).sum()
    delta_lo, delta_hi = confidence(a.assign(pnl=d), a.ws.min(), a.ws.max())
    both = (a.q > 0) & (b.q > 0) & weak
    aonly = (a.q > 0) & (b.q == 0)
    bonly = (a.q == 0) & (b.q > 0)
    common = np.minimum(a.q, b.q)
    price_gain = (common * (cost(p.iv, a.price) - cost(p.iv, b.price))).sum()
    assert (a.up[both] == b.up[both]).all()
    assert np.isclose(d.sum(), d[both].sum() - a.pnl[aonly].sum() + b.pnl[bonly].sum())
    # Strip price improvement relative to the visible ask, while retaining worse fills.
    adverse = np.maximum(b.price, b.ask.fillna(0))
    no_saving = (b.q * (b.win - cost(p.iv, adverse))).sum()
    return dict(
        iv=p.iv,
        size=size,
        period=period,
        baseline=baseline,
        rule=rule,
        eligible=a.fired.sum(),
        weak=weak.sum(),
        initially_won=a.win[weak].sum(),
        before=(weak & (a.q > 0)).sum(),
        after=(weak & (b.q > 0)).sum(),
        before_net=a.pnl[weak].sum(),
        after_net=b.pnl[weak].sum(),
        delta=d.sum(),
        delta_lo=delta_lo,
        delta_hi=delta_hi,
        unchanged=(d == 0).sum(),
        best_day=day.max(),
        both=both.sum(),
        aonly=aonly.sum(),
        bonly=bonly.sum(),
        avoided=-a.pnl[aonly].sum(),
        added=b.pnl[bonly].sum(),
        price_gain=price_gain,
        volume_gain=d[both].sum() - price_gain,
        no_saving=no_saving,
        adverse_below=b.pnl[b.price < 0.9].sum(),
        full_loss=((b.q >= size) & ~b.win).sum(),
        start=pd.to_datetime(p.m.ws.min(), unit="s", utc=True),
    )


def by_state(p, g):
    t = run(p, g, "again")
    j = t.initial_j.to_numpy()
    i = np.arange(len(j))
    ask = p.feat["ask"][i, j]
    strong = g["project_either"][i, j]
    rows = []
    for title, field, edges in [
        ("price", ask * 100, [90, 92, 94, 96, 98]),
        ("remaining", H - j, [3, 16, 31, 46, 60, 61]),
        ("confirmation", strong.astype(int), [0, 1, 2]),
    ]:
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            pack = t[(j >= 0) & (field >= lo) & (field < hi)]
            rows.append(dict(iv=p.iv, field=title, lo=lo, hi=hi, **stats(pack, 100)))
    return rows


def main():
    rows = []
    checks = []
    table = []
    for iv in (15, 60):
        for period in ("early", "late", "all"):
            p = build(iv, period=period)
            g = gates(p.feat)
            for baseline, rule in [("again", "wait_weak"), ("repeat", "weak_repeat")]:
                checks.extend(audit(p, g, period, s, baseline, rule) for s in (5, 100, 500, 1000))
            if period == "all":
                table += by_state(p, g)
            for key, tests in [
                ("start", [dict(h=h) for h in (15, 20, 30, 45, 60, 75, 90, 120, 180)]),
                ("pause", [dict(pause=k, delay=d) for k in (1, 2, 3, 5) for d in (1, 2, 3, 5)]),
                ("delay", [dict(delay=d) for d in (1, 2, 3, 5)]),
                ("scan", [dict(step=m, phase=k) for m in (2, 3, 5) for k in range(m)]),
                ("ack", [dict(ack=d) for d in (2, 5, 10)]),
            ]:
                rows += compare(p, g, period, [(v, MAIN) for v in tests], topic=key)
            if iv == 15:
                idx = p.m.rate.to_numpy() == 0.05
                if idx.any():
                    recent = Panel(
                        iv,
                        p.m[idx].reset_index(drop=True),
                        {k: v[idx] for k, v in p.feat.items()},
                        p.book[idx],
                    )
                    rows += compare(
                        recent,
                        gates(recent.feat),
                        period,
                        [(dict(size=s), MAIN) for s in (5, 100, 500, 1000)],
                        topic="rate05",
                    )
            del p, g
            for variant, kwargs in [
                ("lag2", dict(lag=2)),
                ("lag3", dict(lag=3)),
                ("proxy", dict(proxy=True)),
                ("98", dict(high=0.98)),
                ("99", dict(high=0.99)),
            ]:
                p = build(iv, period=period, **kwargs)
                rows += compare(p, gates(p.feat), period, [({}, MAIN)], topic=variant)
    pd.DataFrame(rows).to_csv(DEST / "stress.csv", index=False)
    pd.DataFrame(checks).to_csv(DEST / "paired.csv", index=False)
    pd.DataFrame(table).to_csv(DEST / "state.csv", index=False)


if __name__ == "__main__":
    main()
