"""Attribute gains to lower cost, avoided fills, missed winners and new exposure."""

import argparse

import numpy as np
import pandas as pd

from .odds_path import split_market
from .pullback import DEST, anchors, decisions, execute, load, masks, paths
from .strategy import cost
from .stress import confidence


def paired(frame):
    base = frame[frame.rule == "now"][["ws", "qty", "price", "pnl", "limit_net"]]
    x = frame.merge(base, on="ws", suffixes=("", "0"), validate="many_to_one")
    iv = x.iv.iloc[0]
    q = np.minimum(x.qty, x.qty0)
    x["saved"] = q * (cost(iv, x.price0) - cost(iv, x.price))
    forgone = (x.qty0 - q) * (x.win - cost(iv, x.price0))
    x["missed"] = forgone.clip(lower=0)
    x["avoided"] = (-forgone).clip(lower=0)
    x["extra"] = (x.qty - q) * (x.win - cost(iv, x.price))
    x["delta"] = x.pnl - x.pnl0
    assert np.allclose(x.delta, x.saved - x.missed + x.avoided + x.extra)
    return x


def stats(t, span, ci):
    g = t[t.qty > 0]
    q = g.qty.sum()
    both = g[g.qty0 > 0]
    orders = t[t.offset >= 0]
    same = orders.dropna(subset=["initial_p", "p"])
    matched = g.dropna(subset=["initial_p", "p"])
    low, high = confidence(t.assign(pnl=t.delta), *span) if ci else (np.nan, np.nan)
    walk = np.r_[0, t.sort_values("ws").pnl.cumsum().to_numpy()]
    daily = t.groupby(t.ws // 86400).pnl.sum()
    return dict(
        anchors=len(t),
        orders=len(orders),
        fills=len(g),
        wins=int(g.win.sum()),
        hit=g.qty.dot(g.win) / q if q else np.nan,
        cost=g.cost.sum(),
        hurdle=g.cost.sum() / q if q else np.nan,
        net=t.pnl.sum(),
        delta=t.delta.sum(),
        low=low,
        high=high,
        roi=100 * g.pnl.sum() / g.cost.sum() if q else np.nan,
        dd=(np.maximum.accumulate(walk) - walk).max(),
        limit_net=t.limit_net.sum(),
        stress=t.pnl.sum() - 0.01 * q,
        strict=t.limit_net.sum() - 0.01 * q,
        no_best=t.pnl.sum() - daily.max(),
        stale=g.stale.sum(),
        partial=(g.qty < 5).sum(),
        matched=len(both),
        cheaper=(both.price < both.price0 - 1e-8).sum(),
        more=(both.price > both.price0 + 1e-8).sum(),
        skipped_wins=((t.qty == 0) & (t.qty0 > 0) & (t.win > 0)).sum(),
        skipped_losses=((t.qty == 0) & (t.qty0 > 0) & (t.win == 0)).sum(),
        gained=((t.qty > 0) & (t.qty0 == 0)).sum(),
        saved=t.saved.sum(),
        missed=t.missed.sum(),
        avoided=t.avoided.sum(),
        extra=t.extra.sum(),
        wait=orders.offset.median(),
        nprob=len(same),
        prior=same.initial_p.mean(),
        current=same.p.mean(),
        realized=orders.win.mean(),
        before_odds=(1 / cost(t.iv.iat[0], orders.anchor)).median(),
        after_odds=(1 / cost(t.iv.iat[0], orders.limit)).median(),
        matched_probability=matched.p.mean(),
        avg_price=g.price.mean(),
    )


def run(phase, refresh=False):
    report = []
    records = []
    for iv in (15, 60):
        m, g, s = load(iv, refresh)
        period = split_market(iv, m, phase)
        span = period.ws.min(), period.ws.max()
        plan = anchors(iv, m, g)
        for group, a in plan[plan.phase == phase].groupby("group"):
            p = paths(iv, g, s, a)
            decision = list(decisions(p, masks(p, iv=iv)))
            for delay in [1, 2, 3, 5, 8]:
                frame = pd.concat([execute(iv, g, m, a, p, d, delay) for d in decision])
                t = paired(frame)
                if delay == 2:
                    records.append(t)
                for rule, sub in t.groupby("rule"):
                    report.append(
                        dict(
                            iv=iv,
                            group=group,
                            rule=rule,
                            delay=delay,
                            **stats(sub, span, delay == 2),
                        )
                    )
    pd.concat(records).to_csv(
        DEST / f"{phase}_orders.csv.gz",
        index=False,
        compression={"method": "gzip", "compresslevel": 1},
    )
    summary = pd.DataFrame(report)
    summary.to_csv(DEST / f"{phase}.csv", index=False)
    cols = "iv group rule anchors orders fills wins net delta limit_net stress".split()
    print(summary[summary.delay == 2][cols].round(2).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("early", "late"))
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    run(args.phase, args.refresh)
