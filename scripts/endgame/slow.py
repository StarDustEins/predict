"""Evaluate sparse polling, execution costs and persistent price leads on fixed BTC windows."""

import argparse

import numpy as np
import pandas as pd

from .anchors import OUT
from .extension import CUTOFF, FRESH
from .replay import match, samples, stats
from .strategy import cost, signals
from .stress import confidence

TIMING = [(1, 1), (2, 1), (3, 1), (1, 5), (1, 10), (3, 5)]
DELAYS = (1, 2, 5, 8)
OUTPUT = OUT / "slow"


def attempts(ctx, ticks, won):
    for lag, cadence in TIMING:
        orders = signals(ctx, ticks, lag=lag, cadence=cadence, research=True)
        for name, order in orders.items():
            if ctx.iv == 60 and ctx.horizon == 180 and (lag, cadence) != (1, 1):
                continue
            if name in ("steady", "one_cent", "direct") and (lag, cadence) != (1, 1):
                continue
            for delay in DELAYS:
                f = match(ticks, ctx.iv, order, delay, won)
                yield dict(
                    iv=ctx.iv,
                    ws=ctx.ws,
                    h=ctx.horizon,
                    rule=name,
                    lag=lag,
                    cadence=cadence,
                    **order,
                    **f,
                )


def summarize(t, span):
    metrics = stats(t)
    filled = t[t.qty > 0]
    gross = ((filled.win - filled.price) * filled.qty).sum()
    iv = t.iv.iloc[0]
    # Limit-only accounting leaves the attempt and its quantity unchanged.
    limit_net = ((filled.win - cost(iv, filled.ask)) * filled.qty).sum()
    low, high = confidence(t, *span)
    return dict(
        **metrics,
        gross=gross,
        fee=gross - metrics["net"],
        limit_net=limit_net,
        low=low,
        high=high,
        shares=filled.qty.sum(),
    )


def run(fresh):
    folder = FRESH if fresh else OUT
    dest = OUTPUT / ("new" if fresh else "history")
    dest.mkdir(exist_ok=True, parents=True)
    records = []
    paths = []
    for ctx, ticks, won, cid in samples(folder):
        if fresh != (ctx.ws >= CUTOFF):
            raise ValueError("sample overlap")
        paths.append(dict(iv=ctx.iv, h=ctx.horizon, ws=ctx.ws, cid=cid))
        records.extend(attempts(ctx, ticks, won))
    coverage = pd.DataFrame(paths)
    coverage.to_csv(dest / "coverage.csv", index=False)
    spans = coverage.groupby(["iv", "h"]).ws.agg(["min", "max", "size"])
    print(spans)
    trades = pd.DataFrame(records)
    trades.to_csv(
        dest / "attempts.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 1}
    )
    keys = ["iv", "h", "rule", "lag", "cadence", "delay"]
    summary = pd.DataFrame(
        [
            dict(**dict(zip(keys, key, strict=True)), **summarize(t, spans.loc[key[:2]].values[:2]))
            for key, t in trades.groupby(keys)
        ]
    )
    summary.to_csv(dest / "summary.csv", index=False)
    print(summary.query("lag==1 and cadence==1 and delay==2").round(3).to_string(index=False))
    base = trades.query("lag==1 and cadence==1 and delay==2 and rule=='base'").copy()
    for c, threshold in [("noise", 0.04), ("floor", 1.0)]:
        base["group"] = np.select(
            [base[c].isna(), base[c] <= threshold + 1e-9], ["missing", "low"], "high"
        )
        table = pd.DataFrame(
            [
                dict(iv=iv, h=h, group=g, **stats(t))
                for (iv, h, g), t in base.groupby(["iv", "h", "group"])
            ]
        )
        table.to_csv(dest / f"{c}.csv", index=False)
        print(c, table.round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true")
    run(parser.parse_args().fresh)
