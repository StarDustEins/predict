"""Decompose a one-cent discount and verify shadow execution at recorded trigger times."""

import argparse
from dataclasses import asdict

import numpy as np
import pandas as pd

from .anchors import OUT
from .extension import FRESH
from .replay import samples, stats
from .shadow import Monitor
from .slow import OUTPUT
from .strategy import COLUMNS


def check_route(ctx, ticks, first, expected):
    # Replay the prefix, then run the incremental monitor from the recorded signal.
    monitor = Monitor(ctx.iv, ctx.ws, routes=True)
    monitor.context = ctx
    j = int(first["index"])
    monitor.rows[:j] = ticks[:j]
    monitor.last = int(ticks[j, 0]) + 1
    events = []
    for row in ticks[j : j + 6]:
        r = int(row[0])
        record = dict(zip(COLUMNS, row, strict=True))
        record.update(iv=ctx.iv, ws=ctx.ws, ts=ctx.ws + ctx.iv * 60 - r)
        if r == ctx.horizon:
            record["context"] = {
                k: v for k, v in asdict(ctx).items() if k not in ("iv", "ws", "horizon")
            }
        events.extend(monitor.observe(record))
    names = ("save",) if ctx.iv == 15 else ("one_cent", "checked_retry")
    fills = [x for x in events if x["event"] == "simulation" and x["rule"] in names]
    assert fills and np.isclose(sum(f["qty"] for f in fills), expected["qty"])
    assert np.isclose(sum(f["cost"] for f in fills), expected["cost"])
    return len(fills) > 1


def run(fresh=False):
    folder = FRESH if fresh else OUT
    dest = OUTPUT / ("new" if fresh else "history")
    orders = pd.read_csv(dest / "attempts.csv.gz")
    orders = orders.query("rule=='one_cent' and delay==2 and lag==1 and cadence==1")
    lookup = orders.set_index(["iv", "h", "ws"]).to_dict("index")
    execution = pd.read_csv(dest / "execution.csv.gz").query(
        "lag==1 and route in ['original','save','checked']"
    )
    audit = execution.set_index(["cid", "route"]).to_dict("index")
    rows = []
    checked = 0
    retries = 0
    for ctx, ticks, _, cid in samples(folder):
        if ctx.iv == 60 and ctx.horizon == 180:
            continue
        if (cid, "original") in audit:
            name = "save" if ctx.iv == 15 else "checked"
            retries += check_route(ctx, ticks, audit[cid, "original"], audit[cid, name])
            checked += 1
        order = lookup.get((ctx.iv, ctx.horizon, ctx.ws))
        if order is None:
            continue
        j = int(order["index"])
        col = 3 if order["up"] else 6
        change = ticks[j, col] - ticks[j - 10, col]
        kind = "unknown" if not np.isfinite(change) else ("bid_down" if change < 0 else "bid_held")
        rows.append(dict(iv=ctx.iv, ws=ctx.ws, bid=change, kind=kind, **order))
    print("checked", checked, "retry attempts", retries)
    df = pd.DataFrame(rows)
    df.to_csv(dest / "attribution.csv", index=False)
    if len(df):
        print(
            pd.DataFrame(
                [dict(iv=iv, kind=kind, **stats(t)) for (iv, kind), t in df.groupby(["iv", "kind"])]
            )
            .round(3)
            .to_string(index=False)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true")
    run(parser.parse_args().fresh)
