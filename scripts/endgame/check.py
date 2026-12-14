"""Check archived prefix decisions and same-expiry overlap for the two shadow candidates."""

import json
from dataclasses import asdict

import numpy as np
import pandas as pd

from .anchors import OUT
from .replay import DAY, samples
from .shadow import WATCH
from .strategy import COLUMNS, cost, signals, simulate
from .stress import confidence

PICK = {15: "steady", 60: "one_cent"}


def example(ctx, ticks):
    context = asdict(ctx)
    for k in ("iv", "ws", "horizon"):
        del context[k]
    with (OUT / f"example{ctx.iv}.jsonl").open("w") as f:
        for row in ticks:
            data = {k: v if np.isfinite(v) else None for k, v in zip(COLUMNS, row, strict=True)}
            r = int(data.pop("r"))
            data.update(iv=ctx.iv, ws=ctx.ws, ts=ctx.ws + ctx.iv * 60 - r)
            if r == ctx.horizon:
                data["context"] = context
            print(json.dumps(data, allow_nan=False), file=f)


def verify():
    orders = pd.read_csv(OUT / "orders.csv")
    orders = orders[(orders.delay == 2) & ((orders.iv == 15) | (orders.horizon == 600))]
    watched = orders[orders.apply(lambda x: x.rule in WATCH[x.iv], axis=1)]
    by_window = {(iv, ws): part for (iv, ws), part in watched.groupby(["iv", "ws"])}
    checked = 0
    examples = set()
    for ctx, ticks, _, _cid in samples():
        iv = ctx.iv
        if iv == 60 and ctx.horizon == 180:
            continue
        known = by_window.pop((iv, ctx.ws), None)
        if known is None:
            continue
        for order in known.itertuples(index=False):
            j = order.index
            prefix = signals(ctx, ticks[: j + 1])
            assert order.rule not in signals(ctx, ticks[:j])
            decision = prefix[order.rule]
            assert decision["up"] == order.up and decision["ask"] == order.ask
            assert decision["remaining"] == order.remaining
            fill = simulate(ticks[j + 2], iv, decision)
            assert np.isclose(fill["qty"], order.qty) and np.isclose(fill["cost"], order.cost)
            if iv not in examples and order.rule == PICK[iv] and order.qty > 0:
                example(ctx, ticks)
                examples.add(iv)
            checked += 1
    assert not by_window
    print("Verified recorded first signals and fills", checked)
    chosen = orders[orders.rule == orders.iv.map(PICK)].copy()
    chosen["end"] = chosen.ws + chosen.iv * 60
    filled = chosen[chosen.qty > 0]
    print("Direction and month by UTC open")
    month = pd.to_datetime(filled.ws, unit="s", utc=True).dt.month
    print(filled.groupby(["iv", month.rename("month")]).pnl.agg(["size", "sum"]).round(3))
    print(filled.groupby(["iv", "up"]).pnl.agg(["size", "sum"]).round(3))
    coverage = pd.read_csv(OUT / "coverage.csv")
    for iv, t in filled.groupby("iv"):
        ws = coverage.loc[coverage.iv == iv, "ws"]
        a = chosen[chosen.iv == iv]
        misses = a[(a.qty == 0) & (~a.win)]
        other = orders[(orders.iv == iv) & (orders.rule == "no_dip")]
        diff = (
            a.set_index("ws").pnl.subtract(other.set_index("ws").pnl, fill_value=0.0).reset_index()
        )
        print("vs direct", iv, diff.pnl.sum(), confidence(diff, ws.min(), ws.max()))
        print(
            "missed losses", len(misses), "if filled", t.pnl.sum() - 5 * cost(iv, misses.ask).sum()
        )
        print(
            iv,
            "daily frequency across calendar span",
            len(t) / (1 + ws.max() // DAY - ws.min() // DAY),
            "median remaining",
            t.remaining.median(),
            "break-even",
            t.cost.sum() / t.qty.sum(),
            "share win",
            (t.qty * t.win).sum() / t.qty.sum(),
        )
    overlap = filled[filled.duplicated("end", keep=False)]
    print(
        "Shared expiries",
        overlap.end.nunique(),
        "same side",
        sum(overlap.groupby("end").up.nunique() == 1),
        "max shared cost",
        overlap.groupby("end").cost.sum().max(),
    )
    chosen.to_csv(OUT / "candidates.csv", index=False)


if __name__ == "__main__":
    verify()
