"""Post-hoc diagnostic: wait two seconds before the only attempt, retaining the first cap."""

import numpy as np
import pandas as pd

from .anchors import OUT
from .extension import FRESH
from .replay import match, samples, stats
from .slow import OUTPUT
from .strategy import project, signals


def confirm(ctx, ticks, order, lag):
    j = order["index"] + 2
    if len(ticks) != j + 1 or ticks[j, 0] < 10:
        return False
    p, risk, ok = project(ticks, max(2.0, 0.75 * ctx.rv + 0.25 * ctx.dv), lag, ctx.horizon)
    sign = 1 if order["up"] else -1
    d = sign * 1e4 * np.log(p * ctx.short / ctx.recent / ctx.strike)
    col = 3 if order["up"] else 6
    bid, ask, qty = ticks[j, col : col + 3]
    return bool(
        ok[j]
        and d[j] >= 1.5 * risk[j]
        and d[j] >= d[j - 12]
        and 0 <= ticks[j, 2] <= 3000
        and 0 < bid < ask < 1
        and ask - bid <= 0.020001
        and np.isfinite(qty)
        and qty >= 5
        and 0.999999 <= ticks[j, 4] + ticks[j, 7] <= 1.020001
    )


def run(fresh):
    dest = OUTPUT / ("new" if fresh else "history")
    records = []
    for ctx, ticks, won, cid in samples(FRESH if fresh else OUT):
        if ctx.horizon != 600:
            continue
        for lag in (1, 2, 3):
            order = signals(ctx, ticks, lag=lag).get("one_cent")
            if not order:
                continue
            ok = confirm(ctx, ticks[: order["index"] + 3], order, lag)
            for delay in (1, 2, 5, 8):
                original = match(ticks, 60, order, delay, won)
                if ok:
                    actual = match(ticks, 60, order, delay + 2, won)
                else:
                    actual = dict(pnl=0.0, win=original["win"], price=np.nan, qty=0.0, cost=0.0)
                records.append(
                    dict(
                        iv=60,
                        ws=ctx.ws,
                        cid=cid,
                        lag=lag,
                        delay=delay,
                        ok=ok,
                        original=original["pnl"],
                        **{k: v for k, v in actual.items() if k != "delay"},
                    )
                )
    t = pd.DataFrame(records)
    t.to_csv(dest / "confirm.csv", index=False)
    out = []
    for (lag, delay), g in t.groupby(["lag", "delay"]):
        lost = g[g.qty == 0].original
        out.append(
            dict(
                lag=lag,
                delay=delay,
                signals=len(g),
                confirmed=int(g.ok.sum()),
                prior=g.original.sum(),
                missed=lost.clip(lower=0).sum(),
                avoided=-lost.clip(upper=0).sum(),
                **stats(g),
            )
        )
    print(
        pd.DataFrame(out)[
            [
                "lag",
                "delay",
                "signals",
                "confirmed",
                "fills",
                "wins",
                "prior",
                "net",
                "missed",
                "avoided",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run(False)
    run(True)
