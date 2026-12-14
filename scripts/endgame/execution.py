"""Match price and timing counterfactuals on the same decisions, including unfilled attempts."""

import argparse

import pandas as pd

from .anchors import OUT
from .extension import CUTOFF, FRESH
from .replay import match, samples, stats
from .slow import OUTPUT
from .strategy import cost, retry_allowed, signals
from .stress import confidence


def routes(ticks, ctx, order, won, lag=1):
    iv = ctx.iv
    price = order["ask"]
    path = [match(ticks, iv, order, d, won) for d in range(1, 9)]
    yield "original", path[1]
    for name, limit in [("save", price - 0.01), ("cross", min(price + 0.01, 0.95))]:
        yield name, match(ticks, iv, dict(order, ask=limit), 2, won)
    # Assuming a terminal miss at +2s, decide at +3s and retry once at the original limit.
    # Any partial first fill ends the attempt, even if capacity remains.
    yield "retry", path[1] if path[1]["qty"] else path[4]
    allowed = not path[1]["qty"] and retry_allowed(ctx, ticks[: order["index"] + 4], order, lag)
    yield "checked", path[4] if allowed else path[1]
    for f in path:
        yield "delay", f


def evaluate(fresh=False):
    folder = FRESH if fresh else OUT
    dest = OUTPUT / ("new" if fresh else "history")
    dest.mkdir(exist_ok=True, parents=True)
    records = []
    spans = {}
    for ctx, ticks, won, cid in samples(folder):
        if ctx.horizon == 180 and ctx.iv == 60:
            continue
        if fresh != (ctx.ws >= CUTOFF):
            raise ValueError("sample overlap")
        spans.setdefault(ctx.iv, [ctx.ws, ctx.ws])[1] = ctx.ws
        for lag in (1, 2, 3):
            order = signals(ctx, ticks, lag=lag, research=True).get("base")
            if not order:
                continue
            for route, f in routes(ticks, ctx, order, won, lag):
                records.append(
                    dict(iv=ctx.iv, ws=ctx.ws, cid=cid, lag=lag, route=route, **order, **f)
                )
    trades = pd.DataFrame(records)
    trades.to_csv(dest / "execution.csv.gz", index=False)
    summary = []
    for iv, t in trades.groupby("iv"):
        for name, branch in (
            [("base", t), ("first_surge", t[t.floor < 1])] if iv == 15 else [("base", t)]
        ):
            for lag, u in branch.groupby("lag"):
                direct = u[u.route == "original"].set_index("ws").pnl
                for route, group in u[u.route != "delay"].groupby("route"):
                    result = stats(group)
                    diff = group[["ws", "pnl"]].copy()
                    diff["pnl"] -= diff.ws.map(direct)
                    low, high = confidence(diff, *spans[iv])
                    summary.append(
                        dict(
                            iv=iv,
                            rule=name,
                            lag=lag,
                            route=route,
                            **result,
                            delta=diff.pnl.sum(),
                            low=low,
                            high=high,
                        )
                    )
                delays = u[u.route == "delay"]
                by_ws = delays.groupby("ws")
                print(
                    iv,
                    name,
                    lag,
                    "all eight",
                    int((by_ws.qty.min() > 0).sum()),
                    "uniform",
                    round(delays.pnl.sum() / 8, 3),
                    "min per order",
                    round(by_ws.pnl.min().sum(), 3),
                    "fixed",
                    delays.groupby("delay").pnl.sum().round(2).tolist(),
                )
                discounted = delays[delays.price <= delays.ask - 0.01 + 1e-9]
                print(
                    "discount 1-8",
                    discounted.groupby("delay").pnl.sum().round(2).to_dict(),
                    "uniform",
                    round(discounted.pnl.sum() / 8, 3),
                )
                limit = delays.qty * (delays.win - cost(iv, delays.ask))
                print("uniform at limit", round(limit.sum() / 8, 3))
    out = pd.DataFrame(summary)
    out.to_csv(dest / "routes.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true")
    evaluate(parser.parse_args().fresh)
