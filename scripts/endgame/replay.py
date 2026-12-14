"""Replay fixed BTC endgame rules against one-second L1 snapshots, without submitting orders."""

import json

import numpy as np
import pandas as pd

from .anchors import OUT, SOURCE, slug
from .strategy import COLUMNS, WARMUP, Context, signals, simulate

DAY = 86400
END = 1797033600
SPLIT = {15: END - 30 * DAY, 60: END - 12 * DAY}


def markets(folder=OUT):
    table = pd.read_csv(folder / "windows.csv").merge(
        pd.read_csv(folder / "context.csv"), on=["iv", "ws"], validate="one_to_many"
    )
    cache = json.loads((folder / "anchors.json").read_text())
    available = {}
    for row in table.itertuples():
        iv, ws = row.iv, row.ws
        target = cache.get(slug(iv, ws), {})
        short = cache.get(
            slug(15, ws + 2700) if row.horizon == 600 else slug(5, ws + iv * 60 - 300), {}
        )
        if target.get("source") != SOURCE or short.get("source") != SOURCE:
            continue
        if not target.get("strike") or not short.get("strike") or target.get("cid") != row.cid:
            continue
        # Audit only. A missing or different closing value must never select a trade.
        final = target.get("final")
        if final is not None and (final >= target["strike"]) != row.won:
            print("official winner discrepancy", row.cid)
        ctx = Context(
            iv,
            ws,
            row.proxy,
            row.recent,
            target["strike"],
            short["strike"],
            row.rv,
            row.dv,
            row.horizon,
        )
        available[iv, ws, row.horizon] = ctx, row.won, row.cid
    return available


def tape(folder=OUT):
    # Preserve missing seconds as NaNs. Never shift later fills forward over gaps.
    tail = pd.DataFrame()
    for chunk in pd.read_csv(folder / "ticks.csv.gz", chunksize=150000):
        frame = pd.concat([tail, chunk], ignore_index=True)
        last = (frame.iv.iloc[-1], frame.ws.iloc[-1])
        mask = (frame.iv == last[0]) & (frame.ws == last[1])
        tail = frame.loc[mask]
        yield from grids(frame.loc[~mask])
    yield from grids(tail)


def grids(frame):
    if frame.empty:
        return
    a = frame[["iv", "ws", *COLUMNS]].to_numpy(float)
    splits = np.flatnonzero(np.any(a[:-1, :2] != a[1:, :2], axis=1)) + 1
    for m in np.split(a, splits):
        key = int(m[0, 0]), int(m[0, 1])
        ticks = m[:, 2:]
        start = (600 if key[0] == 60 else 180) + WARMUP
        if len(ticks) != start:
            grid = np.full((start, len(COLUMNS)), np.nan)
            grid[:, 0] = np.arange(start, 0, -1)
            grid[start - ticks[:, 0].astype(int)] = ticks
            ticks = grid
        yield key, ticks


def match(ticks, iv, order, delay, won):
    j = order["index"] + delay
    if j >= len(ticks) or ticks[j, 0] != order["remaining"] - delay:
        raise ValueError("missing arrival timestamp")
    fill = simulate(ticks[j], iv, order)
    win = order["up"] == won
    return dict(delay=delay, **fill, win=win, pnl=fill["qty"] * win - fill["cost"])


def stats(trades):
    fills = trades[trades.qty > 0]
    equity = np.r_[0.0, fills.pnl.cumsum()]
    return dict(
        attempts=len(trades),
        fills=len(fills),
        wins=int(fills.win.sum()),
        partial=int((fills.qty < 5).sum()),
        price=fills.price.mean(),
        cost=fills.cost.sum(),
        net=fills.pnl.sum(),
        roi=100 * fills.pnl.sum() / fills.cost.sum() if len(fills) else np.nan,
        dd=(np.maximum.accumulate(equity) - equity).max(),
        stress=fills.pnl.sum() - 0.01 * fills.qty.sum(),
        early=fills.loc[fills.ws < SPLIT[trades.iv.iloc[0]], "pnl"].sum(),
        late=fills.loc[fills.ws >= SPLIT[trades.iv.iloc[0]], "pnl"].sum(),
    )


def samples(folder=OUT):
    available = markets(folder)
    for (iv, ws), grid in tape(folder):
        for horizon in (180, 600) if iv == 60 else (180,):
            key = iv, ws, horizon
            if key not in available:
                continue
            ctx, won, cid = available[key]
            if np.isfinite([ctx.proxy, ctx.recent, ctx.rv, ctx.dv]).all():
                yield ctx, grid[-(horizon + WARMUP) :], won, cid


def run():
    records = []
    coverage = []
    for ctx, ticks, won, cid in samples():
        coverage.append((ctx.iv, ctx.horizon, ctx.ws))
        attempts = signals(ctx, ticks)
        for name, order in attempts.items():
            for delay in (1, 2, 5):
                records.append(
                    dict(
                        iv=ctx.iv,
                        horizon=ctx.horizon,
                        ws=ctx.ws,
                        cid=cid,
                        rule=name,
                        **order,
                        **match(ticks, ctx.iv, order, delay, won),
                    )
                )
    windows = pd.DataFrame(coverage, columns=["iv", "horizon", "ws"])
    windows.to_csv(OUT / "coverage.csv", index=False)
    print(windows.groupby(["iv", "horizon"]).ws.agg(["size", "min", "max"]))
    trades = pd.DataFrame(records).sort_values(["iv", "horizon", "ws", "rule", "delay"])
    trades.to_csv(OUT / "orders.csv", index=False)
    summary = pd.DataFrame(
        [
            dict(iv=iv, horizon=horizon, rule=rule, delay=delay, **stats(t))
            for (iv, horizon, rule, delay), t in trades.groupby(["iv", "horizon", "rule", "delay"])
        ]
    )
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary[summary.delay == 2].round(3).to_string(index=False))


if __name__ == "__main__":
    run()
