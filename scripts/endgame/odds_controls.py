"""Match market states and attribute incremental P&L vs. a prior first-attempt strategy."""

import numpy as np
import pandas as pd

from .anchors import OUT
from .odds_pair import DEST, listings
from .odds_path import EPS, archive, cost, signals, split_market
from .odds_validate import PICKS
from .stress import confidence


def controls(iv, grid, m, s, up):
    # For each actual signal use other markets at the exact same elapsed second.
    # This estimates a historical association, not an alternative executable policy.
    s = s[s.up == up].reset_index(drop=True)
    if s.empty:
        return pd.DataFrame()
    elapsed = np.unique(s.t)
    cols = np.searchsorted(elapsed, s.t)
    cols_now = np.arange(len(elapsed)) * 31 + 30
    arr = grid[:, (elapsed[:, None] + np.arange(-30, 1)).ravel()]
    # Bound temporary memory when validating many different elapsed seconds.
    valid, kinds, fields = signals(iv, arr, up)
    ask, bid, depth, a, z, prob, dz, diff, dbid = fields
    output = []
    for row, col in zip(s.itertuples(), cols, strict=True):
        t = cols_now[col]
        valid_time = valid[:, t]
        sigma = m.sigma.values
        use = (
            valid_time
            & (m.ws.values != row.ws)
            & (abs(ask[:, t] - row.ask) <= 0.03 + EPS)
            & (sigma >= row.sigma / 1.5)
            & (sigma <= row.sigma * 1.5)
        )
        same = kinds[row.kind][:, t]
        if row.strategy == "flip":
            same = same & (z[:, t] - dz[:, t] <= 0) & (ask[:, t] < 0.80)
        if row.strategy == "recover80":
            same = same & (ask[:, t] >= 0.8)
        use = use & ~same
        if not use.any():
            continue
        px = ask[use, t]
        fills = grid[use, row.t + 2]
        delayed = fills[:, 2 if up else 5]
        q = fills[:, 3 if up else 6]
        q = np.where((delayed > 0) & (delayed <= px + EPS) & (q > 0), np.minimum(q, 5), 0)
        win = m.won.values[use] == up
        charge = cost(iv, np.where(q > 0, delayed, 0))
        output.append(
            dict(
                ws=row.ws,
                iv=iv,
                strategy=row.strategy,
                n=int(use.sum()),
                signal_win=row.win,
                ref_win=win.mean(),
                ask=row.ask,
                ref_ask=px.mean(),
                pnl=row.pnl,
                ref_pnl=(q * (win - charge)).mean(),
                before=row.old_odds,
                now=row.odds,
                old_p=row.old_p,
                prob=row.prob,
            )
        )
    return pd.DataFrame(output)


def old_signals():
    chunks = []
    for sub in ("history", "new"):
        for table in pd.read_csv(OUT / "slow" / sub / "attempts.csv.gz", chunksize=100000):
            mask = (
                (table.rule == "base")
                & (table.lag == 1)
                & (table.cadence == 1)
                & (table.delay == 2)
                & ((table.iv == 15) | (table.h == 600))
            )
            chunks.append(table[mask])
    return pd.concat(chunks)


def compare(iv, m, old, plan, name):
    g = m[["ws"]].merge(
        old[old.iv == iv][["ws", "pnl", "remaining", "qty"]], on="ws", how="left", validate="1:1"
    )
    g = g.merge(
        plan[["ws", "pnl", "r", "qty"]],
        on="ws",
        how="left",
        suffixes=("_old", "_new"),
        validate="1:1",
    )
    first = g.r.notna() & ((g.r > g.remaining) | g.remaining.isna())
    overlap = g.r.notna() & g.remaining.notna()
    g["pnl"] = np.where(first, g.pnl_new - g.pnl_old.fillna(0), 0)
    lo, hi = confidence(g, g.ws.min(), g.ws.max())
    return dict(
        iv=iv,
        name=name,
        common=int(overlap.sum()),
        extra=int((first & ~overlap).sum()),
        new_first=int((first & overlap).sum()),
        extra_pnl=g.pnl_new[first & ~overlap].sum(),
        old=g.pnl_old.sum(),
        new=g.pnl_new.sum(),
        combined=g.pnl_old.sum() + g.pnl.sum(),
        delta=g.pnl.sum(),
        lo=lo,
        hi=hi,
    )


def main():
    orders = pd.read_csv(DEST / "orders.csv")
    old = old_signals()
    comparisons = []
    matched = []
    for iv, m in listings().groupby("iv"):
        m = m.sort_values("ws").reset_index(drop=True)
        sub = split_market(iv, m, "late")
        grid = archive(iv, m, False)[-len(sub) :]
        phase = orders[(orders.iv == iv) & (orders.delay == 2) & orders.ws.isin(sub.ws)].copy()
        for name in PICKS[iv]:
            a = phase[phase.strategy == name]
            comparisons.append(compare(iv, sub, old, a, name))
        # Limit the number of elapsed seconds processed in a single block.
        for up in [True, False]:
            for j in range(0, len(phase), 40):
                matched.append(controls(iv, grid, sub, phase.iloc[j : j + 40], up))
    c = pd.DataFrame(comparisons)
    c.to_csv(DEST / "increment.csv", index=False)
    print(c.round(2).to_string(index=False))
    p = pd.concat(matched)
    p.to_csv(DEST / "controls.csv", index=False)
    print(
        p.groupby("strategy")
        .agg(
            samples=("ws", "size"),
            matches=("n", "median"),
            win=("signal_win", "mean"),
            ref_win=("ref_win", "mean"),
            ask=("ask", "mean"),
            ref_ask=("ref_ask", "mean"),
            net=("pnl", "sum"),
            ref_net=("ref_pnl", "sum"),
        )
        .round(4)
    )


if __name__ == "__main__":
    main()
