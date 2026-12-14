"""Causal historical path overlays on frozen signals. No network or trading access."""

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from frequency import DATA, DAY, SPLIT, START

OUT = DATA / "history"
STATES = ["--", "-+", "+-", "++"]
PAIRS = {"history": ("older", "recent"), "turn": ("recent", "intra")}
# At most one state may be excluded. These are research decisions, not risk controls.
MIN_RETENTION = 0.80


def enrich(iv):
    """Only completed candles. Slices exclude the entire decision second."""
    bars = DATA.parent / "historical_tape_90d"
    w = iv * 60
    look = 60 if iv == 15 else 300
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "signals.csv"
        sql = f"""
        create temp table marks as
            select close_ms//1000 as stamp, close as price
            from '{bars}/spot_1m.parquet' where symbol='BTC';
        create temp table seconds as
            select (ts_ms+1)//1000 as stamp, btc_mid as price
            from '{bars}/spot_1s.parquet';
        copy (
        with signals as (
            select ws, t::bigint as t, up, if(up,1,-1) as side
            from '{DATA}/opportunities_{iv}.csv' where t is not null
        )
        select s.ws,
            s.side*1e4*ln(b.price/a.price) as older,
            s.side*1e4*ln(c.price/b.price) as recent,
            s.side*1e4*ln(e.price/d.price) as intra,
            s.side*1e4*ln(d.price/c.price) as early,
            e.stamp as last_price_at
        from signals s
        join marks a on a.stamp=s.ws-{4 * w}
        join marks b on b.stamp=s.ws-{w}
        join marks c on c.stamp=s.ws
        join seconds d on d.stamp=s.ws+s.t-1-{look}
        join seconds e on e.stamp=s.ws+s.t-1
        ) to '{out}' (header);
        """
        subprocess.run(["duckdb", "-bail", "-c", sql], check=True)
        hist = pd.read_csv(out)
    x = pd.read_csv(DATA / f"opportunities_{iv}.csv")
    x = x[[c for c in x if not c.startswith("probe_")]].sort_values("ws")
    x = x.merge(hist, on="ws", how="left", validate="one_to_one")
    assert (x.t.notna() == x.older.notna()).all()
    s = x[x.t.notna()]
    assert (s.last_price_at == s.ws + s.t - 1).all()
    assert (s.t > look + 1).all()
    assert (x.day == (x.ws - START) // DAY).all()
    assert (x.pnl.notna() == x.stage.eq("filled")).all()
    for key, (a, b) in PAIRS.items():
        x[key] = classify(x[a], x[b])
    return x


def classify(a, b):
    def sign(x):
        return pd.Series(np.select([x > 0, x < 0], ["+", "-"], "0"), index=x.index)

    return (sign(a) + sign(b)).where(a.notna() & b.notna(), "")


def metrics(x, keep=None):
    selected = x if keep is None else x.loc[keep]
    trades = selected[selected.pnl.notna()]
    cost = trades.cost.sum()
    pnl = trades.pnl.sum()
    cum = np.r_[0, trades.pnl.cumsum().to_numpy()]
    return dict(
        windows=len(x),
        signals=selected.t.count(),
        n=len(trades),
        wins=int(trades.win.sum()),
        rate=100 * len(trades) / len(x) if len(x) else np.nan,
        wr=100 * trades.win.mean() if len(trades) else np.nan,
        ask=trades.ask.mean(),
        pnl=pnl,
        cost=cost,
        roi=100 * pnl / cost if cost else np.nan,
        dd=(np.maximum.accumulate(cum) - cum).max(),
    )


def fit(train):
    """Select using the first 60 days only. Keep all unless a state loses in both halves."""
    assert train.day.max() < SPLIT
    base = metrics(train)
    candidates = []
    for pair in PAIRS:
        for state in STATES:
            drop = train[pair].eq(state)
            m = metrics(train, ~drop)
            if (
                m["n"] >= base["n"] * MIN_RETENTION
                and m["signals"] >= base["signals"] * MIN_RETENTION
                and m["wr"] > base["wr"]
                and m["roi"] > base["roi"]
                and all(
                    train.loc[drop & train.day.between(i, i + 29), "pnl"].sum() < 0 for i in (0, 30)
                )
            ):
                candidates.append((m["pnl"], pair, state))
    return max(candidates)[1:] if candidates else None


def main():
    OUT.mkdir(exist_ok=True)
    states = []
    for iv in (15, 60):
        x = enrich(iv)
        x.to_csv(OUT / f"path_{iv}.csv", index=False)
        rule = fit(x[x.day < SPLIT])
        print(iv, "train selection", rule)
        for lo in (0, 30, 60):
            y = x[x.day.between(lo, lo + 29)]
            for pair in PAIRS:
                for state in STATES:
                    states.append(
                        dict(
                            iv=iv, first=lo, pair=pair, state=state, **metrics(y[y[pair].eq(state)])
                        )
                    )
    z = pd.DataFrame(states)
    z.to_csv(OUT / "states.csv", index=False)
    print(
        z.pivot(index=["iv", "pair", "state"], columns="first", values=["n", "wr", "ask", "pnl"])
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
