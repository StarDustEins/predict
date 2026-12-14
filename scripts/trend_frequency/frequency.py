"""Offline BTC 15m and 1h policy search and replay. No exchange connections."""

import subprocess
import tempfile
from itertools import product
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/research/trend_frequency"
START = 1789257600
DAY = 86400
SPLIT = 60
FLOOR = {15: 10, 60: 4}
FEE = {15: 0.05, 60: 0.01}


def load(iv, development):
    where = f"iv={iv} AND ws {'<' if development else '>='} {START + SPLIT * DAY}"
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "x.csv"
        query = f"select * from '{DATA}/tape.parquet' where {where} order by ws,t"
        sql = f"COPY ({query}) to '{path}' (header)"
        subprocess.run(["duckdb", "-bail", "-c", sql], check=True)
        s = pd.read_csv(path)
    windows = pd.read_csv(DATA / "windows.csv")
    w = windows[(windows.iv == iv) & ((windows.ws < START + SPLIT * DAY) == development)].copy()
    assert not w.ws.duplicated().any() and not s.duplicated(["ws", "t"]).any()
    return w, s


def features(s, terminal=False):
    iv = int(s.iv.iloc[0])
    assert iv in FEE and (s.iv == iv).all()
    s = s.copy()
    sign = np.sign(s.distance)
    s["up"] = sign > 0
    s["z"] = s.distance.abs() / ((0.75 * s.rv + 0.25 * s.dv).clip(lower=2) * np.sqrt(iv - s.t / 60))
    if terminal:
        assert iv == 15
        # Variance of an arithmetic average of a local Brownian price over the last minute.
        remaining = (901 - s.t) / 60
        var = np.where(remaining >= 1, remaining - 2 / 3, remaining**3 / 3)
        sigma = (0.75 * s.rv + 0.25 * s.dv).clip(lower=2)
        # Allow for basis differences between the exchange and the oracle.
        s["z"] = s.distance.abs() / np.sqrt(sigma**2 * var + 2**2)
    s["fair"] = s.z.map(lambda z: 0.5 + 0.5 * erf(z / sqrt(2)))
    s["cap"] = np.minimum(s.ask + 0.02, 0.94)
    s["margin"] = s.fair - s.cap - FEE[iv] * s.cap * (1 - s.cap)
    s["book"] = (
        s.age.between(0, 5000)
        & (s.depth >= 5)
        & (s.bid > 0)
        & (s.ask > s.bid)
        & ((s.ask - s.bid) <= 0.030001)
        & s.pair_ask.between(0.999999, 1.030001)
    )
    s["safe"] = (s.r5.abs() <= 45) & (s.perp_flow * sign <= 0.22)
    s["distance_only"] = True
    s["momentum"] = (sign * s.r5 > 0) & (sign * s.p5 > 0)
    s["flow"] = (
        s.momentum & (sign * s.spot_flow > 0) & (sign * s.perp_flow > 0) & (sign * s.r15 > 0)
    )
    s["held"] = (s.prev >= 0.65) & (s.ask >= s.prev - 0.02)
    return s


def orders(s, rule, z, lo, edge, start):
    ok = (
        s.book
        & s.safe
        & s[rule]
        & (s.z >= z)
        & s.ask.between(lo, 0.94)
        & (s.margin >= edge)
        & (s.t >= start * s.iv * 60)
    )
    return s.loc[ok].drop_duplicates("ws")


def fill(o, w, iv, delay=2):
    assert not o.ws.duplicated().any()
    a = o[f"a{delay}"]
    q = o[f"q{delay}"]
    valid = (a > 0) & (a <= o.cap + 1e-8) & (q > 0)
    g = o.assign(px=a, qty=q.clip(upper=5))[valid].copy()
    g = g.merge(w[["ws", "won", "twap"]], on="ws", validate="one_to_one", how="left")
    assert not g.won.isna().any()
    g["win"] = g.up == g.won
    g["cost"] = g.qty * g.px * (1 + FEE[iv] * (1 - g.px))
    g["pnl"] = g.qty * g.win - g.cost
    return g.sort_values("ws")


def stats(g, days, offset):
    counts = np.bincount((g.ws.to_numpy() - START) // DAY - offset, minlength=days)
    assert len(counts) == days
    pnl = g.pnl.sum()
    day = np.bincount((g.ws.to_numpy() - START) // DAY - offset, weights=g.pnl, minlength=days)
    cum = g.pnl.cumsum()
    return dict(
        n=len(g),
        wins=int(g.win.sum()),
        wr=100 * g.win.mean(),
        active=int((counts > 0).sum()),
        daily=len(g) / days,
        day10=np.quantile(counts, 0.1),
        roll7=np.convolve(counts, np.ones(7), "valid").min() / 7,
        paid=g.cost.sum(),
        pnl=pnl,
        stress=pnl - 0.01 * g.qty.sum(),
        roi=100 * pnl / g.cost.sum() if len(g) else 0,
        dd=(cum.cummax().clip(lower=0) - cum).max(),
        best3out=pnl - np.sort(day)[-3:].sum(),
        streak=(~g.win).groupby(g.win.cumsum()).sum().max(),
        weak=min(day.reshape(3, -1).sum(axis=1)),
    )


def search(iv, terminal=False):
    w, x = load(iv, True)
    s = features(x, terminal)
    if iv == 15 and not terminal:
        s = s[s.t < 810]
    rows = []
    starts = [0.5, 2 / 3, 0.8] if terminal else [1 / 3, 0.5]
    for rule, z, lo, edge, start in product(
        ["distance_only", "momentum", "flow", "held"],
        [1, 1.25, 1.5],
        [0.70, 0.80],
        [0.0, 0.02],
        starts,
    ):
        params = dict(rule=rule, z=z, lo=lo, edge=edge, start=start)
        o = orders(s, **params)
        g = fill(o, w, iv)
        r = stats(g, SPLIT, 0)
        worst = min(fill(o, w, iv, d).pnl.sum() for d in (1, 2, 5))
        r.update(params, signals=len(o), worst=worst)
        rows.append(r)
    table = pd.DataFrame(rows)
    # Gross frequency cannot compensate for poor execution or an unprofitable third.
    table["frequent"] = (table.daily >= FLOOR[iv]) & (table.active >= 54)
    table["qualifies"] = (
        table.frequent
        & (table.wr >= 85)
        & (table.weak >= 0)
        & (table.worst > 0)
        & (table.stress > 0)
    )
    table["score"] = table[["worst", "stress"]].min(axis=1) - table.dd * 0.5
    table = table.sort_values(["qualifies", "frequent", "score", "wr"], ascending=False)
    prefix = "twap" if terminal else "grid"
    table.to_csv(DATA / f"{prefix}{iv}.csv", index=False)
    print(iv, "coverage", table.frequent.sum(), "qualifying", table.qualifies.sum())
    print(
        table[
            [
                "rule",
                "z",
                "lo",
                "edge",
                "start",
                "daily",
                "wr",
                "pnl",
                "weak",
                "stress",
                "dd",
                "worst",
                "score",
            ]
        ]
        .head(7)
        .round(2)
        .to_string(index=False)
    )
    print("best WR frequent")
    print(
        table[table.frequent]
        .nlargest(3, "wr")[
            [
                "rule",
                "z",
                "lo",
                "edge",
                "start",
                "daily",
                "wr",
                "pnl",
                "weak",
                "stress",
                "dd",
                "worst",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    for iv in (15, 60):
        search(iv)
    search(15, True)
