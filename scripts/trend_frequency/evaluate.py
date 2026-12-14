"""Fixed development winners and pre-specified frequency controls. One decision per window."""

import numpy as np
import pandas as pd
from frequency import DATA, DAY, SPLIT, START, features, fill, load, stats


def stages(s, iv, control=False):
    if iv == 15:
        clock = (s.t >= 150) & (s.t < (600 if control else 480))
        trend = s.momentum & s.rv.between(2, 10)
        if not control:
            trend = trend & (s.r30 * s.distance > 0)
        lo = 0.8
        z = 1
    elif iv == 60:
        clock = (s.t >= 1200) & (s.t < 3510)
        trend = s.distance_only if control else s.flow
        lo = 0.7 if control else 0.8
        z = 1.5 if control else 1
    else:
        raise ValueError(iv)
    return [
        ("clock", clock),
        ("book", s.book),
        ("risk", s.safe),
        ("trend", trend),
        ("lead", s.z >= z),
        ("price", s.ask.between(lo, 0.94)),
        ("margin", s.margin >= 0),
    ]


def policy(s, w, iv, control=False):
    ledger = w.copy()
    ledger["stage"] = "no_tape"
    keep = np.ones(len(s), dtype=bool)
    for name, gate in stages(s, iv, control):
        keep &= gate.to_numpy()
        ledger.loc[ledger.ws.isin(s.ws[keep].unique()), "stage"] = name
    o = s[keep].drop_duplicates("ws")
    ledger = ledger.merge(
        o[["ws", "t", "up", "ask", "cap", "z", "age"]], on="ws", how="left", validate="one_to_one"
    )
    return o, ledger


def baseline(iv, development, w):
    if iv == 60:
        prefix = "train" if development else "test"
        return pd.read_csv(DATA.parent / f"trend_v1/pressure_{prefix}.csv").rename(
            columns={"shares": "qty"}
        )
    s = pd.read_csv(DATA.parent / "horizons_1544/signal.csv")
    o = s[
        (s.iv == 15)
        & (s.lag == 0)
        & s.age.between(0, 1000)
        & (s.b0 < s.a0)
        & s.sigma.between(6, 10)
        & s.ws.isin(w.ws)
    ].copy()
    o["up"] = o.up.astype(bool)
    return fill(o, w, iv)


def daily(g, n, offset):
    return np.bincount((g.ws.to_numpy() - START) // DAY - offset, weights=g.pnl, minlength=n)


def ci(x):
    rng = np.random.default_rng(1220)
    samples = x.reshape(-1, 3).sum(axis=1)
    sim = rng.choice(samples, (10000, len(samples))).sum(axis=1)
    return np.quantile(sim, [0.025, 0.975]).round(2)


def evaluate(iv, development):
    w, x = load(iv, development)
    n, offset = (SPLIT, 0) if development else (90 - SPLIT, SPLIT)
    part = "development" if development else "test"
    s = features(x)
    old = baseline(iv, development, w)
    rows = [
        dict(
            iv=iv,
            period=part,
            policy="V1" if iv == 60 else "ConvexRevV2",
            delay=2,
            windows=len(w),
            **stats(old, n, offset),
        )
    ]
    for control in (False, True):
        name = "control" if control else "primary"
        o, ledger = policy(s, w, iv, control)
        for d in (1, 2, 5):
            g = fill(o, w, iv, d)
            v = daily(g, n, offset)
            low, high = ci(v)
            delta_low, delta_high = ci(v - daily(old, n, offset))
            r = dict(
                iv=iv,
                period=part,
                policy=name,
                delay=d,
                windows=len(w),
                signals=len(o),
                **stats(g, n, offset),
                ci_low=low,
                ci_high=high,
                delta_low=delta_low,
                delta_high=delta_high,
            )
            rows.append(r)
            if d == 2:
                ledger = ledger.merge(
                    g[["ws", "px", "qty", "cost", "pnl", "win"]],
                    on="ws",
                    how="left",
                    validate="one_to_one",
                )
                ledger.loc[ledger.stage.eq("margin"), "stage"] = "missed"
                ledger.loc[ledger.pnl.notna(), "stage"] = "filled"
                ledger.to_csv(DATA / f"{name}_{iv}_{part}.csv", index=False)
    return rows


def main():
    rows = []
    for iv in (15, 60):
        for development in (True, False):
            rows.extend(evaluate(iv, development))
    t = pd.DataFrame(rows)
    t.to_csv(DATA / "summary.csv", index=False)
    print(
        t.loc[
            t.delay.eq(2),
            [
                "iv",
                "period",
                "policy",
                "windows",
                "signals",
                "n",
                "wins",
                "daily",
                "active",
                "roll7",
                "wr",
                "paid",
                "pnl",
                "roi",
                "dd",
                "stress",
                "ci_low",
                "ci_high",
            ],
        ]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
