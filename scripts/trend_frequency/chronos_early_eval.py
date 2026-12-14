"""Test advancing the first order, charging for failed early calls and displaced late trades."""

import json
from math import erf, sqrt

import numpy as np
import pandas as pd
from chronos_archive import ARCHIVE
from chronos_calibration import OUT, minute_features
from chronos_calibration_eval import orders, score
from chronos_early_infer import START_MIN
from chronos_factor_eval import FUTURE, Z
from chronos_intrabar import filters
from frequency import DATA, FEE, fill
from history_reprice import query
from kronos_native import OFFSET


def candidates(iv):
    start = 60 * START_MIN[iv]
    f = pd.read_csv(ARCHIVE / f"early{iv}.csv")
    assert f.cutoff.eq(f.ws + start).all() and f.ws.is_unique
    w = pd.read_csv(ARCHIVE / f"ledger{iv}.csv")
    w = w[w.eligible & w.twap & w.ws.isin(f.ws)].sort_values("ws")
    assert len(w) == len(f)
    # Rescale to the old horizon so score() uses the new variance and drift per second.
    ratio = (iv * 60 - OFFSET[iv]) / (iv * 60 - start)
    f["v1mu"] = (f.r7 + f.r8) / 2 * ratio
    f["v1sd"] = (f.r13 - f.r2) / (2 * Z) * sqrt(ratio)
    book = query(f"""select ws,t,distance,rv,dv,age,depth,bid,ask,pair_ask,r30,prev,
        a1,q1,a2,q2,a5,q5 from '{DATA}/tape.parquet' where iv={iv}
        and t between {start + 35} and {iv * 60 - 90} order by ws,t""")
    book = book.merge(f[["ws", "v1mu", "v1sd"]], on="ws", validate="many_to_one")
    assert not book.duplicated(["ws", "t"]).any()
    m = minute_features(pd.read_csv(ARCHIVE / "bars.csv.gz"))
    book["clock"] = book.ws + book.t // 60 * 60
    book = book.join(m, on="clock", validate="many_to_one")
    assert book.trend.notna().all()
    early = book[book.t < OFFSET[iv] + 35]
    # Only the V1 probability and shared execution constraints are needed.
    sigma = (0.75 * early.rv + 0.25 * early.dv).clip(lower=2)
    z = early.distance.abs() / np.sqrt(sigma**2 * ((iv * 60 - early.t - 40) / 60) + 4)
    early = early.assign(simple_prob=z.map(lambda x: 0.5 + 0.5 * erf(x / sqrt(2))))
    s = score(early.drop(columns=FUTURE), iv, json.loads((OUT / f"frozen{iv}.json").read_text()))
    label = "15m" if iv == 15 else "twap1h"
    keys = ["ws", "t", "up", "cap", "v1_prob"]
    old = pd.read_csv(OUT / f"{label}_signals.csv", usecols=keys)
    old = old.merge(book, on=["ws", "t"], validate="one_to_one")
    assert old.t.ge(OFFSET[iv] + 35).all()

    def confirmed(o):
        keep = (filters(o)["spot"] & o.trend.abs().gt(0.5)) if iv == 15 else filters(o)["book"]
        return o.loc[keep, ["ws", "t", "up", "cap", "ask", "v1_prob", *FUTURE]]

    policies = dict(late=confirmed(old))
    for name in ["v1", "simple"]:
        o = orders(s, name).join(early[FUTURE])
        policies[name] = confirmed(o)
    # Exploratory veto, no retries until the regular entry period.
    early_orders = policies["v1"]
    edge = (
        early_orders.v1_prob
        - early_orders.cap
        - FEE[iv] * early_orders.cap * (1 - early_orders.cap)
    )
    policies["gap5"] = early_orders[edge.ge(0.05)]
    return w, policies


def combine(early, late, attempts):
    assert attempts.ws.is_unique and early.ws.isin(attempts.ws).all()
    fallback = late[~late.ws.isin(attempts.ws)]
    result = pd.concat([early, fallback]).sort_values("ws")
    assert result.ws.is_unique
    return result


def paired_delta(g, base, ws):
    v = g.set_index("ws").pnl.reindex(ws, fill_value=0)
    u = base.set_index("ws").pnl.reindex(ws, fill_value=0)
    d = (v - u).groupby(v.index // 86400).sum()
    lo, hi = np.quantile(
        np.random.default_rng(1212).choice(d.to_numpy(), (10000, len(d))).sum(axis=1),
        [0.025, 0.975],
    )
    return dict(delta=d.sum(), low=lo, high=hi)


def decompose(early, late, attempts, output=None):
    # No retry after an early IOC attempt, even if it misses.
    merged = (
        attempts[["ws"]]
        .merge(early, on="ws", how="left")
        .merge(late, on="ws", how="left", suffixes=("_e", "_l"))
    )
    early_fill, late_fill = merged.pnl_e.notna(), merged.pnl_l.notna()
    same = early_fill & late_fill & merged.up_e.eq(merged.up_l)
    rows = []
    merged["group"] = "no_fill"
    merged["pnl_delta"] = merged.pnl_e.fillna(0) - merged.pnl_l.fillna(0)
    for label, mask in [
        ("same", same),
        ("flip", early_fill & late_fill & ~same),
        ("extra", early_fill & ~late_fill),
        ("miss", ~early_fill & late_fill),
    ]:
        merged.loc[mask, "group"] = label
        x = merged[mask]
        rows.append(
            dict(
                group=label,
                n=len(x),
                early=x.pnl_e.sum(),
                late=x.pnl_l.sum(),
                saved_cents=100 * (x.px_l - x.px_e).mean(),
                delta=x.pnl_e.sum() - x.pnl_l.sum(),
            )
        )
    if output is not None:
        merged.to_csv(output, index=False)
    return rows


def evaluate(iv):
    w, policies = candidates(iv)
    late = policies["late"]
    stats, parts = [], []
    for delay in [1, 2, 5]:
        base = fill(late, w, iv, delay)
        if delay == 2:
            prior = pd.read_csv(OUT / "intrabar.csv")
            reference = prior[
                prior.iv.eq(iv)
                & prior.delay.eq(2)
                & prior["mode"].eq("veto" if iv == 15 else "v1")
                & prior.rule.eq("spot" if iv == 15 else "book")
            ].iloc[0]
            assert len(base) == reference.n
            np.testing.assert_allclose(base.pnl.sum(), reference.pnl)
        for rule, attempts in policies.items():
            g = fill(attempts, w, iv, delay)
            if delay == 2 and rule == "v1":
                g.to_csv(OUT / f"early_fills{iv}.csv", index=False)
                comparison = decompose(g, base, attempts, OUT / f"early_pairs{iv}.csv")
                parts.extend(dict(iv=iv, **row) for row in comparison)
            variants = {rule: g}
            if rule != "late":
                combined = combine(g, base, attempts)
                variants[rule + "_then_late"] = combined
                if delay == 2 and rule == "v1":
                    np.testing.assert_allclose(
                        sum(p["delta"] for p in parts),
                        combined.pnl.sum() - base.pnl.sum(),
                        atol=1e-8,
                    )
            for name, x in variants.items():
                for period, windows in [("all", w), ("last_two_thirds", w.iloc[len(w) // 3 :])]:
                    h = x[x.ws.isin(windows.ws)]
                    stats.append(
                        dict(
                            iv=iv,
                            period=period,
                            delay=delay,
                            rule=name,
                            windows=len(windows),
                            n=len(h),
                            rate=100 * len(h) / len(windows),
                            wr=100 * h.win.mean(),
                            price=h.px.mean(),
                            avg_cost=h.cost.sum() / h.qty.sum(),
                            pnl=h.pnl.sum(),
                            roi=100 * h.pnl.sum() / h.cost.sum(),
                            **paired_delta(h, base, windows.ws),
                        )
                    )
    return stats, parts


if __name__ == "__main__":
    a, b = evaluate(15), evaluate(60)
    r = pd.DataFrame(a[0] + b[0])
    p = pd.DataFrame(a[1] + b[1])
    r.to_csv(OUT / "early_replay.csv", index=False)
    p.to_csv(OUT / "early_decomposition.csv", index=False)
    print(r[r.delay.eq(2)].round(4).to_string(index=False))
    print(p.round(4).to_string(index=False))
