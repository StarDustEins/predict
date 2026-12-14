"""Paired experiments on existing first signals only. A fixed delay never uses later labels."""

import numpy as np
import pandas as pd
from alpha import DELAYS, OUT, factors, load_inputs, settle, summary
from evaluate import stages
from frequency import DATA, FEE, SPLIT, features
from history_reprice import query


def follow_hour(o):
    """At t+10, rerun every original 1h check. Original direction and limit still apply."""
    p = query(f"select * from '{DATA}/tape.parquet' where iv=60")
    p = features(p)
    eligible = np.logical_and.reduce([v for _, v in stages(p, 60, True)])
    p = p.loc[eligible, ["ws", "t", "up", "cap"]].copy()
    p.t -= 10
    r = o[["ws", "t", "up", "cap"]].merge(
        p, on=["ws", "t", "up"], how="left", suffixes=("", "_next"), validate="one_to_one"
    )
    return r[["cap", "cap_next"]].min(axis=1, skipna=False).set_axis(o.index)


def timing(o, tape, delay, wait, retry_clock, next_cap=None):
    """Retry only a known miss. Waiting is an alternative to immediate submission."""
    iv = int(o.iv.iloc[0])
    assert o.cid.is_unique and (o.iv == iv).all()
    gate = 135 if iv == 15 else 90

    def at(k):
        return tape[tape.k == k].set_index("cid").reindex(o.cid).set_axis(o.index)

    def clean(q):
        return (
            q.a.between(0.18 if iv == 15 else 0.70, 0.51 if iv == 15 else 0.94)
            & q.age.between(0, 1000 if iv == 15 else 5000)
            & (q.a - q.bid).between(0.00001, 0.040001 if iv == 15 else 0.030001)
            & q.bid.gt(0)
            & q.q.gt(0)
            & q.pair_ask.between(0.999999, 1.040001)
        )

    def pick(k):
        return at(k).where(~wait, at(k + 3))

    later = at(3)
    active = (~wait) | (clean(later) & later.a.le(o.cap) & o.tau.gt(gate + 3))
    arrival = pick(delay)
    cap = o.cap.copy()
    if retry_clock:
        retry = active & arrival.a.gt(0) & (arrival.a.gt(cap + 1e-8) | arrival.q.eq(0))
        if retry_clock == 10:
            now = at(10)
            retry &= clean(now) & now.a.le(cap) & o.tau.gt(gate + 10)
            if next_cap is not None:
                retry &= next_cap.notna()
                cap = cap.where(~retry, next_cap)
            arrival = arrival.where(~retry, at(10 + delay))
        else:
            assert retry_clock == 3 and iv == 15
            arrival = arrival.where(~retry, pick(delay + 3))
    filled = active & arrival.a.gt(0) & arrival.a.le(cap + 1e-8) & arrival.q.gt(0)
    a = arrival.a.where(filled)
    q = arrival.q.clip(upper=5).where(filled)
    return o.assign(px=a, qty=q, cost=q * a * (1 + FEE[iv] * (1 - a)))


def score(s, base, alt):
    """Use the same 8% tail as the veto screen. Fit one delay rule on two development periods."""
    assert s.day.max() < SPLIT
    assert all(y.day.max() < SPLIT for y in base.values())
    scores = []
    for col, v in factors(s).items():
        cutoff = v.quantile(0.08)
        cids = s.cid[v.lt(cutoff)]
        score = dict(factor=col, cutoff=cutoff, wait=len(cids))
        for d, x in base.items():
            diff = (alt[d].pnl.fillna(0) - x.pnl.fillna(0)).where(x.cid.isin(cids), 0)
            score[f"d{d}"] = diff.sum()
            if d == 2:
                score.update(
                    early=diff[x.day < 30].sum(),
                    later=diff[x.day >= 30].sum(),
                    changes=diff.abs().gt(1e-8).sum(),
                )
        scores.append(score)
    r = pd.DataFrame(scores)
    r["min_gain"] = r[["d1", "d2", "d5"]].min(axis=1)
    r["passes"] = r.min_gain.gt(0) & r.early.gt(0) & r.later.gt(0) & r.changes.ge(5)
    return r.sort_values(["passes", "min_gain", "factor"], ascending=[False, False, True])


def run_timing(iv, s, tape):
    o = s[(s.iv == iv) & ~s.late].copy().reset_index(drop=True)
    o["cap"] = o.orig_cap
    w = pd.read_csv(DATA / f"opportunities_{iv}.csv")[["day", "cid", "iv", "ws", "twap", "won"]]
    n = o.t < 0
    old, new = {}, {}
    retry = 3 if iv == 15 else 0
    cap = follow_hour(o) if iv == 60 else None
    for d in DELAYS:
        old[d] = settle(w, timing(o, tape, d, n, retry))
        new[d] = settle(w, timing(o, tape, d, ~n, retry))
    ref = pd.read_csv(DATA / f"opportunities_{iv}.csv")
    assert np.allclose(old[2].pnl, ref.pnl, equal_nan=True)

    def dev(ledgers):
        return {d: v[v.day < SPLIT] for d, v in ledgers.items()}

    r = score(o[o.day < SPLIT], dev(old), dev(new))
    print(iv, r.head(3).round(3).to_string(index=False))
    r.to_csv(OUT / f"timing_fit_{iv}.csv", index=False)
    rule = r.iloc[0]
    rows = []
    for d in DELAYS:
        alt = {"wait_all": new[d], "retry10": settle(w, timing(o, tape, d, n, 10, cap))}
        if rule.passes:
            wait = factors(o)[rule.factor].lt(rule.cutoff)
            alt["wait_selected"] = settle(w, timing(o, tape, d, wait, retry))
        x = old[d]
        for key, y in alt.items():
            if d == 2:
                y.to_csv(OUT / f"{iv}_{key}.csv", index=False)
            for name, keep in [
                ("train", x.day < SPLIT),
                ("test", x.day >= SPLIT),
                ("current", (x.day >= SPLIT) & x.twap),
            ]:
                if name == "current" and iv == 15:
                    continue
                rows.append(summary(y[keep], x[keep], iv, key, name, d))
    return rows


if __name__ == "__main__":
    s, _ = load_inputs()
    tape = query(f"select * from '{OUT}/timing.parquet'")
    r = pd.DataFrame(run_timing(15, s, tape) + run_timing(60, s, tape))
    r.to_csv(OUT / "timing.csv", index=False)
    print(r[r.delay == 2].round(3).to_string(index=False))
