"""Approximate the live V3 retry eligibility before sampling the second arrival."""

import pandas as pd
from alpha import DELAYS, OUT, factors, load_inputs, settle, summary
from alpha_timing import timing
from frequency import DATA, FEE, SPLIT
from history_reprice import query


def allowed(q, cap, remaining):
    return (
        q.valid_both.eq(True)
        & q.age.between(0, 1000)
        & q.spot.gt(0)
        & q.a.ge(0.18)
        & q.a.le(cap)
        & q.q.gt(0)
        & (q.a - q.bid).le(0.040001)
        & q.pair_ask.between(0.999999, 1.040001)
        & remaining.gt(135)
    )


def guarded(o, tape, delay, clocks):
    """Require observed zero match. No retries for ambiguous/partial or late responses."""

    def at(k):
        return tape[tape.k == k].set_index("cid").reindex(o.cid).set_axis(o.index)

    first = at(delay)
    unfilled = first.a.gt(0) & (first.a.gt(o.cap + 1e-8) | first.q.eq(0))
    result = first.copy()
    for k in clocks:
        if k <= delay:
            continue
        retry = unfilled & allowed(at(k), o.cap, o.tau - k)
        result = result.where(~retry, at(k + delay))
        unfilled &= ~retry
    valid = result.a.gt(0) & result.a.le(o.cap + 1e-8) & result.q.gt(0)
    a = result.a.where(valid)
    q = result.q.clip(upper=5).where(valid)
    return o.assign(px=a, qty=q, cost=q * a * (1 + FEE[15] * (1 - a)))


def main():
    s, _ = load_inputs()
    o = s[(s.iv == 15) & ~s.late].copy().reset_index(drop=True)
    o["cap"] = o.orig_cap
    w = pd.read_csv(DATA / "opportunities_15.csv")[["cid", "iv", "ws", "day", "twap", "won"]]
    tape = query(f"select * from '{OUT}/timing.parquet'")
    f = factors(o)
    fit = pd.read_csv(OUT / "screen_15.csv").iloc[0]
    exclude = o.cid[f[fit.factor] < fit.cutoff]
    rows = []
    for d in DELAYS:
        legacy = settle(w, timing(o, tape, d, o.t < 0, 3))
        trial = guarded(o, tape, d, [3])
        base = settle(w, trial)
        policies = {
            "legacy": legacy,
            "live_proxy": base,
            "none": settle(w, guarded(o, tape, d, [])),
            "flex": settle(w, guarded(o, tape, d, [3, 4])),
            "screened": settle(w, trial[~trial.cid.isin(exclude)]),
        }
        for key, x in policies.items():
            if d == 2:
                x.to_csv(OUT / f"15_guard_{key}.csv", index=False)
            for name, keep in [("train", w.day < SPLIT), ("test", w.day >= SPLIT)]:
                rows.append(summary(x[keep], base[keep], 15, key, name, d))
    z = pd.DataFrame(rows)
    print(z[(z.delay == 2) | (z.period == "test")].round(3).to_string(index=False))
    z.to_csv(OUT / "guard.csv", index=False)


if __name__ == "__main__":
    main()
