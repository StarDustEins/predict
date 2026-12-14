"""Compare leader-only, realized volatility and Chronos on identical replay clocks."""

import json
from math import erf, sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd
from chronos_calibration import OUT
from chronos_calibration_eval import orders, prepare, score
from chronos_factor_eval import FUTURE
from chronos_intrabar import filters
from frequency import DATA, fill
from history_reprice import query


def evaluate(iv):
    w, tape = prepare(iv)
    w = w[w.twap].sort_values("ws")
    tape = tape[tape.ws.isin(w.ws)]
    s = score(tape.drop(columns=FUTURE), iv, json.loads((OUT / f"frozen{iv}.json").read_text()))
    sigma = (0.75 * s.rv + 0.25 * s.dv).clip(lower=2)
    z = s.distance.abs() / np.sqrt(sigma**2 * ((iv * 60 - s.t - 40) / 60) + 4)
    s["simple_prob"] = z.map(lambda x: 0.5 + 0.5 * erf(x / sqrt(2)))
    if iv == 60:
        # Isolate the value of forecasting drift vs forecasting volatility.
        z = s.distance.abs() / np.sqrt(
            (sigma**2 / 60 + s.v1sd**2 / 900) / 2 * (iv * 60 - s.t - 40) + 4
        )
        s["sd_only_prob"] = z.map(lambda x: 0.5 + 0.5 * erf(x / sqrt(2)))
    first = s[s.valid].sort_values(["ws", "t"]).drop_duplicates("ws")
    target = (first.up == first.ws.map(w.set_index("ws").won)).astype(float)
    calibration = []
    for name, pred in [
        ("mid", (first.ask + first.bid) / 2),
        ("simple", first.simple_prob),
        ("v1", first.v1_prob),
    ]:
        calibration.append(
            dict(
                iv=iv,
                n=len(first),
                rule=name,
                observed=target.mean(),
                pred=pred.mean(),
                brier=((target - pred) ** 2).mean(),
            )
        )
    ticks = query(f"""select ws,t,r30,prev from '{DATA}/tape.parquet'
                   where iv={iv} and t between {s.t.min()} and {s.t.max()}""")
    # Match the number of first signals before vetoes on the first third only.
    # Monotone in the realized-vol multiplier. No settlement labels used.
    split = w.ws.iloc[len(w) // 3]
    early = s[s.valid & (s.ws < split)]
    target_n = len(orders(early, "v1"))
    cutoff_z = (early.cost_cap + 0.025).clip(lower=0.8).map(NormalDist().inv_cdf)
    max_scale = (
        np.sqrt(
            ((early.distance / cutoff_z) ** 2 - 4).clip(lower=0) / ((iv * 60 - early.t - 40) / 60)
        )
        / sigma.loc[early.index]
    )
    ranked = max_scale.groupby(early.ws).max().sort_values(ascending=False)
    scale = ranked.iloc[target_n - 1 : target_n + 1].mean()
    z = s.distance.abs() / np.sqrt((scale * sigma) ** 2 * ((iv * 60 - s.t - 40) / 60) + 4)
    s["matched_prob"] = z.map(lambda x: 0.5 + 0.5 * erf(x / sqrt(2)))
    assert len(orders(s[s.ws < split], "matched")) == target_n
    matched = []
    rows = []
    controls = {}
    for name in ["simple", "v1", "leader", "matched"] + (["sd_only"] if iv == 60 else []):
        o = first if name == "leader" else orders(s, name)
        o = o.join(tape[FUTURE]).merge(ticks, on=["ws", "t"], validate="one_to_one")
        assert o.r30.notna().all()
        extra = filters(o)["spot" if iv == 15 else "book"]
        masks = {"base": o.ws.notna(), "intrabar": extra}
        if iv == 15:
            masks["trend"] = o.trend.abs() > 0.5
            masks["intrabar"] &= masks["trend"]
        for mode, mask in masks.items():
            for delay in [1, 2, 5]:
                g = fill(o[mask], w, iv, delay)
                if mode == "intrabar":
                    test = w[w.ws >= split]
                    h = g[g.ws >= split]
                    v = h.set_index("ws").pnl.reindex(test.ws, fill_value=0)
                    matched.append(
                        (
                            name,
                            delay,
                            v,
                            dict(
                                iv=iv,
                                rule=name,
                                delay=delay,
                                scale=scale,
                                train_signals=target_n,
                                test_windows=len(test),
                                n=len(h),
                                rate=100 * len(h) / len(test),
                                wr=100 * h.win.mean(),
                                pnl=v.sum(),
                                roi=100 * v.sum() / h.cost.sum(),
                            ),
                        )
                    )
                if name == "matched":
                    continue
                pnl = g.set_index("ws").pnl.reindex(w.ws, fill_value=0)
                if name == "simple":
                    controls[mode, delay] = pnl
                if mode == "base" and name == "v1" and delay == 2:
                    np.testing.assert_allclose(pnl, w.pnl.fillna(0))
                delta = (pnl - controls[mode, delay]).groupby(pnl.index // 86400).sum()
                lo, hi = np.quantile(
                    np.random.default_rng(1212)
                    .choice(delta.to_numpy(), (10000, len(delta)))
                    .sum(axis=1),
                    [0.025, 0.975],
                )
                rows.append(
                    dict(
                        iv=iv,
                        days=len(delta),
                        mode=mode,
                        rule=name,
                        delay=delay,
                        n=len(g),
                        rate=100 * len(g) / len(w),
                        wr=100 * g.win.mean(),
                        pnl=pnl.sum(),
                        roi=100 * pnl.sum() / g.cost.sum(),
                        vs_simple=delta.sum(),
                        low=lo,
                        high=hi,
                        ex_best_delta=delta.sum() - delta.max(),
                    )
                )
    refs = {delay: v for name, delay, v, row in matched if name == "matched"}
    tests = []
    for _name, delay, v, row in matched:
        d = (v - refs[delay]).groupby(v.index // 86400).sum()
        lo, hi = np.quantile(
            np.random.default_rng(1212).choice(d.to_numpy(), (10000, len(d))).sum(axis=1),
            [0.025, 0.975],
        )
        tests.append(dict(**row, vs_matched=d.sum(), low=lo, high=hi))
    return rows, calibration, tests


if __name__ == "__main__":
    a, b = evaluate(15), evaluate(60)
    r = pd.DataFrame(a[0] + b[0])
    q = pd.DataFrame(a[1] + b[1])
    r.to_csv(OUT / "ablation.csv", index=False)
    q.to_csv(OUT / "ablation_quality.csv", index=False)
    t = pd.DataFrame(a[2] + b[2])
    t.to_csv(OUT / "ablation_matched.csv", index=False)
    print(t[t.delay.eq(2) | t.rule.isin(["v1", "matched"])].round(3).to_string(index=False))
    print(q.round(5).to_string(index=False))
