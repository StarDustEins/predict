"""First entry before either side reaches 90 cents. Run chronos_pre90.sql first."""

from statistics import NormalDist

import numpy as np
import pandas as pd
from chronos_archive import ARCHIVE
from chronos_archive_eval import forecasts
from chronos_calibration import OUT, minute_features
from chronos_early_infer import START_MIN
from chronos_factor_eval import FUTURE, Z
from frequency import FEE, fill
from history_reprice import query
from kronos_native import OFFSET


def touches(w):
    rows = []
    for label, u, d in [
        ("offer90", "u90", "d90"),
        ("bid90", "ub90", "db90"),
        ("bid95", "ub95", "db95"),
        ("bid99", "ub99", "db99"),
    ]:
        first = w[[u, d]].min(axis=1)
        valid = first.notna() & w[u].ne(w[d])
        hit = (w[u].eq(first) == w.won)[valid]
        rows.append(
            dict(
                iv=int(w.iv.iloc[0]),
                level=label,
                total=len(w),
                missing=first.isna().sum(),
                tie=w[u].eq(w[d]).sum(),
                n=len(hit),
                wins=hit.sum(),
                wr=100 * hit.mean(),
                median_s=first[valid].median(),
            )
        )
    return rows


def sustained(s, mask):
    adjacent = s.ws.eq(s.ws.shift()) & s.up.eq(s.up.shift()) & s.t.diff().eq(1)
    pair = mask & mask.shift(fill_value=False) & adjacent
    return pair & pair.shift(fill_value=False)


def probabilities(s, iv):
    # Evaluate a probability threshold as a z threshold to avoid millions of cdf calls.
    # Preserve the original 1c safety margin even when the execution cap binds.
    budget = s.ask + 0.01
    cost = budget + FEE[iv] * budget * (1 - budget)
    floor = (cost + 0.025).clip(lower=0.80)
    threshold = floor.map({p: NormalDist().inv_cdf(p) for p in floor.unique()})
    remaining = iv * 60 - s.t
    side = np.where(s.up, 1.0, -1.0)
    distance = s.distance * side
    v = (0.75 * s.rv + 0.25 * s.dv).clip(lower=2) ** 2 / 60
    simple = distance.gt(0) & (distance >= threshold * np.sqrt(v * (remaining - 40) + 4))
    early = pd.read_csv(ARCHIVE / f"early{iv}.csv").set_index("ws")
    late = forecasts(iv).set_index("ws")
    ready = s.t.ge(START_MIN[iv] * 60 + 5)
    refresh = s.t.ge(OFFSET[iv] + 5)
    horizon = np.where(refresh, iv * 60 - OFFSET[iv], (iv - START_MIN[iv]) * 60)
    sd = np.where(refresh, s.ws.map(late.v1sd), s.ws.map((early.r13 - early.r2) / (2 * Z)))
    model_v = sd**2 / horizon
    adjusted = distance
    if iv == 60:
        mu = np.where(refresh, s.ws.map(late.v1mu), s.ws.map((early.r7 + early.r8) / 2))
        model_v = (model_v + v) / 2
        adjusted = distance + side * mu * (remaining - 30) / horizon
    model = (
        ready & distance.gt(0) & (adjusted >= threshold * np.sqrt(model_v * (remaining - 40) + 4))
    )
    confirmed = (s.trend.abs().gt(0.5) & (s.r30 * side > 0)) if iv == 15 else s.ask.ge(s.prev)
    # Preserve the original two phases. The first candidate in each phase
    # may be vetoed. Do not keep retrying until a transient filter accepts.
    prior = {}
    for step in [1, 10]:
        clock = s.t.ge(START_MIN[iv] * 60 + 35)
        if step == 10:
            clock &= s.t.mod(10).eq(5)
        # The early phase uses realized volatility only.
        late = s.t.ge(OFFSET[iv] + 35)
        a = clock & ~late & simple
        b = clock & late & model
        a = a & ~s.ws.where(a).duplicated() & confirmed
        b = b & ~s.ws.where(b).duplicated() & confirmed
        prior[step] = {"hybrid": a | (b & ~s.ws.isin(s.ws[a])), "late_only": b}
    return {
        "hybrid": {step: v["hybrid"] for step, v in prior.items()},
        "late_only": {step: v["late_only"] for step, v in prior.items()},
        "ask75": s.ask >= 0.75,
        "ask80": s.ask >= 0.80,
        "ask85": s.ask >= 0.85,
        "vol": simple,
        "vol_confirm": simple & confirmed,
        "vol_matched": simple & confirmed & ready,
        "chronos": model & confirmed,
        "chronos3s": sustained(s, model & confirmed),
        "vol3s": sustained(s, simple & confirmed),
        "chronos80": model & confirmed & s.ask.ge(0.8),
        "vol80": simple & confirmed & s.ask.ge(0.8),
        "consensus": model & simple & confirmed,
    }


def signals(w, iv):
    m = minute_features(pd.read_csv(ARCHIVE / "bars.csv.gz"))
    chunks = []
    path = OUT / "pre90_tape.parquet"
    for ws in np.array_split(w.ws.to_numpy(), 6 if iv == 15 else 2):
        tape = query(
            f"select * from '{path}' where iv={iv} and ws between {ws.min()} and {ws.max()} "
            "order by ws,t"
        )
        s = tape.drop(columns=FUTURE).join(m[["trend"]], on="clock")
        s["cap"] = (s.ask + 0.01).clip(upper=0.89)
        masks = probabilities(s, iv)
        for rule, mask in masks.items():
            for step in [1, 10]:
                if isinstance(mask, dict):
                    ok = mask[step]
                else:
                    ok = mask if step == 1 else mask & s.t.mod(10).eq(5)
                o = s.loc[ok, ["ws", "t", "up", "ask", "cap"]].drop_duplicates("ws")
                chunks.append(o.join(tape[FUTURE]).assign(rule=rule, step=step))
    return pd.concat(chunks, ignore_index=True)


def evaluate(w, iv, o, detail_step=1):
    rows = []
    details = []
    for (rule, step), attempts in o.groupby(["rule", "step"]):
        assert attempts.ws.is_unique
        for delay in [1, 2, 5]:
            g = fill(attempts, w, iv, delay).merge(
                w.drop(columns=["won", "twap", "cid"]), on="ws", validate="one_to_one"
            )
            assert g.px.le(0.8900001).all() and g.t.lt(g.first90.fillna(np.inf)).all()
            g["arrival"] = g.t + delay
            g["first_cross_inflight"] = g.first90.le(g.arrival)
            g["reached90"] = g.u90.where(g.up, g.d90)
            g["reached99"] = g.ub99.where(g.up, g.db99)
            g["lead"] = g.reached90 - g.arrival
            if delay == 2 and step == detail_step:
                details.append(g)
            for name, a in [
                ("all", w),
                ("first", w.iloc[: len(w) * 2 // 3]),
                ("last", w.iloc[len(w) * 2 // 3 :]),
            ]:
                x = g[g.ws.isin(a.ws)]
                daily = (
                    x.set_index("ws")
                    .pnl.reindex(a.ws, fill_value=0)
                    .groupby(a.ws.to_numpy() // 86400)
                    .sum()
                )
                lo, hi = np.quantile(
                    np.random.default_rng(1212)
                    .choice(daily.to_numpy(), (5000, len(daily)))
                    .sum(axis=1),
                    [0.025, 0.975],
                )
                before = x[~x.first_cross_inflight]
                rows.append(
                    dict(
                        iv=iv,
                        rule=rule,
                        step=step,
                        delay=delay,
                        period=name,
                        windows=len(a),
                        signals=attempts.ws.isin(a.ws).sum(),
                        n=len(x),
                        rate=100 * len(x) / len(a),
                        wr=100 * x.win.mean(),
                        px=x.px.mean(),
                        pnl=x.pnl.sum(),
                        roi=100 * x.pnl.sum() / x.cost.sum(),
                        low=lo,
                        high=hi,
                        inflight=x.first_cross_inflight.sum(),
                        strict_n=len(before),
                        strict_pnl=before.pnl.sum(),
                        hit90=100 * x.reached90.notna().mean(),
                        hit99=100 * x.reached99.notna().mean(),
                        lead_s=before.lead.median(),
                        entry_s=x.arrival.median(),
                        stress=x.pnl.sum() - 0.01 * x.qty.sum(),
                    )
                )
    return pd.DataFrame(rows), pd.concat(details, ignore_index=True)


if __name__ == "__main__":
    all_w = pd.read_csv(OUT / "pre90_clocks.csv").assign(twap=True)
    stats, levels = [], []
    for iv in [15, 60]:
        w = all_w[all_w.iv.eq(iv)]
        levels.extend(touches(w))
        orders = signals(w, iv)
        orders.to_csv(OUT / f"pre90_orders{iv}.csv", index=False)
        r, g = evaluate(w, iv, orders)
        g.to_csv(OUT / f"pre90_fills{iv}.csv", index=False)
        stats.append(r)
    r = pd.concat(stats)
    r.to_csv(OUT / "pre90_results.csv", index=False)
    pd.DataFrame(levels).to_csv(OUT / "pre90_levels.csv", index=False)
    print(pd.DataFrame(levels).round(3).to_string(index=False))
    print(r.query("delay==2 and period=='all' and step==1").round(2).to_string(index=False))
