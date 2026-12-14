"""Frozen models, first qualified IOC, settlement by the archived official outcome."""

import json
from math import erf, sqrt

import numpy as np
import pandas as pd
from chronos_archive import ARCHIVE
from chronos_archive_eval import forecasts
from chronos_calibration import OUT, features, logistic, minute_features
from chronos_factor_eval import FUTURE
from frequency import DATA, FEE, START, fill
from history import metrics
from history_reprice import query
from kronos_native import OFFSET


def prepare(iv):
    w = pd.read_csv(ARCHIVE / f"ledger{iv}.csv")
    w = w[w.eligible].copy()
    m = minute_features(pd.read_csv(ARCHIVE / "bars.csv.gz"))
    s = query(f"""select ws,t,distance,rv,dv,age,depth,bid,ask,pair_ask,a1,q1,a2,q2,a5,q5
        from '{DATA}/tape.parquet' where iv={iv} and t between {OFFSET[iv] + 35}
        and {iv * 60 - 90} order by ws,t""")
    s = s[s.ws.isin(w.ws)].merge(forecasts(iv), on="ws", validate="many_to_one")
    s["clock"] = s.ws + s.t // 60 * 60
    s = s.join(m, on="clock", validate="many_to_one")
    if s.ws.nunique() != len(w) or s.duplicated(["ws", "t"]).any():
        raise ValueError("window mismatch")
    return w, s


def score(s, iv, config):
    if config["latest_label"] >= START or s.ws.min() < START:
        raise ValueError("training label overlaps replay")
    s = s.copy()
    remaining = iv * 60 - s.t
    s["minutes"] = (remaining - 40) / 60
    f = features(s)
    for name, weights in config["models"].items():
        s[name + "_prob"] = logistic(f[list(weights)].to_numpy() @ np.array(list(weights.values())))
    h = iv * 60 - OFFSET[iv]
    v = s.v1sd**2 / h
    delta = s.distance.abs()
    if iv == 60:
        v = (v + (0.75 * s.rv + 0.25 * s.dv).clip(lower=2) ** 2 / 60) / 2
        delta += np.sign(s.distance) * s.v1mu / h * (remaining - 30)
    z = delta / np.sqrt(v * (remaining - 40) + 4)
    s["v1_prob"] = z.map(lambda x: 0.5 + 0.5 * erf(x / sqrt(2)))
    s["blend_prob"] = (s.cross_prob + s.v1_prob) / 2
    s["consensus_prob"] = np.minimum(s.cross_prob, s.v1_prob)
    s["up"] = s.distance.gt(0)
    s["cap"] = (s.ask + 0.01).clip(upper=0.94)
    s["cost_cap"] = s.cap + FEE[iv] * s.cap * (1 - s.cap)
    s["valid"] = (
        s.age.between(0, 5000)
        & s.depth.ge(5)
        & s.bid.gt(0)
        & (s.ask - s.bid).between(0.00001, 0.030001)
        & s.ask.between(0.70, 0.94)
        & s.pair_ask.between(0.999999, 1.030001)
        & s.distance.ne(0)
        & np.isfinite(s.distance)
    )
    return s


def orders(s, rule):
    if rule in ("veto", "veto04", "veto06"):
        first = orders(s, "v1")
        return first[first.trend.abs() > {"veto04": 0.4, "veto06": 0.6}.get(rule, 0.5)]
    if rule in ("rescan", "expand", "sensitivity04", "sensitivity06"):
        threshold = {"sensitivity04": 0.4, "sensitivity06": 0.6}.get(rule, 0.5)
        s = s[s.trend.abs() > threshold]
        p = np.maximum(s.v1_prob, s.cross_prob) if rule == "expand" else s.v1_prob
    else:
        p = s[rule + "_prob"]
    ok = s.valid & (p >= 0.8) & ((p - s.cost_cap) >= 0.025)
    return s[ok].sort_values(["ws", "t"]).drop_duplicates("ws")


def summary(g, w, o, iv, label, delay, rule):
    x = (
        w[["ws"]]
        .merge(o[["ws", "t"]], on="ws", how="left")
        .merge(g[["ws", "ask", "cost", "win", "pnl", "qty"]], on="ws", how="left")
        .sort_values("ws")
    )
    daily = x.pnl.groupby(x.ws // 86400).sum()
    samples = np.random.default_rng(1212).choice(daily.to_numpy(), (10000, len(daily))).sum(axis=1)
    return dict(
        low=np.quantile(samples, 0.025),
        high=np.quantile(samples, 0.975),
        iv=iv,
        market=label,
        delay=delay,
        rule=rule,
        **metrics(x),
        exbest=x.pnl.sum() - daily.max(),
        stress=x.pnl.sum() - 0.01 * x.qty.sum(),
    )


def diagnostic(trades):
    x = trades.copy()
    x["month"] = pd.to_datetime(x.ws, unit="s", utc=True).dt.strftime("%Y-%m")
    x["abs_dist"] = abs(x.distance)
    x["required"] = x.cost / x.qty
    x["fee"] = x.cost - x.qty * x.px
    x["gross"] = x.pnl + x.fee
    x["shock"] = pd.cut(x.burst, [-1, 0.75, 1.25, 10], labels=["quiet", "normal", "active"])
    x["trend_bin"] = pd.cut(abs(x.trend), [-1, 0.5, 1.5, 100], labels=["weak", "normal", "strong"])
    x["vol_bin"] = pd.cut(x.vol, [-1, 4, 8, 1e6], labels=["low", "medium", "high"])
    groups = []
    for key in ["month", "shock", "trend_bin", "vol_bin"]:
        for name, a in x.groupby(key, observed=True):
            groups.append(
                dict(
                    group=key,
                    label=name,
                    n=len(a),
                    wr=a.win.mean(),
                    price=a.px.mean(),
                    required=a.required.mean(),
                    chrono=a.v1_prob.mean(),
                    historical=a.cross_prob.mean(),
                    rv=a.vol.mean(),
                    absolute_distance=a.abs_dist.mean(),
                    gross=a.gross.sum(),
                    fee=a.fee.sum(),
                    pnl=a.pnl.sum(),
                    roi=100 * a.pnl.sum() / a.cost.sum(),
                )
            )
    return pd.DataFrame(groups)


def evaluate(iv):
    w, tape = prepare(iv)
    s = score(tape.drop(columns=FUTURE), iv, json.loads((OUT / f"frozen{iv}.json").read_text()))
    parts = {"15m": w} if iv == 15 else {"old1h": w[~w.twap], "twap1h": w[w.twap]}
    stats = []
    paired = []
    for label, windows in parts.items():
        base = None
        for rule in [
            "v1",
            "distance",
            "regime",
            "cross",
            "blend",
            "consensus",
            "veto",
            "veto04",
            "veto06",
            "rescan",
            "expand",
            "sensitivity04",
            "sensitivity06",
        ]:
            o = orders(s[s.ws.isin(windows.ws)], rule).join(tape[FUTURE])
            for delay in (1, 2, 5):
                g = fill(o, windows, iv, delay)
                stats.append(summary(g, windows, o, iv, label, delay, rule))
                if delay != 2:
                    continue
                g.to_csv(OUT / f"{label}_{rule}.csv", index=False)
                pnl = g.set_index("ws").pnl.reindex(windows.ws, fill_value=0)
                if rule == "v1":
                    if not np.allclose(pnl.to_numpy(), windows.pnl.fillna(0).to_numpy()):
                        raise ValueError("baseline drift")
                    base = pnl
                    diagnostic(g).to_csv(OUT / f"{label}_diagnostic.csv", index=False)
                    all_signals = o.merge(windows[["ws", "won"]], on="ws")
                    all_signals["executed"] = all_signals.ws.isin(g.ws)
                    all_signals["correct"] = all_signals.up == all_signals.won
                    all_signals.to_csv(OUT / f"{label}_signals.csv", index=False)
                    continue
                diff = pnl - base
                d = diff.groupby(diff.index // 86400).sum()
                lo, hi = np.quantile(
                    np.random.default_rng(1212).choice(d.to_numpy(), (10000, len(d))).sum(axis=1),
                    [0.025, 0.975],
                )
                paired.append(
                    dict(
                        market=label,
                        rule=rule,
                        delta=diff.sum(),
                        low=lo,
                        high=hi,
                        exbest=diff.sum() - d.max(),
                    )
                )
    return pd.DataFrame(stats), pd.DataFrame(paired)


if __name__ == "__main__":
    a, b = evaluate(15), evaluate(60)
    r = pd.concat([a[0], b[0]])
    r.to_csv(OUT / "results.csv", index=False)
    pd.concat([a[1], b[1]]).to_csv(OUT / "paired.csv", index=False)
    print(r[r.delay.eq(2)].round(2).to_string(index=False))
