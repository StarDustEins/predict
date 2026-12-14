"""Compare feature groups on matched windows. Never use delayed quotes for entry."""

from math import erf, sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd
from chronos_factors import DEST, GROUPS
from frequency import FEE, fill
from history import metrics
from kronos_native import OFFSET, SAMPLES, decide, inputs

FUTURE = [f"{a}{k}" for a in "aq" for k in [1, 2, 5]]
Z = NormalDist().inv_cdf(13.5 / 16)


def update(s, iv, drift=True, pool=False):
    """Approximate a remaining-return distribution at live spot using forecast scale."""
    if not (s.cutoff.eq(s.ws + OFFSET[iv]) & s.t.between(OFFSET[iv] + 35, iv * 60 - 90)).all():
        raise ValueError("decision outside forecast horizon")
    if s.duplicated(["ws", "t"]).any():
        raise ValueError("duplicate time")
    x = s.sort_values(["ws", "t"]).copy()
    horizon = iv * 60 - OFFSET[iv]
    remain = iv * 60 - x.t
    mu = (x.r7 + x.r8) / 2 if drift else 0
    sd = (x.r13 - x.r2) / (2 * Z)
    if pool:
        live = (0.75 * x.rv + 0.25 * x.dv).clip(lower=2)
        sd = np.sqrt((sd**2 + live**2 * horizon / 60) / 2)
    # The final minute average has less variance than the last tick.
    x["sigma"] = np.sqrt(sd**2 * (remain - 40) / horizon + 4)
    delta = x.distance.abs() + np.sign(x.distance) * mu * (remain - 30) / horizon
    x["score"] = (delta / x.sigma).map(lambda z: 0.5 + 0.5 * erf(z / sqrt(2)))
    x["up"] = x.distance > 0
    x["cap"] = (x.ask + 0.01).clip(upper=0.94)
    x["edge"] = x.score - x.cap - FEE[iv] * x.cap * (1 - x.cap)
    good = (
        x.age.between(0, 5000)
        & x.depth.ge(5)
        & x.bid.gt(0)
        & (x.ask - x.bid).between(0.00001, 0.030001)
        & x.ask.between(0.70, 0.94)
        & x.pair_ask.between(0.999999, 1.030001)
        & x.distance.ne(0)
        & np.isfinite(x.distance)
        & sd.gt(0)
        & np.isfinite(x[SAMPLES]).all(axis=1)
        & x.score.ge(0.8)
        & x.edge.ge(0.025)
    )
    x["signal"] = good & good.groupby(x.ws).cumsum().eq(1)
    return x


def compare(iv):
    w, book = inputs(iv, DEST / "joint")
    f = {}
    for name in GROUPS:
        raw = pd.read_csv(DEST / name / f"returns{iv}.csv")
        if not raw.iv.eq(iv).all() or not raw.cutoff.eq(raw.ws + OFFSET[iv]).all():
            raise ValueError("bad alignment")
        f[name] = raw.set_index("ws")[SAMPLES].dropna()
    eligible = set(book.ws).intersection(*(a.index for a in f.values()))
    w = w[w.ws.isin(eligible)].sort_values("ws")
    book = book[book.ws.isin(eligible)].drop(columns=SAMPLES)
    if set(book.ws) != set(w.ws):
        raise ValueError("unresolved market")
    mid = (w.ws.max() + w.ws.min()) // 2
    summary = []
    diagnostics = []
    ledgers = {}
    controls = []
    for name, forecasts in f.items():
        s = book.drop(columns=FUTURE).join(forecasts, on="ws", validate="many_to_one")
        first = s.drop_duplicates("ws").merge(w[["ws", "won"]], on="ws")
        p = (
            (first[SAMPLES].to_numpy() + first.anchor_bps.to_numpy()[:, None] > 0).sum(axis=1) + 1
        ) / 18
        diagnostics.append(
            dict(
                iv=iv,
                model=name,
                n=len(first),
                brier=np.mean((p - first.won.astype(float)) ** 2),
                hit=100 * np.mean((first.anchor_bps + (first.r7 + first.r8) / 2 > 0) == first.won),
                width=(first.r13 - first.r2).mean(),
            )
        )
        for rule in [
            "wait_distance",
            "confirm",
            "surprise",
            "scale",
            "dynamic",
            "pool",
            "pool_scale",
            "reverse",
        ]:
            if rule == "wait_distance" and name != "joint":
                continue
            features = s
            if rule == "reverse":
                # Reflect the forecast around zero, holding its width fixed.
                features = s.copy()
                features[SAMPLES] = -s[SAMPLES].to_numpy()[:, ::-1]
            d = (
                update(
                    features,
                    iv,
                    rule in ("dynamic", "pool", "reverse"),
                    rule.startswith("pool") or rule == "reverse",
                )
                if rule in ("scale", "dynamic", "pool", "pool_scale", "reverse")
                else decide(s, iv, rule)
            )
            o = d.loc[d.signal].join(book[FUTURE])
            for delay in (1, 2, 5):
                g = fill(o, w, iv, delay)
                x = (
                    w[["ws"]]
                    .merge(o[["ws", "t"]], how="left", on="ws")
                    .merge(g[["ws", "ask", "win", "pnl", "cost", "qty"]], how="left", on="ws")
                )
                if delay == 2:
                    ledgers[name, rule] = x.set_index("ws").pnl
                    g.to_csv(DEST / f"{iv}_{name}_{rule}.csv", index=False)
                for part, a in [("full", x), ("early", x[x.ws <= mid]), ("late", x[x.ws > mid])]:
                    summary.append(
                        dict(
                            iv=iv,
                            model=name,
                            rule=rule,
                            delay=delay,
                            part=part,
                            stress=a.pnl.sum() - 0.01 * a.qty.sum(),
                            **metrics(a),
                        )
                    )
    daily = pd.DataFrame({f"{model}_{rule}": v.fillna(0) for (model, rule), v in ledgers.items()})
    daily.groupby(daily.index // 86400).sum().rename_axis("utc_day_since_epoch").to_csv(
        DEST / f"daily{iv}.csv"
    )
    for name in f:
        base = ledgers[name, "pool"].fillna(0)
        for rule in ("pool_scale", "reverse", "dynamic", "wait_distance"):
            other = ledgers["joint" if rule == "wait_distance" else name, rule].fillna(0)
            diff = (base - other).groupby(base.index // 86400).sum()
            lo, hi = np.quantile(
                np.random.default_rng(1212).choice(diff.to_numpy(), (10000, len(diff))).sum(axis=1),
                [0.025, 0.975],
            )
            controls.append(
                dict(
                    iv=iv,
                    model=name,
                    control=rule,
                    delta=diff.sum(),
                    without_best=diff.sum() - diff.max(),
                    low=lo,
                    high=hi,
                )
            )
    pd.DataFrame(controls).to_csv(DEST / f"controls{iv}.csv", index=False)
    pairs = []
    for (name, rule), v in ledgers.items():
        if name == "joint":
            continue
        b = ledgers["joint", rule]
        delta = v.fillna(0) - b.fillna(0)
        days = delta.groupby(delta.index // 86400).sum()
        lo, hi = np.quantile(
            np.random.default_rng(1212).choice(days.to_numpy(), (10000, len(days))).sum(axis=1),
            [0.025, 0.975],
        )
        pairs.append(
            dict(
                iv=iv,
                model=name,
                rule=rule,
                shared=(v.notna() & b.notna()).sum(),
                delta=delta.sum(),
                without_best=delta.sum() - days.max(),
                low=lo,
                high=hi,
            )
        )
    return tuple(map(pd.DataFrame, (summary, diagnostics, pairs)))


if __name__ == "__main__":
    for name, parts in zip(
        ["summary", "diagnostics", "paired"],
        zip(compare(60), compare(15), strict=True),
        strict=True,
    ):
        out = pd.concat(parts, ignore_index=True)
        out.to_csv(DEST / f"{name}.csv", index=False)
        if name == "summary":
            print(out[(out.delay == 2) & (out.part == "full")].round(2).to_string(index=False))
