"""Fixed 15m scale and 1h variance-pool rules with causal forecast replacements."""

from math import erf, sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd
from chronos_factor_eval import FUTURE, Z
from chronos_v2 import DEST, ROOT, STOP
from frequency import DATA, FEE, fill
from history import metrics
from history_reprice import query
from kronos_native import OFFSET

SPLIT = STOP - 14 * 86400
H = {15: (5, 3), 60: (15, 5)}


def lagged_scale(residual):
    # Last 96 completed observations; freeze for each market before seeing its outcome.
    rms = residual.pow(2).shift(1).rolling(96, min_periods=32).mean().pow(0.5)
    return rms.clip(lower=1, upper=2).fillna(1)


def read_panel(iv):
    first, second = H[iv]
    mode = "flow" if iv == 15 else "all"
    old = pd.read_csv(DEST / mode / f"returns{iv}.csv").dropna()
    if iv == 15:
        old = pd.concat([pd.read_csv(ROOT / "forecast_15_0.csv"), old], ignore_index=True)
    model = old[["ws"]].copy()
    model["v1mu"] = (old.r7 + old.r8) / 2
    model["v1sd"] = (old.r13 - old.r2) / (2 * Z)
    if not (old.ws + OFFSET[iv] == old.cutoff).all():
        raise ValueError("misaligned V1")
    m = pd.read_csv(ROOT / "minutes.csv.gz").set_index("stamp")
    if iv == 15:
        model = model.sort_values("ws")
        realized = 1e4 * np.log((model.ws + 840).map(m.average) / (model.ws + 540).map(m.btc))
        model["factor"] = lagged_scale(realized / model.v1sd)
    for key, h in [("start", first), ("refresh", second)]:
        f = pd.read_csv(
            ROOT / f"forecast_{iv}_{h}.csv", usecols=["ws", "cutoff", "q0.16", "q0.5", "q0.84"]
        )
        if not (f.ws + (iv - h) * 60 == f.cutoff).all():
            raise ValueError("misaligned V2")
        close = (f.cutoff - 60).map(m.btc)
        f[key + "mu"] = 1e4 * np.log(f["q0.5"] / close)
        f[key + "sd"] = 1e4 * np.log(f["q0.84"] / f["q0.16"]) / (2 * NormalDist().inv_cdf(0.84))
        model = model.merge(f[["ws", key + "mu", key + "sd"]], on="ws", validate="one_to_one")
    if not np.isfinite(model.to_numpy()).all():
        raise ValueError("incomplete panel")
    w = pd.read_csv(DATA / "windows.csv")
    w = w[w.twap & w.iv.eq(iv) & w.ws.isin(model.ws)].sort_values("ws")
    q = query(f"""select ws,t,distance,rv,dv,age,depth,bid,ask,pair_ask,a1,q1,a2,q2,a5,q5
    from '{DATA}/tape.parquet' where iv={iv} and ws>={model.ws.min()}
    and t between {OFFSET[iv] + 5} and {iv * 60 - 90} order by ws,t""")
    s = q[q.ws.isin(w.ws)].merge(model, on="ws", validate="many_to_one")
    if s.duplicated(["ws", "t"]).any():
        raise ValueError("duplicate tick")
    return w[w.ws.isin(s.ws)].copy(), s


def decisions(s, iv, rule, wait):
    h1, h2 = H[iv]
    remaining = iv * 60 - s.t
    # Rules are fixed before reading delayed quotes. 35s reproduces prior clock.
    initial = "v1" if rule in ("v1", "handoff", "calibrated", "pooled", "early_v1") else "start"
    use_late = remaining.le(h2 * 60 - wait["refresh"]) & (
        rule in ("rolling", "handoff", "fast", "blend")
    )
    start_wait = wait[initial] if rule in ("fast", "early_v1") else max(35, wait[initial])
    ready = s.t.ge(OFFSET[iv] + start_wait)
    late = use_late.to_numpy()
    horizon = np.where(late, h2, h1) * 60
    mu = np.where(late, s.refreshmu, s[initial + "mu"])
    sd = np.where(late, s.refreshsd, s[initial + "sd"])
    old = (initial == "v1") & ~late
    # Minute averages already contain the final-minute variance reduction.
    v = sd**2 / (horizon - np.where(old, 0, 40))
    drift = mu / (horizon - np.where(old, 0, 30))
    if rule == "blend":
        v = (v + s.v1sd**2 / (60 * h1)) / 2
        drift = (drift + s.v1mu / (60 * h1)) / 2
        ready &= s.t.ge(OFFSET[iv] + wait["v1"])
    if rule == "calibrated":
        v = v * s.factor**2
    if iv == 60 or rule == "pooled":
        realized = (0.75 * s.rv + 0.25 * s.dv).clip(lower=2)
        v = (v + realized**2 / 60) / 2
    sigma = np.sqrt(v * (remaining - 40) + 4)
    distance = s.distance.abs()
    if iv == 60:
        distance += np.sign(s.distance) * drift * (remaining - 30)
    score = (distance / sigma).map(lambda z: 0.5 + 0.5 * erf(z / sqrt(2)))
    cap = (s.ask + 0.01).clip(upper=0.94)
    edge = score - cap - FEE[iv] * cap * (1 - cap)
    good = (
        ready
        & s.age.between(0, 5000)
        & s.depth.ge(5)
        & s.bid.gt(0)
        & (s.ask - s.bid).between(0.00001, 0.030001)
        & s.ask.between(0.70, 0.94)
        & s.pair_ask.between(0.999999, 1.030001)
        & s.distance.ne(0)
        & np.isfinite(s.distance)
        & (sd > 0)
        & score.ge(0.8)
        & edge.ge(0.025)
    )
    x = s[["ws", "t", "ask", "distance"]].assign(
        up=s.distance > 0, cap=cap, score=score, edge=edge, refresh=late, sigma=sigma
    )
    return x.loc[good].sort_values(["ws", "t"]).drop_duplicates("ws")


def latency(iv):
    a = pd.read_csv(ROOT / "latency_mps.csv")
    m = a[a.iv.eq(iv)].set_index("variant").max_ms
    # 2s budget for candle availability; sum both requests for coincident cutoffs.
    return {
        name: 2 + 2 * m[k] / 1000
        for name, k in [("v1", "V1"), ("start", "V2"), ("refresh", "refresh")]
    }


def forecast_quality(iv, w):
    """Fixed clocks, before conditioning on fills. Label prices are evaluation only."""
    m = pd.read_csv(ROOT / "minutes.csv.gz").set_index("stamp")
    y = w[["ws", "won"]].copy()
    y["strike"] = (y.ws - 60).map(m.average)
    y["terminal"] = (y.ws + 60 * iv - 60).map(m.average)
    results = []
    for key, h in zip(["start", "refresh"], H[iv], strict=True):
        f = pd.read_csv(ROOT / f"forecast_{iv}_{h}.csv")
        x = y.merge(f, on="ws", validate="one_to_one")
        prices = x.filter(regex="^q[0-9]").to_numpy()
        if not np.isfinite(x[["strike", "terminal"]]).all().all():
            raise ValueError("invalid reference")
        p = 1 - np.array(
            [
                np.interp(k, row, [float(z[1:]) for z in f if z.startswith("q")])
                for k, row in zip(x.strike, prices, strict=True)
            ]
        )
        leader = (x.cutoff - 60).map(m.btc) >= x.strike
        for name, mask in {
            "full": x.ws.notna(),
            "earlier": x.ws.lt(SPLIT),
            "recent": x.ws.ge(SPLIT),
        }.items():
            if not mask.any():
                continue
            results.append(
                dict(
                    iv=iv,
                    forecast=key,
                    period=name,
                    n=mask.sum(),
                    hit=100 * ((p[mask] >= 0.5) == x.won[mask]).mean(),
                    leader=100 * (leader[mask] == x.won[mask]).mean(),
                    brier=((p[mask] - x.won[mask].astype(float)) ** 2).mean(),
                    proxy_mismatch=((x.terminal[mask] >= x.strike[mask]) != x.won[mask]).sum(),
                    mae=1e4 * np.log(x["q0.5"][mask] / x.terminal[mask]).abs().mean(),
                )
            )
    pd.DataFrame(results).to_csv(ROOT / f"quality{iv}.csv", index=False)


def evaluate(iv):
    w, s = read_panel(iv)
    forecast_quality(iv, w)
    wait = latency(iv)
    rows = []
    trades = []
    pairs = []
    scores = {}
    parts = (
        {"prior": w.ws.lt(SPLIT), "recent": w.ws.ge(SPLIT), "full": w.ws.notna()}
        if iv == 15
        else {
            "early": w.ws.lt(STOP - 15 * 86400),
            "late": w.ws.ge(STOP - 15 * 86400),
            "full": w.ws.notna(),
        }
    )
    extra = ("pooled", "calibrated") if iv == 15 else ("upsampled", "ensemble")
    for rule in ("v1", "static", "rolling", "handoff", "fast", "blend", "early_v1", *extra):
        panel = s.drop(columns=FUTURE)
        policy = rule
        if rule in ("upsampled", "ensemble"):
            ups = pd.read_csv(ROOT / "upsample60.csv").set_index("ws")
            sd = panel.ws.map((ups.r13 - ups.r2) / (2 * Z))
            mu = panel.ws.map((ups.r7 + ups.r8) / 2)
            if sd.isna().any() or mu.isna().any():
                raise ValueError("missing upsampled forecast")
            if rule == "ensemble":
                sd = np.sqrt((panel.v1sd**2 + sd**2) / 2 + (panel.v1mu - mu) ** 2 / 4)
                mu = (panel.v1mu + mu) / 2
            panel = panel.assign(v1sd=sd, v1mu=mu)
            policy = "v1"
            up = pd.read_csv(ROOT / "upsample_ms.csv")
            wait["v1"] = 2 + 2 * up.loc[~up.warmup, "ms"].max() / 1000 + latency(iv)["v1"] - 2
        o = decisions(panel, iv, policy, wait).join(s[FUTURE])
        for delay in [1, 2, 5]:
            g = fill(o, w, iv, delay)
            if delay == 2:
                trades.append(g.assign(rule=rule))
            ledger = (
                w[["ws"]]
                .merge(o[["ws", "t"]], on="ws", how="left")
                .merge(
                    g[["ws", "ask", "win", "cost", "pnl", "qty", "refresh"]], on="ws", how="left"
                )
            )
            for part, keep in parts.items():
                x = ledger.loc[keep.to_numpy()]
                rows.append(
                    dict(
                        iv=iv,
                        rule=rule,
                        period=part,
                        delay=delay,
                        refreshed=x.refresh.sum(),
                        stress=x.pnl.sum() - 0.01 * x.qty.sum(),
                        **metrics(x),
                    )
                )
                if delay != 2:
                    continue
                scores[part, rule] = x.set_index("ws").pnl
                if rule == "v1":
                    continue
                diff = scores[part, rule].fillna(0) - scores[part, "v1"].fillna(0)
                daily = diff.groupby(diff.index // 86400).sum()
                rng = np.random.default_rng(1212)
                lo, hi = np.quantile(
                    rng.choice(daily.to_numpy(), (10000, len(daily))).sum(axis=1), [0.025, 0.975]
                )
                pairs.append(
                    dict(
                        iv=iv,
                        rule=rule,
                        period=part,
                        delta=diff.sum(),
                        without_best=diff.sum() - daily.max(),
                        low=lo,
                        high=hi,
                    )
                )
    pd.concat(trades).to_csv(ROOT / f"trades{iv}.csv", index=False)
    return pd.DataFrame(rows), pd.DataFrame(pairs)


if __name__ == "__main__":
    a, b = evaluate(15), evaluate(60)
    stats = pd.concat([a[0], b[0]], ignore_index=True)
    stats.to_csv(ROOT / "summary.csv", index=False)
    pd.concat([a[1], b[1]]).to_csv(ROOT / "paired.csv", index=False)
    print(stats[stats.delay.eq(2)].round(2).to_string(index=False))
