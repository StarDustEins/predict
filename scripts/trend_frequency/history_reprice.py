"""Can prior trend, taker flow and their interactions improve the price paid?

Train on a wider panel of BTC quotes, never on the final 30 days. A single outcome
per window is shared by up to three probes, so each window gets total weight one.
"""

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from frequency import DATA, DAY, SPLIT, START, fill
from history import OUT, metrics
from retry import retry


def query(sql):
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "q.csv"
        subprocess.run(["duckdb", "-bail", "-c", f"COPY ({sql}) TO '{out}' (header)"], check=True)
        return pd.read_csv(out)


def panel(iv, windows):
    """Use probes at predetermined times, selecting the lagging or leading BTC side."""
    points = "(305,485,665)" if iv == 15 else "(1205,2105,3005)"
    a = "round(pair_ask-ask,4)" if iv == 15 else "ask"
    up = "distance<0" if iv == 15 else "distance>0"
    tape = DATA / "tape.parquet"
    y = query(f"""select ws,t,{a} as offer,{up} as up from '{tape}'
        where iv={iv} and t in {points} and age between 0 and 5000
        and pair_ask between 0.999999 and 1.040001 and distance<>0
        and ws<{START + (SPLIT - 1) * DAY}""").rename(columns={"offer": "ask"})
    low, high = (0.18, 0.45) if iv == 15 else (0.70, 0.94)
    y = y[y.ask.between(low, high)].copy()
    y = y.merge(windows[["ws", "won"]], on="ws", how="left", validate="many_to_one")
    assert y.won.notna().all()
    y["label"] = (y.up == y.won).astype(float)
    y["weight"] = 1 / y.groupby("ws").ws.transform("size")
    return y


def make_features(q, iv):
    root = DATA.parent / "historical_tape_90d"
    w = iv * 60
    look = 60 if iv == 15 else 300
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "obs.csv"
        q[["ws", "t", "up"]].drop_duplicates().to_csv(src, index=False)
        h = query(f"""
        with bars as (
            select close_ms//1000 stamp, close px, volume v, 2*taker_buy_base-volume f,
            1e4*ln(close/open) r from '{root}/spot_1m.parquet' where symbol='BTC'
        ), pre as (
            select stamp, px, sum(f) over short flow, sum(v) over short vol,
                sqrt(sum(r*r) over short) short_rv, sqrt(sum(r*r) over longwin) long_rv
            from bars window short as (order by stamp rows between {iv - 1} preceding
                and current row),
                longwin as (order by stamp rows between {3 * iv - 1} preceding
                and current row)
        ), sec as (
            select (ts_ms+1)//1000 stamp, btc_mid px from '{root}/spot_1s.parquet'
        ), signal as (select ws,t,if(up,1,-1) as side from '{src}')
        select s.ws,s.t,s.side=1 as up,
            side*1e4*ln(b.px/a.px)/greatest(b.long_rv,1) old_z,
            side*1e4*ln(c.px/b.px)/greatest(c.short_rv,1) last_z,
            side*c.flow/greatest(c.vol,1) as delta,
            side*1e4*ln(e.px/d.px)/sqrt({look}/60.0) pulse,
            side*1e4*ln(d.px/c.px)/sqrt((t-{look}-1)/60.0) early_move,
            ln(greatest(c.short_rv,1)/greatest(b.long_rv/sqrt(3),1)) as relative_vol
        from signal s
        join pre a on a.stamp=s.ws-{4 * w}
        join pre b on b.stamp=s.ws-{w}
        join pre c on c.stamp=s.ws
        join sec d on d.stamp=s.ws+s.t-1-{look}
        join sec e on e.stamp=s.ws+s.t-1
        """)
    result = q.merge(h, on=["ws", "t", "up"], how="left", validate="many_to_one")
    assert np.isfinite(result[h.columns].to_numpy(dtype=float)).all()
    return result


def design(q, history):
    cols = [q.ask, q.t, q.pulse, q.early_move]
    if history:
        cols += [
            q.old_z,
            q.last_z,
            q.delta,
            q.relative_vol,
            q.last_z * q.old_z,
            q.last_z * q.pulse,
            q.last_z * q.early_move,
            q.delta * q.last_z,
        ]
    return np.column_stack(cols)


def calibrate(train, signals, history):
    """Ridge logistic model with ask odds as offset and fixed L2 penalty."""
    assert train.ws.max() < START + (SPLIT - 1) * DAY
    x = design(train, history)
    mu, sd = x.mean(axis=0), x.std(axis=0).clip(min=1e-8)

    def inputs(q):
        z = ((design(q, history) - mu) / sd).clip(-3, 3)
        return np.column_stack([np.ones(len(z)), z]), np.log(q.ask / (1 - q.ask)).to_numpy()

    x, offset = inputs(train)
    w = train.weight.to_numpy()
    y = train.label.to_numpy()
    coef = np.zeros(x.shape[1])
    penalty = np.diag([1] + [25] * (len(coef) - 1))
    for _ in range(15):
        p = 1 / (1 + np.exp(-(x @ coef + offset)))
        grad = x.T @ (w * (p - y)) + penalty @ coef
        hess = (x.T * (w * p * (1 - p))) @ x + penalty
        step = np.linalg.solve(hess, grad)
        coef -= step
        if np.linalg.norm(step) < 1e-8:
            break
    z, off = inputs(signals)
    return 1 / (1 + np.exp(-(z @ coef + off)))


def execution(s, x, iv, cap):
    assert (cap <= s.cap + 1e-9).all()
    w = x[["ws", "twap", "won"]]
    o = s[["ws", "up", "a2", "q2", "a5", "q5"]].assign(cap=cap)
    o = o[o.cap >= 0.20]
    g = retry(o, w, 2, True) if iv == 15 else fill(o, w, iv)
    return x.drop(columns=["pnl", "win", "cost", "qty", "px"]).merge(
        g[["ws", "pnl", "win", "cost", "qty", "px"]], on="ws", how="left", validate="one_to_one"
    )


def paired_ci(change, days, low=SPLIT):
    """95% paired interval from circular three-day blocks, including days with no fills."""
    series = np.bincount(np.asarray(days) - low, weights=change, minlength=90 - low)
    assert len(series) == 90 - low
    rng = np.random.default_rng(91560)
    starts = rng.integers(0, len(series), size=(10000, len(series) // 3))
    totals = sum(series[(starts + i) % len(series)].sum(axis=1) for i in range(3))
    return np.quantile(totals, [0.025, 0.975])


def study(iv):
    x = pd.read_csv(OUT / f"path_{iv}.csv")
    train = panel(iv, x)
    s = x.loc[x.t.notna(), ["ws", "day", "t", "up", "ask", "cap", "won"]].copy()
    if iv == 15:
        prices = pd.read_csv(DATA.parent / "horizons_1544/signal.csv")
        prices = prices[(prices.iv == iv) & (prices.lag == 0)].rename(columns={"sec": "t"})
    else:
        prices = query(f"select ws,t,a2,q2,a5,q5 from '{DATA}/tape.parquet' where iv=60")
    s = s.merge(
        prices[["ws", "t", "a2", "q2", "a5", "q5"]],
        on=["ws", "t"],
        how="left",
        validate="one_to_one",
    )
    s["up"] = s.up.astype(bool)
    # Compute features jointly for efficiency. Scaling and fitting use training data only.
    data = make_features(pd.concat([train, s], ignore_index=True), iv)
    train, s = data.iloc[: len(train)].copy(), data.iloc[len(train) :].copy()
    s["without"] = calibrate(train, s, False)
    s["with_history"] = calibrate(train, s, True)
    s["contribution"] = s.with_history - s.without
    threshold = s.loc[s.day < SPLIT - 1, "contribution"].quantile(0.20)
    weak = s.contribution <= threshold
    s["repriced"] = s.cap.where(~weak, s.ask)
    baseline = execution(s, x, iv, s.cap)
    assert np.allclose(x.pnl, baseline.pnl, equal_nan=True)
    revised = execution(s, x, iv, s.repriced)
    s.to_csv(OUT / f"prices_{iv}.csv", index=False)
    out = []
    print("iv", iv, "training windows", train.ws.nunique(), "threshold", threshold)
    for name, mask in [("test", x.day >= SPLIT), ("twap", (x.day >= SPLIT) & x.twap)]:
        if iv == 15 and name == "twap":
            continue
        test = x[mask]
        q = s[s.ws.isin(test.ws)]
        actual = (q.up == q.won).astype(float)
        brier = {k: ((q[k] - actual) ** 2).mean() for k in ("ask", "without", "with_history")}
        print(name, len(q), "brier", brier)
        for key, rows in [("baseline", baseline), ("reprice", revised)]:
            r = rows[mask]
            diff = r.pnl.fillna(0) - test.pnl.fillna(0)
            lo, hi = paired_ci(diff, test.day)
            out.append(
                dict(
                    iv=iv,
                    period=name,
                    policy=key,
                    **metrics(r),
                    change=diff.sum(),
                    low=lo,
                    high=hi,
                    changed=(diff.abs() > 1e-9).sum(),
                    **{f"brier_{k}": v for k, v in brier.items()},
                )
            )
    return out


if __name__ == "__main__":
    report = pd.DataFrame(study(15) + study(60))
    print(report.round(5).to_string(index=False))
    report.to_csv(OUT / "comparison.csv", index=False)
