"""Offline BTC 15m / 1h incremental alpha study. Never connects to a trading service."""

from math import erf, sqrt

import numpy as np
import pandas as pd
from frequency import DATA, FEE, SPLIT
from history import metrics
from history_reprice import paired_ci, query

OUT = DATA / "alpha"
DELAYS = (1, 2, 5)


def factors(s):
    """Orient the factors so that smaller values represent the hypothesized adverse tail."""
    side = s.side
    pressure = np.log1p(s.bid_depth) - np.log1p(s.depth)
    prev = np.log1p(s.bid10) - np.log1p(s.depth10)
    return pd.DataFrame(
        {
            "coinbase": side * s.cb,
            "premium_change": side * s.cb_move,
            "cash_lead": side * (s.sf - s.pf),
            "perp_overheat": -side * s.basis,
            "spot_accel": side * (s.sf - s.slow),
            "perp_accel": side * (s.pf - s.ps),
            "eth_confirm": side * s.eth30,
            "eth_residual": side * (s.eth120 - s.ret120),
            "bid_support": pressure,
            "rebuild": pressure - prev,
            "overreaction": s.ask10 - s.ask,
            "divergence": side * s.ret30 / s.rv.clip(lower=2) - (s.ask - s.ask30) * 10,
            "impulse_fade": side * (s.ret10 - (s.ret30 - s.ret10) / 2),
            "near_vol": -abs(s.ret120) / s.dv.clip(lower=2),
            "vol_premium": -s.vr,
        }
    ).replace([np.inf, -np.inf], np.nan)


def late_signal(x):
    """A new opportunity only after the original strategy's entry deadline has passed."""
    s = x[x.late & x.twap & x.orig.isna()].copy()
    assert (s.tau < np.where(s.iv == 15, 135, 90)).all()
    assert (s.fixed == (59 - s.tau).clip(lower=0)).all()
    r = (s.tau + 1) / 60
    var = np.where(r >= 1, r - 2 / 3, r**3 / 3)
    sigma = (0.75 * s.rv + 0.25 * s.dv).clip(lower=3)
    z = 1e4 * np.abs(np.log(s.projection / s.strike)) / np.sqrt(var * sigma**2 + 2**2)
    s["fair"] = z.map(lambda a: 0.5 + 0.5 * erf(a / sqrt(2)))
    s["cap"] = (s.ask + 0.02).clip(upper=0.94)
    cost = s.cap + s.iv.map(FEE) * s.cap * (1 - s.cap)
    good = (
        s.age.between(0, 1000)
        & s.depth.ge(5)
        & s.bid.gt(0)
        & (s.ask - s.bid).between(0.00001, 0.030001)
        & s.pair_ask.between(0.999999, 1.030001)
        & s.ask.between(0.70, 0.94)
        & (s.fair - cost).ge(0.02)
        & z.ge(1.5)
        & s.r5.abs().le(45)
        & (s.pf * s.side).le(0.22)
    )
    return s[good].sort_values(["ws", "t"]).drop_duplicates("cid")


def execute(o, quotes, delay):
    assert not o.cid.duplicated().any()
    o = o.copy()

    def at(k):
        return (
            quotes[quotes.k == k]
            .set_index(["cid", "t"])[["a", "q"]]
            .reindex(pd.MultiIndex.from_frame(o[["cid", "t"]]))
            .set_axis(o.index)
        )

    a = at(delay)
    b = at(delay + 3)
    retry = ~o.late & o.iv.eq(15) & a.a.gt(0) & (a.a.gt(o.cap + 1e-8) | a.q.eq(0))
    px = a.a.where(~retry, b.a)
    qty = a.q.where(~retry, b.q).clip(upper=5)
    ok = px.gt(0) & px.le(o.cap + 1e-8) & qty.gt(0)
    o["px"] = px.where(ok)
    o["qty"] = qty.where(ok)
    o["cost"] = o.qty * o.px * (1 + o.iv.map(FEE) * (1 - o.px))
    return o


def settle(w, o):
    cols = ["cid", "t", "ask", "cap", "up", "px", "qty", "cost"]
    x = w.merge(o[cols], on="cid", how="left", validate="one_to_one").sort_values("ws")
    x["win"] = x.up.eq(x.won).astype(float).where(x.qty.notna())
    x["pnl"] = x.win * x.qty - x.cost
    return x


def screen(s, ledgers):
    """One predeclared sign per factor. Compare keeping all orders vs vetoing lowest 8%."""
    assert s.day.max() < SPLIT
    assert all(x.day.max() < SPLIT for x in ledgers.values())
    rows = []
    for name, v in factors(s).items():
        cutoff = v.quantile(0.08)
        skip = s.cid[v.lt(cutoff)]
        r = dict(factor=name, cutoff=cutoff, missing=v.isna().sum(), excluded=len(skip))
        for delay, x in ledgers.items():
            blocked = x.cid.isin(skip)
            delta = -x.pnl.where(blocked, 0).fillna(0)
            r[f"gain{delay}"] = delta.sum()
            if delay == 2:
                r.update(
                    first=delta[x.day < 30].sum(),
                    second=delta[x.day >= 30].sum(),
                    n=x.pnl[blocked].count(),
                    retention=x.pnl[~blocked].count() / x.pnl.count(),
                )
        rows.append(r)
    table = pd.DataFrame(rows)
    table["worst"] = table[["gain1", "gain2", "gain5"]].min(axis=1)
    table["eligible"] = (
        (table.worst > 0)
        & (table["first"] > 0)
        & (table.second > 0)
        & (table.retention >= 0.90)
        & (table.n >= 10)
        & (table.missing <= len(s) * 0.1)
    )
    return table.sort_values(["eligible", "worst", "factor"], ascending=[False, False, True])


def summary(x, base, iv, policy, period, delay):
    assert x.cid.equals(base.cid)
    change = x.pnl.fillna(0) - base.pnl.fillna(0)
    days = change.groupby(x.day).sum()
    lo, hi = paired_ci(change, x.day) if period not in ("train", "pre") else (np.nan, np.nan)
    return dict(
        iv=iv,
        period=period,
        policy=policy,
        delay=delay,
        **metrics(x),
        delta=change.sum(),
        low=lo,
        high=hi,
        ex_best=change.sum() - days.max(),
        stress=x.pnl.sum() - 0.01 * x.qty.sum(),
        active=x.day[x.pnl.notna()].nunique(),
    )


def run(iv, signals, quotes):
    ref = pd.read_csv(DATA / f"opportunities_{iv}.csv")
    w = ref[["day", "cid", "iv", "ws", "twap", "won"]]
    x = signals[signals.iv == iv].copy()
    b = x[~x.late].copy()
    b["cap"] = b.orig_cap
    assert np.allclose(b.ask, b.orig_ask) and b.orig.notna().all()
    fills = {d: execute(b, quotes, d) for d in DELAYS}
    ledger = {d: settle(w, o) for d, o in fills.items()}
    for k in ("pnl", "qty", "cost"):
        assert np.allclose(ledger[2][k], ref[k], equal_nan=True), k
    train = b[b.day < SPLIT]
    results = screen(train, {d: v[v.day < SPLIT] for d, v in ledger.items()})
    results.to_csv(OUT / f"screen_{iv}.csv", index=False)
    print(iv, results.head(4).round(3).to_string(index=False))
    winner = results.loc[results.eligible].head(1)
    omit = []
    if len(winner):
        rule = winner.iloc[0]
        omit = b.cid[factors(b)[rule.factor].lt(rule.cutoff)]
    late = late_signal(x)
    assert not set(b.cid) & set(late.cid)
    rows = []
    for d in DELAYS:
        old = fills[d]
        add = execute(late, quotes, d)
        policies = {"baseline": old, "extra": add, "combined": pd.concat([old, add])}
        if len(winner):
            policies["screened"] = old[~old.cid.isin(omit)]
        for policy, o in policies.items():
            m = settle(w, o)
            if d == 2:
                m.to_csv(OUT / f"{iv}_{policy}.csv", index=False)
            for period, keep in [
                ("train", m.day < SPLIT),
                ("test", m.day >= SPLIT),
                ("current", (m.day >= SPLIT) & m.twap),
            ]:
                if iv == 15 and period == "current":
                    continue
                base = ledger[d][keep].copy()
                if policy == "extra":
                    base["pnl"] = 0.0
                rows.append(summary(m[keep], base, iv, policy, period, d))
    return rows


def load_inputs(include_excluded=False):
    signals = query(
        f"select * replace(coalesce(up,false) as up) from '{OUT}/signals.parquet' order by iv,ws,t"
    )
    quotes = query(f"select * from '{OUT}/execution.parquet'")
    assert not signals.duplicated(["cid", "t"]).any()
    assert not quotes.duplicated(["cid", "t", "k"]).any()
    assert (signals.last_spot == signals.ws + signals.t - 1).all()
    assert (signals.ws + signals.t - signals.last_intel).between(1, 60).all()
    assert "won" not in signals
    if not include_excluded:
        signals = signals[signals.late | signals.orig.notna()]
    return signals, quotes


if __name__ == "__main__":
    signals, quotes = load_inputs()
    res = pd.DataFrame(run(15, signals, quotes) + run(60, signals, quotes))
    res.to_csv(OUT / "study.csv", index=False)
    print(res[res.delay == 2].round(3).to_string(index=False))
