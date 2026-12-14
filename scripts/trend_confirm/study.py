"""BTC hourly and four-hour trend confirmation. No order submission or live imports."""

from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data/research/trend_v1"
START = 1789257600
DAY = 86400
CUT = START + 60 * DAY
END = START + 90 * DAY
RULES = ("lead", "pressure", "build", "unwind", "absorb", "retest")


def signals(x):
    """Use only completed bars and OI at least one 5m observation behind."""
    s = x.copy()
    sign = np.sign(s.distance)
    s["up"] = sign > 0
    s["sigma"] = (0.75 * s.spot_rv_60m_bps + 0.25 * s.dvol_1m_bps).clip(lower=2)
    s["z"] = s.distance.abs() / (s.sigma * np.sqrt(s.iv - s.t / 60))
    s["fair"] = s.z.map(lambda v: 0.5 + 0.5 * erf(v / sqrt(2)))
    hour = (s.stamp // 3600) % 24
    expiry = (s.ws // 3600 + s.iv // 60) % 24
    allowed = np.where(
        s.iv.eq(60),
        ~hour.isin([0, 8, 16]) & ~expiry.isin([0, 8, 16]),
        ~hour.isin([0, 20, 21]) & expiry.ne(0),
    )
    r5 = s.btc_ret_5m_bps * sign
    r15 = s.ret15 * sign
    spot = s.spot_ofi_5m * sign
    perp = s.perp_ofi_5m * sign
    # Keep the live HAR exhaustion veto. Positive OFI means a taker-buy majority.
    s["lead"] = (
        allowed
        & (r5.abs() <= np.where(s.iv.eq(60), 45, 55))
        & (s.perp_ofi_15m * sign <= np.where(s.iv.eq(60), 0.22, 0.24))
    )
    s["pressure"] = s.lead & (r15 > 0) & (r5 > 0) & (s.perp5 * sign > 0) & (spot > 0) & (perp > 0)
    s["build"] = s.pressure & (s.oi15 > 0)
    s["unwind"] = s.pressure & (s.oi15 < 0)
    s["absorb"] = s.lead & (r15 > 0) & (r5 > 0) & (spot > 0) & (perp < 0) & (s.oi15 > 0)
    s["retest"] = (
        s.lead
        & (r15 > 0)
        & (r5 <= 0)
        & (r5 >= -s.sigma * sqrt(5))
        & (s.spot_ofi_15m * sign > 0)
        & (s.oi15 > 0)
    )
    return s


def select(s, rule, z, lo, priced=True):
    cutoff = np.where(s.iv.eq(60), 120, 180)
    clock = (
        s.iv.isin([60, 240])
        & (s.t % 60 == 0)
        & (s.t >= s.iv * 30)
        & (s.t + 30 < s.iv * 60 - cutoff)
    )
    mask = clock & s[rule] & s.z.ge(z)
    if not priced:
        return s[mask].drop_duplicates(["iv", "ws"])
    hourly = s.iv.eq(60)
    ask = s.ua.where(s.up, s.da)
    bid = s.ub.where(s.up, s.db)
    depth = s.uq.where(s.up, s.dq)
    quote = ask
    cap = np.minimum(quote + 0.02, 0.94)
    good_book = (
        s.age.between(0, 5000)
        & (depth >= 5)
        & (bid > 0)
        & (ask > bid)
        & ((ask - bid) <= 0.030001)
        & ((s.ua + s.da).between(1, 1.030001))
    )
    eligible = (
        mask
        & good_book
        & quote.between(lo, 0.94)
        & (s.fair >= cap + 0.01 * cap * (1 - cap) + np.where(hourly, 0.02, 0.025))
    )
    return s.assign(quote=quote, cap=cap)[eligible].drop_duplicates(["iv", "ws"])


def execute(o, delay=2):
    if o.empty:
        return o.assign(px=np.nan, shares=np.nan)
    px = o[f"ua{delay}"].where(o.up, o[f"da{delay}"])
    q = o[f"uq{delay}"].where(o.up, o[f"dq{delay}"])
    shares = q.clip(upper=5)
    valid = (px > 0) & (px <= o.cap + 1e-8) & (shares > 0)
    return o.assign(px=px, shares=shares)[valid]


def settle(g):
    assert not g.duplicated(["iv", "ws"]).any()
    win = g.up.eq(g.won)
    cost = g.shares * g.px * (1 + 0.01 * (1 - g.px))
    return g.assign(win=win, cost=cost, pnl=g.shares * win - cost)


def metrics(g):
    if not len(g):
        return {"n": 0}
    cum = g.pnl.cumsum()
    return dict(
        n=len(g),
        wins=g.win.sum(),
        wr=g.win.mean() * 100,
        paid=g.cost.sum(),
        unit=g.cost.sum() / g.shares.sum() * 100,
        pnl=g.pnl.sum(),
        stress=g.pnl.sum() - 0.01 * g.shares.sum(),
        roi=100 * g.pnl.sum() / g.cost.sum(),
        dd=(cum.cummax().clip(lower=0) - cum).max(),
        streak=(~g.win).groupby(g.win.cumsum()).sum().max(),
        next5=(g.future5 * np.where(g.up, 1, -1)).mean(),
    )


def read(filename="features.csv"):
    x = pd.read_csv(DATA / filename).sort_values(["iv", "ws", "t"])
    assert not x.duplicated(["iv", "ws", "t"]).any()
    assert ((x.stamp == x.ws + x.t) & (x.t >= x.iv * 30) & (x.t + 35 < x.iv * 60)).all()
    return signals(x)


def train(s):
    # Optimize only on the first 60 days. Compare the unfiltered reference separately.
    rows = []
    s = s[(s.iv == 60) & (s.ws < CUT)]
    for rule in RULES:
        for z in (1, 1.5, 2):
            for lo in (0.70, 0.80):
                o = select(s, rule, z, lo)
                g = settle(execute(o))
                row = dict(rule=rule, z=z, lo=lo, signals=len(o), **metrics(g))
                for i in range(3):
                    part = g[(g.ws - START) // (20 * DAY) == i]
                    row[f"p{i}"] = part.pnl.sum()
                row["worst_delay"] = min(settle(execute(o, d)).pnl.sum() for d in (1, 2, 5))
                rows.append(row)
    r = pd.DataFrame(rows)
    r["score"] = r[["stress", "worst_delay"]].min(axis=1) - r.dd / 2
    r["eligible"] = (
        (r.rule != "lead")
        & (r.n >= 40)
        & (r.wr >= 85)
        & (r.score > 0)
        & (r[["p0", "p1", "p2"]].gt(0).sum(axis=1) >= 2)
    )
    r = r.sort_values(["eligible", "score", "wr"], ascending=False)
    r.to_csv(DATA / "training.csv", index=False)
    print(r.head(8).round(2).to_string(index=False))


if __name__ == "__main__":
    train(read())
