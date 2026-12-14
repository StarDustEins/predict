"""High participation BTC 90-97c entries, based on the visible close path only."""

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .anchors import OUT, ROOT, SOURCE, slug
from .extension import FRESH
from .odds_path import split_market
from .pullback import load
from .strategy import cost

DEST = ROOT / "t60_entry"
H = 180
LOW = 0.90
HIGH = 0.97
EPS = 1e-8


@dataclass
class Panel:
    iv: int
    m: pd.DataFrame
    feat: dict
    book: np.ndarray
    high: float = HIGH


def rolling(values, n):
    x = np.nan_to_num(values)
    sums = np.cumsum(np.pad(x, ((0, 0), (1, 0))), axis=1)
    counts = np.cumsum(np.pad(np.isfinite(values), ((0, 0), (1, 0))), axis=1)
    return np.where(counts[:, n:] - counts[:, :-n] == n, (sums[:, n:] - sums[:, :-n]) / n, np.nan)


def reference(m):
    cache = {}
    for loc in (OUT, FRESH):
        cache.update(json.loads((loc / "anchors.json").read_text()))
    files = [pd.read_csv(loc / "context.csv").assign(is_new=(loc == FRESH)) for loc in (OUT, FRESH)]
    f = pd.concat(files)
    recent = m.merge(
        f.loc[f.horizon == 180, ["iv", "ws", "recent", "is_new"]],
        on=["iv", "ws", "is_new"],
        validate="1:1",
        how="left",
    )
    short = [cache[slug(5, ts - 300)] for ts in m.expiry]
    assert all(x["source"] == SOURCE and x["strike"] > 0 for x in short)
    return m.strike.values * recent.recent.values / np.array([x["strike"] for x in short])


def features(spot, ref, sigma, lag=1):
    """spot[:, -1] is observed at r=1, using the close ending at expiry-2s."""
    if lag not in (1, 2, 3):
        raise ValueError("lag must be 1, 2 or 3")
    r = np.arange(H, 0, -1)
    x = spot[:, -(H + 79) - lag + 1 : spot.shape[1] - lag + 1]
    recent = rolling(x, 60)
    now = x[:, -H:]
    moving = recent[:, -H:]
    drift = 1e4 * np.log(moving / recent[:, -H - 5 : -5])
    slope = 1e4 * np.log(now / x[:, -H - 5 : -5])
    left = r + lag
    known = np.maximum(60 - left, 0)
    acc = np.cumsum(np.where(known > 0, now, 0), axis=1)
    projected = (acc + now * (60 - known)) / 60
    margin = 1e4 * np.log(projected / ref[:, None])
    # Signed average shock from the last spot needed over all unobserved seconds.
    need = (projected - ref[:, None]) * 60 / np.minimum(left, 60) / now * 1e4
    risk_time = np.where(left >= 60, left - 40, left**3 / 10800)
    risk = np.sqrt(4 + sigma[:, None] ** 2 * risk_time / 60)
    return dict(
        roll=1e4 * np.log(moving / ref[:, None]),
        drift=drift,
        slope=slope,
        margin=margin,
        need=need,
        z=margin / risk,
    )


def build(iv, lag=1, proxy=False, period="all", high=HIGH):
    markets, g, spot = load(iv)
    ref = markets.proxy.values if proxy else reference(markets)
    assert np.isfinite(ref).all()
    if period != "all":
        part = split_market(iv, markets, period)
        ix = np.flatnonzero(markets.ws.isin(part.ws))
    else:
        ix = np.arange(len(markets))
    m = markets.iloc[ix].reset_index(drop=True)
    f = features(spot[ix, -(H + 82) :], ref[ix], m.sigma.values, lag)
    book = g[ix, -H:, :7]
    return orient(iv, m, f, book, high)


def orient(iv, m, f, book, high=HIGH):
    """Sign BTC features in the direction of the in-band outcome."""
    age, ub, ua, uq, db, da, dq = book.transpose(2, 0, 1)
    up = (ua >= LOW) & (ua <= high)
    down = (da >= LOW) & (da <= high)
    ask = np.where(up, ua, da)
    bid = np.where(up, ub, db)
    depth = np.where(up, uq, dq)
    f = {k: np.where(up, v, -v) for k, v in f.items()}
    f.update(
        age=age,
        up=up,
        ask=ask,
        bid=bid,
        depth=depth,
        touch=up | down,
        valid=(up ^ down) & (depth > 0) & (age >= 0) & (age <= 3000) & (bid > 0) & (ask > bid),
    )
    return Panel(iv, m, f, book, high)


def gates(f):
    z = f["z"]
    agree = f["margin"] > 0
    rolling_ok = f["roll"] > 0
    trend = f["drift"] >= 0
    return {
        "first": np.ones_like(agree),
        "rolling": rolling_ok,
        "slope": trend,
        "project": agree,
        "project_roll": agree & rolling_ok,
        "project_slope": agree & trend,
        "project_either": agree & (trend | rolling_ok),
        "calm": agree & (f["slope"] >= -2),
        "half": z >= 0.5,
        "unit": z >= 1,
        "strong": z >= 1.5,
        "shock5": f["need"] >= 5,
        "shock10": f["need"] >= 10,
        "avoid_turn": agree & ((f["slope"] >= -2) | (z >= 1)),
    }


def first(mask):
    has = mask.any(axis=1)
    return np.where(has, mask.argmax(axis=1), -1)


def choose(panel, h, gate, cutoff=3, step=1, phase=0, min_depth=0):
    f = panel.feat
    r = np.arange(H, 0, -1)
    band = f["valid"] & (r <= h) & (r >= cutoff) & (r % step == phase) & (f["depth"] >= min_depth)
    return first(band & gate)


def fill(panel, j, side, delay, size, cap, fok=False):
    i = np.arange(len(j))
    within = (j >= 0) & (j + delay < H)
    arrived = panel.book[i, np.where(within, j + delay, 0)]
    px = np.where(side, arrived[:, 2], arrived[:, 5])
    qty = np.where(side, arrived[:, 3], arrived[:, 6])
    executable = within & (px > 0) & (px <= cap + EPS) & (qty > 0)
    q = np.where(executable, np.minimum(size, qty), 0)
    if fok:
        q = np.where(q >= size, size, 0)
    return (
        q,
        np.where(within, px, np.nan),
        np.where(within, qty, np.nan),
        np.where(within, arrived[:, 0], np.nan),
    )


def replay(panel, j, delay=2, size=100, slip=1.0, fok=False):
    i = np.arange(len(j))
    f = panel.feat
    t = np.maximum(j, 0)
    side = f["up"][i, t]
    cap = np.minimum(panel.high, f["ask"][i, t] + slip)
    q, px, qty, age = fill(panel, j, side, delay, size, cap, fok)
    price = np.where(q > 0, px, 0)
    win = side == panel.m.won.values
    out = dict(
        ws=panel.m.ws.values,
        iv=panel.iv,
        j=j,
        r=np.where(j >= 0, H - j, 0),
        fired=j >= 0,
        win=win,
        cap=np.where(j >= 0, cap, np.nan),
        price=price,
        q=q,
        arrive_ask=px,
        arrive_qty=qty,
        arrive_age=age,
        spend=q * cost(panel.iv, price),
        pnl=q * (win - cost(panel.iv, price)),
        limit_net=q * (win - cost(panel.iv, np.where(q > 0, cap, 0))),
    )
    for k in ["up", "ask", "depth", "age", "margin", "need", "z", "roll", "drift", "slope"]:
        out[k] = f[k][i, t] if k == "up" else np.where(j >= 0, f[k][i, t], np.nan)
    out["archive_net"] = q * (win - price - panel.m.rate.values * price * (1 - price))
    return pd.DataFrame(out)


def stats(t, size):
    a = t[t.fired]
    u = t[t.q > 0]
    q = u.q.sum()
    net = t.pnl.sum()
    spend = t.spend.sum()
    walk = np.r_[0, t.pnl.cumsum().values]
    return dict(
        n=len(t),
        signals=len(a),
        fills=len(u),
        wins=int(u.win.sum()),
        full=(u.q >= size).sum(),
        shares=q,
        capital=spend,
        volume=q / (size * len(t)) if len(t) else np.nan,
        rate=len(u) / len(t) if len(t) else np.nan,
        lead_win=a.win.mean(),
        hit=u.win.mean(),
        hit_shares=(u.q * u.win).sum() / q if q else np.nan,
        hurdle=spend / q if q else np.nan,
        roi=100 * net / spend if spend else np.nan,
        net=net,
        drawdown=(np.maximum.accumulate(walk) - walk).max(),
        archive=t.archive_net.sum(),
        half_cent=net - 0.005 * q,
        conservative=t.limit_net.sum(),
        below=(u.price < LOW).sum(),
        stale=(u.arrive_age > 3000).sum(),
        median_r=a.r.median(),
    )


def scan(period):
    DEST.mkdir(exist_ok=True, parents=True)
    results = []
    for iv in (15, 60):
        p = build(iv, period=period)
        f = p.feat
        for h in [10, 15, 20, 30, 45, 60, 90, 120, 180]:
            seen = first(f["touch"] & (np.arange(H, 0, -1) <= h) & (np.arange(H, 0, -1) >= 3))
            touched = (seen >= 0).sum()
            for name, ok in gates(f).items():
                j = choose(p, h, ok)
                for size in (5, 100, 500):
                    t = replay(p, j, size=size)
                    results.append(
                        dict(iv=iv, h=h, rule=name, size=size, touched=touched, **stats(t, size))
                    )
    out = pd.DataFrame(results)
    out.to_csv(DEST / f"grid_{period}.csv", index=False)
    cols = "iv h rule touched signals fills full wins hit_shares hurdle net half_cent".split()
    print(out[(out.h == 60) & (out["size"] == 100)][cols].round(4).to_string(index=False))


if __name__ == "__main__":
    import sys

    scan(sys.argv[1] if len(sys.argv) > 1 else "early")
