"""Fixed-direction pullback experiments on the BTC odds tape. Offline only."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from poly_mm.intel import student_t_cdf_df12

from .anchors import ROOT
from .odds_controls import old_signals
from .odds_pair import DATA, listings, read_books
from .odds_pair import DEST as PREV
from .odds_path import EPS, archive, past, split_market
from .strategy import cost

DEST = ROOT / "pullback"
WAIT = {15: 30, 60: 90}
NEW = {15: "flip", 60: "mid_catch"}
OLD = {15: "steady", 60: "one_cent"}


def valid(age, ask, bid, depth, pair):
    return (
        (age >= 0)
        & (age <= 3000)
        & (ask > bid)
        & (bid > 0)
        & (ask - bid <= 0.03 + EPS)
        & (depth >= 5)
        & (pair >= 1 - EPS)
        & (pair <= 1.03 + EPS)
    )


def load(iv, refresh=False):
    DEST.mkdir(exist_ok=True, parents=True)
    markets = listings()
    m = markets[markets.iv == iv].sort_values("ws").reset_index(drop=True)
    grid = archive(iv, m, refresh)
    path = DEST / f"spot{iv}.npy"
    if (
        refresh
        or not path.exists()
        or path.stat().st_mtime < (DATA / "paths.parquet").stat().st_mtime
    ):
        d = read_books(f"select ws,t,spot from 'paths.parquet' where iv={iv} order by ws,t")
        assert np.array_equal(d.ws, np.repeat(m.ws.values, iv * 60))
        assert np.array_equal(d.t, np.tile(np.arange(iv * 60), len(m)))
        np.save(path, d.spot.to_numpy().reshape(len(m), -1))
    return m, grid, np.load(path, mmap_mode="r")


def trend_anchors(iv, grid, *, lag=0, threshold=1, step=1, phase=0):
    """First confirmed lead after halfway. A second experiment also requires a rising ask."""
    records = []
    for first in range(0, len(grid), 200):
        g = grid[first : first + 200]
        age, ub, ua, uq, db, da, dq, z, _ = g.transpose(2, 0, 1)
        z = past(z, lag)
        t = np.arange(g.shape[1])
        time = (t >= iv * 30) & (t <= iv * 60 - 90) & (t % step == phase)
        local = []
        for up, ask, bid, q, lead in [(True, ua, ub, uq, z), (False, da, db, dq, -z)]:
            ok = valid(age, ask, bid, q, da + ua)
            stayed = np.cumsum(lead >= 0.5, axis=1)
            stayed[:, 31:] = stayed[:, 31:] - stayed[:, :-31]
            ready = time & ok & (ask >= 0.70) & (ask <= 0.95) & (lead >= threshold) & (stayed == 31)
            rising = ready & (ask - past(ask, 30) >= 0.02 - EPS) & (past(ok.astype(float), 30) == 1)
            for kind, cond in [("trend", ready), ("rising", rising)]:
                i = np.flatnonzero(cond.any(1))
                local.append(
                    pd.DataFrame(dict(group=kind, i=first + i, t=cond[i].argmax(1), up=up))
                )
        records.append(pd.concat(local).sort_values("t").drop_duplicates(["group", "i"]))
    return pd.concat(records, ignore_index=True)


def anchors(iv, m, grid, **kwargs):
    signals = trend_anchors(iv, grid, **kwargs)
    prev = pd.read_csv(PREV / "watch.csv")
    old = old_signals()
    parts = [signals]
    for frame, name in ((prev, NEW[iv]), (old, OLD[iv])):
        a = frame[frame.iv == iv].copy()
        i = pd.Index(m.ws).get_indexer(a.ws)
        t = a.t.to_numpy() if "t" in a else (iv * 60 - a.remaining).to_numpy(dtype=int)
        assert (i >= 0).all() and a.ws.is_unique
        parts.append(pd.DataFrame(dict(group=name, i=i, t=t, up=a.up.values)))
    out = pd.concat(parts, ignore_index=True).sort_values(["group", "i"]).reset_index(drop=True)
    out["ws"] = m.ws.values[out.i]
    cut = split_market(iv, m, "late").ws.min()
    out["phase"] = np.where(out.ws < cut, "early", "late")
    return out


@dataclass
class Path:
    ask: np.ndarray
    z: np.ndarray
    spot: np.ndarray
    impulse: np.ndarray
    ok: np.ndarray
    age: np.ndarray
    p: np.ndarray


def paths(iv, g, spot, a, wait=None, lag=0):
    i = a.i.values[:, None]
    up = a.up.values[:, None]
    start = a.t.values[:, None]
    time = start + np.arange((wait or WAIT[iv]) + 1)
    decision = time <= iv * 60 - 10
    t = np.minimum(time, iv * 60 - 1)
    u = g[i, t]
    age, ub, ua, uq, db, da, dq, _, _ = u.transpose(2, 0, 1)
    ask = np.where(up, ua, da)
    bid = np.where(up, ub, db)
    depth = np.where(up, uq, dq)
    z, p = g[i, t - lag, 7], g[i, t - lag, 8]
    ok = decision & valid(age, ask, bid, depth, ua + da)
    s = spot[i, t - lag]
    side = np.where(up, 1.0, -1.0)
    move = side * 1e4 * np.log(s / s[:, :1])
    impulse = side * 1e4 * np.log(s / spot[i, t - lag - 10])
    return Path(ask, z * side, move, impulse, ok, age, np.where(up, p, 1 - p))


def masks(p, drop=0.02, retained=0.75, impulse=3.5, step=1, drawdown=3.5, reclaim=1.5, iv=None):
    """Each mask is a separate first opportunity. Invalid or flipped leads end guarded waits."""
    ask, z, s = p.ask, p.z, p.spot
    gap = ask[:, :1] - ask
    j = np.arange(ask.shape[1])
    watched = j % step == 0
    live = (j > 0) & watched & p.ok
    positive = np.logical_and.accumulate(z > 0, axis=1)
    intact = live & positive & (z >= retained * z[:, :1])
    dip = gap >= drop - EPS
    low = np.minimum.accumulate(np.where(p.ok & watched, ask, np.inf), axis=1)
    trough = np.minimum.accumulate(np.where(watched, s, np.inf), axis=1)
    # A snap-back uses only post-confirmation spot movement and a fresh L1.
    snap = (j >= 10) & (p.impulse >= impulse - EPS) & (p.age <= 1000)
    bounce = (ask - low >= 0.01 - EPS) & (ask[:, :1] - low >= drop - EPS) & (gap >= 0.01 - EPS)
    # Literal spot drawdown followed by a recovery from that low, no price chase.
    spot_turn = (trough <= -drawdown + EPS) & (s - trough >= reclaim - EPS) & (gap >= 0.01 - EPS)
    peak = np.maximum.accumulate(np.where(p.ok & watched, ask, -np.inf), axis=1)
    rules = dict(
        now=np.broadcast_to(j == 0, ask.shape),
        limit=np.broadcast_to(j == 0, ask.shape),
        clock=live & (j == 10) & (gap >= -EPS),
        dip=live & dip,
        intact=intact & dip,
        firm=intact & dip & (z >= z[:, :1]),
        bounce=intact & bounce & (p.impulse > 0),
        snap=intact & dip & snap,
        spot=intact & spot_turn,
        spot_snap=intact & spot_turn & snap,
        peak=intact & (peak - ask >= drop - EPS) & (gap >= 0.01 - EPS),
    )
    if iv:
        # Use the V3 valuation transform as a separate screen on our TWAP proxy.
        candidate = intact & dip
        fair = np.zeros_like(z)
        fair[candidate] = np.fromiter(map(student_t_cdf_df12, z[candidate]), dtype=float)
        rules["value"] = candidate & (fair - cost(iv, ask) >= 0.06 - EPS)
        rules["value_snap"] = rules["value"] & snap
    return rules


def decisions(p, rules, drop=0.02):
    i = np.arange(len(p.ask))
    for name, mask in rules.items():
        t = mask.argmax(axis=1)
        yes = mask.any(1)
        px = p.ask[i, t] - (drop if name == "limit" else 0)
        yield name, np.where(yes, t, -1), np.where(yes, px, np.nan)


def execute(iv, g, m, a, p, d, delay):
    name, offset, limit = d
    i = a.i.to_numpy()
    t = a.t.to_numpy()
    up = a.up.to_numpy()
    entry = offset >= 0
    when = np.maximum(offset, 0)
    obs = g[i, t + when + delay]
    ask = np.where(up, obs[:, 2], obs[:, 5])
    size = np.where(up, obs[:, 3], obs[:, 6])
    qty = np.where(entry & (ask > 0) & (ask <= limit + EPS) & (size > 0), np.minimum(size, 5), 0)
    px = np.where(qty > 0, ask, 0)
    win = (m.won.values[i] == up).astype(float)
    c = cost(iv, px)
    rows = np.arange(len(a))

    def seen(x):
        return np.where(entry, x[rows, when], np.nan)

    return pd.DataFrame(
        dict(
            iv=iv,
            group=a.group.to_numpy(),
            phase=a.phase.to_numpy(),
            ws=a.ws.to_numpy(),
            t=t,
            up=up,
            rule=name,
            delay=delay,
            offset=offset,
            anchor=p.ask[:, 0],
            limit=limit,
            initial_z=p.z[:, 0],
            z=seen(p.z),
            move=seen(p.spot),
            impulse=seen(p.impulse),
            initial_p=p.p[:, 0],
            p=seen(p.p),
            arrival=np.where(entry, ask, np.nan),
            depth=np.where(entry, size, np.nan),
            stale=(qty > 0) & ~((obs[:, 0] >= 0) & (obs[:, 0] <= 3000)),
            win=win,
            qty=qty,
            price=px,
            cost=qty * c,
            pnl=qty * (win - c),
            limit_net=qty * (win - cost(iv, np.nan_to_num(limit))),
        )
    )
