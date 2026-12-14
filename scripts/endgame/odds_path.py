"""First opportunities after changes of BTC intraday odds, research only."""

import argparse

import numpy as np
import pandas as pd

from .odds_pair import DATA, DELAYS, DEST, listings, read_books
from .strategy import cost

FIELDS = "age_ms ub ua uq db da dq z p_up".split()
DAY = 86400
TAIL = {15: 180, 60: 600}
MIDDLE = {15: 450, 60: 1800}
EPS = 1e-8


def archive(iv, m, refresh):
    path = DEST / f"grid{iv}.npy"
    if refresh or not path.exists():
        columns = ",".join(FIELDS)
        q = f"select ws,t,{columns} from 'paths.parquet' where iv={iv} order by ws,t"
        df = read_books(q)
        n = iv * 60
        assert np.array_equal(df.ws, np.repeat(m.ws.values, n))
        assert np.array_equal(df.t, np.tile(np.arange(n), len(m)))
        x = df[FIELDS].to_numpy().reshape(len(m), n, len(FIELDS))
        np.save(path, x)
        np.save(path.with_suffix(".ws.npy"), m.ws.values)
    assert np.array_equal(np.load(path.with_suffix(".ws.npy")), m.ws.values)
    assert path.stat().st_mtime_ns >= (DATA / "paths.parquet").stat().st_mtime_ns
    return np.load(path, mmap_mode="r")


def past(x, seconds):
    if not seconds:
        return x
    out = np.full_like(x, np.nan)
    out[:, seconds:] = x[:, :-seconds]
    return out


def signals(iv, grid, up, lag=0, look=30):
    # Score arrays depend only on current and earlier features for a fixed direction.
    a, ub, ua, uq, db, da, dq, raw, pup = grid.transpose(2, 0, 1)
    ask, bid, depth, z, prob = (ua, ub, uq, raw, pup) if up else (da, db, dq, -raw, 1 - pup)
    z = past(z, lag)
    prob = past(prob, lag)
    dz = z - past(z, look)
    diff = ask - past(ask, look)
    dbid = bid - past(bid, look)
    valid = (
        (a >= 0)
        & (a <= 3000)
        & (ask > bid)
        & (bid > 0)
        & (ask - bid <= 0.03 + EPS)
        & (ua + da >= 1 - EPS)
        & (ua + da <= 1.03 + EPS)
    )
    base = (
        valid
        & (past(valid.astype(float), look) == 1)
        & (ask >= 0.55)
        & (ask <= 0.95)
        & (depth >= 5)
        & (z > 0)
        & np.isfinite(dz)
    )
    drop = diff <= -0.02 + EPS
    level = np.abs(diff) <= 0.01 + EPS
    rebound = (
        (ask - past(ask, 10) >= 0.01 - EPS)
        & (diff <= -0.01 + EPS)
        & (past(valid.astype(float), 10) == 1)
    )
    kinds = {
        "held": drop & (dz >= 0) & (dbid >= -EPS),
        "both": drop & (dz >= 0) & (dbid < -EPS),
        "weak": drop & (dz < 0),
        "recover": rebound & (dz >= 0),
        "catch": level & (dz >= 0.25),
        "flat": level & (np.abs(dz) < 0.25),
        "moving": (diff >= 0.02 - EPS) & (dz >= 0.25),
        "model": (prob >= cost(iv, ask) + 0.03)
        & (prob - past(prob, look) >= 0.03)
        & (diff <= 0.01 + EPS),
    }
    return base, kinds, (ask, bid, depth, a, z, prob, dz, diff, dbid)


def picks(iv, grid, lag=0, look=30, cadence=1, phase=0, selected=None):
    out = []
    r = iv * 60 - np.arange(grid.shape[1])
    common = (r >= 30) & (r <= iv * 60 - 60) & (r % cadence == phase)
    spans = {
        "open": common & (r > MIDDLE[iv]),
        "mid": common & (r > TAIL[iv]) & (r <= MIDDLE[iv]),
        "tail": common & (r <= TAIL[iv]),
    }
    for up in (True, False):
        base, kinds, fields = signals(iv, grid, up, lag, look)
        for period, appear in spans.items():
            for kind, good in kinds.items():
                if selected and (period, kind) not in selected:
                    continue
                mask = good & base & appear
                ids = np.flatnonzero(mask.any(1))
                if not len(ids):
                    continue
                t = mask[ids].argmax(1)
                f = pd.DataFrame(dict(i=ids, t=t, up=up, period=period, kind=kind))
                for key, mat in zip(
                    ["ask", "bid", "depth", "age", "z", "prob", "dz", "diff", "dbid"],
                    fields,
                    strict=True,
                ):
                    f[key] = mat[ids, t]
                f["old_p"] = fields[5][ids, t - look]
                out.append(f)
    if not out:
        return pd.DataFrame()
    s = pd.concat(out).sort_values("t")
    return s.drop_duplicates(["period", "kind", "i"]).reset_index(drop=True)


def execute(iv, grid, orders, markets, delay, save=0):
    x = orders.copy()
    i = x.i.to_numpy()
    t = x.t.to_numpy()
    up = x.up.to_numpy()
    a = grid[i, t + delay]
    obs = np.where(up, a[:, 2], a[:, 5])
    limit = x.ask.values - save
    depth = np.where(up, a[:, 3], a[:, 6])
    x["arrival_ask"] = obs
    x["arrival_depth"] = depth
    qty = np.where((obs > 0) & (obs <= limit + EPS) & (depth > 0), np.minimum(depth, 5), 0)
    x["missing"] = ~np.isfinite(obs + depth)
    x["stale"] = (a[:, 0] > 3000) | (a[:, 0] < 0) | ~np.isfinite(a[:, 0])
    x["price"] = np.where(qty > 0, obs, 0)
    x["qty"] = qty
    x["win"] = up == markets.won.values[i]
    x["cost"] = qty * cost(iv, x.price)
    x["pnl"] = qty * x.win - x.cost
    x["limit_pnl"] = qty * (x.win.astype(float) - cost(iv, limit))
    x["delay"] = delay
    x["iv"] = iv
    x["ws"] = markets.ws.values[i]
    x["r"] = iv * 60 - t
    x["k"] = markets.rate.values[i]
    x["cid"] = markets.cid.values[i]
    x["sigma"] = markets.sigma.values[i]
    x["hurdle"] = cost(iv, x.ask)
    x["odds"] = 1 / x.hurdle
    x["old_odds"] = 1 / cost(iv, x.ask - x["diff"])
    later = grid[i, t + 20]
    x["future_bid"] = np.where(
        (later[:, 0] <= 3000) & (later[:, 0] >= 0), np.where(up, later[:, 1], later[:, 4]), np.nan
    )
    return x


def summary(t):
    g = t[t.qty > 0]
    spend = g.cost.sum()
    pnl = g.pnl.sum()
    shares = g.qty.sum()
    walk = g.sort_values("ws").pnl.cumsum().values
    return dict(
        attempts=len(t),
        filled=len(g),
        wins=g.win.sum(),
        partial=(g.qty < 5).sum(),
        missing=t.missing.sum(),
        stale=g.stale.sum(),
        win_rate=g.qty.dot(g.win.astype(float)) / shares if shares else np.nan,
        hurdle=spend / shares if shares else np.nan,
        spend=spend,
        net=pnl,
        limit_net=g.limit_pnl.sum(),
        roi=100 * pnl / spend if spend else np.nan,
        stress=pnl - 0.01 * shares,
        drawdown=(np.maximum.accumulate(np.r_[0, walk])[1:] - walk).max(initial=0),
        before=g.old_odds.mean(),
        odds=g.odds.mean(),
        prob=g.prob.mean(),
        past_p=g.old_p.mean(),
        clean=g.loc[~g.stale, "pnl"].sum(),
        old_rate=pnl + g.cost.sum() - (g.qty * g.price * (1 + g.k * (1 - g.price))).sum(),
        no_best=pnl - g.groupby(g.ws // DAY).pnl.sum().max(),
        days=(g.ws // DAY).nunique(),
    )


def batch(iv, m, grid, **kwargs):
    size = 250 if iv == 15 else 75
    trades = []
    for start in range(0, len(m), size):
        b = grid[start : start + size]
        picks_i = picks(iv, b, **kwargs)
        if not picks_i.empty:
            picks_i.i += start
            trades.append(picks_i)
    return pd.concat(trades).sort_values("i").reset_index(drop=True)


def split_market(iv, m, mode):
    # Exploration ends before Nov 2 for 15m and before Nov 30 for the shorter series.
    cutoff = pd.Timestamp("2026-11-02" if iv == 15 else "2026-11-30", tz="UTC").timestamp()
    early = m.ws < cutoff
    return m[early if mode == "early" else ~early].reset_index(drop=True)


def run(iv, m, grid, mode):
    sub = split_market(iv, m, mode)
    g = grid[: len(sub)] if mode == "early" else grid[-len(sub) :]
    s = batch(iv, sub, g)
    all_rows = []
    for delay in DELAYS:
        a = execute(iv, g, s, sub, delay)
        for (period, kind), group in a.groupby(["period", "kind"]):
            all_rows.append(dict(iv=iv, period=period, kind=kind, delay=delay, **summary(group)))
        if delay == 2:
            a.to_csv(
                DEST / f"signals{iv}_{mode}.csv.gz",
                index=False,
                compression={"method": "gzip", "compresslevel": 1},
            )
    result = pd.DataFrame(all_rows)
    result.to_csv(DEST / f"summary{iv}_{mode}.csv", index=False)
    print(iv, mode, len(sub), sub.ws.min(), sub.ws.max())
    idx = ["period", "kind"]
    b = result[result.delay == 2].set_index(idx)[
        ["attempts", "filled", "wins", "net", "limit_net", "stress", "no_best"]
    ]
    print(
        b.join(result.pivot(index=idx, columns="delay", values="net")[[1, 5, 8]])
        .round(2)
        .to_string()
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--mode", choices=["early", "late"], default="early")
    args = parser.parse_args()
    DEST.mkdir(exist_ok=True, parents=True)
    markets = listings()
    for iv, m in markets.groupby("iv"):
        m = m.sort_values("ws").reset_index(drop=True)
        grid = archive(iv, m, args.refresh)
        run(iv, m, grid, args.mode)


if __name__ == "__main__":
    main()
