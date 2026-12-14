"""Walk-forward net payoff model. Fit a fixed ridge equation once per ten UTC days."""

import numpy as np
import pandas as pd
from alpha import DELAYS, OUT, execute, factors, load_inputs, settle, summary
from frequency import DATA, SPLIT
from retry import limit


def rolling(s, target, first=30):
    """At day d use labels through d-2. Decision columns only, missed orders earn zero."""
    x = factors(s).assign(
        offer=s.ask,
        time=s.tau,
        room=s.cap - s.ask,
        base=s.orig.notna().astype(float),
        distance=s.side * 1e4 * np.log(s.btc / s.strike),
        flow=s.side * s.sf,
        rv=s.rv,
    )
    out = pd.DataFrame(index=s.index, columns=["pred", "floor", "asof"], dtype=float)
    for day in range(first, 90, 10):
        train = s.day < day - 1
        test = s.day.between(day, day + 9)
        if not test.any():
            continue
        assert train.sum() >= 30
        tx = x.loc[train]
        z = ((x - tx.mean()) / tx.std().clip(lower=1e-8)).clip(-3, 3).fillna(0)
        a = z.loc[train].to_numpy()
        y = target.loc[train].to_numpy()
        coef = np.linalg.solve(a.T @ a + len(y) * np.eye(a.shape[1]), a.T @ (y - y.mean()))
        out.loc[test, "pred"] = z.loc[test].to_numpy() @ coef + y.mean()
        out.loc[test, "floor"] = np.quantile(a[s.orig[train].notna()] @ coef + y.mean(), 0.08)
        out.loc[test, "asof"] = day - 2
    return out


def walk(iv, signals, quotes):
    s = signals[(signals.iv == iv) & ~signals.late].copy().reset_index(drop=True)
    assert s.cid.is_unique
    w = pd.read_csv(DATA / f"opportunities_{iv}.csv")[["ws", "twap", "cid", "day", "won", "iv"]]
    s["cap"] = s.orig_cap
    if iv == 15:
        h = pd.read_csv(DATA.parent / "horizons_1544/signal.csv")
        h = h[(h.iv == 15) & (h.lag == 0)].copy()
        rebuilt = s.ws.map(h.assign(bound=limit(h, True)).set_index("ws").bound)
        assert np.allclose(rebuilt[s.orig.notna()], s.cap[s.orig.notna()])
        s["cap"] = rebuilt
    assert np.allclose(s.ask, s.orig_ask)
    prices = {d: execute(s, quotes, d) for d in DELAYS}
    y = pd.concat(
        [s.cid.map(settle(w, o).set_index("cid").pnl).fillna(0) / 5 for o in prices.values()],
        axis=1,
    ).mean(axis=1)
    ranks = rolling(s, y)
    assert (s.day[s.day >= 30] - ranks["asof"][s.day >= 30] >= 2).all()
    base = s.orig.notna()
    chosen = base & (ranks.pred >= ranks.floor)
    extra = (~base) & (ranks.pred >= 0.03) & (s.cap >= 0.20) & s.depth.ge(5)
    pd.concat([s[["day", "cid", "ws", "t", "up"]], ranks], axis=1).assign(
        base=base, keep=chosen, extra=extra
    ).to_csv(OUT / f"walk_{iv}.csv", index=False)
    rows = []
    for d, o in prices.items():
        baseline = settle(w, o[base])
        alternatives = {"basket": chosen}
        if iv == 15:
            alternatives["expand"] = base | extra
        for key, select in alternatives.items():
            new = settle(w, o[select])
            for name, keep in [
                ("pre", w.day.between(30, 59)),
                ("test", w.day >= SPLIT),
                ("current", (w.day >= SPLIT) & w.twap),
            ]:
                if name == "current" and iv == 15:
                    continue
                rows.append(summary(new[keep], baseline[keep], iv, key, name, d))
    return rows


if __name__ == "__main__":
    s, q = load_inputs(include_excluded=True)
    stats = pd.DataFrame(walk(15, s, q) + walk(60, s, q))
    stats.to_csv(OUT / "walk.csv", index=False)
    print(stats[stats.delay == 2].round(4).to_string(index=False))
