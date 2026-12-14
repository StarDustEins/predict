"""How much of the 1h result depends on relative, rather than absolute, arrival times?"""

import numpy as np
import pandas as pd

from .odds_path import batch, split_market
from .odds_validate import select
from .pullback import DEST, decisions, execute, load, masks, paths, valid
from .pullback_eval import paired, stats


def realign(iv, g, a, d, extra, check):
    # Same historical reference timestamp for price and book. Observe the pair
    # late, with an optional second check of the current order book before sending.
    name, off, limit = d
    t = a.t.to_numpy() + np.maximum(off, 0) + extra
    good = (off >= 0) & (t <= iv * 60 - 10)
    if check:
        age, ub, ua, uq, db, da, dq, _, _ = g[a.i.values, t].T
        ask = np.where(a.up, ua, da)
        q = np.where(a.up, uq, dq)
        bid = np.where(a.up, ub, db)
        good &= valid(age, ask, bid, q, ua + da) & (ask <= limit + 1e-8)
        limit = np.minimum(ask, limit)
    return name, np.where(good, off, -1), np.where(good, limit, np.nan)


def main():
    iv = 60
    m, g, s = load(iv)
    cut = split_market(iv, m, "late").ws.min()
    rows = []
    order_rows = []
    for extra in (0, 1, 2):
        for mode in ["as_is"] if extra == 0 else ["unmatched", "paired", "recheck"]:
            lag = extra if mode == "unmatched" else 0
            entries = batch(iv, m, g, selected={("mid", "catch")}, lag=lag)
            a = select(entries, iv, "mid_catch").copy()
            a["ws"] = m.ws.values[a.i]
            a["phase"] = np.where(a.ws < cut, "early", "late")
            a["group"] = "mid_catch"
            p = paths(iv, g, s, a, lag=lag)
            choices = masks(p)
            ds = list(decisions(p, {key: choices[key] for key in ("now", "spot")}))
            extra_wait = extra - lag
            if extra_wait:
                ds = [realign(iv, g, a, d, extra_wait, mode == "recheck") for d in ds]
            for delay in (1, 2, 3, 5, 8):
                t = paired(pd.concat([execute(iv, g, m, a, p, d, delay + extra_wait) for d in ds]))
                t["spot_lag"] = extra + 1
                t["mode"] = mode
                t["order_delay"] = delay
                if delay == 2:
                    order_rows.append(t)
                for rule, u in t.groupby("rule"):
                    rows.append(
                        dict(
                            lag=extra + 1,
                            mode=mode,
                            rule=rule,
                            delay=delay,
                            early=u.pnl[u.phase == "early"].sum(),
                            late=u.pnl[u.phase == "late"].sum(),
                            **stats(u, None, False),
                        )
                    )
    pd.concat(order_rows).to_csv(DEST / "timing_orders.csv", index=False)
    res = pd.DataFrame(rows)
    res.to_csv(DEST / "timing.csv", index=False)
    print(
        res[(res.delay == 2) & (res.rule == "spot")][
            "lag mode anchors orders fills wins early late net strict".split()
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
