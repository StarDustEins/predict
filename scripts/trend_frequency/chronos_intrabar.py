"""Fixed-clock direction comparison and causal 30-second vetoes on the same V1 signals."""

import numpy as np
import pandas as pd
from chronos_archive import ARCHIVE
from chronos_calibration import OUT
from frequency import DATA, fill
from history_reprice import query


def filters(s):
    spot = s.r30 * np.sign(s.distance)
    offer = s.ask - s.prev
    return {
        "base": s.ws.notna(),
        "spot": spot > 0,
        "book": offer >= 0,
        "both": (spot > 0) & (offer >= 0),
        "no_joint_fade": ~((spot < 0) & (offer < 0)),
    }


def evaluate(iv, label, t1, t2):
    w = pd.read_csv(ARCHIVE / f"ledger{iv}.csv")
    w = w[w.eligible & w.twap]
    p = query(f"""select ws,t,r30,prev,distance,ask as leading_ask from '{DATA}/tape.parquet'
                where iv={iv} and t between {t1} and {iv * 60 - 90}""")
    clocks = p[p.t.isin([t1, t2])].pivot(index="ws", columns="t", values="distance")
    a = w.join(clocks, on="ws").dropna(subset=[t1, t2])
    early = a[t1].gt(0) == a.won
    late = a[t2].gt(0) == a.won
    direction = dict(
        iv=iv,
        n=len(a),
        first=t1,
        second=t2,
        early=100 * early.mean(),
        late=100 * late.mean(),
        corrected=(late & ~early).sum(),
        lost=(early & ~late).sum(),
    )
    # Quote coverage falls near expiry. Compare hit rates and prices on identical rows.
    for name, t in (("early", t1), ("late", t2)):
        q = a[["ws", "won"]].merge(
            p.loc[p.t == t, ["ws", "leading_ask", "distance"]], on="ws", validate="one_to_one"
        )
        q = q[q.leading_ask.notna()]
        direction[f"{name}_quoted"] = len(q)
        direction[f"{name}_quoted_hit"] = 100 * ((q.distance > 0) == q.won).mean()
        direction[f"{name}_ask_cents"] = 100 * q.leading_ask.mean()
    original = pd.read_csv(OUT / f"{label}_signals.csv")
    s = original[
        ["ws", "t", "up", "ask", "cap", "trend", "a1", "a2", "a5", "q1", "q2", "q5"]
    ].merge(p, on=["ws", "t"], how="left", validate="one_to_one")
    assert s.r30.notna().all() and s.distance.notna().all() and s.up.eq(s.distance > 0).all()
    rows = []
    for mode in ["v1", "veto"] if iv == 15 else ["v1"]:
        x = s if mode == "v1" else s[s.trend.abs() > 0.5]
        masks = filters(x[["ws", "distance", "r30", "ask", "prev"]])
        for delay in (1, 2, 5):
            for rule, keep in masks.items():
                g = fill(x[keep], w, iv, delay)
                v = g.set_index("ws").pnl.reindex(w.ws, fill_value=0)
                if rule == "base":
                    base = v
                    if mode == "v1" and delay == 2:
                        np.testing.assert_allclose(v.to_numpy(), w.pnl.fillna(0).to_numpy())
                daily = (v - base).groupby(v.index // 86400).sum()
                lo, hi = np.quantile(
                    np.random.default_rng(1212)
                    .choice(daily.to_numpy(), (10000, len(daily)))
                    .sum(axis=1),
                    [0.025, 0.975],
                )
                rows.append(
                    dict(
                        iv=iv,
                        mode=mode,
                        rule=rule,
                        delay=delay,
                        n=len(g),
                        rate=100 * len(g) / len(w),
                        wr=100 * g.win.mean(),
                        pnl=g.pnl.sum(),
                        roi=100 * g.pnl.sum() / g.cost.sum(),
                        delta=daily.sum(),
                        low=lo,
                        high=hi,
                    )
                )
    return direction, rows


if __name__ == "__main__":
    a, b = evaluate(15, "15m", 635, 785), evaluate(60, "twap1h", 2735, 3475)
    d = pd.DataFrame([a[0], b[0]])
    r = pd.DataFrame(a[1] + b[1])
    d.to_csv(OUT / "intrabar_direction.csv", index=False)
    r.to_csv(OUT / "intrabar.csv", index=False)
    print(d.round(2).to_string(index=False))
    print(r[r.delay == 2].round(2).to_string(index=False))
