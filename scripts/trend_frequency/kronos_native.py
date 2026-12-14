"""Kronos settlement distribution strategy. No trading client or prior strategy signals."""

from math import erf, sqrt

import numpy as np
import pandas as pd
from frequency import DATA, FEE, fill
from history import metrics
from history_reprice import query

OUT = DATA / "kronos_native"
OFFSET = {15: 600, 60: 2700}
SAMPLES = [f"r{k}" for k in range(16)]


def decide(s, iv, variant="kronos"):
    """One IOC opportunity per TWAP market. Distances and sampled returns in log bps."""
    waiting = variant in ("confirm", "wait_distance", "surprise")
    timing = s.t.between(OFFSET[iv] + 35, iv * 60 - 90) if waiting else s.t.eq(OFFSET[iv] + 35)
    if not (s.iv.eq(iv) & timing & s.cutoff.eq(s.ws + OFFSET[iv])).all():
        raise ValueError("unexpected forecast or decision time")
    if s.duplicated(["ws", "t"]).any():
        raise ValueError("duplicate window")
    s = s.copy()
    paths = s[SAMPLES].to_numpy()
    sign = np.sign(s.distance.to_numpy())
    margins = (s.anchor_bps.to_numpy()[:, None] + paths) * sign[:, None]
    s["votes"] = (margins > 0).sum(axis=1)
    s["tail_bps"] = np.quantile(margins, 0.2, axis=1)
    s["model_score"] = (s.votes + 1) / 18
    sigma = (0.75 * s.rv + 0.25 * s.dv).clip(lower=2)
    z = s.distance.abs() / np.sqrt(sigma**2 * (iv - s.t / 60 - 2 / 3) + 4)
    s["distance_score"] = z.map(lambda v: 0.5 + 0.5 * erf(v / sqrt(2)))
    s["up"] = s.distance > 0
    s["cap"] = (s.ask + 0.01).clip(upper=0.94)
    s["score"] = {
        "kronos": s.model_score,
        "distance": s.distance_score,
        "confirm": s.distance_score,
        "surprise": s.distance_score,
        "wait_distance": s.distance_score,
        "blend": (s.distance_score + s.model_score) / 2,
    }[variant]
    s["edge"] = s.score - s.cap - FEE[iv] * s.cap * (1 - s.cap)
    valid = s.distance.ne(0) & np.isfinite(s.distance) & s.age.between(0, 5000) & (s.depth >= 5)
    valid &= (s.bid > 0) & (s.ask - s.bid).between(0.00001, 0.030001)
    valid &= s.pair_ask.between(0.999999, 1.030001) & s.ask.between(0.70, 0.94)
    if variant == "surprise":
        valid &= np.isfinite(margins).all(axis=1) & (s.votes < 13)
    elif variant not in ("distance", "wait_distance"):
        valid &= np.isfinite(margins).all(axis=1) & (s.tail_bps > 0) & (s.votes >= 13)
    s["signal"] = valid & (s.edge >= 0.025) & (s.score >= 0.80)
    if waiting:
        s = s.sort_values(["ws", "t"])
        s["signal"] &= s.groupby("ws").signal.cumsum().eq(1)
    return s


def inputs(iv, directory=OUT):
    f = pd.read_csv(directory / f"returns{iv}.csv")
    if not f.iv.eq(iv).all() or not np.all(np.diff(f.ws) == iv * 60):
        raise ValueError("incomplete forecast grid")
    windows = pd.read_csv(DATA / "windows.csv")
    w = windows[
        windows.iv.eq(iv) & windows.twap & windows.ws.between(f.ws.min(), f.ws.max())
    ].copy()
    # Anchor at the final second before the model boundary. Strike proxy = prior minute average.
    offset = OFFSET[iv]
    s = query(f"""
    with spot as (
      select ts_ms//1000 as sec,btc_mid from '{DATA.parent}/historical_tape_90d/spot_1s.parquet'
    ), strikes as (
      select (sec//60+1)*60 ws,avg(btc_mid) strike from spot
      group by all having count(btc_mid)=60
    )
    select b.ws,b.iv,t,distance,rv,dv,age,depth,bid,ask,pair_ask,a1,a2,a5,q1,q2,q5,
           1e4*ln(p.btc_mid/a.strike) anchor_bps
    from '{DATA}/tape.parquet' b join strikes a using(ws)
    join spot p on p.sec=b.ws+{offset}-1
    where b.iv={iv} and t between {offset + 35} and {iv * 60 - 90}
      and b.ws between {f.ws.min()} and {f.ws.max()}
    order by b.ws,t""")
    s = s[s.ws.isin(w.ws)].merge(f, on=["ws", "iv"], validate="many_to_one")
    return w, s


def replay(iv, directory=OUT):
    w, s = inputs(iv, directory)
    rows = []
    for variant in ["distance", "kronos", "blend", "wait_distance", "confirm", "surprise"]:
        panel = (
            s if variant in ("wait_distance", "confirm", "surprise") else s[s.t.eq(OFFSET[iv] + 35)]
        )
        # Hold future execution snapshots outside the decision function.
        future = [f"{k}{d}" for k in "aq" for d in (1, 2, 5)]
        d = decide(panel.drop(columns=future), iv, variant)
        d.loc[d.signal | d.t.eq(OFFSET[iv] + 35)].to_csv(
            directory / f"{variant}{iv}_decisions.csv", index=False
        )
        o = d.join(panel[future]).loc[d.signal]
        for delay in (1, 2, 5):
            g = fill(o, w, iv, delay)
            if delay == 2:
                g.to_csv(directory / f"{variant}{iv}_fills.csv", index=False)
            ledger = (
                w[["ws"]]
                .merge(o[["ws", "t"]], how="left")
                .merge(g[["ws", "ask", "win", "pnl", "cost", "qty"]], on="ws", how="left")
                .sort_values("ws")
            )
            mid = (w.ws.min() + w.ws.max()) // 2
            for part, x in [
                ("full", ledger),
                ("early", ledger[ledger.ws <= mid]),
                ("late", ledger[ledger.ws > mid]),
            ]:
                rows.append(
                    dict(
                        iv=iv,
                        variant=variant,
                        delay=delay,
                        part=part,
                        stress=x.pnl.sum() - 0.01 * x.qty.sum(),
                        **metrics(x),
                    )
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    result = pd.concat([replay(60), replay(15)], ignore_index=True)
    result.to_csv(OUT / "summary.csv", index=False)
    print(result[(result.delay == 2) & (result.part == "full")].round(3).to_string(index=False))
