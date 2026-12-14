"""Fixed-rule long-window checks. Keep spot-only, legacy and TWAP-labelled samples separate."""

from statistics import NormalDist

import numpy as np
import pandas as pd
from chronos3_local import LEVELS
from chronos_archive import ARCHIVE, DAY, NAMES, STOP
from chronos_factor_eval import FUTURE, Z
from chronos_v2 import DEST, ROOT
from chronos_v2_eval import decisions, latency
from frequency import DATA, fill
from history import metrics
from history_reprice import query
from kronos_native import OFFSET


def long_check(iv, b):
    f = pd.read_csv(ARCHIVE / f"long{iv}.csv")
    spot = b.btc
    opens = (f.ws - 60).map(spot)
    end = (f.ws + iv * 60 - 60).map(spot)
    last = (f.cutoff - 60).map(spot)
    if (
        not (f.cutoff == f.ws + OFFSET[iv]).all()
        or pd.concat([opens, last, end], axis=1).isna().any().any()
    ):
        raise ValueError("unmatched historical label")
    moves = 1e4 * np.log(end / last)
    distance = 1e4 * np.log(last / opens)
    q = f[NAMES].to_numpy()
    rv = (f.cutoff - 60).map(np.log(spot).diff().rolling(60).std()) * 1e4
    naive = (
        rv.to_numpy()[:, None]
        * np.sqrt(iv - OFFSET[iv] / 60)
        * np.array([NormalDist().inv_cdf(z) for z in LEVELS])
    )
    rows = []
    for name, y in [("chronos", q), ("no_drift", naive)]:
        median = np.median(y, axis=1)
        diff = moves.to_numpy()[:, None] - y
        pin = np.maximum(diff * np.array(LEVELS), diff * (np.array(LEVELS) - 1)).mean(axis=1)
        pred = ((y + distance.to_numpy()[:, None] >= 0).sum(axis=1) + 1) / 18
        df = pd.DataFrame(
            dict(
                ws=f.ws,
                dir_hit=(median > 0) == (moves > 0),
                spot_hit=(median + distance >= 0) == (end >= opens),
                brier=(pred - (end >= opens).astype(float)) ** 2,
                mae=abs(moves - median),
                pinball=pin,
                interval=(moves >= y[:, 2]) & (moves <= y[:, 13]),
            )
        )
        for period, z in [
            ("full", df),
            ("first", df.iloc[: len(df) // 2]),
            ("second", df.iloc[len(df) // 2 :]),
        ]:
            rows.append(
                dict(
                    iv=iv,
                    model=name,
                    period=period,
                    n=len(z),
                    direction=100 * z.dir_hit.mean() if name == "chronos" else np.nan,
                    level=100 * z.spot_hit.mean(),
                    brier=z.brier.mean(),
                    mae=z.mae.mean(),
                    pinball=z.pinball.mean(),
                    coverage=100 * z.interval.mean(),
                )
            )
    return pd.DataFrame(rows)


def forecasts(iv):
    cached = pd.read_csv(DEST / ("flow" if iv == 15 else "all") / f"returns{iv}.csv").dropna()
    groups = [cached, pd.read_csv(ARCHIVE / f"extra{iv}.csv")]
    if iv == 15:
        groups.append(pd.read_csv(ROOT / "forecast_15_0.csv"))
    f = pd.concat([x[["ws", "cutoff", *NAMES]] for x in groups], ignore_index=True)
    if f.ws.duplicated().any() or not f.cutoff.eq(f.ws + OFFSET[iv]).all():
        raise ValueError("overlap or wrong clock")
    return f[["ws"]].assign(
        v1mu=(f.r7 + f.r8) / 2, v1sd=(f.r13 - f.r2) / (2 * Z), refreshmu=0.0, refreshsd=0.0
    )


def replay(iv, control=False):
    f = forecasts(iv)
    w = pd.read_csv(DATA / "windows.csv")
    w = w[w.iv.eq(iv)].sort_values("ws").copy()
    book = query(f"""select ws,t,distance,rv,dv,age,depth,bid,ask,pair_ask,a1,q1,a2,q2,a5,q5
       from '{DATA}/tape.parquet' where iv={iv} and t between {OFFSET[iv] + 35} and {iv * 60 - 90}
       order by ws,t""")
    if book.duplicated(["ws", "t"]).any():
        raise ValueError("duplicate snapshot")
    w["book"] = w.ws.isin(book.ws)
    w["forecast"] = w.ws.isin(f.ws)
    w["eligible"] = w.book & w.forecast
    s = book.merge(f, on="ws", validate="many_to_one")
    if control:
        sigma = (0.75 * s.rv + 0.25 * s.dv).clip(lower=2)
        s = s.assign(v1mu=0.0, v1sd=sigma * np.sqrt(iv - OFFSET[iv] / 60))
    o = decisions(s.drop(columns=FUTURE), iv, "v1", latency(iv)).join(s[FUTURE])
    rows = []
    label = "control" if control else "ledger"
    masks = (
        {
            "new": w.ws.lt(STOP - 28 * DAY),
            "prior14": w.ws.between(STOP - 28 * DAY, STOP - 14 * DAY - 1),
            "recent14": w.ws.ge(STOP - 14 * DAY),
            "all": w.ws.notna(),
        }
        if iv == 15
        else {"legacy": ~w.twap, "twap": w.twap, "twap_previous": w.twap & w.ws.ge(STOP - 30 * DAY)}
    )
    for d in (1, 2, 5):
        g = fill(o, w, iv, d)
        x = w.merge(o[["ws", "t"]], how="left", on="ws").merge(
            g[["ws", "ask", "px", "qty", "win", "cost", "pnl", "up"]], on="ws", how="left"
        )
        if d == 2:
            x.to_csv(ARCHIVE / f"{label}{iv}.csv", index=False)
        for name, mask in masks.items():
            a = x.loc[mask.to_numpy()]
            z = a[a.eligible]
            daily = z.pnl.groupby(z.ws // DAY).sum()
            low, high = np.quantile(
                np.random.default_rng(1212)
                .choice(daily.to_numpy(), (10000, len(daily)))
                .sum(axis=1),
                [0.025, 0.975],
            )
            rows.append(
                dict(
                    iv=iv,
                    period=name,
                    delay=d,
                    rule=label,
                    listed=len(a),
                    days=len(daily),
                    low=low,
                    high=high,
                    stress=z.pnl.sum() - 0.01 * z.qty.sum(),
                    **metrics(z),
                )
            )
    return pd.DataFrame(rows)


def all_spot(iv, b):
    # Reuse all aligned previous candles only. No interpolated or synthesized PM quotes.
    seconds = iv * 60
    start = ((b.index.min() + 192 * 60 + seconds - 1) // seconds) * seconds
    ws = np.arange(start, b.index.max() + 60 - seconds + 1, seconds)
    close = b.btc
    strike = close.loc[ws - 60].to_numpy()
    now = close.loc[ws + OFFSET[iv] - 60].to_numpy()
    terminal = close.loc[ws + seconds - 60].to_numpy()
    return pd.DataFrame(
        dict(
            iv=iv,
            ws=ws,
            leader=now >= strike,
            up=terminal >= strike,
            distance=1e4 * np.log(now / strike),
            move=1e4 * np.log(terminal / now),
        )
    )


def paired(iv):
    x = pd.read_csv(ARCHIVE / f"ledger{iv}.csv")
    y = pd.read_csv(ARCHIVE / f"control{iv}.csv")
    if not x.ws.equals(y.ws):
        raise ValueError("unmatched ledger")
    x["diff"] = x.pnl.fillna(0) - y.pnl.fillna(0)
    z = x[x.eligible]
    rows = []
    for twap, a in z.groupby("twap"):
        daily = a["diff"].groupby(a.ws // DAY).sum()
        lo, hi = np.quantile(
            np.random.default_rng(1212).choice(daily.to_numpy(), (10000, len(daily))).sum(axis=1),
            [0.025, 0.975],
        )
        rows.append(
            dict(
                iv=iv,
                twap=twap,
                delta=daily.sum(),
                low=lo,
                high=hi,
                ex_best=daily.sum() - daily.max(),
            )
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    b = pd.read_csv(ARCHIVE / "long.csv.gz").set_index("stamp")
    spot = pd.concat([all_spot(i, b) for i in (15, 60)])
    spot.to_csv(ARCHIVE / "spot_windows.csv.gz", index=False)
    result = pd.concat([long_check(i, b) for i in (15, 60)])
    print(result.round(4).to_string(index=False))
    result.to_csv(ARCHIVE / "long_check.csv", index=False)
    r = pd.concat([replay(iv, c) for iv in (60, 15) for c in (False, True)])
    pd.concat([paired(i) for i in (15, 60)]).to_csv(ARCHIVE / "paired.csv", index=False)
    print(r[r.delay.eq(2)].round(2).to_string(index=False))
    r.to_csv(ARCHIVE / "replay.csv", index=False)
