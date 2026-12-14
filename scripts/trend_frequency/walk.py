"""Exploratory two-week policy rotation for 15m. No tuning on daily results."""

import pandas as pd
from evaluate import ci, daily
from frequency import DATA, DAY, SPLIT, START, fill, stats


def choice(pnl):
    # Wait one full UTC day for settlement. At the start of d, d-2 is the latest input.
    recent = pnl.shift(2).rolling(14, min_periods=14).sum()
    return recent["early"].gt(recent["rev"]).map({True: "early", False: "rev"})


def main():
    w = pd.read_csv(DATA / "windows.csv")
    w = w[w.iv.eq(15)]
    o = pd.read_csv(DATA.parent / "horizons_1544/signal.csv")
    o = o[
        (o.iv == 15)
        & (o.lag == 0)
        & o.age.between(0, 1000)
        & (o.b0 < o.a0)
        & o.sigma.between(6, 10)
    ].copy()
    o["up"] = o.up.astype(bool)
    rev = fill(o, w, 15)[["ws", "sec", "win", "cost", "pnl", "qty", "px", "up"]].rename(
        columns={"sec": "t"}
    )
    early = pd.concat(
        [pd.read_csv(DATA / f"primary_15_{part}.csv") for part in ("development", "test")]
    )
    early = early[early.stage.eq("filled")][rev.columns].copy()
    early.win = early.win.astype(bool)
    series = pd.DataFrame({key: daily(g, 90, 0) for key, g in [("early", early), ("rev", rev)]})
    series["pick"] = choice(series)
    series["utc"] = pd.to_datetime(series.index * DAY + START, unit="s")
    series.to_csv(DATA / "rotation.csv", index=False)
    both = pd.concat([early.assign(policy="early"), rev.assign(policy="rev")]).sort_values("ws")
    day = (both.ws - START) // DAY
    selected = both[day.ge(SPLIT) & day.map(series.pick).eq(both.policy)].copy()
    assert selected.ws.is_unique
    selected.to_csv(DATA / "rotation_trades.csv", index=False)
    print(series["pick"].iloc[SPLIT:].value_counts())
    print(stats(selected, 30, 60), ci(daily(selected, 30, 60)))
    print(selected.groupby("policy").agg({"pnl": "sum", "win": ["size", "mean"]}))


if __name__ == "__main__":
    main()
