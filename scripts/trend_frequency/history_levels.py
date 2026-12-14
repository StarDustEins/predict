"""Classify failed and sustained breaks of the previous BTC window, using causal mid prices."""

import pandas as pd
from frequency import DATA, SPLIT
from history import OUT, metrics
from history_reprice import paired_ci, query


def classify(iv, prior, path):
    """Prices already signed so larger always favors this trade."""
    if iv == 15:
        level = prior.min()
        if path.min() >= level:
            return "no_break"
        if path[-30:].min() >= level:
            return "reclaimed"
        return "outside" if path[-30:].max() < level else "crossing"
    level = prior.max()
    if path.max() <= level:
        return "no_break"
    if path[-30:].min() > level:
        return "sustained"
    return "failed" if path[-30:].max() <= level else "crossing"


def load_mid():
    tape = DATA.parent / "historical_tape_90d/spot_1s.parquet"
    # No use of finalized Polymarket outcomes as input, even for the previous window.
    p = query(f"""select min(ts_ms) as first, count(*) as n, max(ts_ms) as last,
        count(distinct ts_ms) as distinct_n, count(btc_mid) as have,
        countif(ts_ms%1000 != 999) as bad from '{tape}'""")
    row = p.iloc[0]
    assert row.n == row.distinct_n == row.have == (row["last"] - row["first"]) / 1000 + 1
    assert row.bad == 0
    start = row["first"] // 1000
    mid = query(f"select btc_mid from '{tape}' order by ts_ms").btc_mid.to_numpy()
    return start, mid


def levels(iv, start, mid):
    rows = pd.read_csv(OUT / f"path_{iv}.csv")
    x = rows[rows.t.notna()].copy()

    def tag(s):
        i = int(s.ws - start)
        if i < iv * 60:
            return "incomplete"
        side = 1 if s.up else -1
        # Slice ends before second t-1. The final mid was known by t-1.
        return classify(iv, mid[i - iv * 60 : i] * side, mid[i : i + int(s.t) - 1] * side)

    x["level"] = [tag(s) for s in x.itertuples()]
    x[["ws", "level"]].to_csv(OUT / f"level_{iv}.csv", index=False)
    results = []
    parts = {"train": x.day < SPLIT, "test": x.day >= SPLIT}
    if iv == 60:
        parts["twap"] = (x.day >= SPLIT) & x.twap
    for name, mask in parts.items():
        for level, group in x[mask].groupby("level"):
            stats = metrics(group)
            stats.pop("windows")
            stats.pop("rate")
            results.append(dict(iv=iv, period=name, level=level, **stats))
    if iv == 15:
        test = rows[rows.day >= SPLIT]
        keep = ~test.ws.isin(x.loc[x.level.eq("reclaimed"), "ws"])
        diff = -test.pnl.where(~keep, 0).fillna(0)
        lo, hi = paired_ci(diff, test.day)
        stats = dict(**metrics(test, keep), change=diff.sum(), low=lo, high=hi)
        pd.DataFrame([stats]).to_csv(OUT / "skip_reclaim.csv", index=False)
        print("Exploratory 15m skip", stats)
        recent = x[(x.day >= SPLIT) & x.pnl.notna()].copy()
        recent["segment"] = (recent.day - SPLIT) // 10
        recent["ask_bin"] = (recent.ask * 100).round().astype(int) // 10
        recent["outside"] = recent.level.eq("outside")
        for k in ("segment", "ask_bin"):
            grouped = recent.groupby([k, "outside"]).agg(
                fills=("pnl", "size"), wins=("win", "sum"), pnl=("pnl", "sum"), cost=("cost", "sum")
            )
            grouped.to_csv(OUT / f"by_{k}.csv")
    return results


if __name__ == "__main__":
    series = load_mid()
    result = pd.DataFrame(levels(15, *series) + levels(60, *series))
    result.to_csv(OUT / "levels.csv", index=False)
    print(result.round(3).to_string(index=False))
