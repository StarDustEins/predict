"""BTC TWAP leader discount. Offline only. All times in seconds, price moves in bp."""

import subprocess
import tempfile
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data/research/leader_discount"
FORECAST = DATA.parent / "trend_frequency/chronos3/archive"
FEE = {15: 0.05, 60: 0.01}
LOOKBACK = {15: 180, 60: 600}
START = {15: 420, 60: 2100}
LATE = {15: 600, 60: 2700}
FUTURE = [f"{k}{d}" for d in (1, 2, 5) for k in "aq"]
DAY = 86400
END = 1797033600
SPLIT = {15: END - 30 * DAY, 60: END - 12 * DAY}


def read(iv):
    # Cheap prefilter only. Keep execution quotes separate from every signal.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ticks.csv"
        sql = f"""copy (from 'ticks.parquet' where iv={iv} and ask between 0.65 and 0.90
        and depth>=5 and age between 0 and 3000 and bid>0 and ask-bid between 0.00001 and 0.020001
        and pair_ask between 0.999999 and 1.020001 order by ws,t) to '{path}' (header)"""
        subprocess.run(["duckdb", "-bail", "-c", sql], cwd=DATA, check=True)
        data = pd.read_csv(path)
    if data.duplicated(["ws", "t"]).any():
        raise ValueError("Duplicate time")
    return data.drop(columns=FUTURE), data[FUTURE]


def forecasts(iv):
    f = pd.read_csv(FORECAST / f"early{iv}.csv")
    if not f.cutoff.eq(f.ws + START[iv]).all() or not f.ws.is_unique:
        raise ValueError("Invalid forecast time")
    z = NormalDist().inv_cdf(13.5 / 16)
    sd = (f.r13 - f.r2) / (2 * z)
    return (sd.where(sd > 0) / np.sqrt(iv - START[iv] / 60)).set_axis(f.ws)


def recent_metrics(x, iv):
    """All moves point along the current leader. Drift is never extrapolated."""
    baseline = (0.75 * x.rv + 0.25 * x.dv).clip(lower=2)
    strength = x.trend_bp / (baseline * np.sqrt(LOOKBACK[iv] / 60))
    calm = x.recent_rv.between(0, baseline)
    strong = strength.ge(1)
    intact = x.pullback_bp.between(0, baseline)
    sigma = np.sqrt(0.65 * baseline**2 + 0.35 * x.recent_rv**2).clip(lower=2)
    return x.assign(
        strength=strength,
        calm=calm,
        strong=strong,
        intact=intact,
        recent_sigma=sigma,
        confirmed=calm & strong & intact,
    )


def signals(x, iv, model=None, *, recent=False):
    """Input is a stream of 31-second consistent leaders from samples.sql."""
    remaining = iv * 60 - x.t
    sigma = (0.75 * x.rv + 0.25 * x.dv).clip(lower=2)
    if recent:
        x = recent_metrics(x, iv)
        sigma = x.recent_sigma
    if model is not None:
        sigma = np.sqrt((sigma**2 + x.ws.map(model) ** 2) / 2)
    z = x.distance / np.sqrt(sigma**2 * (remaining + 1 - 40) / 60 + 4)
    cap = (x.ask + 0.01).clip(upper=0.90)
    cost = cap * (1 + FEE[iv] * (1 - cap))
    # The threshold table avoids a normal CDF call on every tick.
    nd = NormalDist()
    minimum = (cost + 0.025).map({p: max(1.5, nd.inv_cdf(p)) for p in (cost + 0.025).unique()})
    valid = (
        x.t.between(iv * 20, iv * 60 - 90)
        & x.ask.between(0.65, 0.90)
        & x.age.between(0, 3000)
        & x.depth.ge(5)
        & x.bid.gt(0)
        & (x.ask - x.bid).between(0.00001, 0.020001)
        & x.pair_ask.between(0.999999, 1.020001)
        & x.distance.gt(0)
        & np.isfinite(z)
        & z.ge(minimum)
    )
    if recent:
        valid &= x.confirmed
    if model is not None:
        valid &= x.t.ge(START[iv] + 5)
    return x.loc[valid].assign(z=z[valid], cap=cap[valid])


def wait_for_discount(base):
    # Arm on the first qualifying tick. No direction change, reset or chasing.
    armed = base.drop_duplicates("ws").set_index("ws")
    target = base.ws.map(armed.ask) - 0.02
    elapsed = base.t - base.ws.map(armed.t)
    ok = base.up.eq(base.ws.map(armed.up)) & elapsed.between(1, 30) & (base.ask <= target + 1e-9)
    return base[ok].assign(cap=target[ok])


def variants(x, iv, model):
    base = signals(x, iv)

    def pulse(s):
        return s[(s.impulse >= 1) & (s.ask - s.old_ask <= 0.010001)]

    yield "first", base
    enriched = recent_metrics(base, iv)
    yield "trend_only", enriched[enriched.strong]
    yield "calm_only", enriched[enriched.calm]
    yield "filter", enriched[enriched.confirmed]
    new = signals(x, iv, recent=True)
    yield "recent", new
    yield "recent_wait", wait_for_discount(new)
    yield "held", base[base.held_bp >= base.distance / base.z]
    yield "wait", wait_for_discount(base)
    yield "pulse", pulse(base)
    yield "dip", base[(base.impulse >= 0) & (base.old_ask - base.ask >= 0.019999)]
    yield "late", base[base.t >= LATE[iv]]
    yield "cheap", base[base.ask <= 0.80].assign(cap=lambda s: s.cap.clip(upper=0.80))
    if model is not None:
        yield "matched", base[(base.t >= START[iv] + 5) & base.ws.isin(model.dropna().index)]
        yield "chronos", signals(x, iv, model)


def execute(first, quotes, w, iv, d):
    orders = first.join(quotes[[f"a{d}", f"q{d}"]]).merge(
        w[["ws", "won"]], on="ws", how="left", validate="one_to_one"
    )
    if orders.won.isna().any():
        raise ValueError("Missing settlement")
    px, depth = orders[f"a{d}"], orders[f"q{d}"]
    ok = (px > 0) & (px <= orders.cap + 1e-9) & (depth > 0)
    orders["px"] = px.where(ok)
    orders["qty"] = depth.clip(upper=5).where(ok, 0)
    orders["win"] = orders.up.eq(orders.won) & ok
    orders["cost"] = (orders.qty * px * (1 + FEE[iv] * (1 - px))).where(ok, 0)
    orders["pnl"] = orders.qty * orders.win - orders.cost
    return orders.sort_values("ws")


def blocks(n):
    rng = np.random.default_rng(1212)
    starts = rng.integers(n, size=(10000, (n + 2) // 3))
    return ((starts[:, :, None] + np.arange(3)) % n).reshape(10000, -1)[:, :n]


def interval(daily):
    idx = blocks(len(daily))
    return np.quantile(daily[idx].sum(axis=1), [0.025, 0.975])


def stats(g, start, end):
    a = g[g.ws.between(start, end - 1)]
    b = a[a.qty > 0]
    daily = (
        a.pnl.groupby(a.ws // DAY)
        .sum()
        .reindex(range(start // DAY, end // DAY), fill_value=0)
        .to_numpy()
    )
    low, high = interval(daily)
    cum = np.r_[0, b.pnl.cumsum()]
    return dict(
        orders=len(a),
        fills=len(b),
        missed_hit=100 * (a.up == a.won)[a.qty == 0].mean(),
        breakeven=100 * b.cost.sum() / b.qty.sum() if len(b) else np.nan,
        qty_wr=100 * b.qty[b.win].sum() / b.qty.sum() if len(b) else np.nan,
        wins=int(b.win.sum()),
        wr=100 * b.win.mean(),
        px=b.px.mean(),
        minute=b.t.median() / 60,
        profit=b.pnl.sum(),
        roi=100 * b.pnl.sum() / b.cost.sum() if len(b) else np.nan,
        drawdown=max(np.maximum.accumulate(cum) - cum),
        stress=b.pnl.sum() - 0.01 * b.qty.sum(),
        low=low,
        high=high,
    )


def matched_interval(a, key, weight):
    """Resample days as blocks with frozen overlap weights and normalize within each group."""
    days = range(a.ws.min() // DAY, a.ws.max() // DAY + 1)
    idx = blocks(len(days))
    rates = []
    for flag in (True, False):
        part = a[a[key].eq(flag)].join(weight.rename("mass"), on=["t", "ask"], how="inner")
        mass = part.mass / part.groupby(["t", "ask"]).ws.transform("size")
        daily = part.assign(mass=mass, loss=mass * part.reversed).groupby(part.ws // DAY)[
            ["mass", "loss"]
        ]
        sampled = daily.sum().reindex(days, fill_value=0).to_numpy()[idx].sum(axis=1)
        with np.errstate(invalid="ignore"):
            rates.append(sampled[:, 1] / sampled[:, 0])
    return np.nanquantile(100 * (rates[0] - rates[1]), [0.025, 0.975])


def reversal_check(x, w, iv, touches=None):
    """Each eligible probe is a directional observation, independent of execution."""
    clocks = [300, 480, 660] if iv == 15 else [1200, 2100, 3000]
    a = recent_metrics(x[x.t.isin(clocks)].dropna(subset=["recent_rv", "rv", "dv"]), iv)
    a = a.merge(w[["ws", "won"]], on="ws", validate="many_to_one")
    if touches is None:
        a["reversed"] = a.up.ne(a.won)
    else:
        a = a.merge(touches, on=["iv", "ws", "t"], validate="one_to_one")
        a["reversed"] = a.up_touch.where(a.up, a.down_touch)
    a["joint"] = a.strong & a.calm
    out = []
    for key in ("calm", "strong", "joint", "confirmed"):
        grouped = a.groupby(["t", "ask", key]).reversed.agg(["sum", "size"]).unstack(key)
        paired = grouped.dropna()
        if paired.empty:
            continue
        weight = paired["size"].min(axis=1)
        rate = paired["sum"] / paired["size"]
        low, high = matched_interval(a, key, weight)
        out.append(
            dict(
                iv=iv,
                outcome="lost" if touches is None else "touched",
                factor=key,
                probes=len(a),
                windows=a.ws.nunique(),
                overlap_cells=len(paired),
                weight=weight.sum(),
                diff_low=low,
                diff_high=high,
                yes_pct=100 * np.average(rate[True], weights=weight),
                no_pct=100 * np.average(rate[False], weights=weight),
            )
        )
    return out


def main():
    windows = pd.read_csv(DATA / "windows.csv")
    rows = []
    comparisons = []
    for iv in FEE:
        w = windows[windows.iv == iv]
        x, q = read(iv)
        comparisons.extend(reversal_check(x, w, iv))
        if (DATA / "touches.csv").exists():
            comparisons.extend(reversal_check(x, w, iv, pd.read_csv(DATA / "touches.csv")))
        model = forecasts(iv) if (FORECAST / f"early{iv}.csv").exists() else None
        start = int(w.ws.min() // DAY) * DAY
        for name, s in variants(x, iv, model):
            first = s.sort_values(["ws", "t"]).drop_duplicates("ws")
            for d in (1, 2, 5):
                g = execute(first, q, w, iv, d)
                if d == 2:
                    g.to_csv(DATA / f"{name}{iv}.csv", index=False)
                for part, begin, end in [
                    ("dev", start, SPLIT[iv]),
                    ("test", SPLIT[iv], END),
                    ("all", start, END),
                ]:
                    rows.append(
                        dict(iv=iv, name=name, delay=d, period=part, **stats(g, begin, end))
                    )
    pd.DataFrame(comparisons).to_csv(DATA / "reversals.csv", index=False)
    result = pd.DataFrame(rows)
    result.to_csv(DATA / "summary.csv", index=False)
    print(result[result.delay.eq(2)].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
