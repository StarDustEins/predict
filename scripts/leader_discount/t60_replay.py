"""Delayed IOC fills. Reuse V2 entry timestamps, including every missed order."""

import numpy as np
import pandas as pd
from replay import DATA, DAY, END, FEE, SPLIT, interval
from t60 import COLUMNS, FEATURES, Learner, Window


def markets():
    tail = pd.DataFrame()
    for frame in pd.read_csv(DATA / "t60.csv.gz", chunksize=180000):
        frame = pd.concat([tail, frame[COLUMNS]], ignore_index=True)
        boundary = frame.index[frame.t == 0][-1]
        tail = frame.iloc[boundary:]
        a = frame.iloc[:boundary].to_numpy(dtype=float)
        for rows in np.split(a, np.flatnonzero(a[:, 2] == 0)[1:]):
            if len(rows):
                yield rows
    yield tail.to_numpy(dtype=float)


def sell(w, d, ids, arrival, qty, delay):
    bid, _, depth, _ = w.book(d)
    j = np.searchsorted(ids, arrival + 1)
    sold = cash = 0.0
    first = -1
    tries = 0
    while j < len(ids) and sold < qty:
        t = int(ids[j])
        k = t + delay
        if k >= len(bid):
            break
        tries += 1
        if bid[k] > 0 and bid[k] >= bid[t] - 0.02 - 1e-9 and depth[k] > 0:
            n = min(qty - sold, depth[k])
            sold += n
            cash += n * bid[k] * (1 - FEE[w.iv] * (1 - bid[k]))
            if first < 0:
                first = t
        j = np.searchsorted(ids, k + 1)
    return dict(sold=sold, cash=cash, exit_t=first, tries=tries)


def replay(w, orders, won, training):
    exits = {}
    for name, t, d in orders:
        if t is None:
            continue
        _, a, _, depth = w.book(d)
        limit = min(0.9, a[t] + 0.01)
        if d not in exits:
            exits[d] = w.exits(d)
        for delay in (1, 2, 5):
            k = t + delay
            fill = k < len(a) and 0 < a[k] <= limit + 1e-9 and depth[k] > 0
            qty = min(5, depth[k]) if fill else 0.0
            price = a[k] if fill else 0.0
            cost = qty * price * (1 + FEE[w.iv] * (1 - price))
            win = (d == 1) == won
            hold = qty * win - cost
            triggers = exits[d]["either"]
            b = w.book(d)[0][triggers]
            profit = b * (1 - FEE[w.iv] * (1 - b)) > price * (1 + FEE[w.iv] * (1 - price))
            sensitivity = {}
            if name == "v2":
                for horizon in (60, 90, 150, 180):
                    sensitivity[f"exit_{horizon}"] = triggers[w.rem[triggers] <= horizon]
            for rule, ids in {
                **sensitivity,
                "hold": [],
                **exits[d],
                "take_only": triggers[profit],
                "stop_only": triggers[~profit],
            }.items():
                result = sell(w, d, ids if fill else [], k, qty, delay)
                if name == "v2" and rule == "tail_exit" and delay == 2:
                    slow = sell(w, d, ids if fill else [], k, qty, 5)
                    slow_delta = slow["cash"] - slow["sold"] * win
                else:
                    slow_delta = np.nan
                delta = result["cash"] - result["sold"] * win
                j = result["exit_t"]
                if delay != 2 and rule in ("take_only", "stop_only"):
                    continue
                yield dict(
                    iv=w.iv,
                    ws=w.ws,
                    entry=name,
                    rule=rule,
                    delay=delay,
                    t=t,
                    up=d == 1,
                    training=training,
                    qty=qty,
                    price=price,
                    cost=cost,
                    win=win,
                    hold=hold,
                    slow_delta=slow_delta,
                    delta=delta,
                    pnl=hold + delta,
                    **result,
                    take=result["cash"] > result["sold"] * price * (1 + FEE[w.iv] * (1 - price)),
                    slope=w.p["slope"][t],
                    gap=w.p["gap"][t],
                    shock=w.p["shock"][t],
                    move=d * w.move[t],
                    edge=d * w.edge[t],
                    exit_slope=w.p["slope"][j] if j >= 0 else np.nan,
                    exit_shock=w.p["shock"][j] if j >= 0 else np.nan,
                )


def summarize(data):
    rows = []
    for (iv, name, rule, delay), g in data.groupby(["iv", "entry", "rule", "delay"]):
        start = int(data[data.iv == iv].ws.min() // DAY)
        for part, begin, end in [
            ("all", start, END // DAY),
            ("early", start, SPLIT[iv] // DAY),
            ("late", SPLIT[iv] // DAY, END // DAY),
        ]:
            a = g[(g.ws >= begin * DAY) & (g.ws < end * DAY)]
            b = a[a.qty > 0]
            x = b[b.sold > 0]
            daily = a.delta.groupby(a.ws // DAY).sum().reindex(range(begin, end), fill_value=0)
            low, high = interval(daily.to_numpy())
            cum = np.r_[0, b.pnl.cumsum()]
            rows.append(
                dict(
                    iv=iv,
                    entry=name,
                    rule=rule,
                    delay=delay,
                    part=part,
                    orders=len(a),
                    fills=len(b),
                    won=int(b.win.sum()),
                    exits=len(x),
                    take=int(x["take"].sum()),
                    saved=x.delta.clip(lower=0).sum(),
                    missed=-x.delta.clip(upper=0).sum(),
                    avg_price=b.price.mean(),
                    minute=b.t.median() / 60,
                    profit=b.pnl.sum(),
                    roi=100 * b.pnl.sum() / b.cost.sum() if len(b) else np.nan,
                    delta=b.delta.sum(),
                    low=low,
                    high=high,
                    dd=max(np.maximum.accumulate(cum) - cum),
                )
            )
    return pd.DataFrame(rows)


def main():
    windows = pd.read_csv(DATA / "windows.csv").set_index(["iv", "ws"]).won
    original = {iv: pd.read_csv(DATA / f"recent{iv}.csv").set_index("ws") for iv in FEE}
    models = {iv: Learner() for iv in FEE}
    records = []
    weights = []
    for rows in markets():
        iv, ws = map(int, rows[0, :2])
        learner = models[iv]
        update = learner.day != ws // DAY
        coef = learner.begin(ws)
        if update:
            for i, target in enumerate(("settlement", "move")):
                weights.append(
                    dict(
                        iv=iv,
                        day=ws // DAY,
                        training=learner.count,
                        target=target,
                        **dict(zip(FEATURES, coef[:, i], strict=True)),
                    )
                )
        w = Window(rows, coef)
        orders = []
        if ws in original[iv].index:
            old = original[iv].loc[ws]
            orders.append(("v2", int(old.t), 1 if old.up else -1))
        for name in ("event", "adaptive", "tail"):
            if name == "adaptive" and learner.count < 48:
                continue
            t = w.entry(name == "adaptive", tail=name == "tail")
            if t is not None:
                orders.append((name, t, int(w.side[t])))
        won = bool(windows.loc[iv, ws])
        records.extend(replay(w, orders, won, learner.count))
        w.learn(learner, won)
    df = pd.DataFrame(records)
    for iv, old in original.items():
        base = df[
            (df.iv == iv) & df.entry.eq("v2") & df.rule.eq("hold") & df.delay.eq(2)
        ].set_index("ws")
        pd.testing.assert_series_equal(base.pnl, old.pnl, atol=1e-8)
    df.to_csv(
        DATA / "t60_trades.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 1}
    )
    pd.DataFrame(weights).to_csv(DATA / "t60_weights.csv", index=False)
    summary = summarize(df)
    summary.to_csv(DATA / "t60_summary.csv", index=False)
    print(summary[(summary.delay == 2) & summary.part.eq("all")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
