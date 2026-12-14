"""Report locked price and trend rules without fitting on the evaluation period."""

import numpy as np
import pandas as pd
from study import CUT, DATA, DAY, END, START, execute, metrics, read, select, settle


def interval(g, start, end):
    day = (
        g.groupby((g.ws - start) // DAY)
        .pnl.sum()
        .reindex(range((end - start) // DAY), fill_value=0)
    )
    rng = np.random.default_rng(1212)
    j = (rng.integers(len(day), size=(10000, (len(day) + 2) // 3, 1)) + np.arange(3)) % len(day)
    samples = day.to_numpy()[j.reshape(len(j), -1)[:, : len(day)]].sum(axis=1)
    return np.quantile(samples, [0.025, 0.975]).round(2), day.sum() - day.nlargest(3).sum()


def report(label, orders, start, end, delays=(2,)):
    for delay in delays:
        g = settle(execute(orders, delay))
        if g.empty:
            print(label, "no fills")
            continue
        ci, ex3 = interval(g, start, end)
        r = metrics(g)
        print(
            label,
            delay,
            len(orders),
            "sig",
            *(f"{k}={v:.2f}" for k, v in r.items()),
            "CI",
            ci,
            "ex3",
            round(ex3, 2),
        )
        if delay == 2:
            g.to_csv(DATA / (label + ".csv"), index=False)


def main():
    s = read("with_four.csv")
    for iv in (60, 240):
        for start, end in [(START, CUT), (CUT, END)]:
            u = s[(s.iv == iv) & s.ws.between(start, end - 1)]
            for rule in ("lead", "pressure", "build", "unwind"):
                d = select(u, rule, 1.5, 0.7, priced=False)
                moves = d.future5 * np.where(d.up, 1, -1)
                print(
                    iv,
                    start,
                    rule,
                    "direction",
                    len(d),
                    sum(d.up == d.won),
                    round((d.up == d.won).mean() * 100, 2),
                    "future5",
                    round(moves.mean(), 2),
                )
    one = s[s.iv == 60].copy()
    # Diagnostic only. Hold price momentum fixed while removing the two volume checks.
    direction = np.sign(one.distance)
    one["momentum"] = (
        one.lead
        & (one.ret15 * direction > 0)
        & (one.btc_ret_5m_bps * direction > 0)
        & (one.perp5 * direction > 0)
    )
    base = pd.read_csv(DATA.parent / "horizons_1544/signal.csv")
    base = base[(base.iv == 60) & (base.lag == 0)].sort_values("ws").copy()
    for h in (1, 2, 5):
        for side in ("u", "d"):
            for k in ("a", "q"):
                base[f"{side}{k}{h}"] = base[f"{k}{h}"]
    base["won"] = base.up.eq(base.win)
    base["up"] = base.up.astype(bool)
    base["future5"] = np.nan
    for label, start, end in [("train", START, CUT), ("test", CUT, END), ("all", START, END)]:
        x = one[one.ws.between(start, end - 1)]
        report("har_" + label, base[base.ws.between(start, end - 1)], start, end)
        for rule in ("lead", "momentum", "pressure", "build", "unwind"):
            orders = select(x, rule, 1.5, 0.70)
            report(
                rule + "_" + label, orders, start, end, (1, 2, 5) if rule == "pressure" else (2,)
            )
    four = s[(s.iv == 240) & (s.ws >= END - 7 * DAY)]
    needed = four[four.pressure & four.z.ge(1.5)]
    if needed.age.isna().any():
        raise ValueError("Missing book hours, rerun books.py 7")
    report("four_recent", select(four, "pressure", 1.5, 0.70), END - 7 * DAY, END, (1, 2, 5))


if __name__ == "__main__":
    main()
