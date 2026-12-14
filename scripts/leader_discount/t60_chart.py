"""Self-contained inspection of every executed 15m rolling exit, including losing decisions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from replay import DATA
from t60 import FEATURES, Window
from t60_replay import markets


def main():
    trades = pd.read_csv(DATA / "t60_switch.csv")
    events = trades[(trades.iv == 15) & (trades.delay == 2) & (trades.sold > 0)].set_index("ws")
    cases = []
    for rows in markets():
        iv, ws = map(int, rows[0, :2])
        if iv != 15 or ws not in events.index:
            continue
        e = events.loc[ws]
        w = Window(rows, np.zeros((len(FEATURES), 2)))
        d = 1 if e.up else -1
        bid = w.book(d)[0]
        t = int(e.exit_t)
        turn, jump = w.events[-d]
        reasons = [k for k, flag in [("斜率转向或减速", turn[t]), ("偏离突变", jump[t])] if flag]
        data = np.column_stack(
            [
                1e4 * np.log(rows[:, 4] / rows[0, 3]),
                1e4 * np.log(w.p["t60"] / rows[0, 3]),
                w.p["slope"],
                w.p["gap"],
                w.p["shock"],
                100 * bid,
            ]
        )[705:]
        cases.append(
            dict(
                ws=ws,
                side="Up" if d == 1 else "Down",
                t=t,
                price=e.price,
                delta=e.delta,
                hold=e.hold,
                pnl=e.pnl,
                reason=" + ".join(reasons),
                win=bool(e.win),
                data=[[round(float(v), 4) if np.isfinite(v) else None for v in r] for r in data],
            )
        )
    assert len(cases) == len(events)
    template = Path(__file__).with_name("t60_chart.html").read_text()
    (DATA / "t60.html").write_text(
        template.replace("__CASES__", json.dumps(cases, allow_nan=False))
    )


if __name__ == "__main__":
    main()
