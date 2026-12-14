"""Replay the archived V2 trigger and all later seconds through the paper engine."""

import numpy as np
import pandas as pd
from replay import DATA, FEE
from t60 import ExitPreference
from t60_replay import markets
from t60_shadow import Paper


def main():
    prefs = {iv: ExitPreference() for iv in FEE}
    original = {iv: pd.read_csv(DATA / f"recent{iv}.csv").set_index("ws") for iv in FEE}
    switched = pd.read_csv(DATA / "t60_switch.csv").query("delay == 2").set_index(["iv", "ws"])
    exits = (
        pd.read_csv(DATA / "t60_trades.csv.gz")
        .query("delay == 2 and entry == 'v2' and rule == 'tail_exit'")
        .set_index(["iv", "ws"])
    )
    n = 0
    for a in markets():
        iv, ws = map(int, a[0, :2])
        if ws not in original[iv].index:
            continue
        old = original[iv].loc[ws]
        paper = Paper(ws, iv, a[0, 3])
        paper.enabled = prefs[iv].enabled(ws)
        for row in a:
            t = int(row[2])
            # Prior V2 trigger search is checked separately by check_shadow.py.
            paper.tick(
                t,
                row[4],
                old.rv if t == old.t else None,
                old.dv,
                row[5],
                row[[6, 7, 9, 8]],
                row[[10, 11, 13, 12]],
            )
        amounts = paper.settle("Up" if old.won else "Down", prefs[iv])
        np.testing.assert_allclose(
            [amounts["held"], amounts["exited"], amounts["rolling"]],
            [old.pnl, exits.loc[(iv, ws), "pnl"], switched.loc[(iv, ws), "pnl"]],
            atol=1e-8,
        )
        n += 1
    assert n == len(switched) == len(exits)
    print(n, "paper windows matched")


if __name__ == "__main__":
    main()
