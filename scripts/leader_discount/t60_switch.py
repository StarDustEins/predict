"""One rolling hold-versus-exit comparison, without refitting the timing boundary."""

import pandas as pd
from replay import DATA
from t60 import ExitPreference
from t60_replay import summarize


def switch(g):
    pref = ExitPreference()
    flags = []
    for r in g.itertuples():
        flags.append(pref.enabled(r.ws))
        pref.settled(r.ws, r.sold, r.cash, r.win)
    g = g.copy()
    g["enabled"] = flags
    g["rule"] = "rolling_exit"
    off = ~g.enabled
    g.loc[off, ["delta", "cash", "sold", "tries"]] = 0
    g.loc[off, "exit_t"] = -1
    g.loc[off, ["exit_slope", "exit_shock", "slow_delta"]] = float("nan")
    g.loc[off, "take"] = False
    g.loc[off, "pnl"] = g.loc[off, "hold"]
    return g


if __name__ == "__main__":
    trades = pd.read_csv(DATA / "t60_trades.csv.gz")
    g = trades[(trades.entry == "v2") & (trades.rule == "tail_exit")].sort_values("ws")
    result = pd.concat([switch(x) for _, x in g.groupby(["iv", "delay"])])
    result.to_csv(DATA / "t60_switch.csv", index=False)
    s = summarize(result)
    s.to_csv(DATA / "t60_switch_summary.csv", index=False)
    print(s[s.iv == 15].round(2).to_string(index=False))
