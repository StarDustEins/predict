"""Candidate definitions selected from the earlier date range only."""

import argparse

import pandas as pd

from .odds_pair import DELAYS, DEST, listings
from .odds_path import archive, batch, execute, split_market, summary
from .stress import confidence

# Filter after the first event. Never search for a second signal that fits the filter.
PICKS = {
    15: {
        "recover80": ("open", "recover"),
        "flip": ("tail", "moving"),
    },
    60: {
        "moving": ("tail", "moving"),
        "catch": ("tail", "catch"),
        "model": ("tail", "model"),
        "mid_catch": ("mid", "catch"),
        "flat": ("open", "flat"),
    },
}


def select(s, iv, name):
    phase, kind = PICKS[iv][name]
    a = s[(s.period == phase) & (s.kind == kind)]
    if name == "recover80":
        a = a[a.ask >= 0.8]
    if name == "flip":
        a = a[(a.ask < 0.8) & (a.z - a.dz <= 0)]
    return a


def scenario(iv, m, grid, scenario, opts, cut):
    entries = batch(iv, m, grid, selected=set(PICKS[iv].values()), **opts)
    cases = []
    raw = []
    for name in PICKS[iv]:
        plan = select(entries, iv, name)
        if plan.empty:
            continue
        for delay in DELAYS if scenario == "base" else [2]:
            trades = execute(iv, grid, plan, m, delay)
            trades["strategy"] = name
            if scenario == "base":
                raw.append(trades)
            for phase, sub in [("early", m[m.ws < cut]), ("late", m[m.ws >= cut])]:
                t = trades[trades.ws.isin(sub.ws)]
                if t.empty:
                    continue
                lo, hi = confidence(t, sub.ws.min(), sub.ws.max())
                cases.append(
                    dict(
                        iv=iv,
                        phase=phase,
                        name=name,
                        scenario=scenario,
                        delay=delay,
                        low=lo,
                        high=hi,
                        **summary(t),
                    )
                )
    return cases, raw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    rows = []
    trades = []
    for iv, m in listings().groupby("iv"):
        m = m.sort_values("ws").reset_index(drop=True)
        cut = split_market(iv, m, "late").ws.min()
        grid = archive(iv, m, False)
        cases = {"base": {}}
        if args.stress:
            cases.update({f"poll{p}": dict(cadence=5, phase=p) for p in range(5)})
            cases.update(
                lag2=dict(lag=1), lag3=dict(lag=2), short=dict(look=20), long=dict(look=40)
            )
        for scenario_name, opts in cases.items():
            c, t = scenario(iv, m, grid, scenario_name, opts, cut)
            rows.extend(c)
            trades.extend(t)
    report = pd.DataFrame(rows)
    report.to_csv(DEST / "validation.csv", index=False)
    pd.concat(trades).to_csv(DEST / "orders.csv", index=False)
    cols = (
        "iv name phase attempts filled wins win_rate hurdle roi net limit_net "
        "low high stress no_best"
    ).split()
    print(
        report[(report.scenario == "base") & (report.delay == 2)][cols]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
