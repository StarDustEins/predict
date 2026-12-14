"""Separate BTC opportunity counts from fills. Label synthetic probes explicitly."""

import numpy as np
import pandas as pd
from evaluate import policy
from frequency import DATA, DAY, SPLIT, START, features, fill, load
from retry import limit, retry


def reversal(w, source):
    raw = source[(source.iv == 15) & (source.lag == 0) & source.ws.isin(w.ws)].copy()
    raw["up"] = raw.up.astype(bool)
    out = w.copy()
    out["stage"] = "no_reversal"
    for label, ok in [
        ("book", raw.age.between(0, 1000) & (raw.b0 < raw.a0)),
        ("volatility", raw.sigma.between(6, 10)),
    ]:
        out.loc[out.ws.isin(raw.ws), "stage"] = "reject_" + label
        raw = raw.loc[ok.loc[raw.index]]
    raw["cap"] = limit(raw, True)
    g = retry(raw, w, 2, True)
    out.loc[out.ws.isin(raw.ws), "stage"] = "missed_both"
    out.loc[out.ws.isin(g.ws), "stage"] = "filled"
    out = out.merge(
        raw[["ws", "sec", "a0", "cap", "up"]], how="left", on="ws", validate="one_to_one"
    )
    return out.merge(
        g[["ws", "px", "qty", "pnl", "cost", "attempt", "win"]],
        how="left",
        on="ws",
        validate="one_to_one",
    ).rename(columns={"sec": "t", "a0": "ask"})


def diagnostics(s, w, iv):
    # Same clock across time, regardless of signals. These are counterfactual,
    # unsubmitted observations and never included in realized strategy PnL.
    probes = []
    for clock in (305, 485, 665) if iv == 15 else (1205, 2105, 3005):
        rows = s[s.t == clock].copy()
        event = rows[["ws", "up", "ask", "bid", "depth", "z", "age", "a2", "q2", "book"]].copy()
        g = fill(rows[rows.book & rows.z.gt(0) & rows.ask.between(0.20, 0.94)], w, iv)
        col = f"probe_{clock}s"
        event = event.merge(
            g[["ws", "pnl"]].rename(columns={"pnl": "virtual_pnl"}),
            on="ws",
            how="left",
            validate="one_to_one",
        )
        probes.append(event.set_index("ws").add_prefix(col + "_"))
    return pd.concat(probes, axis=1).reset_index()


def main():
    source = pd.read_csv(DATA.parent / "horizons_1544/signal.csv")
    reports = []
    for iv in (15, 60):
        ledgers = []
        for dev in [True, False]:
            w, x = load(iv, dev)
            s = features(x)
            if iv == 15:
                ledger = reversal(w, source)
            else:
                o, ledger = policy(s, w, iv, True)
                g = fill(o, w, iv)
                ledger.loc[ledger.stage.eq("margin"), "stage"] = "missed"
                ledger.loc[ledger.ws.isin(g.ws), "stage"] = "filled"
                ledger = ledger.merge(
                    g[["ws", "px", "qty", "cost", "win", "pnl"]],
                    on="ws",
                    how="left",
                    validate="one_to_one",
                )
            ledger = ledger.merge(diagnostics(s, w, iv), how="left", on="ws", validate="one_to_one")
            ledger["day"] = (ledger.ws - START) // DAY
            assert (ledger.pnl.notna() == ledger.stage.eq("filled")).all()
            ledgers.append(ledger)
        rows = pd.concat(ledgers, ignore_index=True).sort_values("ws")
        rows["utc"] = pd.to_datetime(rows.ws, unit="s", utc=True)
        rows.to_csv(DATA / f"opportunities_{iv}.csv", index=False)
        virtual = rows.filter(regex="virtual_pnl$").notna().any(axis=1)
        print(
            iv, "windows / with valid probe / with fill", len(rows), virtual.sum(), rows.pnl.count()
        )
        day = (
            rows.assign(probe=virtual)
            .groupby("day")
            .agg(
                windows=("ws", "size"),
                probes=("probe", "sum"),
                signals=("t", "count"),
                trades=("pnl", "count"),
                wins=("win", "sum"),
                cost=("cost", "sum"),
                pnl=("pnl", "sum"),
            )
            .reindex(range(90), fill_value=0)
        )
        day["iv"] = iv
        day["utc"] = pd.to_datetime(day.index * DAY + START, unit="s")
        day["period"] = np.where(day.index < SPLIT, "development", "test")
        print(
            day.groupby("period")[["windows", "probes", "trades", "signals", "wins", "cost", "pnl"]]
            .sum()
            .round(2)
        )
        reports.append(day)
    pd.concat(reports).to_csv(DATA / "daily.csv", index=False)


if __name__ == "__main__":
    main()
