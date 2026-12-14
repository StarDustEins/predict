"""Compare the streaming scanner against each first signal using raw book history."""

import subprocess
import tempfile
from pathlib import Path

import pandas as pd
from replay import DATA, LOOKBACK
from shadow import Shadow


def check(iv, variant="first"):
    recent = variant == "recent"
    warmup = LOOKBACK[iv] + 1 if recent else 31
    # Rebuild each trigger from the raw inputs, independently of ticks.parquet.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "rows.csv"
        sql = f"""copy (
        with anchors as (
        select (ts_ms//60000+1)*60 ws,avg(btc_mid) strike
        from '../historical_tape_90d/spot_1s.parquet' where ts_ms//60000%15=14 group by all
        ), sample as (
        select ws,t trigger_t,cid,strike,up,cap from '{variant}{iv}.csv'
        join 'windows.csv' using(iv,ws)
        join anchors using(ws)
        )
        select ws,trigger_t,up,cap,strike,t_rel::int t,
        lag(btc_mid) over(partition by ws order by t_rel) spot,
        b.ts_ms-last_book_change_ms age,up_bid,up_ask,up_ask_sz,dn_bid,dn_ask,dn_ask_sz,
        spot_rv_60m_bps rv,dvol_1m_bps dv
        from sample join '../historical_tape_90d/tape/dt=*.parquet' b on cid=condition_id
        join '../historical_tape_90d/intel.parquet' i on i.symbol='BTC'
        and i.ts_ms=1000*(ws+(trigger_t//60-1)*60)
        where t_rel between trigger_t-{warmup} and trigger_t
        order by ws,t_rel) to '{path}' (header)"""
        subprocess.run(["duckdb", "-bail", "-c", sql], check=True, cwd=DATA)
        raw = pd.read_csv(path)
    expected = pd.read_csv(DATA / f"{variant}{iv}.csv").set_index("ws")
    n = 0
    for ws, group in raw.groupby("ws"):
        s = Shadow(ws, iv, group.strike.iloc[0], recent=recent)
        for row in group.itertuples():
            signal = s.tick(
                row.t,
                row.spot,
                row.rv,
                row.dv,
                row.age,
                [row.up_bid, row.up_ask, row.up_ask_sz],
                [row.dn_bid, row.dn_ask, row.dn_ask_sz],
            )
        if (
            not signal
            or signal["t"] != row.trigger_t
            or (signal["side"] == "Up") != row.up
            or abs(signal["cap"] - row.cap) > 1e-8
        ):
            raise ValueError(f"Mismatch at {ws}")
        for key in (
            ["z", "recent_rv", "trend_bp", "pullback_bp", "recent_sigma", "strength"]
            if recent
            else ["z"]
        ):
            if abs(signal[key] - expected.loc[ws, key]) > 1e-7:
                raise ValueError(f"Mismatch in {key} at {ws}")
        n += 1
    assert n == len(expected)
    print(f"{variant} {iv}m: {n} triggers matched")


if __name__ == "__main__":
    for iv in (15, 60):
        check(iv)
        check(iv, "recent")
