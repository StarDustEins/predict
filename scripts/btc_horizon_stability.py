"""Compare BTC first-signal replays and fixed half-hour entries on the 90-day archive."""

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import research_execution_edge as edge


def previous_hour(s):
    # Use only a completed UTC hour. The signal always occurs after this close.
    prices = (
        edge.audit.read_duckdb_sql(f"""
        SELECT close_ms // 1000 AS t, close AS px FROM '{edge.DATA}/spot_1m.parquet'
        WHERE symbol='BTC' AND close_ms % 3600000 = 0
    """)
        .set_index("t")
        .px
    )
    end = (s.ws + s.sec - s.lag) // 3600 * 3600
    change = end.map(prices) - (end - 3600).map(prices)
    return np.sign(change) * (2 * s.up - 1)


def halfway():
    # Decision uses only the start and minute-30 samples. No retries.
    frame = edge.audit.read_duckdb_sql(f"""
        SELECT a.window_start_sec AS ws, a.t_rel AS t, a.btc_mid, a.up_ask, a.dn_ask,
               a.up_bid, a.dn_bid, a.up_ask_sz, a.dn_ask_sz, c.official_winner
        FROM '{edge.DATA}/tape/dt=*.parquet' a
        JOIN '{edge.DATA}/catalog.parquet' c USING(condition_id)
        WHERE a.symbol='BTC' AND a.interval_mins=60 AND a.t_rel IN (0,1800,1802)
          AND c.official_winner IN ('Up','Down')
        -- Select one market per hour as in edge.day_signals. Two hours have dual listings.
        QUALIFY dense_rank() OVER (PARTITION BY a.window_start_sec ORDER BY a.condition_id) = 1
        ORDER BY ws,t
    """)
    samples = frame.set_index(["ws", "t"])
    assert samples.index.is_unique
    start, now, later = [samples.xs(t, level="t") for t in (0, 1800, 1802)]
    assert now.index.equals(later.index) and now.index.equals(start.index)
    move = now.btc_mid - start.btc_mid
    for name, sign in (("1h follow", 1), ("1h fade", -1)):
        up = move * sign > 0
        ask = now.up_ask.where(up, now.dn_ask)
        bid = now.up_bid.where(up, now.dn_bid)
        active = move.abs().gt(0) & ask.between(0.20, 0.80) & bid.gt(0) & bid.lt(ask)
        orders = pd.DataFrame(
            {
                "cap": ask + 0.04,
                "qty": 6,
                "theta": 0.01,
                "win": (up == now.official_winner.eq("Up")).astype(int),
                "a2": later.up_ask.where(up, later.dn_ask),
                "q2": later.up_ask_sz.where(up, later.dn_ask_sz),
            }
        )
        yield name, orders.loc[active].reset_index()


def stats(name, orders):
    g = edge.taker(orders, 2).sort_values("ws")
    days = edge.daily(g)
    assert np.isclose(days.sum(), g.pnl.sum()) and g.ws.is_unique and len(g)
    rolling = np.convolve(days, np.ones(30), mode="valid")
    cum = g.pnl.cumsum()
    qty = g.filled.sum()
    pnl = g.pnl.sum()
    print(
        name,
        "signals/fills",
        len(orders),
        len(g),
        "pnl/ROI%/DD",
        np.round([pnl, 100 * pnl / g.cost.sum(), (cum.cummax().clip(lower=0) - cum).max()], 2),
        "thirds",
        days.reshape(3, 30).sum(axis=1).round(2),
        "roll+ / min",
        (rolling > 0).sum(),
        round(rolling.min(), 2),
        "CI",
        edge.interval(days),
        "ex3",
        round(np.sort(days)[:-3].sum(), 2),
        "streak",
        (1 - g.win).groupby(g.win.cumsum()).sum().max(),
        "win%/weighted%/cost_per_share_c",
        np.round(
            [100 * g.win.mean(), 100 * (g.win * g.filled).sum() / qty, 100 * g.cost.sum() / qty], 2
        ),
        "1c/2c drag",
        np.round([pnl - 0.01 * qty, pnl - 0.02 * qty], 2),
    )


def main(path):
    os.environ.setdefault("OPENCODE_TMP", tempfile.gettempdir())
    signals = pd.read_csv(path).sort_values("ws")
    assert not signals.duplicated(["iv", "lag", "ws"]).any()
    stats("1h HAR", signals[signals.iv == 60])
    stats("15m original", signals[(signals.iv == 15) & (signals.lag == 0)])
    v2 = signals[
        (signals.iv == 15)
        & signals.age.between(0, 1000)
        & (signals.b0 < signals.a0)
        & signals.sigma.between(6, 10)
    ]
    for lag, s in v2.groupby("lag"):
        relation = previous_hour(s)
        print("spot lag", lag, "unclassified", (~relation.isin([-1, 1])).sum())
        stats("15m V2", s)
        for cents in (0, 2, 6):
            cap = np.minimum(s.cap, s.a0 + cents / 100)
            for tick in range(5, cents + 1):
                px = s.a0 + tick / 100
                # Stored fair is rounded to 4 decimals. Use its lower bound.
                valid = px + s.theta * px * (1 - px) <= s.fair - 0.00005 - 0.03
                cap = cap.where(~valid, px)
            adjusted = s.assign(cap=cap)
            stats(f"15m V2 cap {cents}c", adjusted)
            if cents == 6:
                for delay in (1, 2, 3, 5):
                    base = edge.taker(s, delay)
                    wider = edge.taker(adjusted, delay)
                    extra = wider.loc[~wider.index.isin(base.index)]
                    assert base.index.isin(wider.index).all()
                    print(
                        "6c vs 4c",
                        delay,
                        "s additional fills/wins/pnl/CI",
                        len(extra),
                        extra.win.sum(),
                        round(extra.pnl.sum(), 2),
                        edge.interval(edge.daily(extra)),
                    )
        stats("15m V2 aligned", s[relation > 0])
        stats("15m V2 opposed", s[relation < 0])
    for name, s in halfway():
        stats(name, s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("signals", type=Path)
    main(parser.parse_args().signals)
