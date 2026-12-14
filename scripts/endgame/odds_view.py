"""Build the recent-window chart from the full intraday extract."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .anchors import ROOT

DEST = ROOT / "intraday"


def pack(rows):
    result = []
    for row in rows.itertuples():
        prices = []
        for x in (row.ua, row.da):
            if pd.isna(x):
                prices.append(None)
            else:
                assert 0 < x < 1 and round(x * 1000) == x * 1000
                prices.append(round(x * 1000))
        result.append([*prices, int(row.n), int(row.wins_up) if row.n else None])
    return result


def build():
    data = pd.read_csv(DEST / "recent.csv.gz")
    outcomes = pd.read_csv(DEST / "markets.csv").set_index(["iv", "ws"]).won
    output = {15: {}, 60: {}}
    for (iv, ws), group in data.groupby(["iv", "ws"]):
        assert np.array_equal(group.t, np.arange(iv * 60))
        ts = datetime.fromtimestamp(ws, timezone(timedelta(hours=8)))
        output[iv][int(ws)] = dict(
            time=ts.strftime("%m-%d %H:%M"),
            result="Up" if outcomes[iv, ws] else "Down",
            all=pack(group.iloc[:: iv // 3]),
            tail=pack(group.tail(180 if iv == 15 else 600)),
        )
    source = Path(__file__).with_name("odds-view.html").read_text()
    content = source.replace(
        "ODDS_DATA", json.dumps(output, separators=(",", ":"), allow_nan=False)
    )
    if len(content.encode()) >= 1_000_000:
        raise ValueError(len(content.encode()))
    (DEST / "btc-odds.html").write_text(content)


if __name__ == "__main__":
    build()
