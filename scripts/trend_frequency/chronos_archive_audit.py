"""Read archived SQLite feeds. Keep first received revision, never fill missing seconds."""

import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
from chronos_archive import ARCHIVE, LEGACY, OUT


def read_feeds():
    chunks = []
    sources = []
    for file in sorted(LEGACY.rglob("*.sqlite3")):
        with closing(sqlite3.connect(file.resolve().as_uri() + "?mode=ro", uri=True)) as c:
            fields = {x[1] for x in c.execute("pragma table_info(feed_events)")}
            if not {"kind", "symbol", "payload", "recv_ts"} <= fields:
                continue
            x = pd.read_sql_query(
                """select json_extract(payload,'$.feed_ms') as ms,
                json_extract(payload,'$.value') as px,recv_ts as received
                from feed_events where kind='chainlink' and symbol='BTC'""",
                c,
            )
        if not x.empty:
            chunks.append(x)
            sources.append(
                dict(
                    file=str(file.relative_to(LEGACY)), n=len(x), first=x.ms.min(), last=x.ms.max()
                )
            )
    pd.DataFrame(sources).to_csv(ARCHIVE / "sources.csv", index=False)
    return pd.concat(chunks, ignore_index=True)


def clean(raw):
    x = raw.dropna().sort_values("received")
    x = x[(x.ms % 1000 == 0) & x.px.gt(0)].drop_duplicates("ms").copy()
    x["sec"] = (x.ms // 1000).astype("int64")
    x["lag"] = x.received - x.sec
    return x.sort_values("sec")


def minutes(x):
    m = x.groupby(x.sec // 60 * 60).agg(
        n=("px", "size"), average=("px", "mean"), last_recv=("received", "max")
    )
    m = m.reindex(np.arange(m.index.min(), m.index.max() + 60, 60))
    m.loc[m.n.ne(60), "average"] = np.nan
    return m


def main():
    raw = read_feeds()
    x = clean(raw)
    m = minutes(x)
    m.to_csv(ARCHIVE / "chainlink_minutes.csv", index_label="stamp")
    print("rows/unique/conflicting", len(raw), len(x), raw.groupby("ms").px.nunique().gt(1).sum())
    print(pd.to_datetime([x.sec.min(), x.sec.max()], unit="s", utc=True))
    print("lag", x.lag.quantile([0.5, 0.95, 0.99]).tolist(), "negative", (x.lag < 0).sum())
    print(
        "minutes/full/run",
        len(m),
        m.average.count(),
        m.average.notna().groupby(m.average.isna().cumsum()).sum().max(),
    )
    w = pd.read_csv(OUT.parent / "windows.csv")
    w = w[w.twap & w.ws.between(m.index.min(), m.index.max())].copy()
    w["strike"] = (w.ws - 60).map(m.average)
    w["expiry"] = (w.ws + w.iv * 60 - 60).map(m.average)
    w["context"] = (w.ws + w.iv.map({15: 600, 60: 2700}) - 60).map(
        m.average.rolling(192).count().eq(192)
    )
    w["complete"] = w.strike.notna() & w.expiry.notna()
    w["agrees"] = w.complete & ((w.expiry >= w.strike) == w.won)
    w.to_csv(ARCHIVE / "chainlink_checks.csv", index=False)
    print(
        w.groupby("iv").agg(
            listings=("ws", "size"),
            both=("complete", "sum"),
            agrees=("agrees", "sum"),
            usable=("context", "sum"),
        )
    )


if __name__ == "__main__":
    main()
