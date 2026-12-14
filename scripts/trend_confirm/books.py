"""Extract only BTC 4h L1 samples needed by the frozen price-independent signals."""

import datetime as dt
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from study import DATA, DAY, END, read

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ingest_historical_poly_tape as etl


def extract(job):
    stamp, m = job
    p = DATA / "book4" / f"{stamp}.csv"
    if p.exists():
        return "cached"
    ds, h = dt.datetime.fromtimestamp(stamp, dt.UTC).strftime("%F %H").split()
    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        os.environ["OPENCODE_TMP"] = tmp
        _, path = etl._download_hour(ds, int(h), Path(tmp))
        if not path:
            return "missing " + str(stamp)
        rows = etl._reconstruct_hour(ds, int(h), [m], path)
        if not rows:
            return "empty " + str(stamp)
        df = pd.DataFrame(rows)
        k = df.ts_ms // 1000
        df = df[(k >= stamp) & (k < stamp + 3600) & (k % 60).isin([30, 31, 32, 35])]
        assert len(df) == 240
        df.to_csv(p, index=False)
        return "ok " + str(stamp)


def main(days):
    (DATA / "book4").mkdir(exist_ok=True)
    events = {
        a["markets"][0]["conditionId"]: a["markets"][0]
        for file in DATA.glob("gh*.json")
        for a in json.loads(file.read_text())
    }
    s = read()
    s = s[(s.iv == 240) & (s.ws >= END - days * DAY) & s.pressure & (s.z >= 1.5)]
    jobs = {}
    for r in s.itertuples():
        m = events[r.cid]
        tokens = dict(zip(json.loads(m["outcomes"]), json.loads(m["clobTokenIds"]), strict=True))
        jobs[(r.stamp // 3600) * 3600] = dict(
            condition_id=r.cid,
            interval_mins=240,
            window_start_sec=r.ws,
            window_end_sec=r.ws + 14400,
            up_token_hex=f"0x{int(tokens['Up']):064x}",
            dn_token_hex=f"0x{int(tokens['Down']):064x}",
        )
    print("hours", len(jobs), flush=True)
    with ProcessPoolExecutor(6) as pool:
        for msg in pool.map(extract, sorted(jobs.items(), reverse=True)):
            print(msg, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
