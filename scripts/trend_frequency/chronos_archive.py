"""Local history only. Prior minute forecasts and matched 90-day window coverage."""

import os
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from chronos3_local import HOME, OUT, predict
from chronos_factors import GROUPS, load, panel
from chronos_v2 import STOP

ARCHIVE = OUT / "archive"
LEGACY = Path(
    os.environ.get("PREDICT_HISTORY", Path.home() / "orca/workspaces/predict/predict/data")
)
DAY = 86400
NAMES = [f"r{i}" for i in range(16)]


def older():
    src = LEGACY.as_posix().replace("'", "''")
    target = ARCHIVE / "long.csv.gz"
    subprocess.run(
        [
            "duckdb",
            "-bail",
            "-c",
            f"""
    copy (select epoch(b.open_time)::bigint stamp,b.close btc,e.close eth,b.volume volume_btc,
           2*b.taker_buy_base-b.volume flow_btc
    from '{src}/btc_1m.parquet' b join '{src}/eth_1m.parquet' e using(open_time)
    order by stamp) to '{target}' (header,compression gzip)""",
        ],
        check=True,
    )
    return pd.read_csv(target)


def infer(pipe, iv, b, windows, cols, path):
    h = 5 if iv == 15 else 15
    ends = windows + (iv - h) * 60
    x, valid = panel(b, ends, cols)
    ids = np.flatnonzero(valid)
    data = pd.DataFrame({"ws": windows[ids], "cutoff": ends[ids]})
    q = []
    start = time.monotonic()
    for j in range(0, len(ids), 128):
        block = x[ids[j : j + 128]]
        r = predict(pipe, block, h)
        if j == 0 and np.max(abs(predict(pipe, block[:1], h) - r[:1])) > 0.25:
            raise ValueError("batch mismatch")
        q.append(r)
        if j % 512 == 0:
            print(path, j, len(ids), round(time.monotonic() - start, 1))
    data[NAMES] = np.concatenate(q)
    data.to_csv(ARCHIVE / path, index=False)
    print(path, len(data), len(windows))


def rotating(stamps, iv):
    days = np.arange((stamps.min() + 192 * 60 + DAY - 1) // DAY, (stamps.max() + 60) // DAY)
    slots = np.arange(len(days)) * (37 if iv == 15 else 7) % (1440 // iv)
    return days * DAY + slots * iv * 60


def main():
    import torch
    from chronos import Chronos3Pipeline
    from chronos.chronos3 import text_layers

    ARCHIVE.mkdir(exist_ok=True)
    pipe = Chronos3Pipeline.from_pretrained(
        str(HOME / "base"), device_map="mps", dtype=torch.float32
    )
    original = text_layers.context_scale_features

    def scale(x, s):
        return original(x.cpu(), s.cpu()).to(x.device)

    with patch.object(text_layers, "context_scale_features", scale):
        b = older()
        for iv in (15, 60):
            infer(pipe, iv, b, rotating(b.stamp, iv), GROUPS["joint"], f"long{iv}.csv")
        b = load(ARCHIVE, 0)
        w = pd.read_csv(OUT.parent / "windows.csv")
        for iv, days, name in [(60, 30, "all"), (15, 28, "flow")]:
            ws = w.loc[w.iv.eq(iv) & w.ws.lt(STOP - days * DAY), "ws"].sort_values().to_numpy()
            infer(pipe, iv, b, ws, GROUPS[name], f"extra{iv}.csv")


if __name__ == "__main__":
    main()
