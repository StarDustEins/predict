"""Joint forecasts within a single market window, never across windows."""

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path(__file__).resolve().parents[2] / "data/chronos3"
OUT = HOME.parent / "research/trend_frequency/chronos3"
LEVELS = ((np.arange(16) + 0.5) / 16).tolist()


def contexts(bars, ends, size=192):
    stamps = bars.stamp.to_numpy()
    if not np.all(np.diff(stamps) == 60):
        raise ValueError("gap in one-minute series")
    i = np.searchsorted(stamps, ends)
    if (i < size).any() or not np.all(stamps[i - 1] + 60 == ends):
        raise ValueError("invalid cutoff")
    raw = bars[["btc", "eth", "volume_btc", "flow_btc"]].to_numpy(dtype="float32")
    x = raw[i[:, None] - np.arange(size, 0, -1)].transpose(0, 2, 1).copy()
    if not np.isfinite(x).all() or (x[:, :2] <= 0).any():
        raise ValueError("bad input")
    return x


def predict(pipe, x, horizon):
    import torch

    result, _ = pipe.predict_quantiles(
        torch.from_numpy(x),
        prediction_length=horizon,
        quantile_levels=LEVELS,
        cross_learning=False,
        context_upsampling=False,
        symmetric_averaging=False,
        batch_size=128,
    )
    q = torch.stack(result)[:, 0, -1, :].float().cpu().numpy()
    if not np.isfinite(q).all() or (q <= 0).any() or (np.diff(q, axis=1) < 0).any():
        raise ValueError("invalid quantiles")
    return 1e4 * np.log(q / x[:, 0, -1, None])


def main():
    import torch
    from chronos import Chronos3Pipeline

    device = os.getenv("CHRONOS_DEVICE", "cpu")
    print("Chronos-3 Base", device)
    pipe = Chronos3Pipeline.from_pretrained(
        str(HOME / "base"), device_map=device, dtype=torch.float32
    )
    bars = pd.read_csv(HOME / "bars.csv.gz")
    start = time.monotonic()
    for iv, horizon, days in [(60, 15, 30), (15, 5, 14)]:
        stop = 1797033600
        ws = np.arange(stop - days * 86400, stop, iv * 60)
        ends = ws + (iv - horizon) * 60
        full = contexts(bars, ends)
        for mode, n in [("joint", 4), ("btc", 1)]:
            dest = OUT / mode
            dest.mkdir(parents=True, exist_ok=True)
            chunks = []
            for i in range(0, len(ws), 128):
                x = full[i : i + 128, :n].copy()
                q = predict(pipe, x, horizon)
                if i == 0:
                    # An unrelated later event must not affect an earlier prediction.
                    single = predict(pipe, x[:1], horizon)
                    delta = np.max(abs(single - q[:1]))
                    print(mode, iv, "batch difference bps", delta)
                    if delta > 0.25:
                        raise ValueError("batch dependence")
                chunks.append(q)
                print(mode, iv, i + len(x), round(time.monotonic() - start, 2))
            f = pd.DataFrame(np.concatenate(chunks), columns=[f"r{k}" for k in range(16)])
            f["ws"], f["iv"], f["cutoff"] = ws, iv, ends
            f.to_csv(dest / f"returns{iv}.csv", index=False)


if __name__ == "__main__":
    main()
