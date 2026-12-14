"""Offline inference on the Mac mini. Only candles and event clocks are inputs."""

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
N = 96


def candles(bars, first, end, step):
    last = (end - first) // 60
    assert (end - first) % 60 == 0 and last >= step * N and last <= len(bars)
    b = bars[last - step * N : last].reshape(N, step, 5)
    amount = (b[:, :, -1] * b[:, :, :4].mean(axis=2)).sum(axis=1)
    return np.column_stack(
        [
            b[:, 0, 0],
            b[:, :, 1].max(axis=1),
            b[:, :, 2].min(axis=1),
            b[:, -1, 3],
            b[:, :, 4].sum(axis=1),
            amount,
        ]
    )


def prepare(root):
    b = pd.read_csv(root / "bars.csv.gz")
    assert np.all(np.diff(b.stamp) == 60)
    raw = b.iloc[:, 1:].to_numpy()
    events = pd.read_csv(root / "events.csv")
    assert list(events) == ["ws", "iv", "t"]
    records = []
    for s in events.itertuples():
        for mode in ["open", "rolling"]:
            end = s.ws if mode == "open" else ((s.ws + s.t - 30) // 60) * 60
            step = (s.ws + s.iv * 60 - end) // 60
            assert end <= s.ws + s.t - 30 and step > 0
            x = candles(raw, b.stamp.iloc[0], end, step)
            records.append(((s.ws, s.iv, s.t, mode, end, step), x))
    return records


def main():
    import torch
    from kronos_sidecar import KronosSidecarRunner
    from kronos_vendor.kronos import calc_time_stamps

    records = prepare(ROOT)
    runner = KronosSidecarRunner("base")
    pred = runner._ensure_loaded()
    print(runner.model_id, runner.device, len(records))
    torch.manual_seed(int(os.environ.get("KRONOS_TRIAL_SEED", "726")))
    begin = time.monotonic()
    batch = 12
    for i in range(0, len(records), batch):
        block = records[i : i + batch]
        x = np.stack([a for _, a in block]).astype("float32")
        mean = x.mean(axis=1, keepdims=True)
        std = x.std(axis=1, keepdims=True) + 1e-5
        stamps = np.stack([end - np.arange(N, -1, -1) * 60 * step for (*_, end, step), _ in block])
        ts = pd.Series(pd.to_datetime(stamps.ravel(), unit="s", utc=True))
        cal = calc_time_stamps(ts).to_numpy(dtype="float32").reshape(len(x), N + 1, 5)
        with torch.inference_mode():
            raw = pred.generate(
                np.clip((x - mean) / std, -5, 5),
                cal[:, :-1],
                cal[:, -1:],
                pred_len=1,
                T=0.85,
                top_k=0,
                top_p=0.90,
                sample_count=8,
                verbose=False,
                return_all_samples=True,
            )
        close = raw[:, :, 0, 3] * std[:, :, 3] + mean[:, :, 3]
        assert np.isfinite(close).all()
        out = pd.DataFrame([m for m, _ in block], columns=["ws", "iv", "t", "mode", "end", "step"])
        out["last"] = x[:, -1, 3]
        for k in range(close.shape[1]):
            out[f"c{k}"] = close[:, k]
        out.to_csv(ROOT / "result.csv", index=False, mode="a" if i else "w", header=i == 0)
        if i % 60 == 0:
            print(i + len(block), round(time.monotonic() - begin, 2))
    print("done", time.monotonic() - begin)


if __name__ == "__main__":
    main()
