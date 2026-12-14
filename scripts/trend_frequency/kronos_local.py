"""Local isolated inference. No outcome or book input."""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from kronos_infer import N, candles

HOME = Path(__file__).resolve().parents[2] / "data/kronos"
DATA = HOME.parent / "research/trend_frequency"
OUT = DATA / "kronos_native"
BASE = HOME / "models--NeoQuasar--Kronos-base/snapshots/2b554741eca47781b64468546e77fef3e85130e6"
TOKEN = (
    HOME
    / "models--NeoQuasar--Kronos-Tokenizer-base/snapshots/0e0117387f39004a9016484a186a908917e22426"
)


def load_model():
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(HOME))
    import torch
    from kronos_vendor import Kronos, KronosPredictor, KronosTokenizer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("Kronos-base", device)
    return KronosPredictor(
        Kronos.from_pretrained(str(BASE)).eval(),
        KronosTokenizer.from_pretrained(str(TOKEN)).eval(),
        device=device,
    )


def forecast(model, x, ends, step):
    import torch
    from kronos_vendor.kronos import calc_time_stamps

    x = np.asarray(x, dtype="float32")
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True) + 1e-5
    stamps = np.asarray(ends)[:, None] - np.arange(N, -1, -1) * 60 * step
    ts = pd.Series(pd.to_datetime(stamps.ravel(), unit="s", utc=True))
    cal = calc_time_stamps(ts).to_numpy(dtype="float32").reshape(len(x), N + 1, 5)
    with torch.inference_mode():
        raw = model.generate(
            np.clip((x - mean) / std, -5, 5),
            cal[:, :-1],
            cal[:, -1:],
            pred_len=1,
            T=0.85,
            top_k=0,
            top_p=0.90,
            sample_count=16,
            verbose=False,
            return_all_samples=True,
        )
    close = raw[:, :, 0, 3] * std[:, :, 3] + mean[:, :, 3]
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("bad forecast")
    return 1e4 * np.log(close / x[:, -1, 3, None])


def main():
    import torch

    model = load_model()
    b = pd.read_csv(DATA / "kronos/bars.csv.gz")
    if not np.all(np.diff(b.stamp) == 60):
        raise ValueError("missing minute")
    raw = b.iloc[:, 1:].to_numpy()
    OUT.mkdir(exist_ok=True)
    for iv, step, days in [(60, 15, 30), (15, 5, 14)]:
        torch.manual_seed(1212 + iv)
        stop = 1797033600
        windows = np.arange(stop - days * 86400, stop, iv * 60)
        path = OUT / f"returns{iv}.tmp"
        for i in range(0, len(windows), 12):
            ws = windows[i : i + 12]
            end = ws + (iv - step) * 60
            x = [candles(raw, b.stamp.iloc[0], t, step) for t in end]
            samples = forecast(model, x, end, step)
            frame = pd.DataFrame(samples, columns=[f"r{k}" for k in range(16)])
            frame["ws"], frame["iv"], frame["cutoff"] = ws, iv, end
            frame.to_csv(path, index=False, mode="a" if i else "w", header=i == 0)
            if i % 120 == 0:
                print(iv, i + len(ws), len(windows))
        path.replace(path.with_suffix(".csv"))


if __name__ == "__main__":
    main()
