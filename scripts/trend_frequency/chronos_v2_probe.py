"""One request at a time. Run via CHRONOS_PROBE=1 chronos_v2.py."""

import time

import numpy as np
import pandas as pd
from chronos_v2 import COLS, DEST, GROUPS, ROOT, context, forecast


def probe(pipe, b, device):
    import torch

    def sync():
        if device == "mps":
            torch.mps.synchronize()

    rows = []
    for iv, group, h in [(15, "flow", 5), (60, "all", 15)]:
        valid = pd.read_csv(DEST / group / f"returns{iv}.csv").dropna()
        candidates = valid.cutoff.to_numpy()
        _, ok = context(b, candidates, GROUPS[group] + ["average"], 512)
        ends = candidates[ok]
        sample = ends[np.linspace(0, len(ends) - 1, 35, dtype=int)]
        times = b.stamp.to_numpy()
        for key, mode, length, up, sym, steps in [
            ("V1", "old", 192, False, False, h),
            ("V2", "past", 192, False, False, h),
            ("refresh", "past", 192, False, False, 3 if iv == 15 else 5),
            ("joint", "joint", 192, False, False, h),
            ("upsample", "past", 192, True, False, h),
            ("full", "past", 512, True, True, h),
        ]:
            columns = GROUPS[group] if mode == "old" else COLS
            raw = b[columns].to_numpy(dtype="float32")
            for k, end in enumerate(sample):
                boundary = end + (h - steps) * 60
                sync()
                begin = time.perf_counter_ns()
                i = np.searchsorted(times, boundary)
                x = raw[i - length : i].T.copy()[None, :, :]
                if not np.isfinite(x).all() or times[i - 1] + 60 != boundary:
                    raise ValueError("invalid input")
                t0 = time.perf_counter_ns()
                q = forecast(pipe, x, steps, mode, up, sym)
                sync()
                done = time.perf_counter_ns()
                # Labels are read after timing, never in the input tensor.
                label = b.average.iloc[i + steps - 1]
                levels = np.asarray(pipe.quantiles)
                target = 1e4 * np.log(label / q[0])
                pin = (
                    np.mean(np.maximum(target * levels, target * (levels - 1)))
                    if mode != "old"
                    else np.nan
                )
                rows.append(
                    dict(
                        device=device,
                        iv=iv,
                        variant=key,
                        cutoff=boundary,
                        warmup=k < 3,
                        ms=(done - begin) / 1e6,
                        model_ms=(done - t0) / 1e6,
                        pinball=pin,
                        mae=abs(np.median(target)),
                    )
                )
            df = pd.DataFrame(rows)
            df.to_csv(ROOT / f"requests_{device}.csv", index=False)
            stats = (
                df[~df.warmup]
                .groupby(["iv", "variant"])
                .agg(
                    n=("ms", "size"),
                    p50=("ms", "median"),
                    p95=("ms", lambda z: z.quantile(0.95)),
                    p99=("ms", lambda z: z.quantile(0.99)),
                    max_ms=("ms", "max"),
                    pinball=("pinball", "mean"),
                    mae=("mae", "mean"),
                )
            )
            stats.to_csv(ROOT / f"latency_{device}.csv")
            print(iv, key, stats.loc[(iv, key)].round(3).to_dict(), flush=True)
