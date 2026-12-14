"""Offline Chronos-3 Base inference and synchronized single-window timing."""

import os
import subprocess
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
from chronos3_local import HOME, LEVELS, OUT
from chronos_factors import DEST, GROUPS

ROOT = OUT / "v2"
STOP = 1797033600
COLS = ["average", "btc", "eth", "flow_btc"]


def bars():
    ROOT.mkdir(exist_ok=True)
    raw = HOME.parent / "research/historical_tape_90d"
    path = ROOT / "minutes.csv.gz"
    subprocess.run(
        [
            "duckdb",
            "-bail",
            "-c",
            f"""
        copy (with minutes as (
            select ts_ms//60000*60 stamp,avg(btc_mid) as average
            from '{raw}/spot_1s.parquet'
            group by all having count(distinct ts_ms//1000)=60 and count(btc_mid)=60
        ) select b.*,m.average from '{DEST}/bars.csv.gz' b left join minutes m using(stamp)
        order by stamp) to '{path}' (header,compression gzip)
        """,
        ],
        check=True,
    )
    return pd.read_csv(path)


def context(b, ends, columns, length=192):
    stamps = b.stamp.to_numpy()
    idx = np.searchsorted(stamps, ends)
    if (
        not np.all(np.diff(stamps) == 60)
        or idx.min() < length
        or not np.all(stamps[idx - 1] + 60 == ends)
    ):
        raise ValueError("invalid closed minute grid")
    raw = b[columns].to_numpy(dtype="float32")
    x = raw[idx[:, None] - np.arange(length, 0, -1)].transpose(0, 2, 1).copy()
    return x, np.isfinite(x).all(axis=(1, 2))


def forecast(pipe, x, h, mode="past", up=False, sym=False):
    import torch

    if mode == "past":
        inp = [
            dict(target=a[0], past_covariates={k: v for k, v in zip(COLS[1:], a[1:], strict=True)})
            for a in x
        ]
    else:
        inp = torch.from_numpy(x)
    qs, _ = pipe.predict_quantiles(
        inp,
        prediction_length=h,
        quantile_levels=LEVELS if mode == "old" else pipe.quantiles,
        batch_size=128,
        cross_learning=False,
        symmetric_averaging=sym,
        context_upsampling=up,
        trend_differencing=False,
        snap_integers=False,
    )
    q = torch.stack(qs)[:, 0, -1, :].float().cpu().numpy()
    if not np.isfinite(q).all() or (q <= 0).any() or (np.diff(q, axis=1) < 0).any():
        raise ValueError("invalid output")
    return q


def infer(pipe, b):
    w = pd.read_csv(OUT.parent / "windows.csv")
    for iv, h in [(60, 15), (60, 5), (15, 5), (15, 3), (15, 0)]:
        old = h == 0
        start = STOP - (30 if iv == 60 else 28) * 86400
        stop = STOP - 14 * 86400 if old else STOP
        ws = (
            w.loc[w.twap & w.iv.eq(iv) & w.ws.between(start, stop - 1), "ws"]
            .sort_values()
            .to_numpy()
        )
        horizon = h or 5
        ends = ws + (iv - horizon) * 60
        x, good = context(b, ends, GROUPS["flow"] if old else COLS)
        ids = np.flatnonzero(good)
        f = pd.DataFrame(dict(ws=ws[ids], cutoff=ends[ids], last=x[ids, 0, -1]))
        print(iv, h, len(ids), flush=True)
        qs = []
        begin = time.perf_counter()
        for j in range(0, len(ids), 128):
            block = x[ids[j : j + 128]]
            q = forecast(pipe, block, horizon, "old" if old else "past")
            if j == 0:
                single = forecast(pipe, block[:1], horizon, "old" if old else "past")
                if (np.abs(1e4 * np.log(q[:1] / single)) > 0.25).any():
                    raise ValueError("batch effects")
            qs.append(q)
            if j % 512 == 0:
                print(iv, h, j, round(time.perf_counter() - begin, 2), flush=True)
        quantiles = np.concatenate(qs)
        if old:
            quantiles = 1e4 * np.log(quantiles / x[ids, 0, -1, None])
        names = [f"r{i}" for i in range(16)] if old else [f"q{z}" for z in pipe.quantiles]
        pd.concat([f, pd.DataFrame(quantiles, columns=names)], axis=1).to_csv(
            ROOT / f"forecast_{iv}_{h}.csv", index=False
        )


def upsample_hour(pipe, b):
    w = pd.read_csv(OUT.parent / "windows.csv")
    f = pd.read_csv(DEST / "all/returns60.csv").dropna()
    f = f[f.ws.isin(w.loc[w.iv.eq(60) & w.twap, "ws"])].copy()
    x, ok = context(b, f.cutoff.to_numpy(), GROUPS["all"])
    if not ok.all():
        raise ValueError("unexpected missing inputs")
    times = []
    for i in np.linspace(0, len(x) - 1, 35, dtype=int):
        begin = time.perf_counter_ns()
        forecast(pipe, x[i : i + 1], 15, "old", up=True)
        times.append((time.perf_counter_ns() - begin) / 1e6)
    pd.DataFrame({"ms": times, "warmup": np.arange(len(times)) < 3}).to_csv(
        ROOT / "upsample_ms.csv", index=False
    )
    print("p50,p95,max", np.quantile(times[3:], [0.5, 0.95, 1]))
    qs = []
    begin = time.monotonic()
    for j in range(0, len(x), 64):
        q = forecast(pipe, x[j : j + 64], 15, "old", up=True)
        qs.append(q)
        print(j, len(x), time.monotonic() - begin, flush=True)
    f[[f"r{i}" for i in range(16)]] = 1e4 * np.log(np.concatenate(qs) / x[:, 0, -1, None])
    f.to_csv(ROOT / "upsample60.csv", index=False)


def main():
    import torch
    from chronos import Chronos3Pipeline
    from chronos.chronos3 import text_layers

    b = bars()
    device = os.getenv("CHRONOS_DEVICE", "mps" if torch.backends.mps.is_available() else "cpu")
    begin = time.perf_counter()
    pipe = Chronos3Pipeline.from_pretrained(
        str(HOME / "base"), device_map=device, dtype=torch.float32
    )
    if device == "mps":
        torch.mps.synchronize()
    print("load", device, time.perf_counter() - begin, flush=True)
    original = text_layers.context_scale_features

    def scale(x, s):
        return original(x.cpu(), s.cpu()).to(x.device)

    with patch.object(text_layers, "context_scale_features", scale):
        if os.environ.get("CHRONOS_UP"):
            upsample_hour(pipe, b)
        elif os.environ.get("CHRONOS_PROBE"):
            from chronos_v2_probe import probe

            probe(pipe, b, device)
        else:
            infer(pipe, b)


if __name__ == "__main__":
    main()
