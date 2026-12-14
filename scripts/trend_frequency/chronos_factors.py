"""Chronos-3 controlled factor additions on closed BTC/ETH minutes."""

import os
import subprocess
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
from chronos3_local import HOME, OUT, predict

DEST = OUT / "factors"
BASE = ["btc", "eth", "volume_btc", "flow_btc"]
FLOW = ["premium", "basis", "perp_flow", "spot_flow"]
RISK = ["rv", "range_bps", "eth_relative", "efficiency"]
GROUPS = {"joint": BASE, "flow": BASE + FLOW, "risk": BASE + RISK, "all": BASE + FLOW + RISK}
N = 192


def load(directory=DEST, first_ms=1794200000000):
    directory.mkdir(parents=True, exist_ok=True)
    raw = HOME.parent / "research/historical_tape_90d"
    file = directory / "bars.csv.gz"
    subprocess.run(
        [
            "duckdb",
            "-bail",
            "-c",
            f"""
    copy (select b.open_ms//1000 stamp,b.close btc,e.close eth,b.volume volume_btc,
    2*b.taker_buy_base-b.volume flow_btc,
    i.coinbase_prem_bps premium,i.perp_spot_basis_bps basis,
    i.perp_ofi_5m perp_flow,i.spot_ofi_5m spot_flow,i.spot_rv_60m_bps rv,
    1e4*ln(b.high/b.low) range_bps,1e4*ln(e.close/b.close) eth_relative,i.er_30m efficiency
    from '{raw}/spot_1m.parquet' b join '{raw}/spot_1m.parquet' e using(open_ms)
    left join '{raw}/intel.parquet' i on i.ts_ms=b.close_ms and i.symbol='BTC'
    and i.spot_close=b.close
    where b.symbol='BTC' and e.symbol='ETH' and b.close_ms=e.close_ms
    and b.close_ms=b.open_ms+60000 and b.open_ms>={int(first_ms)} order by stamp)
    to '{file}' (header,compression gzip)""",
        ],
        check=True,
    )
    return pd.read_csv(file)


def panel(b, ends, cols):
    times = b.stamp.to_numpy()
    i = np.searchsorted(times, ends)
    if not np.all(np.diff(times) == 60) or (i < N).any() or not np.all(times[i - 1] + 60 == ends):
        raise ValueError("invalid minute grid")
    x = (
        b[cols]
        .to_numpy(dtype="float32")[i[:, None] - np.arange(N, 0, -1)]
        .transpose(0, 2, 1)
        .copy()
    )
    return x, np.isfinite(x).all(axis=(1, 2))


def main():
    import torch
    from chronos import Chronos3Pipeline
    from chronos.chronos3 import text_layers

    b = load()
    device = os.getenv("CHRONOS_DEVICE", "mps" if torch.backends.mps.is_available() else "cpu")
    pipe = Chronos3Pipeline.from_pretrained(
        str(HOME / "base"), device_map=device, dtype=torch.float32
    )
    original = text_layers.context_scale_features

    def scale(x, s):
        return original(x.cpu(), s.cpu()).to(x.device)

    start = time.monotonic()
    with patch.object(text_layers, "context_scale_features", scale):
        for iv, horizon in [(60, 15), (15, 5)]:
            template = pd.read_csv(OUT / "joint" / f"returns{iv}.csv")
            for mode, cols in GROUPS.items():
                target = DEST / mode
                target.mkdir(exist_ok=True)
                x, valid = panel(b, template.cutoff.to_numpy(), cols)
                print(device, iv, mode, valid.sum(), len(valid))
                frame = template[["ws", "iv", "cutoff"]].copy()
                q = np.full((len(x), 16), np.nan)
                idx = np.flatnonzero(valid)
                for k in range(0, len(idx), 128):
                    ids = idx[k : k + 128]
                    q[ids] = predict(pipe, x[ids], horizon)
                    if k == 0:
                        check = predict(pipe, x[ids[:1]], horizon)
                        if np.max(abs(check - q[ids[:1]])) > 0.25:
                            raise ValueError("batch dependence")
                    if k % 512 == 0:
                        print(k, round(time.monotonic() - start, 2))
                names = [f"r{j}" for j in range(16)]
                frame[names] = q
                if mode == "joint":
                    diff = np.max(abs(q - template[names].to_numpy()))
                    print("CPU baseline difference bps", diff)
                    if diff > 0.5:
                        raise ValueError("baseline mismatch")
                frame.to_csv(target / f"returns{iv}.csv", index=False)


if __name__ == "__main__":
    main()
