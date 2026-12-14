"""Matched Chronos inference parameter pilot; no trading or parameter optimization."""

import time
from unittest.mock import patch

import numpy as np
import pandas as pd
from chronos3_local import HOME, LEVELS
from chronos_factors import DEST, GROUPS


def main():
    import torch
    from chronos import Chronos3Pipeline
    from chronos.chronos3 import text_layers

    bars = pd.read_csv(DEST / "bars.csv.gz")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    pipe = Chronos3Pipeline.from_pretrained(
        str(HOME / "base"), device_map=device, dtype=torch.float32
    )
    orig = text_layers.context_scale_features

    def cpu_scale(x, s):
        return orig(x.cpu(), s.cpu()).to(x.device)

    records = []
    with patch.object(text_layers, "context_scale_features", cpu_scale):
        for iv, name, h in [(15, "flow", 5), (60, "all", 15)]:
            f = pd.read_csv(DEST / name / f"returns{iv}.csv").dropna()
            w = pd.read_csv(DEST.parents[1] / "windows.csv")
            f = f[f.ws.isin(w.loc[w.twap & w.iv.eq(iv), "ws"])]
            ends = f.cutoff.to_numpy()
            stamps = bars.stamp.to_numpy()
            i = np.searchsorted(stamps, ends)
            if (
                not np.all(np.diff(stamps) == 60)
                or i.min() < 512
                or not np.all(stamps[i - 1] + 60 == ends)
            ):
                raise ValueError("invalid grid")
            raw = bars[GROUPS[name]].to_numpy(dtype="float32")
            x = raw[i[:, None] - np.arange(512, 0, -1)].transpose(0, 2, 1)
            ids = np.flatnonzero(np.isfinite(x).all(axis=(1, 2)) & (i + h <= len(raw)))
            ids = ids[np.linspace(0, len(ids) - 1, 48, dtype=int)]
            actual = raw[i[ids] + h - 1, 0]
            for length, sym, up in [
                (192, False, False),
                (512, False, False),
                (192, True, False),
                (192, False, True),
            ]:
                start = time.monotonic()
                seq = x[ids, :, -length:].copy()
                qs, _ = pipe.predict_quantiles(
                    torch.from_numpy(seq),
                    prediction_length=h,
                    quantile_levels=LEVELS,
                    cross_learning=False,
                    context_upsampling=up,
                    symmetric_averaging=sym,
                    batch_size=128,
                )
                q = torch.stack(qs)[:, 0, -1, :].float().cpu().numpy()
                if not np.isfinite(q).all():
                    raise ValueError("invalid forecast")
                errors = 1e4 * np.log(actual[:, None] / q)
                loss = np.mean(
                    np.maximum(errors * np.array(LEVELS), errors * (np.array(LEVELS) - 1))
                )
                row = dict(
                    iv=iv,
                    n=len(q),
                    minutes=length,
                    symmetric=sym,
                    upsampling=up,
                    seconds=time.monotonic() - start,
                    pinball_bps=loss,
                    mae_bps=np.abs(np.median(errors, axis=1)).mean(),
                )
                print(row, flush=True)
                records.append(row)
                pd.DataFrame(records).to_csv(DEST / "parameter_probe.csv", index=False)


if __name__ == "__main__":
    main()
