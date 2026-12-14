"""Offline forecasts from closed bars strictly before the original entry period."""

from unittest.mock import patch

import numpy as np
import pandas as pd
from chronos3_local import HOME, predict
from chronos_archive import ARCHIVE, NAMES
from chronos_factors import GROUPS, panel

START_MIN = {15: 7, 60: 35}


def main():
    import torch
    from chronos import Chronos3Pipeline
    from chronos.chronos3 import text_layers

    pipe = Chronos3Pipeline.from_pretrained(
        str(HOME / "base"), device_map="mps", dtype=torch.float32
    )
    original = text_layers.context_scale_features

    def scale(x, s):
        return original(x.cpu(), s.cpu()).to(x.device)

    b = pd.read_csv(ARCHIVE / "bars.csv.gz")
    with patch.object(text_layers, "context_scale_features", scale):
        for iv, mode in [(60, "all"), (15, "flow")]:
            w = pd.read_csv(ARCHIVE / f"ledger{iv}.csv")
            ws = w.loc[w.eligible & w.twap, "ws"].sort_values().to_numpy()
            cutoff = ws + START_MIN[iv] * 60
            safe = cutoff >= b.stamp.min() + 192 * 60
            ws, cutoff = ws[safe], cutoff[safe]
            x, valid = panel(b, cutoff, GROUPS[mode])
            ids = np.flatnonzero(valid)
            horizon = iv - START_MIN[iv]
            forecasts = []
            for j in range(0, len(ids), 128):
                batch = x[ids[j : j + 128]]
                q = predict(pipe, batch, horizon)
                if j == 0:
                    np.testing.assert_allclose(q[:1], predict(pipe, batch[:1], horizon), atol=0.25)
                forecasts.append(q)
                if j % 1024 == 0:
                    print(iv, j, len(ids))
            out = pd.DataFrame(dict(ws=ws[ids], cutoff=cutoff[ids]))
            out[NAMES] = np.concatenate(forecasts)
            out.to_csv(ARCHIVE / f"early{iv}.csv", index=False)
            print(iv, "complete", len(out))


if __name__ == "__main__":
    main()
