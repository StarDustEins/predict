"""Compare backtracking with equal time-to-expiry and ask buckets on common dates."""

import numpy as np
import pandas as pd

from .replay import DAY, OUT, samples
from .slow import OUTPUT
from .strategy import path_quality


def compare():
    coverage = pd.read_csv(OUT / "coverage.csv")
    common = set(coverage[coverage.iv == 60].ws)
    rows = []
    for ctx, ticks, _, _cid in samples():
        if ctx.horizon != 180 or ctx.ws // 3600 * 3600 not in common:
            continue
        for col in (3, 6):
            bid, ask, depth = ticks[:, col : col + 3].T
            age = ticks[:, 2]
            noise, _ = path_quality(bid, ask, age, np.zeros(len(age)), np.ones(len(age)))
            for r in (180, 120, 60):
                j = len(age) - r
                if not (0.80 <= ask[j] <= 0.95 and 0 < bid[j] < ask[j]):
                    continue
                rows.append(
                    dict(
                        ws=ctx.ws,
                        iv=ctx.iv,
                        r=r,
                        band=int((ask[j] * 100 + 1e-6) // 5),
                        noise=noise[j] * 100,
                        spread=100 * (ask[j] - bid[j]),
                        age=age[j],
                        quiet=float(noise[j] <= 0.040000001) if np.isfinite(noise[j]) else np.nan,
                        depth=depth[j],
                        stale=age[j] > 3000,
                    )
                )
    raw = pd.DataFrame(rows)
    raw.to_csv(OUTPUT / "history/noise_sample.csv", index=False)
    print(
        raw.groupby("iv").agg(
            points=("ws", "size"),
            markets=("ws", "nunique"),
            valid=("noise", "count"),
            stale=("stale", "mean"),
            spread=("spread", "mean"),
            depth=("depth", "median"),
            age=("age", "median"),
        )
    )
    # Average each cell, then use the smaller observation count as its paired weight.
    x = raw.dropna(subset=["noise"]).copy()
    x["day"] = x.ws // DAY
    days = np.array(sorted({ws // DAY for ws in common}))
    cells = sorted(set(zip(x.r, x.band, strict=True)))

    def matrix(iv, metric):
        p = x[x.iv == iv].groupby(["day", "r", "band"])[metric].sum().unstack(["r", "band"])
        return p.reindex(index=days, columns=cells).fillna(0.0).to_numpy()

    x["n"] = 1.0
    rng = np.random.default_rng(1212)
    n = len(days)
    ids = ((rng.integers(n, size=(10000, (n + 2) // 3, 1)) + np.arange(3)) % n).reshape(10000, -1)[
        :, :n
    ]
    counts = np.eye(n)[ids].sum(axis=1)
    weights = np.vstack([np.ones(n), counts])
    a, b = (weights @ matrix(iv, "n") for iv in (15, 60))
    w = np.minimum(a, b)
    for key in ("noise", "quiet", "spread"):
        u = (weights @ matrix(15, key) / np.maximum(1, a) * w).sum(axis=1) / w.sum(axis=1)
        v = (weights @ matrix(60, key) / np.maximum(1, b) * w).sum(axis=1) / w.sum(axis=1)
        print(
            key,
            w[0].sum(),
            u[0],
            v[0],
            "1h minus 15m",
            v[0] - u[0],
            np.quantile((v - u)[1:], [0.025, 0.975]),
        )


if __name__ == "__main__":
    compare()
