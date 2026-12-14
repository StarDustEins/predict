"""Polling sensitivity across all clock offsets. The phase is fixed before the window."""

import pandas as pd

from .anchors import OUT
from .replay import match, samples, stats
from .slow import OUTPUT
from .strategy import signals


def main():
    (OUTPUT / "history").mkdir(exist_ok=True, parents=True)
    records = []
    for ctx, ticks, won, _cid in samples(OUT):
        if ctx.iv == 60 and ctx.horizon != 600:
            continue
        name = "steady" if ctx.iv == 15 else "one_cent"
        if name not in signals(ctx, ticks):
            continue
        for cadence in (5, 10):
            for phase in range(cadence):
                order = signals(ctx, ticks, cadence=cadence, phase=phase).get(name)
                if order:
                    records.append(
                        dict(
                            iv=ctx.iv,
                            ws=ctx.ws,
                            cadence=cadence,
                            phase=phase,
                            **match(ticks, ctx.iv, order, 2, won),
                        )
                    )
    frame = pd.DataFrame(records)
    summary = pd.DataFrame(
        [
            dict(iv=iv, cadence=cadence, phase=phase, **stats(t))
            for (iv, cadence, phase), t in frame.groupby(["iv", "cadence", "phase"])
        ]
    )
    summary.to_csv(OUTPUT / "history/phase.csv", index=False)
    print(
        summary.groupby(["iv", "cadence"])[["net", "fills", "stress"]]
        .agg(["min", "mean", "max"])
        .round(3)
    )


if __name__ == "__main__":
    main()
