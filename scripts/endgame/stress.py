"""Sensitivity, oracle basis and tail-loss diagnostics for one-shot endgame attempts."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd

from .anchors import OUT, slug
from .replay import DAY, match, samples, stats
from .strategy import signals


def scenarios(ctx):
    yield "base", ctx, {}
    yield "lag2", ctx, dict(lag=2)
    yield "lag3", ctx, dict(lag=3)
    yield "looser", ctx, dict(fade_z=1.4, top_z=2.25)
    yield "stricter", ctx, dict(fade_z=1.6, top_z=2.75)
    yield "proxy", replace(ctx, short=ctx.strike, recent=ctx.proxy), {}
    if ctx.iv == 60:
        yield "drop1", ctx, dict(drop=0.01)
        yield "drop3", ctx, dict(drop=0.03)


def confidence(t, first, last):
    """Calendar-day circular three-day block bootstrap. Includes no-trade days."""
    days = np.arange(first // DAY, last // DAY + 1)
    daily = t.groupby(t.ws // DAY).pnl.sum().reindex(days, fill_value=0.0).to_numpy()
    rng = np.random.default_rng(1212)
    n = len(days)
    if n < 6:  # Fewer than two complete blocks cannot support this diagnostic.
        return np.nan, np.nan
    starts = rng.integers(n, size=(10000, (n + 2) // 3, 1))
    idx = ((starts + np.arange(3)) % n).reshape(10000, -1)[:, :n]
    return np.quantile(daily[idx].sum(axis=1), [0.025, 0.975])


def audit():
    # Independent of signal selection. Final oracle data is only used here.
    cache = json.loads((OUT / "anchors.json").read_text())
    proxy = pd.read_csv(OUT / "final_proxy.csv").set_index("stamp").mean_px
    basis = []
    spans = {}
    rows = []
    for ctx, ticks, won, _cid in samples():
        iv, ws, h = ctx.iv, ctx.ws, ctx.horizon
        key = dict(iv=iv, horizon=h, ws=ws)
        end = ws + iv * 60
        target = cache[slug(iv, ws)]
        final = target.get("final")
        if final and end in proxy:
            raw = proxy[end] / final
            basis.append(
                dict(
                    **key,
                    original=1e4 * np.log(raw * ctx.strike / ctx.proxy),
                    corrected=1e4 * np.log(raw * ctx.short / ctx.recent),
                    match=(final >= ctx.strike) == won,
                )
            )
        if (iv, h) == (60, 180):
            continue
        spans.setdefault(iv, [ws, ws])[1] = ws
        for scenario, inputs, kw in scenarios(ctx):
            orders = signals(inputs, ticks, **kw)
            for name in (
                ("hold", "endgame", "no_dip", "fade", "one_cent", "steady")
                if iv == 15
                else ("no_dip", "fresh_fade", "one_cent")
            ):
                if scenario.startswith("drop") and name != "fresh_fade":
                    continue
                if name not in orders:
                    continue
                order = orders[name]
                rows.append(
                    dict(
                        **key,
                        scenario=scenario,
                        rule=name,
                        **order,
                        **match(ticks, iv, order, 2, won),
                    )
                )
    b = pd.DataFrame(basis)
    b.to_csv(OUT / "basis.csv", index=False)
    for key, t in b.groupby(["iv", "horizon"]):
        print("basis", key, len(t), "discrepancies", (~t.match).sum())
        print(t[["original", "corrected"]].abs().quantile([0.5, 0.95, 0.99]).round(3))
    trades = pd.DataFrame(rows)
    result = []
    for (iv, rule, scenario), t in trades.groupby(["iv", "rule", "scenario"]):
        metrics = stats(t)
        daily = t.groupby(t.ws // DAY).pnl.sum()
        lower, upper = confidence(t, *spans[iv])
        result.append(
            dict(
                low=lower,
                high=upper,
                iv=iv,
                rule=rule,
                scenario=scenario,
                **metrics,
                days=len(daily[daily != 0]),
                without_best_3=daily.sum() - daily.nlargest(3).sum(),
                missed_losses=int(((t.qty == 0) & ~t.win).sum()),
            )
        )
    result = pd.DataFrame(result)
    result.to_csv(OUT / "stress.csv", index=False)
    print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    audit()
