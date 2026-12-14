"""Check incremental value of a path-based limit vs other ways to submit fewer aggressive orders."""

import numpy as np
import pandas as pd
from alpha import DELAYS, settle
from alpha import OUT as ALPHA
from alpha_retry import guarded
from alpha_timing import timing
from analog import OUT
from analog_eval import guards, prices
from frequency import DATA
from history_reprice import query


def null_test(flag, delta, groups, n=20000):
    """Within each comparable price/time stratum, reassign the same number of alerts."""
    rng = np.random.default_rng(151260)
    simu = np.zeros(n)
    movable = 0
    for group in np.unique(groups):
        ids = np.flatnonzero(groups == group)
        count = int(flag[ids].sum())
        if count == 0:
            continue
        if count == len(ids):
            simu += delta[ids].sum()
        else:
            movable += count
            sample = rng.random((n, len(ids)))
            choice = np.argpartition(sample, count - 1, axis=1)[:, :count]
            simu += delta[ids[choice]].sum(axis=1)
    actual = delta[flag].sum()
    return dict(
        movable=movable,
        alerts=int(flag.sum()),
        observed=actual,
        random_avg=simu.mean(),
        versus_random=actual - simu.mean(),
        p95=np.quantile(simu, 0.95),
        fraction_ge=(1 + (simu >= actual - 1e-9).sum()) / (n + 1),
    )


def check_group(iv, early=False):
    scores = pd.read_csv(OUT / f"scores_{iv}.csv")
    x = scores[scores.day.lt(60) == early].copy().reset_index(drop=True)
    x["up"] = x.side.eq(1)
    x["iv"] = iv
    x["tau"] = iv * 60 - x.t
    tape = query(f"select * from '{ALPHA}/timing.parquet'")
    ref = pd.read_csv(DATA / f"opportunities_{iv}.csv")
    w = ref[(ref.day >= 30) & (ref.day.lt(60) == early) & ref.twap][
        ["cid", "ws", "iv", "twap", "won", "day"]
    ]
    flags = guards(x, iv)
    rows = []

    def ledger(orders, d):
        fills = (
            guarded(orders, tape, d, [3])
            if iv == 15
            else timing(orders, tape, d, orders.t.lt(0), 0)
        )
        return settle(w, fills).set_index("cid").reindex(x.cid)

    for delay in DELAYS:
        base = ledger(x, delay)
        strict = ledger(prices(x, x.t.gt(0)), delay)
        change = (strict.pnl.fillna(0) - base.pnl.fillna(0)).to_numpy()
        for key in ("quote", "spot"):
            active = x[f"{key}_shift"].notna() & x.cap.gt(x.ask + 1e-8)
            eligible = np.flatnonzero(active)
            # Keep identical the number of affected low-price orders and the expiry/offer mix.
            offer = (x.ask * 100).round().astype(int) // 5
            time_bin = x.t // (iv * 12)
            stratum = offer * 100 + time_bin
            flag = flags[key].to_numpy()
            record = null_test(flag[eligible], change[eligible], stratum.to_numpy()[eligible])
            assert np.isclose(record["observed"], change[flag].sum())
            alternative = ledger(prices(x, flags[key]), delay)
            np.testing.assert_allclose(
                alternative.pnl.fillna(0), base.pnl.fillna(0) + flag * change
            )
            rows.append(
                dict(
                    iv=iv,
                    period="pre" if early else "test",
                    method=key,
                    delay=delay,
                    base=base.pnl.sum(),
                    strict=strict.pnl.sum(),
                    pnl=alternative.pnl.sum(),
                    fills=alternative.pnl.count(),
                    wins=alternative.win.sum(),
                    **record,
                )
            )
    return rows


def verify_neighbors(iv):
    pairs = pd.read_csv(OUT / f"neighbors_{iv}.csv")
    scores = pd.read_csv(OUT / f"scores_{iv}.csv")
    joined = pairs.merge(
        scores[["ws", "t", "ask"]],
        on="ws",
        suffixes=("", "_signal"),
        how="left",
        validate="many_to_one",
    )
    assert not joined.duplicated(["ws", "method", "history_ws"]).any()
    assert (joined.ws // 86400 - joined.history_ws // 86400 >= 2).all()
    q = joined.method.eq("quote")
    assert (joined.clock[q] - joined.t[q]).abs().le(iv * 4).all()
    assert (joined.ask[q] - joined.ask_signal[q]).abs().le(0.040001).all()
    assert (joined.clock[~q] == joined.t[~q]).all()
    return len(joined)


if __name__ == "__main__":
    print("Neighbor pairs checked", verify_neighbors(15) + verify_neighbors(60))
    z = pd.DataFrame(check_group(15, True) + check_group(15) + check_group(60))
    z.to_csv(OUT / "placebo.csv", index=False)
    print(z.round(4).to_string(index=False))
