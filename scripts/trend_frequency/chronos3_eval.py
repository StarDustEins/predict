"""Shared Kronos/Chronos policy with a matched BTC-only ablation."""

import numpy as np
import pandas as pd
from chronos3_local import OUT
from frequency import DATA
from history_reprice import query
from kronos_native import OFFSET, SAMPLES, inputs, replay
from kronos_native import OUT as KRONOS


def diagnostics(iv, folder, model):
    w, s = inputs(iv, folder)
    first = s.loc[s.t.eq(OFFSET[iv] + 35)].merge(w[["ws", "won"]], on="ws", validate="one_to_one")
    if len(first) != s.ws.nunique():
        raise ValueError("missing fixed-time evaluation")
    end = query(f"""
        select (ts_ms//{iv * 60000})*{iv * 60} ws,avg(btc_mid) terminal
        from '{DATA.parent}/historical_tape_90d/spot_1s.parquet'
        where ts_ms//1000%{iv * 60}>={iv * 60 - 60}
        group by all having count(btc_mid)=60""")
    ref = query(f"""select ts_ms//1000+1-{OFFSET[iv]} ws,btc_mid cutoff_mid
        from '{DATA.parent}/historical_tape_90d/spot_1s.parquet'
        where (ts_ms//1000+1)%{iv * 60}={OFFSET[iv]}""")
    y = first.merge(end, on="ws", validate="one_to_one").merge(ref, on="ws", validate="one_to_one")
    if len(y) != len(first):
        raise ValueError("missing spot targets")
    samples = y[SAMPLES].to_numpy()
    med = np.median(samples, axis=1)
    actual = 1e4 * np.log(y.terminal / y.cutoff_mid)
    p = ((samples + y.anchor_bps.to_numpy()[:, None] > 0).sum(axis=1) + 1) / 18
    return dict(
        iv=iv,
        model=model,
        windows=len(y),
        mae_bps=np.mean(abs(med - actual)),
        move_hit=100 * np.mean((med > 0) == (actual > 0)),
        settlement_hit=100 * np.mean((med + y.anchor_bps > 0) == y.won),
        leader_hit=100 * np.mean((y.anchor_bps > 0) == y.won),
        brier=np.mean((p - y.won.astype(float)) ** 2),
    )


def paired(iv, variant):
    """Paired daily PnL difference, joint minus BTC-only, including zero-trade days."""
    days = pd.read_csv(OUT / "btc" / f"returns{iv}.csv").ws // 86400

    def ledger(mode):
        trades = pd.read_csv(OUT / mode / f"{variant}{iv}_fills.csv")
        return trades.set_index("ws").pnl

    x = pd.concat([ledger("joint"), ledger("btc")], axis=1, keys=["joint", "btc"])
    both = x.notna().all(axis=1)
    y = x.fillna(0)
    diff = y.joint - y.btc
    daily = diff.groupby(diff.index // 86400).sum().reindex(days.unique(), fill_value=0)
    rng = np.random.default_rng(1212)
    boot = rng.choice(daily.to_numpy(), size=(10000, len(daily))).sum(axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    return dict(
        iv=iv,
        variant="direct" if variant == "kronos" else variant,
        common=int(both.sum()),
        joint_only=int(x.btc.isna().sum()),
        btc_only=int(x.joint.isna().sum()),
        delta=diff.sum(),
        ex_best_day=diff.sum() - daily.max(),
        low=low,
        high=high,
    )


def main():
    rows = []
    stats = []
    for iv in (60, 15):
        base = pd.read_csv(KRONOS / f"returns{iv}.csv")[["ws", "iv", "cutoff"]]
        for name, folder in [("kronos", KRONOS), ("btc", OUT / "btc"), ("joint", OUT / "joint")]:
            f = pd.read_csv(folder / f"returns{iv}.csv")
            pd.testing.assert_frame_equal(base, f[base.columns])
            if not np.isfinite(f[SAMPLES].to_numpy()).all():
                raise ValueError("nonfinite returns")
            if name == "kronos":
                r = pd.read_csv(KRONOS / "summary.csv")
                r = r[r.iv.eq(iv)]
            else:
                r = replay(iv, folder)
            rows.append(r.assign(model=name))
            stats.append(diagnostics(iv, folder, name))
    summary = pd.concat(rows, ignore_index=True).replace({"variant": {"kronos": "direct"}})
    summary.to_csv(OUT / "comparison.csv", index=False)
    pairs = [paired(i, v) for i in (60, 15) for v in ("kronos", "surprise", "confirm", "blend")]
    pd.DataFrame(pairs).to_csv(OUT / "paired.csv", index=False)
    d = pd.DataFrame(stats)
    d.to_csv(OUT / "diagnostics.csv", index=False)
    print(d.round(4).to_string(index=False))
    print(
        summary[
            (summary.part == "full")
            & (summary.delay == 2)
            & summary.variant.isin(["direct", "surprise", "confirm"])
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
