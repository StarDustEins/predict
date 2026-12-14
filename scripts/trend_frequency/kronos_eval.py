"""Evaluate sealed Mac mini forecasts on BTC paths and market settlements separately."""

import numpy as np
import pandas as pd
from alpha import DELAYS, settle, summary
from alpha import OUT as ALPHA
from alpha_retry import guarded
from alpha_timing import timing
from analog import ROOT
from analog_eval import guards, prices
from frequency import DATA
from history_reprice import query

OUT = DATA / "kronos"


def forecasts(filename):
    p = pd.read_csv(filename)
    assert not p.duplicated(["ws", "iv", "mode"]).any()
    assert set(p["mode"]) == {"open", "rolling"}
    assert (p.end + 60 * p.step == p.ws + p.iv * 60).all()
    assert (p.end <= p.ws + p.t - 30).all()
    assert (p.end[p["mode"] == "open"] == p.ws[p["mode"] == "open"]).all()
    samples = p[[f"c{i}" for i in range(8)]].to_numpy()
    assert (samples > 0).all() and np.isfinite(samples).all()
    for label, paths in [("", samples), ("_a", samples[:, :4]), ("_b", samples[:, 4:])]:
        p[f"vote{label}"] = (paths > p["last"].to_numpy()[:, None]).mean(axis=1)
    p["pred"] = np.median(samples, axis=1)
    return p


def combine(iv, p):
    s = query(f"""select ws,iv,cid,day,t,side,ask,orig_cap as cap,btc,ret120,strike
    from '{ALPHA}/signals.parquet' where orig is not null and twap and iv={iv} and day>=30
    order by ws""")
    ends = query(f"""select ((ts_ms//{iv * 60000})+1)*{iv * 60} as fin, avg(btc_mid) as terminal
    from '{ROOT}/spot_1s.parquet' where (ts_ms//1000)%{iv * 60}>={iv * 60 - 60}
    group by all having count(btc_mid)=60""")
    s["terminal"] = (s.ws + iv * 60).map(ends.set_index("fin").terminal)
    s["up"] = s.side.eq(1)
    s["tau"] = iv * 60 - s.t
    s["forward"] = 1e4 * np.log(s.terminal / s.btc)
    for mode in ["open", "rolling"]:
        group = p[(p.iv == iv) & p["mode"].eq(mode)].set_index(["ws", "t"])
        for c in ["last", "pred", "end", "vote", "vote_a", "vote_b"]:
            s[f"{mode}_{c}"] = group[c].reindex(pd.MultiIndex.from_frame(s[["ws", "t"]])).to_numpy()
    assert not s.isna().any().any()
    return s


def adverse(o, mode, suffix=""):
    # Vote is a path frequency, never interpreted as calibrated odds.
    v = o[mode + "_vote" + suffix]
    return (o.up & (v <= 0.25)) | (~o.up & (v >= 0.75))


def mean_interval(values, days):
    """Sample contiguous blocks and divide by the actual sample count in each draw."""
    labels = np.asarray(days) - 60
    n = np.bincount(labels, minlength=30)
    sums = np.bincount(labels, weights=values, minlength=30)
    rng = np.random.default_rng(91560)
    starts = rng.integers(0, 30, size=(10000, 10))
    draws = (starts[:, :, None] + np.arange(3)) % 30
    counts = n[draws].sum(axis=(1, 2))
    totals = sums[draws].sum(axis=(1, 2))
    return np.quantile(totals[counts > 0] / counts[counts > 0], [0.025, 0.975])


def stats(iv, s, w):
    rows = []
    y = s.cid.map(w.set_index("cid").won)
    future = s.forward > 0
    for mode in ["open", "rolling"]:
        p = s[mode + "_pred"]
        trend = p > s[mode + "_last"]
        hit = (trend == future).astype(float)
        diff = hit - ((s.ret120 > 0) == future).astype(float)
        lo, hi = mean_interval(diff, s.day)
        contrarian = ((s.ret120 < 0) == future).astype(float)
        lower, upper = mean_interval(hit - contrarian, s.day)
        raw_lo, raw_hi = mean_interval(hit, s.day)
        rows.append(
            dict(
                iv=iv,
                mode=mode,
                n=len(s),
                trend_low=raw_lo,
                trend_high=raw_hi,
                contrarian=contrarian.mean(),
                vs_contrarian_low=lower,
                vs_contrarian_high=upper,
                mean_revert_rate=(trend == (s.ret120 < 0)).mean(),
                trend=hit.mean(),
                since_input=(trend == (s.terminal > s[mode + "_last"])).mean(),
                level_direction=((p > s.btc) == future).mean(),
                mae_bp=(1e4 * (p / s.terminal - 1).abs()).mean(),
                flat_mae_bp=(1e4 * (s.btc / s.terminal - 1).abs()).mean(),
                vs_momentum_low=lo,
                vs_momentum_high=hi,
                up_share=trend.mean(),
                actual_up=future.mean(),
                momentum=((s.ret120 > 0) == future).mean(),
                follow_side=(s.up == future).mean(),
                settlement=((p >= s.strike) == y).mean(),
                spot_leader=((s.btc >= s.strike) == y).mean(),
                pm_leader=((s.up == s.ask.gt(0.5)) == y).mean(),
                half_agreement=(adverse(s, mode, "_a") == adverse(s, mode, "_b")).mean(),
                alerts=adverse(s, mode).sum(),
            )
        )
    return rows


def run(iv, p, tape, out=OUT):
    all_s = combine(iv, p)
    all_s.to_csv(out / f"inputs_{iv}.csv", index=False)
    w = pd.read_csv(DATA / f"opportunities_{iv}.csv")
    w = w[w.twap & w.day.ge(30)][["cid", "iv", "ws", "day", "twap", "won"]]
    distribution = stats(iv, all_s[all_s.day >= 60], w)
    report = []
    for period, early in [("test", False), ("pre", True)]:
        s = all_s[all_s.day.lt(60) == early].copy()
        if s.empty:
            continue
        windows = w[w.day.lt(60) == early]
        signals = {m: adverse(s, m) for m in ["open", "rolling"]}
        signals["contrarian"] = s.side * s.ret120 > 0
        signals["both"] = signals["open"] & signals["rolling"]
        analog = pd.read_csv(DATA / f"analog/scores_{iv}.csv").set_index("cid").loc[s.cid]
        caution = guards(analog, iv)["quote"].set_axis(s.index)
        signals["analog"] = caution
        signals["joint"] = caution & signals["rolling"]
        for suffix in ("_a", "_b"):
            signals["rolling" + suffix] = adverse(s, "rolling", suffix)
        policies = {"original": s, **{name: prices(s, flag) for name, flag in signals.items()}}
        for d in DELAYS:
            for name, o in policies.items():
                executed = (
                    guarded(o, tape, d, [3]) if iv == 15 else timing(o, tape, d, o.t.lt(0), 0)
                )
                ledger = settle(windows, executed)
                if name == "original":
                    base = ledger
                if d == 2 and not early:
                    if name in ("original", "analog"):
                        method = "original" if name == "original" else "quote"
                        orig = pd.read_csv(DATA / f"analog/{iv}_{method}.csv")
                        np.testing.assert_allclose(orig.pnl, ledger.pnl, equal_nan=True)
                    ledger.to_csv(out / f"{iv}_{name}.csv", index=False)
                r = summary(ledger, base, iv, name, period, d)
                diff = ledger.pnl.fillna(0) - base.pnl.fillna(0)
                r.update(
                    changed=(diff.abs() > 1e-8).sum(),
                    retention=ledger.pnl.notna()[base.pnl.notna()].mean(),
                    lost_wins=base.win[ledger.pnl.isna()].sum(),
                    saved_losses=(base.win.eq(0) & ledger.pnl.isna()).sum(),
                )
                report.append(r)
    return report, distribution


def pool(a, b):
    keys = ["ws", "iv", "t", "mode", "end", "step", "last"]
    assert a[keys].equals(b[keys])
    cols = [f"c{i}" for i in range(8)]
    merged = a.copy()
    merged["vote_a"] = a.vote
    merged["vote_b"] = b.vote
    merged["vote"] = (a.vote + b.vote) / 2
    merged["pred"] = np.median(np.column_stack([a[cols], b[cols]]), axis=1)
    return merged


def evaluate(p, tape, out):
    out.mkdir(exist_ok=True)
    a, b = run(15, p, tape, out)
    c, d = run(60, p, tape, out)
    r = pd.DataFrame(a + c)
    r.to_csv(out / "comparison.csv", index=False)
    diag = pd.DataFrame(b + d)
    diag.to_csv(out / "diagnostics.csv", index=False)
    print(out.name)
    print(
        diag[
            [
                "iv",
                "mode",
                "trend",
                "trend_low",
                "trend_high",
                "contrarian",
                "mean_revert_rate",
                "settlement",
                "half_agreement",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(r.pivot(index=["iv", "period", "policy"], columns="delay", values="delta").round(2))


if __name__ == "__main__":
    p = forecasts(OUT / "result.csv")
    tape = query(f"select * from '{ALPHA}/timing.parquet'")
    evaluate(p, tape, OUT)
    if (OUT / "repeat/result.csv").exists():
        b = forecasts(OUT / "repeat/result.csv")
        evaluate(b, tape, OUT / "repeat")
        evaluate(pool(p, b), tape, OUT / "pooled")
