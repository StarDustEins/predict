"""Matched-path diagnostics and capped order simulations, separate from signal generation."""

import numpy as np
import pandas as pd
from alpha import DELAYS, settle, summary
from alpha import OUT as ALPHA
from alpha_retry import guarded
from alpha_timing import follow_hour, timing
from analog import CUT, OUT
from frequency import DATA, FEE
from history_reprice import paired_ci, query


def guards(o, iv):
    """A negative shift only blocks slippage when the adjusted chance is below cost."""
    cost = o.cap + FEE[iv] * o.cap * (1 - o.cap)
    weak = {}
    for k in ("quote", "spot"):
        weak[k] = o[k + "_shift"].le(-CUT[iv]) & o[k + "_match"].lt(cost)
    weak["agree"] = weak["quote"] & weak["spot"]
    return weak


def prices(o, bad):
    p = o.copy()
    p["cap"] = p.cap.where(~bad, p.ask)
    assert (p.cap <= o.cap).all()
    return p[p.cap >= 0.20].copy()


def diagnostics(o, w, iv):
    out = []
    for k in ("quote", "spot"):
        s = o[o[k + "_shift"].notna()].copy()
        won = w.set_index("cid").won
        y = s.up.eq(s.cid.map(won)).astype(float)
        b = s[k + "_control"]
        p = s[k + "_match"]
        err = (b - y) ** 2 - (p - y) ** 2
        lo, hi = paired_ci(err, s.day)
        qloss = guards(s, iv)[k]
        out.append(
            dict(
                iv=iv,
                method=k,
                available=len(s),
                all_signals=len(o),
                ask_mse=((s.ask - y) ** 2).mean(),
                base_mse=((b - y) ** 2).mean(),
                match_mse=((p - y) ** 2).mean(),
                improvement=err.mean(),
                low=lo / len(s),
                high=hi / len(s),
                flagged=qloss.sum(),
                weak_win=y[qloss].mean(),
                normal_win=y[~qloss].mean(),
                weak_residual=(y - s.ask)[qloss].mean(),
                normal_residual=(y - s.ask)[~qloss].mean(),
                weak_losses=(1 - y)[qloss].sum(),
                total_losses=(1 - y).sum(),
            )
        )
    return out


def compare(iv):
    ref = pd.read_csv(DATA / f"opportunities_{iv}.csv")
    w = ref[(ref.day >= 60) & ref.twap][["cid", "day", "ws", "won", "twap", "iv"]]
    o = pd.read_csv(OUT / f"scores_{iv}.csv").query("day>=60").reset_index(drop=True)
    o["up"] = o.side.eq(1)
    o["iv"] = iv
    o["tau"] = iv * 60 - o.t
    assert o.cid.is_unique and set(o.cid) == set(ref[ref.cid.isin(w.cid) & ref.t.notna()].cid)
    tape = query(f"select * from '{ALPHA}/timing.parquet'")
    flags = guards(o, iv)
    policies = {"original": o, **{k: prices(o, f) for k, f in flags.items()}}
    if iv == 60:
        policies["retry"] = o
        policies.update({k + "_retry": prices(o, f) for k, f in flags.items()})
        nxt = follow_hour(o)
    # Sensitivity only. No selecting among ablations on this same 30-day period.
    for label in ("offer_time", "current", "preopen", "without_pre"):
        alt = o.assign(quote_match=o[label], quote_shift=o[label] - o.quote_control)
        policies[label] = prices(o, guards(alt, iv)["quote"])
    policies["one_tick"] = o.assign(
        cap=o.cap.where(~flags["quote"], np.minimum(o.cap, np.maximum(0.20, o.ask + 0.01)))
    )
    stats = []
    for d in DELAYS:
        for key, s in policies.items():
            if iv == 15:
                fills = guarded(s, tape, d, [3])
            else:
                retry = key.endswith("retry")
                cap = np.minimum(nxt.loc[s.index], s.cap)
                fills = timing(s, tape, d, s.t.lt(0), 10 if retry else 0, cap)
            x = settle(w, fills)
            if key == "original":
                base = x
                if d == 2:
                    name = "15_guard_live_proxy" if iv == 15 else "60_baseline"
                    prior = pd.read_csv(ALPHA / f"{name}.csv").set_index("cid").loc[x.cid]
                    for col in ["qty", "cost", "pnl"]:
                        np.testing.assert_allclose(x[col], prior[col], equal_nan=True)
            if d == 2:
                x.to_csv(OUT / f"{iv}_{key}.csv", index=False)
            r = summary(x, base, iv, key, "test", d)
            delta = x.pnl.fillna(0) - base.pnl.fillna(0)
            r.update(
                changed=(delta.abs() > 1e-8).sum(),
                retained=x.pnl.notna()[base.pnl.notna()].mean(),
                first=delta[x.day < 70].sum(),
                middle=delta[x.day.between(70, 79)].sum(),
                last=delta[x.day >= 80].sum(),
            )
            stats.append(r)
    return stats, diagnostics(o, w, iv)


if __name__ == "__main__":
    a, b = compare(15)
    c, d = compare(60)
    perf = pd.DataFrame(a + c)
    diag = pd.DataFrame(b + d)
    perf.to_csv(OUT / "comparison.csv", index=False)
    diag.to_csv(OUT / "diagnostics.csv", index=False)
    print(diag.round(4).to_string(index=False))
    print(perf[perf.delay == 2].round(3).to_string(index=False))
    print(perf.pivot(index=["iv", "policy"], columns="delay", values="delta").round(3))
