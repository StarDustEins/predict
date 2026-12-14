"""Sensitivity and paired comparisons for the two preselected pullbacks."""

import numpy as np
import pandas as pd

from .odds_path import batch, split_market
from .odds_validate import PICKS, select
from .pullback import DEST, NEW, OLD, WAIT, anchors, decisions, execute, load, masks, paths
from .pullback_eval import paired, stats
from .stress import confidence

PRIMARY = {15: "intact", 60: "spot"}


def stress(iv, m, g, s):
    group = NEW[iv]
    cut = split_market(iv, m, "late").ws.min()
    candidates = PICKS[iv][group]
    records = []
    trades = []
    settings = {
        "base": {},
        "fast": {"wait": WAIT[iv] // 2},
        "slow": {"wait": WAIT[iv] * 2},
        "hold60": {"retained": 0.6},
        "hold90": {"retained": 0.9},
    }
    if iv == 15:
        settings.update(cent={"drop": 0.01}, three={"drop": 0.03}, five={"drop": 0.05})
    else:
        settings.update(
            shallow={"drawdown": 2.5},
            deep={"drawdown": 4.5},
            small={"reclaim": 1},
            big={"reclaim": 2},
            exact={"reclaim": 3.5},
        )
    cases = [(1, 0, 0), (1, 1, 0), (1, 2, 0), *((5, 0, p) for p in range(5))]
    for cadence, lag, phase in cases:
        entries = batch(iv, m, g, selected={candidates}, lag=lag, cadence=cadence, phase=phase)
        a = select(entries, iv, group).copy()
        a["ws"] = m.ws.values[a.i]
        a["phase"] = np.where(a.ws < cut, "early", "late")
        a["group"] = group
        grid = (
            settings
            if cadence == 1 and lag == 0
            else {f"poll{phase}" if cadence == 5 else f"lag{lag + 1}": {}}
        )
        for scenario, opts in grid.items():
            p = paths(iv, g, s, a, wait=opts.get("wait"), lag=lag)
            rules = masks(p, step=cadence, **{k: v for k, v in opts.items() if k != "wait"})
            keep = {"now", PRIMARY[iv]}
            if iv == 60:
                keep.add("bounce")
            items = [x for x in decisions(p, rules) if x[0] in keep]
            for delay in [1, 2, 3, 5, 8] if scenario == "base" else [2]:
                t = paired(pd.concat([execute(iv, g, m, a, p, d, delay) for d in items]))
                if scenario == "base" and delay == 2:
                    trades.append(t)
                for (part, rule), u in t.groupby(["phase", "rule"]):
                    records.append(
                        dict(
                            iv=iv,
                            phase=part,
                            rule=rule,
                            scenario=scenario,
                            delay=delay,
                            **stats(u, None, False),
                        )
                    )
    return records, pd.concat(trades)


def compare(iv, m, t, old):
    out = []
    events = []
    for phase in ("early", "late", "all"):
        sub = m if phase == "all" else split_market(iv, m, phase)
        a = t[t.ws.isin(sub.ws)]
        o = old[old.ws.isin(sub.ws)]
        span = sub.ws.min(), sub.ws.max()

        def pnl_frame(f, sub=sub):
            v = f.set_index("ws").reindex(sub.ws)
            assert v.index.is_unique
            return v

        now = pnl_frame(a[a.rule == "now"])
        legacy = pnl_frame(o)

        def first(u, legacy=legacy):
            # A submission consumes the market even if it goes unfilled. Legacy wins a tie.
            before = u["offset"].ge(0) & (legacy.t.isna() | (u.t + u["offset"] < legacy.t))
            return legacy.where(~before, u), before

        ref, _ = first(now)
        for rule, b in a.groupby("rule"):
            d = pnl_frame(b)
            combined, before = first(d)
            for choice, base, target in [("alone", now, d), ("with_tail", ref, combined)]:
                net = target.pnl.fillna(0)
                delta = net - base.pnl.fillna(0)

                def ci(series, sub=sub, span=span):
                    return confidence(
                        pd.DataFrame({"ws": sub.ws.values, "pnl": series.values}), *span
                    )

                low, high = ci(delta)
                lnet, hnet = ci(net)
                walk = np.r_[0, net.cumsum().values]
                spent = target.cost.sum()
                fills = target[target.qty > 0]
                out.append(
                    dict(
                        iv=iv,
                        phase=phase,
                        rule=rule,
                        choice=choice,
                        orders=target["offset"].ge(0).sum(),
                        fills=len(fills),
                        wins=int(fills.win.sum()),
                        cost=spent,
                        net=net.sum(),
                        roi=100 * net.sum() / spent if spent else np.nan,
                        dd=(np.maximum.accumulate(walk) - walk).max(),
                        delta=delta.sum(),
                        low=low,
                        high=high,
                        net_low=lnet,
                        net_high=hnet,
                        tail_only=legacy.pnl.sum(),
                        old_fills=int((legacy.qty > 0).sum()),
                        added_tail=int(((legacy.qty > 0) & ~before).sum())
                        if choice == "with_tail"
                        else 0,
                        lost_tail=int(((legacy.qty > 0) & before).sum())
                        if choice == "with_tail"
                        else 0,
                        strict=target.limit_net.sum() - 0.01 * target.qty.sum(),
                        no_best=net.sum() - net.groupby(net.index // 86400).sum().max(),
                        late17=net[net.index >= 1796994000].sum(),
                        fresh_fills=(fills.index >= 1796994000).sum(),
                    )
                )
                if choice == "with_tail" and phase == "all":
                    v = target.dropna(subset=["t"]).copy()
                    v["policy"] = rule
                    v["decision"] = v.t + v["offset"]
                    events.append(v.reset_index())
    return out, pd.concat(events)


def main():
    reports = []
    pools = []
    events = []
    main_trades = []
    for iv in (15, 60):
        m, g, s = load(iv)
        summary, t = stress(iv, m, g, s)
        reports.extend(summary)
        plan = anchors(iv, m, g)
        o = plan[plan.group == OLD[iv]]
        p = paths(iv, g, s, o)
        old = paired(execute(iv, g, m, o, p, next(decisions(p, masks(p))), 2))
        result, selected = compare(iv, m, t, old)
        pools.extend(result)
        events.append(selected)
        main_trades.append(t)
    pd.DataFrame(reports).to_csv(DEST / "stress.csv", index=False)
    pooled = pd.DataFrame(pools)
    pooled.to_csv(DEST / "portfolio.csv", index=False)
    pd.concat(events).to_csv(DEST / "portfolio_orders.csv", index=False)
    pd.concat(main_trades).to_csv(DEST / "candidates.csv", index=False)
    cols = "iv rule choice orders fills wins cost net roi dd delta low high strict late17".split()
    print(pooled[pooled.phase == "all"][cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
