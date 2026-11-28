"""Replay ETH 15m Taker policies on matched, settled paper windows."""

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

# 首单候选在上一次审计中确定。跨越审计时刻的窗口单列。
AUDIT_TS = 1795833195.2025


def read_fills(db: Path) -> pd.DataFrame:
    with sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True) as con:
        return pd.read_sql_query(
            """
            SELECT w.slug, w.start_epoch, w.end_epoch, w.up_won AS outcome,
                   w.resolved_at, w.taker_fee_rate AS fee,
                   EXISTS (SELECT 1 FROM market_ticks m WHERE m.slug=w.slug) AS observed,
                   t.id, t.run_tag, t.trigger_ts, t.fill_ts, t.side,
                   t.fill_shares, t.fill_cost_usd, t.fill_px_1200ms, t.p_model_entry,
                   t.exit_triggered, t.exit_ts, t.exit_px_1200ms, t.exit_net_usd,
                   t.exit_pnl_usd, t.settled, t.up_won, t.hold_pnl_usd
            FROM windows w LEFT JOIN taker_trades t ON w.slug=t.slug
            WHERE w.symbol='ETH' AND w.horizon_min=15
              AND w.start_epoch >= (
                  SELECT MIN(w2.start_epoch) FROM windows w2
                  JOIN taker_trades t2 USING(slug)
                  WHERE t2.symbol='ETH' AND t2.run_tag='v3.2')
            ORDER BY w.start_epoch, t.fill_ts, t.id
            """,
            con,
        )


def replay(rows: pd.DataFrame) -> pd.DataFrame:
    version_starts = rows.groupby("run_tag").start_epoch.min().to_dict()
    out = []
    for slug, window in rows.groupby("slug", sort=False):
        w = window.iloc[0]
        fills = window[window.id.notna()].sort_values(["fill_ts", "id"])
        if not w.observed or pd.isna(w.outcome) or not fills.settled.eq(1).all():
            continue
        version = (
            fills.run_tag.iloc[0]
            if len(fills)
            else next(
                (
                    v
                    for v, ts in sorted(version_starts.items(), key=lambda kv: -kv[1])
                    if ts <= w.start_epoch
                ),
                None,
            )
        )
        if not fills.run_tag.eq(version).all():
            raise ValueError(f"Mixed versions in {slug}")
        if version not in {"v3.2", "v3.3"}:
            raise ValueError(f"Unsupported execution version {version}")
        period = (
            "forward"
            if w.start_epoch > AUDIT_TS
            else "late-settled"
            if pd.Timestamp(w.resolved_at).timestamp() > AUDIT_TS
            else "history"
        )
        for policy in ("baseline", "first-dyn", "first-hold"):
            selected = fills if policy == "baseline" else fills.head(1)
            pnl = cost = ev = stress = 0.0
            for t in selected.itertuples():
                if (
                    t.side not in ("UP", "DOWN")
                    or w.outcome not in (0, 1)
                    or t.up_won != w.outcome
                    or not w.start_epoch <= t.trigger_ts <= t.fill_ts < w.end_epoch
                    or t.fill_ts - t.trigger_ts < 1.19
                ):
                    raise ValueError(f"Invalid trade time or label in {slug}")
                unit = t.fill_px_1200ms
                shares = t.fill_cost_usd / (unit + w.fee * unit * (1 - unit))
                won = (t.side == "UP") == bool(w.outcome)
                hold = shares * won - t.fill_cost_usd
                if not np.allclose(
                    [shares, hold], [t.fill_shares, t.hold_pnl_usd], atol=1e-6, rtol=0
                ):
                    raise ValueError(f"Settlement mismatch in {slug}")
                exit_used = t.exit_triggered and policy != "first-hold"
                net = hold
                if exit_used:
                    bid = t.exit_px_1200ms
                    proceeds = shares * (bid - w.fee * bid * (1 - bid))
                    net = proceeds - t.fill_cost_usd
                    if not (
                        t.fill_ts <= t.exit_ts < w.end_epoch
                        and np.allclose(
                            [proceeds, net], [t.exit_net_usd, t.exit_pnl_usd], atol=1e-6, rtol=0
                        )
                    ):
                        raise ValueError(f"Partial or inconsistent exit in {slug}")
                cost += t.fill_cost_usd
                pnl += net
                ev += t.p_model_entry * shares - t.fill_cost_usd
                # 固定成交份额，每一条实际使用的买卖腿额外扣 1¢。
                stress += net - shares * 0.01 * (1 + int(bool(exit_used)))
            out.append(
                (slug, w.start_epoch, version, period, policy, len(selected), cost, ev, pnl, stress)
            )
    return pd.DataFrame(
        out, columns="slug start version period policy fills cost hold_ev pnl stress".split()
    )


def summarize(frame: pd.DataFrame) -> None:
    for (version, period), sample in frame.groupby(["version", "period"], sort=False):
        baseline = sample[sample.policy == "baseline"].set_index("slug").pnl
        for policy, data in sample.groupby("policy", sort=False):
            data = data.sort_values("start").set_index("slug")
            pnl = data.pnl
            equity = np.r_[0, pnl.cumsum()]
            dd = (np.maximum.accumulate(equity) - equity).max()
            diff = pnl - baseline.reindex(data.index)
            groups = diff.groupby(data.start // 3600).agg(["sum", "count"]).to_numpy()
            ci = "NA"
            if len(groups) >= 2:
                idx = np.random.default_rng(20261128).integers(
                    len(groups), size=(10000, len(groups))
                )
                sums = groups[idx].sum(axis=1)
                lo, hi = np.percentile(sums[:, 0] / sums[:, 1], [2.5, 97.5])
                ci = f"[{lo:.2f},{hi:.2f}]"
            roi = pnl.sum() / data.cost.sum() if data.cost.sum() else float("nan")
            print(
                version,
                period,
                policy,
                len(pnl),
                int(data.fills.sum()),
                f"{pnl.sum():.2f}",
                f"{roi:.2%}",
                f"{dd:.2f}",
                f"{data.hold_ev.sum():.2f}",
                f"{data.stress.sum():.2f}",
                f"{diff.sum():.2f}",
                f"{diff.mean():.2f}",
                ci,
                sep="\t",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path)
    parser.add_argument("--csv", type=Path, help="Per-window audit ledger")
    args = parser.parse_args()
    rows = read_fills(args.db)
    result = replay(rows)
    if args.csv:
        result.to_csv(args.csv, index=False)
    print(
        "version\tperiod\tpolicy\twindows\tfills\tpnl\tROI\tDD\thold_EV\tstress\tdelta\tdelta/window\tCI95"
    )
    summarize(result)
    print(
        "observed windows",
        rows.slug.nunique(),
        "scored",
        result.slug.nunique(),
        "unscored",
        rows.slug.nunique() - result.slug.nunique(),
    )
