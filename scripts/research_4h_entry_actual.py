"""Read-only matched-book audit for captured BTC 4h tape and official labels."""

import os
from pathlib import Path

import pandas as pd

from poly_mm.db import connect as pg_connect
from poly_mm.db import resolve_dsn

DB_DSN = os.environ.get("PREDICT_SNAPSHOT_DSN") or resolve_dsn(None)
LABELS = Path("/tmp/predict-horizon-dec09-official.csv")
OUT = Path("docs/research/entry_4h_verified_actual.csv")
CLOCKS = (5760, 7200, 9000)


def main() -> None:
    connection = pg_connect(DB_DSN)
    try:
        tape = pd.read_sql_query(
            "select * from market_tape where strategy_id='POLY-HAR-BTC4H' and interval_mins=240",
            connection,
        )
    finally:
        connection.close()
    labels = pd.read_csv(LABELS)
    labels = labels[labels.interval_mins == 240].drop_duplicates("condition_id")
    tape = tape.merge(
        labels[["condition_id", "winner", "resolved_at_utc"]], on="condition_id", how="left"
    )
    tape = tape.sort_values(["condition_id", "t_rel"])
    tape["p_favorite"] = tape.p_fair_up.where(tape.p_fair_up >= 0.5, 1 - tape.p_fair_up)
    tape["pred_side"] = tape.p_fair_up.map(
        lambda p: "Up" if pd.notna(p) and p >= 0.5 else "Down" if pd.notna(p) else None
    )
    tape["correct"] = (tape.pred_side == tape.winner).where(tape.p_favorite.notna())

    rows = []
    for condition_id, group in tape.groupby("condition_id"):
        for clock in CLOCKS:
            eligible_asof = group[group.t_rel <= clock]
            if eligible_asof.empty:
                continue
            quote = eligible_asof.iloc[-1]
            rows.append(
                {
                    "condition_id": condition_id,
                    "clock_t_rel": clock,
                    "actual_t_rel": quote.t_rel,
                    "clock_lag_sec": clock - quote.t_rel,
                    "winner": quote.winner,
                    "resolved_at_utc": quote.resolved_at_utc,
                    "pred_side": quote.pred_side,
                    "p_fair_up": quote.p_fair_up,
                    "p_favorite": quote.p_favorite,
                    "ask": quote.up_ask
                    if quote.pred_side == "Up"
                    else quote.dn_ask
                    if quote.pred_side == "Down"
                    else None,
                    "spread_sum": (quote.up_ask - quote.up_bid) + (quote.dn_ask - quote.dn_bid),
                    "up_ask_depth": quote.up_ask_sz,
                    "dn_ask_depth": quote.dn_ask_sz,
                    "correct": quote.correct,
                    "phase": quote.phase,
                    "session": quote.session,
                }
            )

    sampled = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sampled.to_csv(OUT, index=False)
    print(
        f"rows={len(tape)} markets={tape.condition_id.nunique()} official_labels={len(labels)} matched={tape.winner.notna().groupby(tape.condition_id).any().sum()} output={OUT}"
    )
    print("clock_asof_summary (missing p_fair remains unscored)")
    for clock, group in sampled.groupby("clock_t_rel"):
        scored = group[group.p_favorite.notna() & group.winner.notna()]
        eligible = scored[scored.p_favorite >= 0.72]
        print(
            f"clock={clock} markets={len(group)} quotes_within_clock={group.actual_t_rel.notna().sum()} scored={len(scored)} accuracy={scored.correct.mean() if len(scored) else float('nan'):.3f} mean_p={scored.p_favorite.mean() if len(scored) else float('nan'):.3f} p72={len(eligible)} eligible_accuracy={eligible.correct.mean() if len(eligible) else float('nan'):.3f}"
        )

    tape["clock_band"] = pd.cut(
        tape.t_rel,
        [-1, 5760, 7200, 9000, 14401],
        labels=["0-96m", "96-120m", "120-150m", "150-240m"],
    )
    print("full_tape_intervals")
    for band, group in tape.groupby("clock_band", observed=True):
        finite = group[group.p_favorite.notna()]
        eligible = finite[finite.p_favorite >= 0.72]
        scored = finite[finite.winner.notna()]
        print(
            f"{band}: rows={len(group)} markets={group.condition_id.nunique()} finite_p={len(finite)} eligible_p72={len(eligible)} eligible_rate={len(eligible) / len(finite) if len(finite) else float('nan'):.4f} officially_labeled={len(scored)} official_accuracy={scored.correct.mean() if len(scored) else float('nan'):.4f}"
        )

    first = tape[tape.p_fair_up.notna()].groupby("condition_id", as_index=False).first()
    print(
        f"first_finite_p_fair: markets={len(first)}/{tape.condition_id.nunique()} median_t_rel={first.t_rel.median():.1f} sec range={first.t_rel.min():.1f}-{first.t_rel.max():.1f}"
    )
    print(f"first_fair_by_96m={(first.t_rel <= 5760).sum()} by_120m={(first.t_rel <= 7200).sum()}")


if __name__ == "__main__":
    main()
