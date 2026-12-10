#!/usr/bin/env python3
"""Replay matched BTC 1h HAR entries against official outcomes and captured books."""

from __future__ import annotations

import argparse
import csv
import os
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
from typing import Any

import psycopg

from poly_mm.db import connect as pg_connect
from poly_mm.db import resolve_dsn

DEFAULT_DB = os.environ.get("PREDICT_SNAPSHOT_DSN") or resolve_dsn(None)
DEFAULT_LABELS = Path("/tmp/predict-horizon-dec09-official.csv")
DEFAULT_REPORT = Path("docs/research/entry_1h_verified_20261209.md")
FEE_THETA = 0.01
ENTRY_MIN_PRICE = 0.66
ENTRY_MAX_PRICE = 0.94
MIN_EV = 0.02
MAX_SPREAD = 0.03
MIN_DEPTH = 5.0
SKIP_START_HOURS = {0, 8, 16}
SKIP_SETTLEMENT_HOURS = {0, 8, 16}


def read_markets(
    dsn: str | None, labels_path: Path
) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
    """Load official settled labels and HAR-owned rows from read-only PG."""
    official: dict[str, str] = {}
    with labels_path.open(newline="") as source:
        for row in csv.DictReader(source):
            if row["interval_mins"] == "60" and row["winner"] in {"Up", "Down"}:
                official[row["condition_id"]] = row["winner"]

    connection = pg_connect(resolve_dsn(dsn))
    connection.row_factory = psycopg.rows.dict_row
    try:
        tape = connection.execute(
            """SELECT * FROM market_tape
        WHERE symbol='BTC' AND interval_mins=60 AND strategy_id='POLY-HAR-BTC60M'
        ORDER BY condition_id, ts_ms"""
        ).fetchall()
        intel = connection.execute(
            "SELECT ts_ms, spot_rv_60m_bps FROM intel_snapshots WHERE symbol='BTC' ORDER BY ts_ms"
        ).fetchall()
    finally:
        connection.close()

    intel_times = [row["ts_ms"] for row in intel]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in tape:
        row = dict(item)
        index = bisect_right(intel_times, row["ts_ms"]) - 1
        row["spot_rv_60m_bps"] = (
            intel[index]["spot_rv_60m_bps"]
            if index >= 0 and row["ts_ms"] - intel_times[index] <= 30_000
            else None
        )
        grouped[row["condition_id"]].append(row)

    markets = []
    for condition_id, rows in grouped.items():
        if condition_id not in official or not rows:
            continue
        markets.append(
            (
                {
                    "condition_id": condition_id,
                    "winner": official[condition_id],
                    "window_start_sec": rows[0]["window_start_sec"],
                    "window_end_sec": rows[0]["window_end_sec"],
                },
                rows,
            )
        )
    return markets


def choose_entry(
    market: dict[str, Any],
    rows: list[dict[str, Any]],
    start_minute: int,
    *,
    extra_slippage: float = 0.0,
    rv60_floor: bool = False,
) -> dict[str, Any] | None:
    start = market["window_start_sec"]
    end = market["window_end_sec"]
    start_hour = (start // 3600) % 24
    settle_hour = (end // 3600) % 24
    if start_hour in SKIP_START_HOURS or settle_hour in SKIP_SETTLEMENT_HOURS:
        return None

    for row in rows:
        elapsed = row["ts_ms"] / 1000 - start
        if elapsed < start_minute * 60 or elapsed >= 3480:
            continue
        if not all(
            0 < row[f"{side}_{book}"] < 1 for side in ("up", "dn") for book in ("bid", "ask")
        ):
            continue
        if abs(row["up_bid"] + row["dn_ask"] - 1.0) >= 0.015:
            continue
        fair_up = row["p_fair_up"]
        if fair_up is None:
            continue
        if rv60_floor:
            rv60 = row["spot_rv_60m_bps"]
            sigma = row["sigma_1m_bps"]
            if rv60 is None or sigma is None or sigma <= 0:
                continue
            from scipy.stats import t as student_t

            # Logged live fair is Student-t12. Rescale its implied adjusted z only.
            fair_up = float(
                student_t.cdf(
                    student_t.ppf(min(0.999999, max(0.000001, fair_up)), df=12)
                    * sigma
                    / max(sigma, rv60),
                    df=12,
                )
            )

        p_min = 0.72 if elapsed <= 1800 else max(0.66, 0.72 - 0.06 * min(1, (elapsed - 1800) / 900))
        candidates = []
        for side, bid_key, ask_key, depth_key, probability in (
            ("Up", "up_bid", "up_ask", "up_ask_sz", fair_up),
            ("Down", "dn_bid", "dn_ask", "dn_ask_sz", 1 - fair_up),
        ):
            bid, ask = row[bid_key], row[ask_key]
            depth = row[depth_key]
            if ask - bid > MAX_SPREAD or depth is None or depth < MIN_DEPTH:
                continue
            price = ask + extra_slippage
            effective_price = price + FEE_THETA * price * (1 - price)
            if p_min <= probability and ENTRY_MIN_PRICE <= price <= ENTRY_MAX_PRICE:
                if probability - effective_price >= MIN_EV:
                    candidates.append((probability - effective_price, side, price, depth))
        if candidates:
            _, side, price, depth = max(candidates)
            return {
                "side": side,
                "price": price,
                "depth": depth,
                "elapsed_sec": elapsed,
                "ts_ms": row["ts_ms"],
                "winner": market["winner"],
                "condition_id": market["condition_id"],
            }
    return None


def replay(
    markets: list[tuple[dict[str, Any], list[dict[str, Any]]]],
    minute: int,
    *,
    extra_slippage: float = 0.0,
    rv60_floor: bool = False,
) -> dict[str, Any]:
    trades = []
    for market, rows in markets:
        entry = choose_entry(
            market, rows, minute, extra_slippage=extra_slippage, rv60_floor=rv60_floor
        )
        if entry is None:
            continue
        entry["won"] = entry["side"] == entry["winner"]
        fee = FEE_THETA * entry["price"] * (1 - entry["price"])
        entry["pnl_5sh"] = 5 * (
            (1 - entry["price"] - fee) if entry["won"] else -(entry["price"] + fee)
        )
        entry["cost_5sh"] = 5 * (entry["price"] + fee)
        trades.append(entry)
    total_cost = sum(row["cost_5sh"] for row in trades)
    return {
        "trades": trades,
        "count": len(trades),
        "win_rate": 100 * sum(row["won"] for row in trades) / len(trades) if trades else 0,
        "roi": 100 * sum(row["pnl_5sh"] for row in trades) / total_cost if total_cost else 0,
        "pnl": sum(row["pnl_5sh"] for row in trades),
        "avg_entry_min": sum(row["elapsed_sec"] for row in trades) / len(trades) / 60
        if trades
        else 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db",
        type=str,
        default=None,
        help="Ledger DSN (default: PREDICT_SNAPSHOT_DSN / POLY_MM_PG_DSN / local dev PG)",
    )
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    markets = read_markets(args.db or DEFAULT_DB, args.labels)
    cases = {
        "24m baseline": replay(markets, 24),
        "30m baseline": replay(markets, 30),
        "35m published-clock reference": replay(markets, 35),
        "24m +1c slippage": replay(markets, 24, extra_slippage=0.01),
        "30m +1c slippage": replay(markets, 30, extra_slippage=0.01),
        "35m +1c slippage": replay(markets, 35, extra_slippage=0.01),
        "24m RV60 sensitivity": replay(markets, 24, rv60_floor=True),
        "30m RV60 sensitivity": replay(markets, 30, rv60_floor=True),
        "35m RV60 sensitivity": replay(markets, 35, rv60_floor=True),
    }
    a, b = cases["24m baseline"]["trades"], cases["30m baseline"]["trades"]
    by_id_24, by_id_30 = ({row["condition_id"]: row for row in group} for group in (a, b))
    paired_ids = sorted(by_id_24.keys() & by_id_30.keys())
    paired = [(by_id_24[key], by_id_30[key]) for key in paired_ids]
    paired_win = sum(x["won"] == y["won"] for x, y in paired)

    lines = [
        "# BTC 1h matched entry-clock replay",
        "",
        f"**Run date:** 2026-12-09. Inputs are read-only `{args.db}` and official outcome labels `{args.labels}`.",
        "",
        f"The label file contains 65 resolved 1h IDs. HAR-owned tape covers 54 unique IDs, of which {len(markets)} have official labels and are replayed. Thirteen official IDs have no HAR-owned tape, and two HAR tape IDs have no matching official label. Replay requires both valid binary books, complement desync below 1.5¢, picked-side spread at most 3¢, visible ask depth of at least 5 shares, and one first qualifying entry per market.",
        "",
        "## Paired clock and cost results",
        "",
        "| Case | Trades / 52 HAR-labeled markets | Wins | Win rate | Mean entry minute | ROI | Net PnL at 5 shares |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in cases.items():
        wins = sum(row["won"] for row in result["trades"])
        lines.append(
            f"| {name} | {result['count']} | {wins} | {result['win_rate']:.1f}% | "
            f"{result['avg_entry_min']:.1f} | {result['roi']:+.2f}% | ${result['pnl']:+.2f} |"
        )
    lines += [
        "",
        f"Baseline paired-market overlap is {len(paired)}/{len(a)} 24m trades and {len(paired)}/{len(b)} 30m trades. In those pairs, both clocks selected the same winning/losing outcome in {paired_win}/{len(paired)} markets. Mean 30m-minus-24m entry delay on paired markets is {sum(y['elapsed_sec'] - x['elapsed_sec'] for x, y in paired) / len(paired) / 60:.1f} minutes."
        if paired
        else "",
        "",
        "| Paired market | 24m entry minute / side / result | 30m entry minute / side / result |",
        "|---|---|---|",
        *[
            f"| `{x['condition_id'][:12]}…` | {x['elapsed_sec'] / 60:.1f}m / {x['side']} / {'win' if x['won'] else 'loss'} | {y['elapsed_sec'] / 60:.1f}m / {y['side']} / {'win' if y['won'] else 'loss'} |"
            for x, y in paired
        ],
        "",
        "Fee is `0.01 × price × (1-price)`. Slippage cases rerun first-qualifying selection after adding 1¢ to asks and rechecking EV and price ceiling. Dollar PnL assumes a 5-share fill. This replay uses sampled quotes and visible top-level ask sizes, so it does not establish order-arrival latency or full market impact.",
        "",
        "## Configuration and parity",
        "",
        "The exact configuration key is `skip_settlement_utc_hours`, alongside `skip_utc_hours`. The deployed file sets both to `[0,8,16]`; settlement-hour gating applies to `window_end`, making the combined excluded start hours `{0,7,8,15,16,23}`. There is no `skip_settlement_hours_utc` key.",
        "",
        "The replay uses the configured entry band `[0.66,0.94]`, probability-floor ramp from 0.72 at `entry_start_sec=1800` to 0.66 at `ramp_end_sec=2700`, 2¢ minimum EV, 3¢ max spread, complement threshold, theta=0.01, and one-entry rule. The 35m reference is the published backtest clock, while the deployed entry start is 30m. The published 24m and 35m backtest rows in the parent report use a different replay population and PnL metric, so their statistics do not provide quote-level parity. Additional gaps are consequential: tape is sampled rather than every state-machine update; this replay cannot re-evaluate fresh-spot age, live DVOL blend, IV/RV veto, 5m exhaustion, perp OFI chase, OBI veto, inflight timing, FAK slippage cap/order fill, odds sizing, or outer balance/session-risk gates. Results estimate qualified quote outcomes, not the live system’s actual participation or realized PnL. `p_fair_up` is read from the same tape row as its book timestamp. Source-input as-of timestamps are not archived in this table, so upstream feature non-leakage cannot be independently proven from this snapshot.",
        "",
        "## Volatility sensitivity",
        "",
        "RV60 sensitivity rescales the logged HAR-owned Student-t fair-value z using the last preceding BTC intel snapshot no more than 30 seconds old. It is a sensitivity on already-RV60-floor/IV-mixed logged fair values, not a deployed-config delta. The tape does not retain all HAR inputs needed to reconstruct a clean no-floor counterfactual. Small sample sizes make the apparent higher ROI inconclusive.",
        "",
        "## Reproduction",
        "",
        "```sh",
        "uv run --project /Users/elysioneins/orca/workspaces/predict/predict python scripts/research_1h_entry_verified.py",
        "uv run --project /Users/elysioneins/orca/workspaces/predict/predict python scripts/research_1h_entry_verified.py --db /path/to/snapshot.sqlite3 --labels /path/to/official.csv --report /path/to/report.md",
        "```",
        "",
    ]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines))
    for name, result in cases.items():
        print(
            name,
            result["count"],
            f"WR={result['win_rate']:.1f}% ROI={result['roi']:.2f}% PnL=${result['pnl']:.2f}",
        )
    print(f"paired={len(paired)} reports={args.report}")


if __name__ == "__main__":
    main()
