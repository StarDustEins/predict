"""Replay the BTC 15m Pure entry policy with final Polymarket payouts."""

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import psycopg

from poly_mm.config import load_params
from poly_mm.db import connect as pg_connect
from poly_mm.db import resolve_dsn
from poly_mm.pure_mm import PurePolyParams, PurePolyStateMachine
from poly_mm.state_machine import BookTop, PlaceTakerBuy

NS = 1_000_000_000
SHARES = 5
CONFIG = Path("config/research/btc_15m_pure_poly_live.json")


@dataclass(frozen=True)
class Trade:
    signal_ms: int
    side: str
    price: float


def book(row, side):
    return BookTop(*(row[f"{side}_{key}"] or 0 for key in ("bid", "ask", "bid_sz", "ask_sz")))


def simulate(cid, rows, params, latency, stress):
    start, end = rows[0]["window_start_sec"], rows[0]["window_end_sec"]
    machine = PurePolyStateMachine(cid, start * NS, end * NS, params)
    pending = None
    for row in rows:
        ms = row["ts_ms"]
        ts = ms * 1_000_000
        up, down = book(row, "up"), book(row, "dn")
        if pending is not None:
            signal, action = pending
            if ms < signal + latency:
                continue
            chosen = up if action.outcome == "Up" else down
            price = round(chosen.ask + stress, 6)
            # 盘口快照可能间断。到达附近缺盘口时跳过这次模拟撮合。
            if (
                ms - signal - latency <= 2500
                and ms < end * 1000
                and 0 < chosen.bid < chosen.ask < 1
                and chosen.ask_size >= SHARES
                and price <= action.max_price + 1e-9
            ):
                return Trade(signal, action.outcome, price)
            machine.on_order_rejected("replay", "no orders found to match", ts, action.intent)
            pending = None
        for action in machine.on_book_update(ts, up, down):
            if isinstance(action, PlaceTakerBuy):
                machine.on_taker_submitted("replay", ts, SHARES, action.intent)
                pending = ms, action
                break
    return None


def load_windows(dsn: str | None, labels: Path):
    with labels.open(newline="") as stream:
        winners = {row["condition_id"]: row["winner"] for row in csv.DictReader(stream)}
    windows = defaultdict(list)
    conn = pg_connect(resolve_dsn(dsn))
    conn.row_factory = psycopg.rows.dict_row
    try:
        for row in conn.execute("""SELECT * FROM market_tape WHERE symbol='BTC'
            AND interval_mins=15 AND strategy_id='POLY-PURE-BTC15M'
            AND ts_ms BETWEEN window_start_sec*1000 AND window_end_sec*1000-1
            ORDER BY window_start_sec, condition_id, ts_ms, id"""):
            cid = row["condition_id"]
            if cid not in winners:
                continue
            rows = windows[cid]
            if rows and rows[-1]["ts_ms"] == row["ts_ms"]:
                continue
            rows.append(row)
    finally:
        conn.close()
    return winners, windows


def score(trades, winners, count, theta):
    cost = pnl = peak = drawdown = 0.0
    wins = 0
    for cid, trade in trades.items():
        price = trade.price
        paid = SHARES * (price + theta * price * (1 - price))
        won = trade.side == winners[cid]
        wins += won
        cost += paid
        pnl += SHARES * won - paid
        peak = max(peak, pnl)
        drawdown = max(drawdown, peak - pnl)
    return (
        f"{len(trades)}/{count}, {wins}W/{len(trades) - wins}L, "
        f"net={pnl:+.2f}, ROI={pnl / cost if cost else 0:+.2%}, DD={drawdown:.2f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dsn",
        nargs="?",
        default=None,
        help="Ledger DSN (default: POLY_MM_PG_DSN or local dev PostgreSQL)",
    )
    parser.add_argument("labels", type=Path)
    args = parser.parse_args()
    winners, windows = load_windows(args.dsn, args.labels)
    holdout = int(datetime(2026, 12, 9, 2, 45, tzinfo=UTC).timestamp())
    config = load_params(CONFIG)
    base = dict(config.pure_poly, order_size=SHARES, max_net_shares=SHARES)
    variants = (
        ("360s", base),
        ("240s", base | {"entry_start_sec": 240}),
        (
            "240s early cap",
            base
            | {
                "entry_start_sec": 240,
                "entry_band_schedule": ((359.999, 0.90, 0.93), (900, 0.90, 0.96)),
            },
        ),
    )
    for group, recent in (("earlier", False), ("Dec 9 after rollout", True)):
        cohort = {
            cid: rows
            for cid, rows in windows.items()
            if (rows[0]["window_start_sec"] >= holdout) == recent
        }
        for latency, stress in ((500, 0), (1500, 0.01), (3000, 0.02)):
            print(group, f"latency={latency}ms stress={stress:.2f}")
            baseline = {}
            for name, overrides in variants:
                params = PurePolyParams.for_interval(15, **overrides)
                trades = {
                    cid: trade
                    for cid, rows in cohort.items()
                    if (trade := simulate(cid, rows, params, latency, stress)) is not None
                }
                if name == "360s":
                    baseline = trades
                added = trades.keys() - baseline.keys()
                removed = baseline.keys() - trades.keys()
                changed = sum(
                    trades[cid] != baseline[cid] for cid in trades.keys() & baseline.keys()
                )
                print(
                    name,
                    score(trades, winners, len(cohort), params.taker_fee_theta),
                    f"added={len(added)} removed={len(removed)} changed={changed}",
                )
                if latency == 500:
                    # 完全截掉首次模拟成交之后的行情，成交信号和价格应保持一致。
                    for cid, trade in trades.items():
                        rows = cohort[cid]
                        end = next(
                            i
                            for i, row in enumerate(rows)
                            if row["ts_ms"] >= trade.signal_ms + latency
                        )
                        assert simulate(cid, rows[: end + 1], params, latency, stress) == trade


if __name__ == "__main__":
    main()
