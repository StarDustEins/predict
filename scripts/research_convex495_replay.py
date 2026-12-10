"""Paired BTC 15m Convex entry-cap replay on sampled top-of-book and official winners.

uv run python scripts/research_convex495_replay.py SNAPSHOT.sqlite3 LABELS.csv [--klines FILE]
--klines accepts a JSON array of Binance BTCUSDT 1m kline rows. Omit to fetch the matching dates.
Each market starts flat and is scored independently of account-level risk and available capital.
The archived BTC mid is treated as observed at the book timestamp. Original spot age, queue
position, partial fills and unsampled quote moves cannot be recovered.
"""

import argparse
import csv
import json
import os
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlencode
from urllib.request import urlopen

import psycopg

from poly_mm.config import load_params
from poly_mm.convex_reversal import ConvexReversalParams, ConvexReversalStateMachine
from poly_mm.db import connect as pg_connect
from poly_mm.db import resolve_dsn
from poly_mm.har_mr_1h import MS_PER_MIN, NS_PER_MS, HarMr1hTracker, parse_binance_1m_klines
from poly_mm.pricing import polymarket_taker_fee
from poly_mm.state_machine import BookTop, PlaceTakerBuy

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config/research"
DEFAULT_DSN = os.environ.get("PREDICT_SNAPSHOT_DSN") or resolve_dsn(None)


WARMUP = 1500


class Fill(NamedTuple):
    side: str
    price: float
    shares: float
    signal_ms: int
    arrival_ms: int


def load_windows(dsn, label_path):
    with label_path.open(newline="") as stream:
        winners = {}
        for row in csv.DictReader(stream):
            if row["interval_mins"] == "15" and row["winner"] in {"Up", "Down"}:
                cid, side = row["condition_id"], row["winner"]
                if cid in winners and winners[cid] != side:
                    raise ValueError(f"Conflicting official winners for {cid}")
                winners[cid] = side
    windows = defaultdict(list)
    conn = pg_connect(resolve_dsn(dsn))
    conn.row_factory = psycopg.rows.dict_row
    try:
        for row in conn.execute("""SELECT * FROM market_tape
                WHERE symbol='BTC' AND interval_mins=15 AND strategy_id='POLY-LIVE-CREV15M'
                AND ts_ms BETWEEN window_start_sec*1000 AND window_end_sec*1000-1
                ORDER BY window_start_sec, condition_id, ts_ms, id"""):
            cid = row["condition_id"]
            if cid in winners:
                quotes = windows[cid]
                if not quotes or row["ts_ms"] > quotes[-1]["ts_ms"]:
                    quotes.append(row)
    finally:
        conn.close()
    if not windows:
        raise ValueError("No resolved BTC 15m Convex tape windows")
    return windows, winners


def load_bars(windows, klines):
    start = min(w[0]["window_start_sec"] for w in windows.values()) * 1000 - WARMUP * MS_PER_MIN
    end = max(w[0]["window_end_sec"] for w in windows.values()) * 1000
    if klines:
        raw = json.loads(klines.read_text())
    else:
        raw, cursor = [], start
        while cursor < end:
            query = urlencode(
                dict(symbol="BTCUSDT", interval="1m", startTime=cursor, endTime=end - 1, limit=1000)
            )
            with urlopen(f"https://api.binance.com/api/v3/klines?{query}", timeout=15) as response:
                page = json.load(response)
            if not page or int(page[-1][0]) < cursor:
                break
            raw.extend(page)
            cursor = int(page[-1][0]) + MS_PER_MIN
    bars = [b for b in parse_binance_1m_klines(raw, now_ms=end) if b.open_ms >= start]
    if [b.open_ms for b in bars] != list(range(start, end, MS_PER_MIN)):
        raise ValueError("BTCUSDT 1m history has a gap or lacks required warmup")
    return bars


def replay(rows, params, bars, closes, latency_ms, stress):
    first = rows[0]
    start_ms = first["window_start_sec"] * 1000
    index = bisect_right(closes, start_ms)
    tracker = HarMr1hTracker()
    tracker.seed_closed_1m_bars(bars[max(0, index - WARMUP) : index], now_ns=start_ms * NS_PER_MS)
    sm = ConvexReversalStateMachine(
        first["condition_id"],
        start_ms * NS_PER_MS,
        first["window_end_sec"] * 10**9,
        params,
        tracker,
    )
    pending = None
    for row in rows:
        ms = row["ts_ms"]
        ns = ms * NS_PER_MS
        if row["spot_open"]:
            sm.set_spot_open(row["spot_open"])
        if row["btc_mid"]:
            sm.on_spot_tick(row["btc_mid"], ns)
        next_index = bisect_right(closes, ms)
        if next_index > index:
            tracker.seed_closed_1m_bars(bars[index:next_index], now_ns=ns)
            index = next_index
        up, down = (
            BookTop(*(row[f"{s}_{k}"] or 0 for k in ("bid", "ask", "bid_sz", "ask_sz")))
            for s in ("up", "dn")
        )
        if pending:
            signal_ms, action = pending
            delay = ms - (signal_ms + latency_ms)
            if delay < 0:
                continue
            book = up if action.outcome == "Up" else down
            price = round(book.ask + stress, 6)
            # 到达后只看首个报价，缺失盘口超过 2.5 秒或顶层数量不足则按未匹配处理。
            if (
                delay <= 2500
                and 0 < book.bid < book.ask < 1
                and book.ask_size >= action.shares
                and price <= action.max_price + 1e-9
            ):
                return Fill(action.outcome, price, action.shares, signal_ms, ms)
            sm.on_order_rejected("replay", "FAK no match", ns, action.intent)
            pending = None
        for action in sm.on_book_update(ns, up, down):
            if isinstance(action, PlaceTakerBuy):
                sm.on_taker_submitted("replay", ns, action.shares, action.intent)
                pending = ms, action
                break
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dsn",
        nargs="?",
        default=None,
        help="Ledger DSN (default: PREDICT_SNAPSHOT_DSN / POLY_MM_PG_DSN / local dev PG)",
    )
    parser.add_argument("labels", type=Path)
    parser.add_argument("--klines", type=Path)
    args = parser.parse_args()
    windows, winners = load_windows(args.dsn or DEFAULT_DSN, args.labels)
    bars = load_bars(windows, args.klines)
    closes = [bar.close_ms for bar in bars]
    configs = (
        load_params(CONFIG_DIR / "btc_15m_convex_rev_paper.json"),
        load_params(CONFIG_DIR / "btc_15m_convex_ask495_paper.json"),
    )
    print(
        f"{len(windows)} labeled markets, {sum(map(len, windows.values()))} quotes, "
        f"{len(bars)} completed BTCUSDT minutes"
    )
    for latency, stress in ((500, 0.0), (1500, 0.01), (3000, 0.02)):
        print(f"latency_ms={latency} adverse_price={stress:.2f}")
        baseline = {}
        for config in configs:
            params = ConvexReversalParams.model_validate(config.convex_reversal)
            cap = params.entry_max_price
            assert params.taker_fee_theta == config.taker_fee_theta
            trades = {}
            cost = fees = pnl = peak = drawdown = 0.0
            wins = 0
            for cid, rows in windows.items():
                fill = replay(rows, params, bars, closes, latency, stress)
                if not fill:
                    continue
                # 截断盘口和分钟线到首次成交，验证后续行情无法改变入场及价格。
                prefix = [row for row in rows if row["ts_ms"] <= fill.arrival_ms]
                cut = bisect_right(closes, fill.arrival_ms)
                assert replay(prefix, params, bars[:cut], closes[:cut], latency, stress) == fill
                trades[cid] = fill
                won = fill.side == winners[cid]
                fee = polymarket_taker_fee(fill.shares, fill.price, config.taker_fee_theta)
                paid = fill.shares * fill.price + fee
                cost += paid
                fees += fee
                wins += won
                pnl += won * fill.shares - paid
                peak = max(peak, pnl)
                drawdown = max(drawdown, peak - pnl)
            print(
                f"  cap={cap:.3f} trades={len(trades)}/{len(windows)} wins={wins} "
                f"cost={cost:.6f} fees={fees:.6f} net={pnl:+.6f} "
                f"ROI={pnl / cost if cost else 0:+.2%} DD={drawdown:.6f}"
            )
            if cap == 0.45:
                baseline = trades
            else:
                for cid in windows:
                    if trades.get(cid) != baseline.get(cid):
                        print(
                            f"    {cid} winner={winners[cid]} "
                            f"baseline={baseline.get(cid)} candidate={trades.get(cid)}"
                        )


if __name__ == "__main__":
    main()
