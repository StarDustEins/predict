"""Replay first-side restrictions on archived BTC 5m signals. No live credentials."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import subprocess
from bisect import bisect_right
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

from poly_mm.convex_reversal import ConvexReversalParams, ConvexReversalStateMachine
from poly_mm.har_mr_1h import Closed1mBar, HarMr1hTracker
from poly_mm.intel import MarketIntelSnapshot
from poly_mm.regime_mm import RegimeAdaptiveMMParams, RegimeAdaptiveMMStateMachine
from poly_mm.state_machine import BookTop, PlaceTakerBuy

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/research"
OUT = DATA / "first_side_1212"
S = 10**9
DIRS = (
    "almach_oct",
    "btc5_late_holdout",
    "btc5_ab6_holdout",
    "btc5_prior",
    "btc5_hist",
    "btc5_confirm",
    "btc5_dec6",
    "almach_reserve",
    "almach_books",
    "almach_check",
    "btc5_dec11",
)
BACKOFF = (5, 10, 20, 40, 80)
# Units are tenths of a second. Rejection reporting includes execution time.
DELAYS = ((1, 9), (3, 9), (4, 9), (6, 9), (4, 22), (10, 22), (20, 22))


class CachedTracker(HarMr1hTracker):
    def estimate_sigma_1m_bps(self, ts_ns, **kw):
        key = (self._version, ts_ns // (60 * S), kw)
        if getattr(self, "_vol_key", None) != key:
            self._vol = super().estimate_sigma_1m_bps(ts_ns, **kw)
            self._vol_key = key
        return self._vol


class Signal(NamedTuple):
    tick: int
    side: str
    qty: float
    cap: float
    wider: float


def params(name, cls, section):
    p = cls(**json.loads((ROOT / f"config/research/btc_5m_{name}_live.json").read_text())[section])
    assert p.max_entries_per_window == 1
    return p, p.model_copy(update={"taker_slip_cap": round(p.taker_slip_cap + 0.01, 2)})


RG = params("regime_mm", RegimeAdaptiveMMParams, "regime_mm")
CV = params("convex_rev", ConvexReversalParams, "convex_reversal")


def inputs():
    tape = DATA / "historical_tape_90d"
    for table, cols in [
        ("spot_1m", "open_ms,open,high,low,close,volume,taker_buy_base"),
        ("intel", "ts_ms,spot_rv_60m_bps,dvol_1m_bps,iv_rv60_ratio"),
    ]:
        dest = OUT / f"{table}.csv"
        sql = f"""COPY (SELECT {cols} FROM '{tape}/{table}.parquet'
                 WHERE symbol='BTC' ORDER BY 1) TO '{dest}' (HEADER,FORMAT CSV)"""
        subprocess.run(["duckdb", "-c", sql], check=True)


def initialize():
    global bars, closes, intel
    with (OUT / "spot_1m.csv").open() as f:
        r = csv.reader(f)
        next(r)
        bars = [Closed1mBar(int(t), *map(float, rest)) for t, *rest in r]
    closes = [b.close_ms // 1000 for b in bars]
    intel = {}
    with (OUT / "intel.csv").open() as f:
        r = csv.reader(f)
        next(r)
        for t, rv, dvol, ratio in r:
            ts = int(t) * 10**6
            intel[ts // S] = MarketIntelSnapshot(
                ts_ns=ts,
                binance_ts_ns=ts if rv else 0,
                dvol_ts_ns=ts if dvol else 0,
                spot_rv_60m_bps=float(rv) if rv else None,
                dvol_1m_bps=float(dvol) if dvol else None,
                iv_rv60_ratio=float(ratio) if ratio else None,
            )


def replay(signals, book, winner, delay, reply, policy, budget=True):
    """Apply independent backoff and position state until the first nonzero fill."""
    first = None
    n = ready = 0
    for sig in signals:
        if sig.tick < ready:
            continue
        if first is None:
            first = sig.side
        elif policy == "once":
            break
        elif policy in ("lock", "both") and sig.side != first:
            continue
        cap = sig.wider if policy in ("extra", "both") else sig.cap
        n += 1
        side = 0 if sig.side == "Up" else 1
        future = book.get(sig.tick + delay)
        if future:
            top = future[side]
            if 0 < top.ask <= cap + 1e-9 and top.ask_size > 0:
                # Compare at equal original principal. No extra spend for higher limits.
                size = sig.qty * sig.cap / top.ask if budget else sig.qty
                size = min(size, top.ask_size)
                cost = size * top.ask * (1 + 0.05 * (1 - top.ask))
                return n, sig.side, cost, size * (sig.side == winner) - cost
        ready = sig.tick + reply + BACKOFF[min(n - 1, len(BACKOFF) - 1)]
    return n, "", 0.0, 0.0


def candidates(ws, cid, spot, book):
    start = ws - 65
    j = bisect_right(closes, start)
    if j < 1500 or start - closes[j - 1] > 60 or ws not in spot:
        return None
    tr, tc = CachedTracker(), CachedTracker()
    for tracker in (tr, tc):
        tracker.seed_closed_1m_bars(bars[j - 1500 : j], now_ns=start * S)
    args = (cid, ws * S, (ws + 300) * S)
    rg = RegimeAdaptiveMMStateMachine(*args, RG[1], tracker=tr)
    cv = ConvexReversalStateMachine(*args, CV[1], har_tracker=tc)
    models = (("Regime", rg, RG[0]), ("Convex", cv, CV[0]))
    choices = {"Regime": [], "Convex": []}
    for sec in range(start, ws + 265):
        if sec not in spot:
            return None
        while j < len(bars) and closes[j] <= sec:
            for tracker in (tr, tc):
                tracker.seed_closed_1m_bars([bars[j]], now_ns=sec * S)
            j += 1
        for _, sm, _ in models:
            sm.on_spot_tick(spot[sec], sec * S - 10**6)
            if sec % 60 == 0:
                sm.set_intel_snapshot(intel.get(sec))
        if sec < ws:
            continue
        if sec == ws:
            cv.set_spot_open(spot[sec])
        for tick in range((sec - ws) * 10, (sec - ws + 1) * 10, 2):
            if tick not in book:
                continue
            pair = book[tick]
            for name, sm, p in models:
                if name == "Convex" and tick < 450:
                    continue
                for act in sm.on_book_update(ws * S + tick * 10**8, *pair):
                    if isinstance(act, PlaceTakerBuy):
                        ask = pair[0 if act.outcome == "Up" else 1].ask
                        # Only the max price calculation uses the slip parameter.
                        cap = min(
                            act.max_price, math.ceil(100 * (ask + p.taker_slip_cap) - 1e-9) / 100
                        )
                        choices[name].append(
                            Signal(tick, act.outcome, act.shares, cap, act.max_price)
                        )
    return choices


def read_books(path, age_limit):
    books = defaultdict(dict)
    with gzip.open(path, "rt") as f:
        for tick, arrival, b, a, bs, az in csv.reader(f):
            tick = int(tick)
            age = tick * 100 - int(arrival)
            if age < 0:
                raise ValueError("look-ahead quote")
            if age > age_limit or not 0 < int(b) < int(a) < 10000:
                continue
            bid, ask = int(b), int(a)
            books[tick // 3000 * 300][tick % 3000] = (
                BookTop(bid / 10000, ask / 10000, float(bs), float(az)),
                BookTop((10000 - ask) / 10000, (10000 - bid) / 10000, float(az), float(bs)),
            )
    return books


def run_hour(job):
    path, labels, spot, mode = job
    age = 1500 if mode == "broad" else 500
    books = read_books(path, age)
    execution = books
    if mode.startswith("venue"):
        execution = read_books(path.with_name(path.name.replace(".l1.", ".venue100.")), age)
    results = []
    for ws, book in books.items():
        if ws not in labels or (
            mode not in ("all", "venue_all") and min(len(book), len(execution[ws])) < 2400
        ):
            continue
        cid, winner = labels[ws]
        if winner not in ("Up", "Down"):
            continue
        choices = candidates(ws, cid, spot, book)
        if choices is None:
            continue
        for name, signals in choices.items():
            if not signals:
                results.append((ws, name, winner, "", 0, 0, "none", 0, "", 0, 0))
                continue
            for d, reply in DELAYS:
                for policy in ("base", "lock", "once", "extra", "both"):
                    for budget in (True, False):
                        res = replay(signals, execution[ws], winner, d, reply, policy, budget)
                        results.append(
                            (
                                ws,
                                name,
                                winner,
                                signals[0].side,
                                d * 100,
                                reply * 100,
                                policy if budget else policy + "_qty",
                                *res,
                            )
                        )
    return results


def jobs(mode):
    seen = set()
    for folder in DIRS:
        root = DATA / folder
        catalog = json.loads((root / "catalog.json").read_text())
        with gzip.open(root / "spot.csv.gz", "rt") as f:
            spot = {int(t): float(v) for t, v in csv.reader(f)}
        for path in sorted(root.glob("*.l1.gz")):
            if (
                mode.startswith("venue")
                and not path.with_name(path.name.replace(".l1.", ".venue100.")).exists()
            ):
                continue
            hour = int(
                datetime.strptime(path.name[:13], "%Y-%m-%dT%H").replace(tzinfo=UTC).timestamp()
            )
            if hour in seen:
                continue
            seen.add(hour)
            labels = {t: catalog[str(t)][:2] for t in range(hour, hour + 3600, 300)}
            yield (
                path,
                labels,
                {t: spot[t] for t in range(hour - 65, hour + 3600) if t in spot},
                mode,
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--mode", choices=("all", "venue_all", "results", "venue", "broad"), default="all"
    )
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    inputs()
    work = list(jobs(args.mode))
    print(len(work), "unique hours", flush=True)
    name = "pilot" if args.limit else args.mode
    with (
        (OUT / f"{name}.csv").open("w") as out,
        ProcessPoolExecutor(args.workers, initializer=initialize) as pool,
    ):
        w = csv.writer(out)
        w.writerow(
            "ws,strategy,winner,first_side,delay,reply,policy,tries,filled,cost,pnl".split(",")
        )
        for i, rows in enumerate(pool.map(run_hour, work[: args.limit or None]), 1):
            w.writerows(rows)
            if i % 20 == 0 or i == 1:
                out.flush()
                print(i, len(rows), flush=True)


if __name__ == "__main__":
    main()
