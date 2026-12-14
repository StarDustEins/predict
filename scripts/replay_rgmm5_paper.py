"""Replay the archived BTC 5m receipt and venue clocks. Never connects to an account."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from poly_mm.har_mr_1h import Closed1mBar, HarMr1hTracker, effective_taker_ask
from poly_mm.intel import MarketIntelSnapshot
from poly_mm.pricing import SpotTwapTracker
from poly_mm.regime_mm import RegimeAdaptiveMMParams, RegimeAdaptiveMMStateMachine
from poly_mm.state_machine import BookTop, PlaceTakerBuy

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/research"
OUT = DATA / "rgmm5_paper"
LIVE = ROOT / "config/research/btc_5m_regime_mm_live.json"
NS = 10**9
TICK = NS // 10
DELAYS = (4, 10)
SOURCES = (
    "almach_oct",
    "almach_books",
    "almach_check",
    "almach_reserve",
    "profit_check_1212",
    "btc5_dec11",
)


def variants():
    base = json.loads(LIVE.read_text())["regime_mm"]
    chop = dict(base, preopen_enabled=False, chop_only=True, min_open_twap_sec=55.0)
    late = dict(chop, entry_start_sec=180.0)
    choices = {
        "original": base,
        "chop": chop,
        "late": late,
        "basis": dict(late, settlement_basis_bps=1.0),
        "consensus": dict(chop, chop_min_price=0.50),
        "buffer": dict(chop, chop_min_price=0.50, settlement_basis_bps=1.0),
        "strict": dict(late, chop_min_ev=0.07, taker_slip_cap=0.01),
    }
    return {name: RegimeAdaptiveMMParams.model_validate(p) for name, p in choices.items()}


def prepare():
    OUT.mkdir(exist_ok=True)
    parquet = DATA / "historical_tape_90d"
    for file, cols in [
        ("spot_1m", "open_ms,open,high,low,close,volume,taker_buy_base"),
        ("intel", "ts_ms,dvol_1m_bps,iv_rv60_ratio"),
    ]:
        src = str(parquet / f"{file}.parquet").replace("'", "''")
        with (OUT / f"{file}.csv").open("w") as buf:
            subprocess.run(
                [
                    "duckdb",
                    "-csv",
                    "-noheader",
                    "-bail",
                    "-c",
                    f"SELECT {cols} FROM '{src}' WHERE symbol='BTC' ORDER BY 1",
                ],
                stdout=buf,
                check=True,
            )


def worker_init(compare_turn=False):
    global BARS, INTEL, PARAMS
    with (OUT / "spot_1m.csv").open() as buf:
        BARS = {
            int(t) // 1000: Closed1mBar(int(t), *map(float, rest)) for t, *rest in csv.reader(buf)
        }
    with (OUT / "intel.csv").open() as buf:
        INTEL = {
            int(t) // 1000: (float(d), float(v))
            for t, d, v in csv.reader(buf)
            if d not in ("NULL", "") and v not in ("NULL", "")
        }
    PARAMS = variants()
    if compare_turn:
        PARAMS = {
            name: RegimeAdaptiveMMParams.model_validate(
                json.loads((LIVE.parent / f"btc_5m_regime_mm_{name}_paper.json").read_text())[
                    "regime_mm"
                ]
            )
            for name in ("edge", "edge_turn")
        }


class MinuteTracker(HarMr1hTracker):
    """The replay updates the bars and IV inputs only at the minute boundary."""

    def estimate_sigma_1m_bps(self, ts_ns, **kw):
        key = (ts_ns // (60 * NS), self._version, tuple(kw.items()))
        if getattr(self, "sigma_key", None) != key:
            self.sigma = super().estimate_sigma_1m_bps(ts_ns, **kw)
            self.sigma_key = key
        return self.sigma


def books(path):
    out = {}
    with gzip.open(path, "rt") as buf:
        for tick, stamp, b, a, bq, aq in csv.reader(buf):
            i = int(tick)
            if 0 <= i * 100 - int(stamp) <= 1500 and 0 < int(b) < int(a) < 10000:
                bid, ask = int(b) / 10000, int(a) / 10000
                out[i] = (
                    BookTop(bid, ask, float(bq), float(aq)),
                    BookTop(
                        (10000 - int(a)) / 10000, (10000 - int(b)) / 10000, float(aq), float(bq)
                    ),
                )
    return out


def arrive(order, book):
    if book is None:
        return None
    top = book[0 if order.outcome == "Up" else 1]
    if top.ask > order.max_price + 1e-9 or top.ask_size <= 0:
        return None
    qty = min(order.shares, top.ask_size)
    return top.ask, qty


def replay(start, cid, spot, receipt, venue):
    tr = MinuteTracker()
    tr.seed_closed_1m_bars([BARS[t] for t in range(start - 900 * 60, start, 60)], now_ns=start * NS)
    twap = SpotTwapTracker(window_sec=95)
    for t in range(start - 61, start + 1):
        twap.update(spot[t], (t - 1) * 1000)
    cases = {}
    for name, params in PARAMS.items():
        for d in DELAYS:
            sm = RegimeAdaptiveMMStateMachine(
                cid, start * NS, (start + 300) * NS, params, tracker=tr, twap_tracker=twap
            )
            cases[name, d] = sm
    results = {
        key: dict(
            start=start,
            name=key[0],
            delay=key[1] * 100,
            attempts=0,
            qty=0,
            price=0,
            side="",
            cap=0,
            tau=0,
            regime="",
        )
        for key in cases
    }
    # Decisions at second boundary + 300ms using only closed seconds. Apply the
    # exchange book on arrival. A rejected IOC cannot be retried before its response.
    for sec in range(start, start + 265):
        if not cases:
            break
        stamp = sec * NS + 3 * TICK
        if sec % 60 == 0:
            if sec > start:
                tr.seed_closed_1m_bars([BARS[sec - 60]], now_ns=stamp)
            dv, ratio = INTEL.get(sec - 60, (None, None))
            snap = MarketIntelSnapshot(
                dvol_ts_ns=(sec - 60) * NS, dvol_1m_bps=dv, iv_rv60_ratio=ratio
            )
            for sm in cases.values():
                sm.set_intel_snapshot(snap)
        tr.last_spot_price = spot[sec]
        tr.last_spot_ts_ns = sec * NS
        twap.update(spot[sec], sec * 1000)
        if sec == start:
            for sm in cases.values():
                sm._auto_seed_spot_open(stamp)
        tick = sec * 10 + 3
        pair = receipt.get(tick)
        if not pair:
            continue
        for key, sm in list(cases.items()):
            if sec - start < sm.params.entry_start_sec and not sm.params.preopen_enabled:
                continue
            actions = sm.on_book_update(stamp, *pair)
            if not actions:
                continue
            (order,) = actions
            assert isinstance(order, PlaceTakerBuy)
            row = results[key]
            row["attempts"] += 1
            delay = key[1]
            fill = arrive(order, venue.get(tick + delay))
            if not fill:
                sm.on_order_rejected(
                    reason="no match", ts_ns=stamp + delay * TICK, intent=order.intent
                )
                continue
            price, qty = fill
            row.update(
                price=price,
                qty=qty,
                side=order.outcome,
                cap=order.max_price,
                tau=start + 300 - sec - 0.3,
                regime=sm.current_regime,
            )
            if key[0] in ("edge", "edge_turn"):
                row["signal_ask"] = pair[int(order.outcome == "Down")].ask
            del cases[key]
    return results.values()


def run_hour(job):
    directory, hour, spot, markets = job
    path = DATA / directory
    stem = datetime.fromtimestamp(hour, UTC).strftime("%Y-%m-%dT%H")
    book = books(path / (stem + ".l1.gz"))
    # These two archives only have receipt clocks. Keep this proxy split separate.
    if directory in ("btc5_hist", "btc5_confirm"):
        venue = book
    else:
        venue = books(path / (stem + ".venue100.gz"))
    rows = []
    for start in range(hour, hour + 3600, 300):
        cid, winner, *_ = markets[str(start)]
        assert winner in ("Up", "Down")
        for row in replay(start, cid, spot, book, venue):
            won = row["side"] == winner
            row["net"] = row["qty"] * (float(won) - effective_taker_ask(row["price"], 0.05))
            row["cap_net"] = row["qty"] * (float(won) - effective_taker_ask(row["cap"], 0.05))
            row["winner"] = winner
            rows.append(row)
    return rows


def jobs(sources):
    seen = set()
    for source in sources:
        path = DATA / source
        catalog = json.loads((path / "catalog.json").read_text())
        with gzip.open(path / "spot.csv.gz", "rt") as buf:
            spot = {int(t): float(px) for t, px in csv.reader(buf)}
        for hour in sorted(int(t) for t in catalog if int(t) % 3600 == 0):
            if hour in seen:
                raise ValueError(f"Duplicate {hour}")
            seen.add(hour)
            yield (source, hour, {t: spot[t] for t in range(hour - 61, hour + 3600)}, catalog)


def summarize(rows):
    by = defaultdict(list)
    for row in rows:
        by[row["name"], row["delay"]].append(row)
    print("variant / latency_ms, markets, filled, wins, net, net_at_limit, drawdown")
    for key, market in sorted(by.items()):
        trades = [x for x in sorted(market, key=lambda r: r["start"]) if x["qty"]]
        peak = net = dd = 0.0
        for x in trades:
            net += x["net"]
            peak = max(peak, net)
            dd = max(dd, peak - net)
        print(
            key,
            len(market),
            len(trades),
            sum(x["net"] > 0 for x in trades),
            round(net, 2),
            round(sum(x["cap_net"] for x in trades), 2),
            round(dd, 2),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "split",
        choices=("development", "validation", "test", "smoke", "all", "november", "receipt"),
    )
    parser.add_argument("--compare-turn", action="store_true")
    args = parser.parse_args()
    prepare()
    sources = {
        "all": SOURCES,
        "receipt": ("btc5_hist", "btc5_confirm"),
        "november": ("btc5_prior", "btc5_ab6_holdout", "btc5_late_holdout"),
        "development": SOURCES[:1],
        "validation": SOURCES[1:-1],
        "test": SOURCES[-1:],
        "smoke": SOURCES[:1],
    }[args.split]
    work = list(jobs(sources))
    if args.split == "receipt":
        print("Receipt-clock proxy only. Excluding Dec 6 onward to avoid overlap.")
        work = [job for job in work if job[1] < 1796515200]
    if args.split == "smoke":
        work = work[:1]
    with ProcessPoolExecutor(
        max_workers=4, initializer=worker_init, initargs=(args.compare_turn,)
    ) as pool:
        results = [r for chunk in pool.map(run_hour, work) for r in chunk]
    prefix = "turn_" if args.compare_turn else ""
    if args.compare_turn:
        for row in results:
            row.setdefault("signal_ask", None)
    with (OUT / f"{prefix}{args.split}.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    summarize(results)
