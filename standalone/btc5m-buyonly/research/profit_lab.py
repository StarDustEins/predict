"""First-attempt IOC study. Choose on local tape, then score a frozen rule on disjoint hours."""

import csv
import gzip
import json
import random
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean

from history_books import sql_csv
from replay import NS, ROOT, windows
from sample_history import sample_hours

from btc5m_buyonly.config import load_params
from btc5m_buyonly.pricing import RollingSubsampledVolEstimator, effective_taker_price
from btc5m_buyonly.state_machine import BookTop, PlaceTakerBuy, WindowStateMachine

BASE = load_params(ROOT / "configs" / "btc_5m_ab4_paper.json")
AB5 = load_params(ROOT / "configs" / "btc_5m_ab5_paper.json")
RECIPES = {
    "AB4": {},
    "all_hours": {"blocked_utc_hours": ()},
    "early": {"min_open_sec": 30, "entry_cutoff_sec": 180},
    "middle": {"min_open_sec": 100, "entry_cutoff_sec": 90, "entry_cutoff_pct": 0.7},
    "late": {"min_open_sec": 150, "entry_cutoff_sec": 60, "entry_cutoff_pct": 0.8},
    "no_momentum": {"entry_min_signed_30s_bps": None},
    "momentum3": {"entry_min_signed_30s_bps": 3},
    "low_band": {"entry_max_price": 0.70},
    "high_band": {"entry_min_price": 0.65},
    "tight_edge": {"max_fair_overpay": -0.06},
    "vol_floor5": {"min_sigma_1m_bps": 5},
    "unscaled_vol": {"vol_iv_scale": 1.0},
    "instant": {"confirm_ms": 0},
}


def params_for(name):
    p = BASE.model_copy(deep=True)
    for key, val in RECIPES[name].items():
        setattr(p.entry_guard if key == "confirm_ms" else p, key, val)
    return type(p).model_validate(p.model_dump())


def archive(root, scale=1):
    markets = json.loads((root / "catalog.json").read_text())
    cache = root / "spot.csv.gz"
    if not cache.exists():
        path = str((root.parent / "historical_tape_90d" / "spot_1s.parquet").resolve()).replace(
            "'", "''"
        )
        targets = ",".join(f"({int(k)})" for k in sorted(markets) if int(k) % 3600 == 0)
        if not targets:
            raise ValueError("Missing hour boundaries")
        with gzip.open(cache, "wt") as out:
            csv.writer(out).writerows(
                sql_csv(f"""
            WITH hours AS (FROM (VALUES {targets}) AS t(s))
            SELECT (ts_ms+1)//1000, btc_mid FROM '{path}'
            WHERE ts_ms % 1000=999 AND
                ((ts_ms//3600000)*3600 IN (SELECT s FROM hours)
                OR (ts_ms//3600000+1)*3600 IN (SELECT s FROM hours))""")
            )
    with gzip.open(cache, "rt") as f:
        spot = {int(t): float(px) for t, px in csv.reader(f)}
    suffix = ".csv.gz" if scale == 1 else ".l1.gz"
    for path in sorted(root.glob("2026-*" + suffix)):
        hour = datetime.strptime(path.name.removesuffix(suffix), "%Y-%m-%dT%H")
        hour_s = int(hour.replace(tzinfo=UTC).timestamp())
        books = {}
        with gzip.open(path, "rt") as f:
            for sec, arrival, bid, ask, bsize, asize in csv.reader(f):
                t = int(sec)
                b, a = int(bid), int(ask)
                if not 0 < b < a < 10000 or not 0 <= t * 1000 // scale - int(arrival) <= 1500:
                    continue
                books[t] = (
                    BookTop(b / 1e4, a / 1e4, float(bsize), float(asize)),
                    BookTop((10000 - a) / 1e4, (10000 - b) / 1e4, float(asize), float(bsize)),
                )
        for s in range(hour_s, hour_s + 3600, 300):
            cid, winner, _, _ = markets[str(s)]
            anchor = mean(spot[t] for t in range(s - 59, s + 1))
            empty = BookTop(0, 0)
            rows = [
                (
                    t * NS // scale,
                    spot[t // scale] if t % scale == 0 else None,
                    anchor,
                    *books.get(t, (empty, empty)),
                )
                for t in range(s * scale, (s + 300) * scale)
            ]
            warm = [(t * NS, spot[t]) for t in range(s - 900, s)]
            yield s, cid, winner, rows, warm


def entries(tape, p, lag=0):
    vol = None
    signals = []
    for start, cid, winner, rows, warm in tape:
        if vol is None or warm:
            vol = RollingSubsampledVolEstimator(
                min_sigma_1m_bps=p.min_sigma_1m_bps,
                iv_scale=p.vol_iv_scale,
                max_sigma_1m_bps=p.max_sigma_1m_bps,
                default_sigma_1m_bps=p.default_sigma_1m_bps,
                lookback_sec=p.vol_lookback_sec,
                sample_sec=p.vol_sample_sec,
            )
        if warm:
            for ts, mid in warm:
                vol.update(mid, ts // 1_000_000)
        sm = WindowStateMachine(cid, start * NS, (start + 300) * NS, p, vol_estimator=vol)
        sm.set_spot_open(rows[0][2])
        done = False
        for i, (ts, mid, _, up, dn) in enumerate(rows):
            if lag:
                if i < lag:
                    continue
                mid = rows[i - lag][1]
            if done or ts >= (start + p.max_entry_elapsed_sec()) * NS:
                if warm:  # An independent full warm-up is supplied for the next window.
                    break
                vol.update(mid, ts // 1_000_000)
                continue
            if i and ts - rows[i - 1][0] > p.entry_guard.max_feed_age_ms * 1_000_000:
                sm.reset_build_confirmation()
            if mid is None:
                if ts < (start + p.min_open_sec) * NS:
                    continue
                actions = sm.on_book_update(ts, up, dn)
            else:
                actions = sm.on_spot_tick(mid, ts, up, dn)
            for action in actions:
                if isinstance(action, PlaceTakerBuy):
                    signals.append((start, winner, rows[i:], action))
                    done = True
    return signals


def cross(rows, ts, side, limit, qty, delay):
    target = ts + round(delay * NS)
    for idx, row in enumerate(rows):
        if row[0] < target:
            continue
        b = row[side]
        if row[0] - target > 1.5 * NS or not 0 < b.ask <= limit + 1e-9 or b.ask_size <= 0:
            return None
        return idx, min(qty, b.ask_size), effective_taker_price(b.ask, BASE.taker_fee_theta)
    return None


def result(signal, delay, exit_rule, terminal_delay=None):
    start, winner, rows, act = signal
    side = 3 if act.outcome == "Up" else 4
    first = cross(rows, rows[0][0], side, act.max_price, act.shares, delay)
    if not first:
        return None
    idx, qty, paid = first
    pnl = qty * ((act.outcome == winner) - paid)
    if exit_rule == "hold" or qty < BASE.min_order_shares:
        return pnl, qty, 0
    if exit_rule == "ab5":
        # Use the actual paper stop state machine, including feed-gap resets.
        sm = WindowStateMachine("replay", start * NS, (start + 300) * NS, AB5)
        sm._build_attempted = True
        px = rows[idx][side].ask
        confirmed = max(rows[idx][0], rows[0][0] + round((terminal_delay or delay) * NS))
        sm.on_fill(act.outcome, qty, px, True, confirmed, fee=qty * (paid - px), intent=act.intent)
        for ts, _, _, up, dn in rows[idx + 1 :]:
            if ts <= confirmed:
                continue
            for action in sm.on_book_update(ts, up, dn):
                if not isinstance(action, PlaceTakerBuy):
                    continue
                fill = cross(rows, ts, 7 - side, action.max_price, action.shares, delay)
                if not fill:
                    return pnl, qty, 0
                _, hedged, price = fill
                return pnl + hedged * ((act.outcome != winner) - price), qty + hedged, 1
        return pnl, qty, 0
    # One capped IOC against confirmed shares. Never pre-credit a future hedge.
    hard_since = None
    for row in rows[idx + 1 :]:
        ts = row[0]
        ask = row[7 - side].ask
        if not 0 < ask < 1 or ask * qty < 1.02:
            hard_since = None
            continue
        limit = min(0.99, round(ask + 0.01, 2))
        margin = 1 - paid - effective_taker_price(limit, BASE.taker_fee_theta)
        if ask >= 0.72 and margin <= -0.28:
            hard_since = hard_since or ts
        else:
            hard_since = None
        lock = exit_rule == "lock" and margin >= 0.05
        cut = exit_rule == "stop" and hard_since is not None and ts - hard_since >= 3 * NS
        if not lock and not cut:
            continue
        fill = cross(rows, ts, 7 - side, limit, qty, delay)
        if fill:
            _, hedged, price = fill
            return pnl + hedged * ((act.outcome != winner) - price), qty + hedged, 1
        break
    return pnl, qty, 0


def score(signals, delay, exit_rule="hold", pause=False, days=(), terminal_delay=None):
    trades = wins = peak = dd = net = shares = paused_until = hedges = 0
    daily = defaultdict(float)
    daily.update(dict.fromkeys(days, 0.0))
    submitted = 0
    for sig in signals:
        ts = sig[2][0][0]
        if ts < paused_until:
            continue
        submitted += 1
        if pause and (terminal_delay or delay) * 1000 >= BASE.entry_guard.accept_ms:
            paused_until = ts + round(
                (BASE.rtt_guard_pause_sec + BASE.entry_guard.accept_ms / 1000) * NS
            )
        fill = result(sig, delay, exit_rule, terminal_delay)
        if not fill:
            continue
        pnl, q, h = fill
        net += pnl
        hedges += h
        daily[datetime.fromtimestamp(sig[0], UTC).date().isoformat()] += pnl
        trades += 1
        wins += pnl > 0
        shares += q
        peak = max(net, peak)
        dd = max(dd, peak - net)
    interval = None
    if days:
        rng = random.Random(42)
        values = list(daily.values())
        samples = sorted(sum(rng.choices(values, k=len(values))) for _ in range(10000))
        interval = [round(samples[i], 3) for i in (249, 9749)]
    return dict(
        submitted=submitted,
        interval=interval,
        n=trades,
        w=wins,
        net=round(net, 3),
        dd=round(dd, 3),
        stress=round(net - 0.01 * shares, 3),
        drop_best=round(net - max(daily.values(), default=0), 3),
        hedges=hedges,
        daily={d: round(x, 4) for d, x in daily.items()},
    )


def compare(name, rule, signals):
    tests = {str(d): score(signals, d, rule) for d in (1, 2, 3, 5)}
    tests["pause"] = score(signals, 2, rule, True)
    objective = min(tests[d]["net"] for d in ("1", "2", "3", "pause"))
    objective = min(objective, tests["2"]["stress"])
    print(
        name,
        rule,
        len(signals),
        tests["2"]["n"],
        *(v["net"] for v in tests.values()),
        tests["2"]["drop_best"],
        objective,
        flush=True,
    )
    return {"signals": len(signals), "tests": tests, "objective": objective}


def validate_batch(root, batch):
    hours = list(sample_hours(batch))
    expected = {int(h.timestamp()) + t for h in hours for t in range(0, 3600, 300)}
    files = {h.strftime("%Y-%m-%dT%H.csv.gz") for h in hours}
    if {p.name for p in root.glob("2026-*.csv.gz")} != files:
        raise ValueError("Unexpected or missing sample hours")
    catalog = json.loads((root / "catalog.json").read_text())
    if set(map(int, catalog)) != expected or len({v[0] for v in catalog.values()}) != 900:
        raise ValueError("Unexpected market sample")
    if batch == 1:
        prior = json.loads((root.parent / "btc5_hist" / "catalog.json").read_text())
        if set(catalog) & set(prior) or {v[0] for v in catalog.values()} & {
            v[0] for v in prior.values()
        }:
            raise ValueError("Overlapping markets")


def frozen_report(root, mode):
    validate_batch(root, int(mode == "confirm"))
    tape = list(archive(root))
    days = sorted({datetime.fromtimestamp(t, UTC).date().isoformat() for t, *_ in tape})
    seconds = [
        sum(r[3].ask_size > 0 and r[4].ask_size > 0 for r in rows[60:178]) for *_, rows, _ in tape
    ]
    if not min(seconds):
        raise ValueError("Missing entry depth")
    print("two-sided seconds", sum(seconds), "min per market", min(seconds), flush=True)
    report = {}
    for name, p, lag in [("AB4", BASE, 0), ("AB5", AB5, 0), ("AB5_lag", AB5, 1)]:
        signals = entries(tape, p, lag)
        for rule in ("hold",) if p is BASE else ("hold", "ab5"):
            tests = {}
            for pause in (False, True):
                for d in (1, 2, 3, 5):
                    key = ("pause" if pause else "") + str(d)
                    tests[key] = score(signals, d, rule, pause, days)
                    r = tests[key]
                    print(
                        name,
                        rule,
                        key,
                        len(signals),
                        r["submitted"],
                        r["n"],
                        r["net"],
                        r["dd"],
                        r["stress"],
                        r["drop_best"],
                        r["interval"],
                        flush=True,
                    )
            report[name + "/" + rule] = {"signals": len(signals), "tests": tests}
    (root / (mode + ".json")).write_text(json.dumps(report, indent=2))


def fine_report(root, batch, lag=False):
    validate_batch(root, batch)
    fine = {p.name for p in root.glob("2026-*.l1.gz")}
    if fine != {h.strftime("%Y-%m-%dT%H.l1.gz") for h in sample_hours(batch)}:
        raise ValueError("Incomplete 100ms books")
    days = sorted({h.date().isoformat() for h in sample_hours(batch)})
    signals = entries(archive(root, scale=10), AB5, lag=10 if lag else 0)
    report = {"signals": len(signals), "tests": {}}
    for rule in ("hold", "ab5"):
        for d, ack in [
            (0.3, 0.3),
            (0.5, 0.5),
            (0.8, 0.8),
            (1, 1),
            (0.5, 2),
            (2, 2),
            (3, 3),
            (5, 5),
        ]:
            name = f"{rule}/{d}/{ack}"
            r = score(signals, d, rule, True, days, ack)
            report["tests"][name] = r
            print(
                name,
                len(signals),
                r["submitted"],
                r["n"],
                r["hedges"],
                r["net"],
                r["dd"],
                r["stress"],
                r["drop_best"],
                r["interval"],
                flush=True,
            )
    (root / ("fine_lag.json" if lag else "fine.json")).write_text(json.dumps(report, indent=2))


def main(root, mode):
    if mode in ("fine_verify", "fine_confirm", "fine_verify_lag", "fine_confirm_lag"):
        return fine_report(root, int("confirm" in mode), lag=mode.endswith("_lag"))
    if mode in ("verify", "confirm"):
        return frozen_report(root, mode)
    if mode == "train":
        tape = [(*w, None) for w in windows(root.parent / "buyonly1212")]
        experiments = list(RECIPES)
    elif mode == "test":
        validate_batch(root, 0)
        tape = list(archive(root))
        if len(tape) != 900 or len(list(root.glob("2026-*.csv.gz"))) != 75:
            raise ValueError("Incomplete sample")
        print("valid book seconds", sum(row[3].ask > 0 for *_, rows, _ in tape for row in rows))
        # Primary previously selected rule, plus two low-count exploratory controls.
        primary = json.loads((root / "train.json").read_text())["selected"]
        print("primary", primary)
        experiments = ["AB4", primary.split("/")[0], "low_band", "unscaled_vol"]
    else:
        raise ValueError(mode)
    report = {}
    print("name exit signals n2 net1 net2 net3 net5 net2_pause net2_ex_best objective")
    for name in dict.fromkeys(experiments):
        params = params_for(name)
        signals = entries(tape, params)
        for rule in ("hold", "lock", "stop"):
            report[f"{name}/{rule}"] = compare(name, rule, signals)
        if mode == "test":
            lag = entries(tape, params, 1)
            for rule in ("hold", "lock"):
                report[name + "/lag_" + rule] = compare(name + "-lag", rule, lag)
    if mode == "train":
        eligible = [k for k, r in report.items() if r["tests"]["2"]["n"] >= 20]
        selected = max(eligible, key=lambda k: report[k]["objective"])
        print("selected", selected)
        report["selected"] = selected
    (root / (mode + ".json")).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
