"""Frozen BTC 5m comparisons. Research only. Uses the same market/spot clocks across policies."""

import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from compare_sample import hours_for
from original_compare import END, FIXED, START, bars, engine, machine, maker_window, seed, summarize
from profit_lab import AB5, archive, result, validate_batch
from replay import NS, ROOT

from btc5m_buyonly import state_machine as sm
from btc5m_buyonly.config import load_params

REF = load_params(ROOT / "configs/btc_5m_dec6_segment1_5u.json")
DEV = ("btc5_hist", "btc5_prior")
EXTRA = ("open", "wide", "wide_ma", "quicker")
MODELS = ("ab5", "wait", "ma", "early", "original_ioc", "fast", "maker", *EXTRA)
# Maker scenarios use the same cancellable lifecycle and hedge simulator as the archive.
MAKER_LAGS = {"500": (5, 5, False), "800": (8, 4, False), "cross": (5, 5, True)}
DELAYS = {"500": (0.5, 0.5), "1000": (1, 1), "2000": (2, 2), "slow_ack": (0.5, 2)}


def params(name):
    # Post-hoc ablation, never included in the original candidate selection.
    if name == "late":
        p = AB5.model_copy(deep=True)
        p.entry_cutoff_sec = REF.entry_cutoff_sec
        p.entry_cutoff_pct = REF.entry_cutoff_pct
        return type(p).model_validate(p.model_dump())
    if name not in MODELS:
        raise ValueError(name)
    p = AB5.model_copy(deep=True)
    if name == "ab5":
        return p
    p.entry_guard.wait_for_liquidity = True
    if name == "wait":
        return p
    if name == "quicker":
        p.entry_guard.confirm_ms = 100
        return p
    if name in ("open", "wide", "wide_ma"):
        p.min_open_sec = REF.min_open_sec
        if name != "open":
            p.entry_cutoff_sec = REF.entry_cutoff_sec
            p.entry_cutoff_pct = REF.entry_cutoff_pct
        if name == "wide_ma":
            for k, v in REF.model_dump().items():
                if k.startswith(("ma_", "ma5_")):
                    setattr(p, k, v)
        return type(p).model_validate(p.model_dump())
    if name == "maker":
        p = REF.model_copy(deep=True)
        p.entry_guard = AB5.entry_guard.model_copy(
            update=dict(route="maker", confirm_ms=100, adverse_bps=0.0)
        )
        p.blocked_utc_hours = AB5.blocked_utc_hours
        p.rtt_guard_pause_sec = AB5.rtt_guard_pause_sec
        return p
    # Preserve the AB5 one-shot stop. Restore original MA, opening rules and
    # volatility scaling. The IOC price ceiling still covers fees plus a tick.
    for k, v in REF.model_dump().items():
        if (
            k.startswith("ma_")
            or k.startswith("ma5_")
            or k
            in (
                "vol_iv_scale",
                "early_min_fair_sec",
                "early_min_fair_prob",
                "high_fair_prob_thresh",
                "high_fair_max_overpay",
            )
        ):
            setattr(p, k, v)
    if name != "ma":
        p.min_open_sec = REF.min_open_sec
    if name in ("original_ioc", "fast"):
        p.entry_cutoff_sec = REF.entry_cutoff_sec
        p.entry_cutoff_pct = REF.entry_cutoff_pct
    if name == "fast":
        p.entry_guard.confirm_ms = 100
        p.entry_guard.adverse_bps = 0
    return type(p).model_validate(p.model_dump())


def signal(sample, m, p):
    start, _, winner, rows, _ = sample
    found = None
    for i, (ts, mid, _, up, dn) in enumerate(rows):
        if found or ts >= (start + p.max_entry_elapsed_sec()) * NS:
            if m.ma_engine is None:
                break
            if mid is not None:
                m.ma_engine.on_spot_tick(mid, ts)
            continue
        if mid is not None:
            acts = m.on_spot_tick(mid, ts, up, dn)
        elif ts >= (start + p.min_open_sec) * NS:
            acts = m.on_book_update(ts, up, dn)
        else:
            continue
        for a in acts:
            if isinstance(a, sm.PlaceTakerBuy):
                found = (start, winner, rows[i:], a)
    return found


def ioc_outcomes(sample, m, p, paused):
    start, _, winner, _, _ = sample
    sig = signal(sample, m, p)
    for tag, (lag, ack) in DELAYS.items():
        row = dict(
            s=start, winner=winner, pnl=0.0, qty=0.0, traded=0, cost=0.0, attempts=0, hedge=0
        )
        if sig and sig[2][0][0] >= paused[tag]:
            ts = sig[2][0][0]
            row.update(attempts=1, side=sig[3].outcome, elapsed=(ts - start * NS) / NS)
            if ack * 1000 >= p.entry_guard.accept_ms:
                paused[tag] = ts + round(
                    (p.rtt_guard_pause_sec + p.entry_guard.accept_ms / 1000) * NS
                )
            fill = result(sig, lag, "ab5", ack)
            if fill:
                net, qty, hedge = fill
                hold, q, _ = result(sig, lag, "hold")
                payout = q if winner == sig[3].outcome else qty - q
                row.update(pnl=net, cost=payout - net, qty=qty, hedge=hedge, hold=hold, traded=1)
        row["unmarketable"] = m.blocked_by_reason.get("ioc_unmarketable", 0) > 0
        yield tag, row


def preopen(m, warm):
    # Windows subscribed ahead of time already have a return history at the open.
    for ts, price in warm[-60:]:
        m.shock_monitor.update(price, ts // 1_000_000, count_open_crosses=False)


def evaluate(job):
    root, dataset, name, tag, preload = job
    path = root / dataset
    p = FIXED if name == "ref" else params(name)
    frames = bars(root) if p.ma_enabled else None
    ma = None
    last = None
    out = defaultdict(list)
    paused = defaultdict(int)
    for sample in archive(path, 10):
        s = sample[0]
        if dataset == "btc5_dec6" and not START <= s < END:
            continue
        if frames and (last is None or last + 300 != s or s % 3600 == 0):
            ma = seed(frames, s, p)
        last = s
        model = engine if name == "ref" else sm
        m = machine(sample, p, ma, 100, 100, model=model)
        if preload:
            preopen(m, sample[-1])
        if tag:
            lag, wait, strict = MAKER_LAGS[tag]
            r = maker_window(sample, m, lag, wait, strict, model=model)
            r["qty"] = sum(f["qty"] for f in r["fills"])
            out[tag].append(r)
        else:
            for k, r in ioc_outcomes(sample, m, p, paused):
                out[k].append(r)
    count = 50 if dataset == "btc5_dec6" else len(json.loads((path / "catalog.json").read_text()))
    for k, rows in out.items():
        if len(rows) != count or len(set(r["s"] for r in rows)) != count:
            raise ValueError("Coverage gap")
        target = root / ("ab6_warm" if preload else "ab6") / f"{dataset}.{name}.{k}.json"
        target.write_text(json.dumps(rows))
    print(dataset, name, *[(k, metrics(v)) for k, v in out.items()], flush=True)


def metrics(rows):
    s = summarize(rows)
    extra = s["net"] - sum(r["qty"] * 0.01 for r in rows)
    return s["n"], round(s["net"], 2), round(s["dd"], 2), round(extra, 2)


def run(root, sets, names, preload=False):
    (root / ("ab6_warm" if preload else "ab6")).mkdir(exist_ok=True)
    tasks = []
    for dataset in sets:
        path = root / dataset
        if dataset in ("btc5_hist", "btc5_confirm"):
            validate_batch(path, int(dataset == "btc5_confirm"))
        else:
            expected = {
                int(h.timestamp()) + o for h in hours_for(dataset) for o in range(0, 3600, 300)
            }
            if set(map(int, json.loads((path / "catalog.json").read_text()))) != expected:
                raise ValueError("Unexpected sample")
        next(archive(path, 10))
        for name in names:
            for tag in MAKER_LAGS if name == "maker" else ("500",) if name == "ref" else (None,):
                tasks.append((root, dataset, name, tag, preload))
    with ProcessPoolExecutor(7) as pool:
        list(pool.map(evaluate, tasks))


if __name__ == "__main__":
    if "--late" in sys.argv:
        run(Path(sys.argv[1]), [d for d in sys.argv[2:] if d != "--late"], ("late",), True)
    elif "--warm" in sys.argv:
        run(
            Path(sys.argv[1]),
            [d for d in sys.argv[2:] if d != "--warm"],
            ("ref", "ab5", "wide"),
            True,
        )
    elif "--verify" in sys.argv:
        run(
            Path(sys.argv[1]),
            [d for d in sys.argv[2:] if d != "--verify"],
            ("ref", "ab5", "wait", "wide"),
        )
    else:
        run(Path(sys.argv[1]), sys.argv[2:] or DEV, MODELS)
