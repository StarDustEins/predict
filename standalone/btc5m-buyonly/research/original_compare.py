"""Reconcile the archived LIVE fills and replay the two policies on identical books."""

import json
import sqlite3
import sys
from bisect import bisect_right
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from compare_sample import hours_for
from history_books import sql_csv
from profit_lab import AB5, archive, entries, result, validate_batch
from replay import NS, ROOT, windows

SNAPSHOT = ROOT.parents[1] / "archive/20261206-07-profit-period/segment1_20261206-btc5m-buyonly"


def archived_modules():
    # Resolve the original engine inside the worker. Avoid leaving repo-wide poly_mm
    # imports pinned to a historical deployment after the replay.
    old = {n: m for n, m in sys.modules.items() if n == "poly_mm" or n.startswith("poly_mm.")}
    for n in old:
        del sys.modules[n]
    sys.path.insert(0, str(SNAPSHOT / "src"))
    try:
        from poly_mm import config, ma_regime, pricing, sizing, state_machine

        if not Path(state_machine.__file__).resolve().is_relative_to(SNAPSHOT):
            raise RuntimeError("Cannot load the archived production engine")
        return config, state_machine, ma_regime, pricing, sizing
    finally:
        sys.path.pop(0)
        for n in list(sys.modules):
            if n == "poly_mm" or n.startswith("poly_mm."):
                del sys.modules[n]
        sys.modules.update(old)


archived_config, engine, ma_module, pricing, sizing = archived_modules()
ORIG = archived_config.load_params(SNAPSHOT / "config/btc_5m_compounding_ma_merge.json")
FIXED = archived_config.load_params(ROOT / "configs/btc_5m_dec6_segment1_5u.json")
V42 = archived_config.load_params(ROOT / "configs/btc_5m_dec6am_v42.json")
FIVE_TEN = FIXED.model_copy(update={"max_net_shares": 10.0})
START = int(datetime(2026, 12, 6, 3, 45, tzinfo=UTC).timestamp())
SPLIT = START + 38 * 300
END = START + 50 * 300
LATE = int(datetime(2026, 12, 4, tzinfo=UTC).timestamp())


def summarize(rows):
    peak = dd = pnl = cost = n = w = 0
    for row in sorted(rows, key=lambda r: r["s"]):
        pnl += row["pnl"]
        peak = max(peak, pnl)
        dd = max(dd, peak - pnl)
        cost += row.get("cost", 0)
        n += row["traded"]
        w += row["pnl"] > 1e-6
    return dict(n=n, wins=w, net=round(pnl, 6), dd=round(dd, 6), cost=round(cost, 6))


def live(root):
    catalog = json.loads((root / "btc5_dec6/catalog.json").read_text())
    db = (root / "buyonly1212/dec6.db").resolve()
    with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as cx:
        cx.row_factory = sqlite3.Row
        rows = []
        for s in range(START, END, 300):
            cid, winner, *_ = catalog[str(s)]
            w = cx.execute(
                "select * from window_results where mode='LIVE' and condition_id=?", (cid,)
            ).fetchone()
            fills = []
            for f in cx.execute(
                "select * from fills where mode='LIVE' and condition_id=? order by id", (cid,)
            ):
                # This ledger stores fee inclusive notional. Never subtract the fee again.
                if abs(f["qty"] * f["price"] + f["fee"] - f["notional"]) > 1e-4:
                    raise ValueError("Check fee accounting")
                fills.append(
                    dict(
                        intent=f["intent"],
                        side=f["outcome"],
                        qty=f["qty"],
                        price=f["price"],
                        fee=f["fee"],
                        pnl=f["qty"] * (f["outcome"] == winner) - f["notional"],
                        cost=f["notional"],
                        elapsed=int(
                            datetime.fromisoformat(f["ts_utc"]).replace(tzinfo=UTC).timestamp()
                        )
                        - s,
                        adverse=f["adverse_inflight"],
                        order=f["order_id"],
                    )
                )
            r = dict(
                s=s,
                traded=int(bool(fills)),
                pnl=sum(f["pnl"] for f in fills),
                cost=sum(f["cost"] for f in fills),
                fills=fills,
                winner=winner,
                book=w["net_pnl"] if w else None,
                same_label=w["winner"] == winner if w else None,
            )
            if w and abs(w["total_cost"] - r["cost"]) > 1e-4:
                raise ValueError(f"Missing fills {s}")
            rows.append(r)
    return rows


def first_build(row):
    return next((f for f in row["fills"] if f["intent"] == "BUILD"), None)


def attribution(rows):
    groups = defaultdict(list)
    legs = defaultdict(float)
    orders = defaultdict(list)
    for row in rows:
        f = first_build(row)
        if not f:
            continue
        t = f["elapsed"]
        groups["<60" if t < 60 else "60-179" if t < 180 else ">=180"].append(row)
        groups["all"].append(row)
        for fill in row["fills"]:
            key = fill["intent"]
            if key == "BUILD":
                key = "first" if fill["order"] == f["order"] else "later"
                orders[key].append(fill)
            legs[key] += fill["pnl"]
    detail = {}
    for k, chunk in groups.items():
        # Hold five shares at actual first execution price (conditional on filling).
        sim = [
            dict(
                s=r["s"],
                traded=1,
                pnl=5 * ((first_build(r)["side"] == r["winner"]) - first_build(r)["price"]),
                cost=5 * first_build(r)["price"],
            )
            for r in chunk
        ]
        detail[k] = dict(actual=summarize(chunk), hold_first5=summarize(sim))
    return dict(
        by_first_fill=detail,
        leg_net={k: round(v, 6) for k, v in legs.items()},
        orders={k: len({f["order"] for f in v}) for k, v in orders.items()},
    )


def bars(root):
    path = str((root / "historical_tape_90d/spot_1m.parquet").resolve()).replace("'", "''")
    frames = {}
    for tf, m in [("1m", 1), ("5m", 5), ("15m", 15), ("1h", 60)]:
        step = m * 60000
        data = []
        for stamp, *ohlc in sql_csv(f"""
            select open_ms//{step}*{step} as bucket, arg_min(open,open_ms),
                   max(high), min(low), arg_max(close,open_ms)
            from '{path}' where symbol='BTC'
            group by 1 having count(*)={m} order by 1"""):
            t = int(stamp)
            data.append(ma_module.OHLCBar(t * 10**6, (t + step) * 10**6, *map(float, ohlc)))
        frames[tf] = ([x.close_ns for x in data], data)
    return frames


def seed(frames, s, p):
    ma = engine.MultiTimeframeMAEngine.from_params(p)
    for tf, (times, series) in frames.items():
        end = bisect_right(times, s * NS)
        batch = series[max(0, end - p.ma_max_bars) : end]
        if len(batch) < p.ma_max_bars or ma.seed_klines(tf, batch, now_ns=s * NS) != len(batch):
            raise ValueError(f"Incomplete MA history {s} {tf}")
    ma.seed_partial_htf_from_1m(s * NS)
    return ma


def machine(sample, p, ma, cash, peak, *, model=engine):
    start, cid, _, rows, warm = sample
    vol = engine.RollingSubsampledVolEstimator(
        min_sigma_1m_bps=p.min_sigma_1m_bps,
        iv_scale=p.vol_iv_scale,
        max_sigma_1m_bps=p.max_sigma_1m_bps,
        default_sigma_1m_bps=p.default_sigma_1m_bps,
        lookback_sec=p.vol_lookback_sec,
        sample_sec=p.vol_sample_sec,
    )
    for ts, mid in warm:
        vol.update(mid, ts // 10**6)
    sm = model.WindowStateMachine(
        cid, start * NS, (start + 300) * NS, p, vol_estimator=vol, ma_engine=ma
    )
    sm.set_spot_open(rows[0][2])
    if p.dynamic_sizing_enabled:
        sm.apply_window_sizing(
            sizing.compute_dynamic_sizing(
                equity_usdc=cash,
                free_usdc=cash,
                peak_equity_usdc=peak,
                params=p,
                sigma_1m_bps=vol.sigma_1m_bps,
            )
        )
    return sm


def maker_window(sample, sm, lag, cancel_lag, strict=False, ioc_lag=5, *, model=engine, gate=None):
    """Delay units are 100 ms. The book is never consulted ahead of the current tick."""
    start, _, winner, rows, _ = sample
    fills = []
    attempts = rejects = 0
    cancel_at = arrival = previous = merge = immediate = None
    accepted = False
    step = NS // 10
    streak = blocked_until = 0
    p = sm.params

    guard = getattr(p, "entry_guard", None)

    def record(a, qty, price, taker, oid, now):
        fee = pricing.polymarket_taker_fee(qty, price, p.taker_fee_theta) if taker else 0.0
        cost = qty * price + fee
        fills.append(
            dict(
                intent=a.intent.value,
                side=a.outcome,
                qty=qty,
                price=price,
                cost=cost,
                fee=fee,
                pnl=qty * (a.outcome == winner) - cost,
                elapsed=(now - start * NS) / NS,
                order=oid,
                adverse=bool(not taker and cancel_at),
            )
        )
        sm.on_fill(
            a.outcome,
            qty,
            price,
            taker,
            now,
            fee=fee,
            client_order_id=oid,
            intent=a.intent,
            order_closed=taker or qty >= a.size - 1e-6,
        )

    for i, (ts, mid, _, up, dn) in enumerate(rows):
        if merge and ts >= merge[0]:
            sm.on_merge_confirmed(merge[1])
            merge = None
        a = sm.active_order
        if (
            guard
            and a
            and a.intent == model.OrderIntent.BUILD
            and cancel_at is None
            and (not up.ask or sm.build_deadline_reason(ts))
        ):
            cancel_at = max(arrival, ts) + cancel_lag * step
            sm._pending_cancel_id = a.client_order_id
        if guard and not up.ask:
            sm.reset_build_confirmation()
        if a and cancel_at is not None and ts >= cancel_at:
            if gate is not None:
                gate.observe(ts, cancel_lag * 100)
            sm.on_order_canceled(a.client_order_id)
            a = None
        if a and ts >= arrival:
            book = up if a.outcome == "Up" else dn
            if not accepted:
                accepted = True
                if not book.ask or book.ask <= a.price + 1e-9:
                    sm.on_order_canceled(a.client_order_id)
                    rejects += 1
                    if a.intent != model.OrderIntent.SOFT_SL:
                        streak += 1
                        blocked_until = ts + (2, 4, 6)[min(streak - 1, 2)] * step
                else:
                    streak = 0
                    if (
                        gate is not None
                        and gate.observe(ts, lag * 100)
                        and a.intent == model.OrderIntent.BUILD
                        and cancel_at is None
                    ):
                        # The order can still fill before its cancellation is confirmed.
                        cancel_at = ts + cancel_lag * step
                        sm._pending_cancel_id = a.client_order_id
            elif book.ask > 0 and book.ask <= a.price - p.tick_size * strict + 1e-9:
                # Count at most a newly displayed amount, never consume a static quote twice.
                new = max(
                    0.0,
                    book.ask_size - (previous[1] if previous and previous[0] == book.ask else 0.0),
                )
                if new:
                    record(a, min(a.size, new), a.price, False, a.client_order_id, ts)
            previous = book.ask, book.ask_size
        if immediate and ts >= immediate[0]:
            _, a, oid = immediate
            book = up if a.outcome == "Up" else dn
            if 0 < book.ask <= a.max_price + 1e-9 and book.ask_size > 0:
                record(a, min(a.shares, book.ask_size), book.ask, True, oid, ts)
            sm.on_order_canceled(oid)
            immediate = None
        if mid is not None:
            actions = sm.on_spot_tick(mid, ts, up, dn) if up.ask else sm.on_spot_tick(mid, ts)
        elif up.ask and ts >= sm.window_start_ns + p.min_open_sec * NS:
            actions = sm.on_book_update(ts, up, dn)
        else:
            continue
        for act in actions:
            if isinstance(act, model.RequestMerge) and not merge:
                merge = (ts + 3 * NS, act.matched_shares)
            elif isinstance(act, model.CancelOrder) and sm.active_order and cancel_at is None:
                cancel_at = max(arrival, ts) + cancel_lag * step
            elif (
                isinstance(act, model.PlaceMakerBid) and not sm.active_order and ts >= blocked_until
            ):
                if gate is not None and act.intent == model.OrderIntent.BUILD and gate.blocked(ts):
                    continue
                if act.size < p.min_order_shares - 1e-6 or (
                    act.intent == model.OrderIntent.BUILD
                    and sm.sizing_decision
                    and sm.sizing_decision.pause_build
                ):
                    continue
                attempts += int(act.intent == model.OrderIntent.BUILD)
                sm.on_order_acked(f"m{i}", act.outcome, act.price, act.size, act.intent, ts)
                arrival = ts + lag * step
                accepted = False
                cancel_at = previous = None
            elif (
                isinstance(act, model.PlaceTakerBuy)
                and not immediate
                and act.shares >= p.min_order_shares - 1e-6
            ):
                immediate = (ts + ioc_lag * step, act, f"t{i}")
                sm.on_taker_submitted(immediate[2], ts, act.shares)
    return dict(
        s=start,
        winner=winner,
        traded=int(bool(fills)),
        pnl=sum(f["pnl"] for f in fills),
        cost=sum(f["cost"] for f in fills),
        attempts=attempts,
        rejects=rejects,
        fills=fills,
    )


def overnight(root):
    """Use original local sample times. Skip windows with poor coverage in replay.windows."""
    local = root / "buyonly1212"
    begin = int(datetime(2026, 12, 11, 10, tzinfo=UTC).timestamp())
    end = int(datetime(2026, 12, 12, tzinfo=UTC).timestamp())
    path = str((root / "historical_tape_90d/spot_1s.parquet").resolve()).replace("'", "''")
    spot = {
        int(t): float(v)
        for t, v in sql_csv(f"""
        select (ts_ms+1)//1000, btc_mid from '{path}'
        where ts_ms % 1000=999 and (ts_ms+1)//1000 between {begin - 900} and {end}""")
    }
    for s, cid, winner, rows in windows(local):
        if begin <= s < end:
            warm = [(t * NS, spot[t]) for t in range(s - 900, s)]
            yield s, cid, winner, rows, warm


def run(root, name, variant, lag=5, cancel=5, strict=False):
    sample_root = root / name
    p = {"original": ORIG, "fixed": FIXED, "v42": V42, "five_ten": FIVE_TEN}.get(variant)
    original = p is not None
    if original:
        frames = bars(root)
    else:
        p = AB5.model_copy(deep=True)
        if variant == "early":
            p.min_open_sec = ORIG.min_open_sec
        elif variant != "ab5":
            raise ValueError(variant)
    if name in ("btc5_hist", "btc5_confirm"):
        validate_batch(sample_root, ["btc5_hist", "btc5_confirm"].index(name))
    elif name != "overnight":
        expected = {int(h.timestamp()) + t for h in hours_for(name) for t in range(0, 3600, 300)}
        if set(map(int, json.loads((sample_root / "catalog.json").read_text()))) != expected:
            raise ValueError("Unexpected sample")
    out = []
    last = None
    cash = peak = 100.0
    pause_until = 0
    tape = overnight(root) if name == "overnight" else archive(sample_root, 10)
    for sample in tape:
        s, _, winner, rows, _ = sample
        if name == "btc5_dec6" and not START <= s < END:
            continue
        if original:
            if last is None or last + 300 != s or s % 3600 == 0:
                ma = seed(frames, s, p) if p.ma_enabled else None
            sm = machine(sample, p, ma, cash, peak)
            r = maker_window(sample, sm, lag, cancel, strict)
            cash += r["pnl"]
            peak = max(cash, peak)
        else:
            sig = next(iter(entries([sample], p)), None)
            r = dict(s=s, winner=winner, traded=0, pnl=0.0, attempts=0)
            if sig and sig[2][0][0] >= pause_until:
                r.update(attempts=1, side=sig[3].outcome, elapsed=(sig[2][0][0] - s * NS) / NS)
                if lag * 100 >= p.entry_guard.accept_ms:
                    pause_until = sig[2][0][0] + round(
                        (p.rtt_guard_pause_sec + p.entry_guard.accept_ms / 1000) * NS
                    )
                fill = result(sig, lag / 10, "ab5")
                if fill:
                    hold, entry_qty, _ = result(sig, lag / 10, "hold")
                    paid = entry_qty if r["side"] == winner else fill[1] - entry_qty
                    r.update(
                        traded=1,
                        pnl=fill[0],
                        qty=fill[1],
                        hedge=fill[2],
                        hold=hold,
                        cost=paid - fill[0],
                        entry_qty=entry_qty,
                    )
        last = s
        out.append(r)
    if (
        not out
        or name != "overnight"
        and len(out)
        != {
            "btc5_dec6": 50,
            "btc5_dec11": 156,
            "btc5_prior": 420,
            "btc5_ab6_holdout": 420,
            "btc5_hist": 900,
            "btc5_confirm": 900,
        }[name]
    ):
        raise ValueError("Coverage gap")
    key = f"{name}.{variant}.{lag}.{cancel}.{int(strict)}"
    (root / "compare_dec6" / f"{key}.json").write_text(json.dumps(out))
    print(key, summarize(out), flush=True)


def job(args):
    run(*args)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    dest = root / "compare_dec6"
    dest.mkdir(exist_ok=True)
    actual = live(root)
    print("LIVE", summarize(actual), attribution(actual), flush=True)
    (dest / "live.json").write_text(json.dumps(actual))
    extra_only = "--extra" in sys.argv
    names = [arg for arg in sys.argv[2:] if arg != "--extra"] or [
        "btc5_dec6",
        "btc5_hist",
        "btc5_confirm",
        "btc5_dec11",
        "btc5_prior",
        "overnight",
    ]
    scenarios = [
        ("original", 5, 5, False),
        ("fixed", 5, 5, False),
        ("fixed", 5, 5, True),
        ("fixed", 8, 4, False),
        ("fixed", 35, 34, False),
        ("ab5", 5, 5, False),
        ("early", 5, 5, False),
        ("ab5", 20, 5, False),
        ("early", 20, 5, False),
    ]
    extra = [("v42", 5, 5, False), ("five_ten", 5, 5, False), ("ab5", 10, 5, False)]
    scenarios = extra if extra_only else scenarios + extra
    for name in names:
        if name == "overnight":
            continue
        next(archive(root / name, 10))  # Build the shared spot cache before starting workers.
    jobs = [(root, name, *scenario) for name in names for scenario in scenarios]
    with ProcessPoolExecutor(7) as pool:
        list(pool.map(job, jobs))
