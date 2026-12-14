"""Compare first BUILD orders only. Offline L1 scenarios, no venue connections."""

import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

from btc5m_buyonly.config import load_params
from btc5m_buyonly.pricing import RollingSubsampledVolEstimator, polymarket_taker_fee
from btc5m_buyonly.state_machine import (
    BookTop,
    CancelOrder,
    PlaceMakerBid,
    PlaceTakerBuy,
    WindowStateMachine,
)

ROOT = Path(__file__).resolve().parents[1]
NS = 10**9
RECENT = 1796950800  # 2026-12-11 09:00 Asia/Shanghai, tape source switch
FIELDS = "btc_mid spot_open up_bid up_ask dn_bid dn_ask up_ask_sz dn_ask_sz".split()


def windows(root):
    labels = json.loads((root / "gamma.json").read_text())
    old = root.parent / "pg_snapshot_20261211_0115" / "market_tape.csv.gz"
    groups = defaultdict(dict)
    for path in (old, root / "latest.csv.gz"):
        with gzip.open(path, "rt") as f:
            for row in csv.DictReader(f):
                if row.get("strategy_id", "POLY-ALMACH-BTC5M") != "POLY-ALMACH-BTC5M":
                    continue
                start = int(row["window_start_sec"])
                if path == old and start >= RECENT:
                    continue
                cid = row["condition_id"]
                ts = int(row["ts_ms"]) * 1_000_000
                if cid not in labels or not start * NS <= ts < (start + 300) * NS:
                    continue
                try:
                    mid, anchor, ub, ua, db, da, us, ds = (float(row[k]) for k in FIELDS)
                except ValueError, TypeError:
                    continue
                if min(mid, anchor, ua, da) <= 0:
                    continue
                groups[start, cid][ts] = (
                    mid,
                    anchor,
                    BookTop(ub, ua, ask_size=us),
                    BookTop(db, da, ask_size=ds),
                )
    for (start, cid), d in sorted(groups.items()):
        times = sorted(d)
        if len(times) < 150 or times[0] > (start + 10) * NS or times[-1] < (start + 220) * NS:
            continue
        yield start, cid, labels[cid], [(t, *d[t]) for t in times]


def signal(params, vol, start, cid, rows, lag_spot=False):
    sm = WindowStateMachine(cid, start * NS, (start + 300) * NS, params, vol_estimator=vol)
    sm.set_spot_open(rows[0][2])
    order = None
    cancel = None
    for i, (ts, mid, _, up, dn) in enumerate(rows):
        if lag_spot:
            if not i:
                continue
            mid = rows[i - 1][1]
        if cancel is not None or ts >= (start + 215) * NS:
            vol.update(mid, ts // 1_000_000)
            continue
        if (
            params.entry_guard
            and i
            and ts - rows[i - 1][0] > params.entry_guard.max_feed_age_ms * 1_000_000
        ):
            sm.reset_build_confirmation()
        for act in sm.on_spot_tick(mid, ts, up, dn):
            if isinstance(act, PlaceTakerBuy) and order is None:
                order = (i, act)
                cancel = ts
            elif isinstance(act, PlaceMakerBid) and order is None:
                order = (i, act)
                sm.on_order_acked("first", act.outcome, act.price, act.size, act.intent, ts)
            elif isinstance(act, CancelOrder):
                cancel = ts
    if order is None:
        return None
    i, bid = order
    t = rows[i][0]
    if params.entry_guard and isinstance(bid, PlaceMakerBid):
        cancel = min(
            cancel or (start + 300) * NS,
            t + params.entry_guard.ttl_ms * 1_000_000,
            (start + params.max_entry_elapsed_sec(300)) * NS
            - params.entry_guard.cancel_ms * 1_000_000,
        )
    return (
        t,
        bid,
        cancel,
        params.entry_guard,
        [(row[0], row[3 if bid.outcome == "Up" else 4]) for row in rows[i:]],
    )


def fill(sig, win, ack, delay, touch=False):
    t, bid, cancel, guard, path = sig
    # Arrival at +1s, acknowledgement can lag behind matching.
    if ack == 0:
        if isinstance(bid, PlaceTakerBuy):
            cap, shares = bid.max_price, bid.shares
        else:
            cap, shares = min(path[0][1].ask + 0.01, bid.price + 0.03), bid.size
        for ts, b in path:
            if ts >= t + delay * NS:
                if ts - t - delay * NS > 1.5 * NS or b.ask > cap + 1e-9:
                    return None
                q = min(shares, b.ask_size)
                if q <= 0:
                    return None
                return (
                    q * ((bid.outcome == win) - b.ask) - polymarket_taker_fee(q, b.ask, 0.05),
                    q,
                    False,
                )
        return None
    if guard and ack * 1000 > guard.accept_ms:  # AB4 watchdog hypothesis for slow acknowledgement
        cancel = min(cancel or t + 300 * NS, t + guard.accept_ms * 1_000_000)
    gone = max(t + ack * NS, cancel) + delay * NS if cancel else t + 300 * NS
    arrived = False
    for ts, b in path:
        if ts > gone + 1.5 * NS:
            break
        if ts < t + NS:
            continue
        if not arrived:
            if b.ask <= bid.price + 1e-9:
                return None
            arrived = True
        elif b.ask <= bid.price - (0 if touch else 0.01) + 1e-9 and b.ask_size > 0:
            q = min(bid.size, b.ask_size)
            return q * ((bid.outcome == win) - bid.price), q, cancel is not None and ts > cancel
        if ts >= gone:
            break
    return None


def run(root):
    tape = list(windows(root))
    print(
        "eligible",
        len(tape),
        tape[0][0],
        tape[-1][0],
        "recent",
        sum(t[0] >= RECENT for t in tape),
    )
    ab3 = load_params(ROOT / "configs" / "btc_5m_dec6am_v42_clean_ab3.json")
    ab4 = load_params(ROOT / "configs" / "btc_5m_ab4_paper.json")
    maker = ab4.model_copy(deep=True)
    maker.entry_guard.route = "maker"
    for name, params in [("AB3", ab3), ("AB4", ab4), ("AB4 lag", ab4), ("AB4 maker", maker)]:
        vol = RollingSubsampledVolEstimator()
        signals = []
        for start, cid, win, rows in tape:
            sig = signal(params, vol, start, cid, rows, lag_spot=name == "AB4 lag")
            if sig:
                signals.append((start, sig, win))
        print(name, "signals", len(signals), "recent", sum(t[0] >= RECENT for t in signals))
        scenarios = [(1, 1, False), (1, 3, False), (1, 5, False), (1, 3, True), (3, 3, False)]
        taker = [(0, d, False) for d in (1, 2, 3, 5)]
        if params is ab4:
            scenarios = taker
        elif params is ab3:
            scenarios += taker
        for ack, delay, touch in scenarios:
            daily = defaultdict(float)
            wins = 0
            paused_until = guarded_pnl = guarded_count = 0
            peak = cash = dd = qty = late = n = recent = rn = late_pnl = 0
            for start, sig, win in signals:
                result = fill(sig, win, ack, delay, touch)
                if params is ab4 and sig[0] >= paused_until:
                    # Separate fixed-delay IOC scenario including the 10-minute pause.
                    if delay * 1000 >= params.entry_guard.accept_ms:
                        paused_until = (
                            sig[0]
                            + (params.rtt_guard_pause_sec + params.entry_guard.accept_ms / 1000)
                            * NS
                        )
                    if result:
                        guarded_pnl += result[0]
                        guarded_count += 1
                if result is None:
                    continue
                pnl, q, after = result
                n += 1
                daily[(start + 8 * 3600) // 86400] += pnl
                wins += pnl > 0
                cash += pnl
                qty += q
                late += after
                late_pnl += after * pnl
                peak = max(peak, cash)
                dd = max(dd, peak - cash)
                if start >= RECENT:
                    recent += pnl
                    rn += 1
            print(
                ack,
                delay,
                touch,
                "n, late, late pnl, qty, pnl, dd, -1c, recent n & pnl",
                *[
                    round(v, 2)
                    for v in (n, late, late_pnl, qty, cash, dd, cash - 0.01 * qty, rn, recent)
                ],
                wins,
                {day: round(x, 2) for day, x in daily.items()},
                ("with pause", guarded_count, round(guarded_pnl, 2)) if params is ab4 else "",
            )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
