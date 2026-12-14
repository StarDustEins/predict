"""High-coverage execution comparisons. One side and at most one positive fill per market."""

import sys

import numpy as np
import pandas as pd

from .stress import confidence
from .t60_entry import DEST, H, build, first, gates, reference, replay, stats

# Choose on the early period. Try again only after a terminal zero and a fresh in-band signal.
RULES = {
    "now": ("first", 0),
    "again": ("first", 1),
    "repeat": ("first", H),
    "same_price": ("first", 1),
    "one_tick": ("first", 1),
    "adapt": ("first", 1),
    "wait_weak": ("first", 1),
    "weak_once": ("first", 0),
    "weak_repeat": ("first", H),
    "wait_thin": ("first", 1),
    "wait_thin5": ("first", 1),
    "project": ("project", 1),
    "confirm": ("project_either", 1),
    "confirm_repeat": ("project_either", H),
    "rolling": ("rolling", 1),
    "guard": ("avoid_turn", 1),
    "half": ("half", 1),
}


def run(p, g, rule, size=100, h=60, delay=2, ack=1, step=1, phase=0, records=None, pause=2):
    if min(size, step, delay, ack) < 1 or not 0 <= phase < step or not 3 <= h <= H or pause < 0:
        raise ValueError("Invalid entry, order or scan parameters")
    gate, retries = RULES[rule]
    f = p.feat
    i = np.arange(len(p.m))
    r = np.arange(H, 0, -1)
    allowed = (r <= h) & (r >= max(3, delay + 1)) & (r % step == phase)
    ok = f["valid"] & allowed & g[gate]
    j = first(ok)
    initial = j.copy()
    side = f["up"][i, j]
    same = ok & (f["up"] == side[:, None])
    if rule.startswith(("wait_", "weak_")):
        strong = g["project_either"] if "weak" in rule else f["depth"] >= size
        limit = 5 if rule == "wait_thin5" else pause
        j = first(same & (strong | (np.arange(H) >= j[:, None] + limit)))

    count = np.zeros(len(j), int)
    for attempt in range(retries + 1):
        extra = 1.0
        if rule == "same_price":
            extra = 0.0
        elif rule == "one_tick":
            extra = 0.01
        elif rule == "adapt":
            extra = np.where(g["project_either"][i, j], 1.0, 0.0)
        order = replay(p, j, delay, size, extra)
        sent = j >= 0
        count += sent
        if records is not None:
            records.append(
                order[sent].assign(rule=rule, attempt=attempt + 1, size=size, h=h, delay=delay)
            )
        if attempt == 0:
            t = order.copy()
            t["first_r"] = t.r
        else:
            t.loc[sent, order.columns] = order.loc[sent]
        if attempt == retries:
            break
        # No retry for missing observations or partial fills. With L1 data a known
        # valid quote above cap at arrival is only a proxy for a confirmed zero.
        zero = (
            sent
            & (order.arrive_ask > order.cap + 1e-8)
            & (order.arrive_qty > 0)
            & (order.arrive_age >= 0)
            & (order.arrive_age <= 3000)
        ).to_numpy()
        if not zero.any():
            break
        j = first(same & zero[:, None] & (np.arange(H) >= j[:, None] + delay + ack))
        if (j < 0).all():
            break
    t["orders"] = count
    t["initial_j"] = initial
    return t


def compare(p, g, period, scenarios, topic="timing", records=None):
    rows = []
    for kwargs, rules in scenarios:
        size = kwargs.get("size", 100)
        h = kwargs.get("h", 60)
        seen = (p.feat["touch"][:, H - h : H - 2]).any(axis=1).sum()
        base = None
        for rule in rules:
            t = run(p, g, rule, records=records, **kwargs)
            if base is None:
                base = t
            row = dict(iv=p.iv, ceiling=p.high, period=period, topic=topic, rule=rule, **kwargs)
            row.update(
                size=size,
                h=h,
                delay=kwargs.get("delay", 2),
                touched=seen,
                orders=t.orders.sum(),
                **stats(t, size),
            )
            row.update(
                new=((t.q > 0) & (base.q == 0)).sum(),
                lost=((t.q == 0) & (base.q > 0)).sum(),
                delta=t.pnl.sum() - base.pnl.sum(),
                retimed=((t.q > 0) & (base.q > 0) & (t.j != base.j)).sum(),
            )
            if h == 60 and topic == "timing":
                for key, x in (("net", t), ("delta", t.assign(pnl=t.pnl - base.pnl))):
                    row[key + "_lo"], row[key + "_hi"] = confidence(x, t.ws.min(), t.ws.max())
            rows.append(row)
    return rows


def depth_limit(p, delay=2):
    """Ex post upper bound on one-shot L1 capacity, with hindsight, never a signal."""
    f = p.feat
    seq = slice(H - 60, H - delay)
    valid = f["valid"][:, seq]
    up = f["up"][:, seq]
    book = p.book[:, H - 60 + delay :]
    ask = np.where(up, book[:, :, 2], book[:, :, 5])
    depth = np.where(up, book[:, :, 3], book[:, :, 6])
    best = np.max(np.where(valid & (ask > 0) & (ask <= p.high) & (depth > 0), depth, 0), axis=1)
    return dict(
        iv=p.iv,
        touched=f["touch"][:, seq].any(1).sum(),
        valid=valid.any(1).sum(),
        feasible=(best > 0).sum(),
        **{f"max{q}": (best >= q).sum() for q in (5, 100, 500, 1000)},
    )


def scan(period):
    DEST.mkdir(parents=True, exist_ok=True)
    rows = []
    records = []
    limits = []
    refs = []
    for iv in (15, 60):
        p = build(iv, period=period)
        g = gates(p.feat)
        limits.append(depth_limit(p))
        if period == "all":
            refs.append(p.m[["iv", "ws", "rate", "cid"]].assign(ref=reference(p.m)))
        rows += compare(
            p,
            g,
            period,
            [(dict(size=s), RULES) for s in (5, 100, 500, 1000)],
            records=records if period == "all" else None,
        )
    out = pd.DataFrame(rows)
    out.to_csv(DEST / f"timing_{period}.csv", index=False)
    if records:
        pd.concat(refs).to_csv(DEST / "thresholds.csv", index=False)
        pd.concat(records).to_csv(
            DEST / "orders.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 1}
        )
    pd.DataFrame(limits).to_csv(DEST / f"limits_{period}.csv", index=False)
    cols = "iv rule signals orders fills full wins hit_shares hurdle net delta drawdown".split()
    print(out[out["size"] == 100][cols].round(4).to_string(index=False))


if __name__ == "__main__":
    scan(sys.argv[1] if len(sys.argv) > 1 else "early")
