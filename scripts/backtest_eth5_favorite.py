"""Compare ETH 5m $10 entries by scheduled window, including windows without a fill."""

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from predict.strategies.reactive_inplay import polymarket_fee
from scripts.backtest_closed_entry import START
from scripts.backtest_reactive_coverage import open_ro
from scripts.reactive_coverage_entry import STAKE, choose, delayed_book, entry_time, purchase

POLICIES = (
    "first30",
    "first60",
    "first60_cap",
    "favorite30",
    "priority30",
    "market30",
    "trend30",
    "late_favorite",
)


def market_favorite(t):
    bids, asks = (t["yes_bid"], t["no_bid"]), (t["yes_ask"], t["no_ask"])
    if any(b is None or a is None or not 0 < b <= a < 1 for b, a in zip(bids, asks, strict=True)):
        return None
    mids = [(b + a) / 2 for b, a in zip(bids, asks, strict=True)]
    if mids[0] == mids[1]:
        return None
    side = int(mids[1] > mids[0])
    return (side, asks[side], None) if mids[side] >= 0.5 and asks[side] <= 0.75 else None


def prior_direction(start, closes):
    # close key 是该分钟结束后的首秒；策略最早在开窗 30 秒以后读取。
    then, now = closes[start - 900], closes[start]
    if then == now:
        return None
    return "UP" if now > then else "DOWN"


def signal_at(policy, w, t, trend):
    if policy == "market30":
        return market_favorite(t)
    signal = choose(t, 5, w["taker_fee_rate"])
    if signal:
        side, ask, _ = signal
        bid = t["no_bid" if side else "yes_bid"]
        favor_only = (
            policy in ("favorite30", "late_favorite")
            or (policy == "priority30" and t["ts"] - w["start_epoch"] < 60)
            or (policy == "trend30" and trend != ("DOWN" if side else "UP"))
        )
        if not favor_only or (bid + ask) / 2 >= 0.50:
            return signal
    if policy == "late_favorite" and w["end_epoch"] - t["ts"] <= 120:
        return market_favorite(t)
    return None


def entry(policy, w, ticks, probes, trend=None):
    for j, t in enumerate(ticks):
        if not entry_time(5, w["end_epoch"] - t["ts"], policy.startswith("first60")):
            continue
        signal = signal_at(policy, w, t, trend)
        if signal is None:
            continue
        side, ask, p = signal
        fill = purchase(
            t,
            ticks[j + 1] if j + 1 < len(ticks) else None,
            probes.get(t["id"]) if probes is not None else None,
            probes is not None,
            side,
            ask,
            p,
            w,
            policy == "first60_cap",
        )
        if fill:
            win = (side == 0) == bool(w["up_won"])
            gross_cost = STAKE / fill["shares"]
            signal_cost = ask + polymarket_fee(ask, w["taker_fee_rate"])
            return dict(
                **fill,
                tick=t["id"],
                p=p,
                ask=ask,
                bid=t["no_bid" if side else "yes_bid"],
                cost=gross_cost,
                spot=t["spot_now"],
                won=int(win),
                net=win * fill["shares"] - STAKE,
                no_improvement=win * STAKE / max(signal_cost, gross_cost) - STAKE,
            )
    return {}


def liquidation(f, w, ticks, probes, delay):
    """以首张合格全深度买盘估算卖出整仓所得；目标时刻之后最多容许 15 秒。"""
    side = int(f["side"] == "DOWN")
    for t in ticks:
        probe = probes.get(t["id"])
        if not probe or probe["received_ts"] is None:
            continue
        if not delay <= probe["received_ts"] - f["fill"] <= delay + 15:
            continue
        book = delayed_book(t, w, side, probe)
        if book is None or float(book["timestamp"]) / 1000 < f["fill"] + delay:
            continue
        left, cash = f["shares"], 0.0
        for px, qty in sorted(
            ((float(b["price"]), float(b["size"])) for b in book["bids"]), reverse=True
        ):
            if 0 < px < 1 and qty > 0:
                take = min(qty, left)
                cash += take * (px - polymarket_fee(px, w["taker_fee_rate"]))
                left -= take
            if left < 1e-8:
                return cash - STAKE
        return None
    return None


def replay(folder):
    src, depth = (open_ro(folder / f"{s}.sqlite3") for s in ("source", "depth"))
    labels = json.loads((folder / "labels.json").read_text())
    earlier = folder / "earlier_labels.json"
    older_labels = json.loads(earlier.read_text()) if earlier.exists() else {}
    labels.update(older_labels)
    starts = dict(depth.execute("SELECT id,start FROM inception"))
    probes = {r["tick_id"]: r for r in depth.execute("SELECT * FROM probes")}
    # 截断在两份快照共有的完整排期，未回填结算的窗口不进入当天的账。
    cutoff = int(max(r["seen_ts"] for r in probes.values()) // 300) * 300
    for r in src.execute(
        """SELECT start_epoch FROM windows WHERE symbol='ETH' AND horizon_min=5
           AND start_epoch>=? AND up_won IS NULL""",
        (START,),
    ):
        cutoff = min(cutoff, r[0])
    for r in depth.execute("SELECT slug FROM eth5_paper WHERE shares IS NOT NULL AND pnl IS NULL"):
        cutoff = min(cutoff, int(r[0].rsplit("-", 1)[1]))
    windows = {
        w["start_epoch"]: w
        for w in src.execute("SELECT * FROM windows WHERE symbol='ETH' AND horizon_min=5")
    }
    bars = json.loads((folder / "ethusdt_1m.json").read_text())
    assert all(b[6] == b[0] + 59_999 for b in bars)
    assert all(b[0] - a[0] == 60_000 for a, b in zip(bars, bars[1:], strict=False))
    closes = {(b[6] + 1) // 1000: float(b[4]) for b in bars}
    rows = []
    prior = sorted(int(slug.rsplit("-", 1)[1]) for slug in older_labels)
    for start in [*prior, *range(START, cutoff, 300)]:
        # 历史区间与上一轮冻结的 150 窗相同。11:30 的采集器处于启动阶段。
        if starts[1] - 300 == start:
            continue
        w = windows[start]
        lab = labels[w["slug"]]
        assert lab["closed"] and lab["outcomes"] == ["Up", "Down"]
        assert list(map(float, lab["prices"])) == [w["up_won"], 1 - w["up_won"]]
        assert lab["tokens"] == [w["yes_token_id"], w["no_token_id"]]
        assert lab["fee"]["rate"] == w["taker_fee_rate"] and lab["fee"]["exponent"] == 1
        ticks = list(
            src.execute("SELECT * FROM market_ticks WHERE slug=? ORDER BY ts,id", (w["slug"],))
        )
        full = start >= starts[1]
        if full:
            for t in ticks:
                v = probes.get(t["id"])
                if v:
                    assert (v["slug"], v["tick_ts"]) == (t["slug"], t["ts"])
        trend = prior_direction(start, closes)
        for policy in POLICIES:
            if full and policy == "first60_cap" and start < starts[2]:
                continue
            f = entry(policy, w, ticks, probes if full else None, trend)
            if full and policy in ("first30", "first60", "first60_cap"):
                actual = depth.execute(
                    "SELECT * FROM eth5_paper WHERE policy=? AND slug=? AND shares IS NOT NULL",
                    (policy, w["slug"]),
                ).fetchall()
                assert len(actual) == int(bool(f))
                if f:
                    a = actual[0]
                    assert a["decision_ts"] < probes[f["tick"]]["request_ts"] <= a["fill_ts"]
                    assert (a["tick_id"], a["side"], a["shares"], a["p"], a["up_won"]) == (
                        f["tick"],
                        f["side"],
                        f["shares"],
                        f["p"],
                        w["up_won"],
                    )
                    assert math.isclose(a["pnl"], f["net"], abs_tol=1e-8)
            if full and f:
                for delay in (10, 30):
                    f[f"mark{delay}"] = liquidation(f, w, ticks, probes, delay)
            rows.append(
                dict(
                    start=start,
                    slug=w["slug"],
                    up_won=w["up_won"],
                    policy=policy,
                    sample="depth" if full else ("history" if start >= START else "earlier"),
                    trend=trend,
                    traded=int(bool(f)),
                    **f,
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(folder / "eth5_paired.csv", index=False)
    print(
        df.groupby(["sample", "policy"])
        .agg(
            windows=("slug", "size"),
            trades=("traded", "sum"),
            net=("net", "sum"),
            no_improvement=("no_improvement", "sum"),
        )
        .round(2)
    )
    src.close()
    depth.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    replay(parser.parse_args().folder)
