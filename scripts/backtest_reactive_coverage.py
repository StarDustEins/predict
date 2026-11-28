"""Replay fixed $10 Taker policies on every scheduled BTC/ETH 15m and ETH 5m window."""

import argparse
import json
import math
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import pandas as pd

from predict.strategies.reactive_inplay import polymarket_fee
from scripts.backtest_closed_entry import SPLIT, START
from scripts.reactive_coverage_entry import STAKE, choose, delayed_book, entry_time, purchase
from scripts.reactive_paper_service import _evaluate_dyn_exit


def open_ro(path):
    con = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def ledger(window, orders, keep):
    result = []
    for seq, t in enumerate(orders, 1):
        if not (
            t["settled"]
            and t["fill_cost_usd"] == STAKE
            and t["up_won"] == window["up_won"]
            and window["start_epoch"] <= t["trigger_ts"] <= t["fill_ts"] < window["end_epoch"]
            and t["fill_ts"] - t["trigger_ts"] >= 1.19
        ):
            raise ValueError(f"Invalid receipt {t['id']}")
        shares = t["fill_shares"]
        px = t["fill_px_1200ms"]
        fee = window["taker_fee_rate"]
        if not math.isclose(shares * (px + polymarket_fee(px, fee)), STAKE):
            raise ValueError("Incomplete fill")
        exited = bool(t["exit_triggered"])
        hold = shares * ((t["side"] == "UP") == bool(t["up_won"])) - STAKE
        net = hold
        if exited:
            bid = t["exit_px_1200ms"]
            net = shares * (bid - polymarket_fee(bid, fee)) - STAKE
            if not math.isclose(net, t["exit_pnl_usd"], abs_tol=1e-6):
                raise ValueError("Incomplete exit")
        if not math.isclose(hold, t["hold_pnl_usd"], abs_tol=1e-6):
            raise ValueError("Invalid payout")
        # 入场时就能判断是否还有重入机会，不使用事后才知道的退出成交时间。
        keep_position = (
            keep
            and exited
            and t["exit_reason"] == "止盈"
            and (seq == 2 or t["fill_ts"] + 90 > window["end_epoch"] - 240)
        )
        exited = exited and not keep_position
        net = net if exited else hold
        result.append(
            dict(
                side=t["side"],
                signal=t["trigger_ts"],
                fill=t["fill_ts"],
                end=t["exit_ts"] if exited else window["end_epoch"],
                net=net,
                model_ev=t["p_model_entry"] * shares - STAKE,
                stress=net - 0.01 * shares * (1 + int(exited)),
            )
        )
    if any(a["end"] > b["signal"] for a, b in zip(result, result[1:], strict=False)):
        raise ValueError("Overlapping baseline positions")
    return result


def extra_trade(w, quotes, occupied, probes, first_minute_closed=False, symmetric_slip=False):
    horizon = w["horizon_min"]
    for j, t in enumerate(quotes):
        if not entry_time(horizon, w["end_epoch"] - t["ts"], first_minute_closed):
            continue
        if any(r["signal"] <= t["ts"] < r["end"] for r in occupied):
            continue
        signal = choose(t, horizon, w["taker_fee_rate"])
        if signal:
            following = quotes[j + 1] if j + 1 < len(quotes) else None
            probe = probes.get(t["id"]) if probes is not None else None
            trade = purchase(t, following, probe, probes is not None, *signal, w, symmetric_slip)
            if trade:
                if any(r["signal"] < trade["end"] and r["end"] > trade["signal"] for r in occupied):
                    raise ValueError("Extra position overlaps a baseline order")
                won = (trade["side"] == "UP") == bool(w["up_won"])
                net = trade["shares"] * won - STAKE
                return [{**trade, "net": net, "stress": net - 0.01 * trade["shares"]}]
    return []


def dynamic_eth5(w, quotes, fills, probes):
    if not fills:
        return []
    f = fills[0]
    i = int(f["side"] == "DOWN")
    bid_col, ask_col = ("no_bid", "no_ask") if i else ("yes_bid", "yes_ask")
    shares, fee = f["shares"], w["taker_fee_rate"]
    reason, last = None, 0
    for j, t in enumerate(quotes):
        ts, bid, ask = t["ts"], t[bid_col], t[ask_col]
        if ts <= f["fill"] or not (bid and ask and 0 < bid <= ask < 1):
            reason = None
            continue
        current = _evaluate_dyn_exit(
            horizon_min=5,
            held_s=ts - f["fill"],
            secs_left=w["end_epoch"] - ts,
            cost_px=STAKE / shares,
            net_bid=bid - polymarket_fee(bid, fee),
            p_side=1 - t["p_model"] if i else t["p_model"],
            side_d_slp=(-1 if i else 1) * t["eth_d_slope_5s"],
        )
        confirmed = current is not None and current == reason and ts - last <= 15
        reason, last = current, ts
        if not confirmed:
            continue
        reason = None
        if probes is None:
            if j + 1 == len(quotes):
                continue
            q = quotes[j + 1]
            px, a, end = q[bid_col], q[ask_col], q["ts"]
            if not (
                1.2 <= end - ts <= 15 and px and a and 0 < px <= a < 1 and end < w["end_epoch"]
            ):
                continue
            cash = shares * (px - polymarket_fee(px, fee))
        else:
            probe = probes.get(t["id"])
            book = delayed_book(t, w, i, probe)
            if not book or shares < float(book["min_order_size"]):
                continue
            cash, remaining = 0.0, shares
            for px, size in sorted(
                ((float(b["price"]), float(b["size"])) for b in book["bids"]), reverse=True
            ):
                if 0 < px < 1 and size > 0:
                    take = min(remaining, size)
                    cash += take * (px - polymarket_fee(px, fee))
                    remaining -= take
            if remaining > 1e-8:
                continue
            end = probe["received_ts"]
        net = cash - STAKE
        return [{**f, "end": end, "net": net, "stress": net - 0.02 * shares}]
    return fills


def replay(db, labels, output, depth=None):
    probes = None
    start = START
    if depth:
        with closing(open_ro(depth)) as con:
            probes = {p["tick_id"]: p for p in con.execute("SELECT * FROM probes")}
        start = (int(min(p["seen_ts"] for p in probes.values())) // 900 + 1) * 900
    with closing(open_ro(db)) as con:
        wins = list(
            con.execute("SELECT * FROM windows WHERE start_epoch>=? ORDER BY start_epoch", (start,))
        )
        ticks, orders = defaultdict(list), defaultdict(list)
        for row in con.execute("SELECT * FROM market_ticks WHERE ts>=? ORDER BY ts,id", (start,)):
            ticks[row["slug"]].append(row)
        for row in con.execute(
            """SELECT * FROM taker_trades WHERE run_tag IN ('v3.2','v3.3')
                               AND trigger_ts>=? ORDER BY trigger_ts,id""",
            (start,),
        ):
            orders[row["slug"]].append(row)
    # 只看两币 15m 的共同已结算区间；其中所有已排期的 5m/15m 空窗都进入分母。
    ends = [
        max(
            (
                w["end_epoch"]
                for w in wins
                if w["up_won"] is not None and w["symbol"] == s and w["horizon_min"] == 15
            ),
            default=start,
        )
        for s in ("BTC", "ETH")
    ]
    end = min(ends)
    metadata = json.loads(labels.read_text())
    summaries, trades = [], []
    for w in wins:
        slug = w["slug"]
        if w["end_epoch"] > end:
            continue
        d = metadata[slug]
        if (
            not d["closed"]
            or d["outcomes"] != ["Up", "Down"]
            or list(map(int, d["prices"])) != [w["up_won"], 1 - w["up_won"]]
            or d["tokens"] != [w["yes_token_id"], w["no_token_id"]]
            or d["fee"]["rate"] != w["taker_fee_rate"]
            or d["fee"]["exponent"] != 1
        ):
            raise ValueError(f"Unverified outcome or fee {slug}")
        raw = ticks[slug]
        if depth and any(
            p["slug"] != slug or p["tick_ts"] != t["ts"]
            for t in raw
            if (p := probes.get(t["id"])) is not None
        ):
            raise ValueError("Probe/source mismatch")
        if w["horizon_min"] == 15:
            base = ledger(w, orders[slug], False)
            runner = ledger(w, orders[slug], True)
            tail = extra_trade(w, raw, base, probes)
            policies = {
                "baseline": base,
                "terminal_hold": runner,
                "tail_increment": tail,
                "baseline_plus_tail": base + tail,
            }
        else:
            later = extra_trade(w, raw, [], probes, first_minute_closed=True)
            policies = {
                "eth5_increment": extra_trade(w, raw, [], probes),
                "eth5_after_minute": later,
                "eth5_after_minute_dyn": dynamic_eth5(w, raw, later, probes),
                "eth5_two_sided_cap": extra_trade(
                    w, raw, [], probes, first_minute_closed=True, symmetric_slip=True
                ),
            }
        for name, fills in policies.items():
            key = dict(
                policy=name,
                slug=slug,
                symbol=w["symbol"],
                start=w["start_epoch"],
                period="early" if w["start_epoch"] < SPLIT else "late",
            )
            sums = {c: sum(f[c] for f in fills) for c in ("model_ev", "net", "stress")}
            summaries.append({**key, "observed": int(bool(raw)), "fills": len(fills), **sums})
            trades.extend({**key, **f} for f in fills)
    df = pd.DataFrame(summaries)
    if not len(df):
        raise ValueError("No complete common interval")
    for name, size in (("baseline", 2), ("eth5_increment", 3)):
        if len(df[df.policy == name]) != (end - start) // 900 * size:
            raise ValueError(
                "Missing scheduled market: investigate the gap before reporting coverage"
            )
    output.mkdir(parents=True, exist_ok=True)
    df.to_csv(output / "windows.csv", index=False)
    pd.DataFrame(trades).to_csv(output / "trades.csv", index=False)
    grouped = df.assign(active=df.fills.gt(0)).groupby(["period", "policy"])
    print(
        grouped.agg(
            windows=("slug", "size"),
            active=("active", "sum"),
            fills=("fills", "sum"),
            net=("net", "sum"),
            model_ev=("model_ev", "sum"),
            stress=("stress", "sum"),
        ).round(2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--depth", type=Path)
    args = parser.parse_args()
    replay(args.db, args.labels, args.output, args.depth)
