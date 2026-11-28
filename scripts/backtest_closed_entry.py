"""Paired BTC/ETH 15m replay of closed-minute Taker entry models on captured quotes."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sqlite3
from bisect import bisect_right
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from predict.strategies.reactive_inplay import load_reactive_bundle, polymarket_fee
from scripts.reactive_paper_service import (
    BJT_TZ,
    ReactivePaperService,
    _calibrate_live_prob,
    _evaluate_dyn_exit,
    closed_taker_probability,
    taker_entry_signal,
    taker_threshold,
)

START = 1795791600  # v3.2 首个完整 15m 窗
SPLIT = 1795825800  # v3.3 首个完整 15m 窗
MODES = ("rolling", "closed", "closed_mid")


def read_anchors(path):
    events = defaultdict(list)
    pattern = re.compile(
        r"((?:btc|eth)-updown-15m-\d+).*?(?:open=|open -> (?:Gamma priceToBeat )?)([\d.]+)"
    )
    for line in path.read_text().splitlines():
        match = pattern.search(line)
        if match:
            # 日志只有整秒精度，下一秒才放行该锚点。
            second = datetime.strptime(line[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=BJT_TZ)
            events[match[1]].append((int(second.timestamp()), float(match[2])))
    return events


def minute_frames(path):
    raw = json.loads(gzip.decompress(path.read_bytes()))
    frames = {}
    for symbol in ("BTC", "ETH"):
        legs = []
        for market in ("spot", "perp"):
            values = raw[f"{symbol}_{market}"]
            idx = np.array([int(r[0]) // 1000 for r in values])
            if not np.all(np.diff(idx) == 60) or any(r[6] != r[0] + 59999 for r in values):
                raise ValueError(f"{symbol} {market}: incomplete minutes")
            frame = pd.DataFrame(
                [[float(r[i]) for i in (1, 2, 3, 4, 5, 9)] for r in values],
                index=idx,
                columns="open high low close volume taker_buy_base".split(),
            )
            legs.append(frame if market == "spot" else frame.add_prefix("p_"))
        frames[symbol] = pd.concat(legs, axis=1)
    if not frames["BTC"].index.equals(frames["ETH"].index) or any(
        f.isna().any().any() for f in frames.values()
    ):
        raise ValueError("Four Binance input clocks must align")
    return frames


def score_ticks(ticks, inputs, models):
    frames = minute_frames(inputs / "bars.json.gz")
    seconds = json.loads(gzip.decompress((inputs / "seconds.json.gz").read_bytes()))
    anchors = read_anchors(inputs / "anchors.log")
    scores = {}
    # 每分钟只算一次，用与服务相同的 499 根历史。删掉未来的行应给出相同的结果。
    for minute in sorted(set(ticks.ts.astype(int) // 60 * 60)):
        hist = {s: f.loc[minute - 499 * 60 : minute - 60] for s, f in frames.items()}
        if any(len(f) != 499 for f in hist.values()):
            raise ValueError(f"Insufficient warmup at {minute}")
        bv, ba, ev, ea = ReactivePaperService._compute_pair_features(hist["BTC"], hist["ETH"])
        scores[minute] = {"BTC": (bv[-1], ba[-1]), "ETH": (ev[-1], ea[-1])}
    result = []
    for symbol, group in ticks.groupby("symbol"):
        bundle = load_reactive_bundle(models, symbol, 15)
        prices = pd.DataFrame(seconds[symbol], columns=["ts", "close"]).set_index("ts").close
        if not np.all(np.diff(prices.index) == 1):
            raise ValueError(f"{symbol}: incomplete Binance seconds")
        ret3 = (prices / prices.shift(3) - 1) * 10000
        ema = prices.ewm(span=5, adjust=False).mean()
        sig = np.log(prices / prices.shift()).rolling(300).std().clip(lower=1e-6)
        # 两个斜率共用当前 300 秒波动率，与服务保持一致。
        dv = np.log(ema / ema.shift())
        slope = ((dv / sig).clip(-6, 6) - (dv.shift(3) / sig).clip(-6, 6)).clip(-6, 6)
        for row in group.itertuples():
            sec = int(row.ts)
            # 只读取上一秒已收盘的数据，不能用当前秒未来的最终成交。
            move = ret3.at[sec - 1]
            ds = slope.at[sec - 1] if symbol == "BTC" else row.eth_d_slope_5s
            history = anchors.get(row.slug, [])
            i = bisect_right(history, (sec, math.inf)) - 1
            fair = math.nan
            if i >= 0 and history[i][0] < sec and history[i][1] > 0 and row.secs_to_end >= 60:
                v, a = scores[sec // 60 * 60][symbol]
                _, fair = closed_taker_probability(
                    bundle, v, a, row.spot_now, history[i][1], max(row.secs_to_end - 40, 20)
                )
            result.append(
                (
                    row.id,
                    _calibrate_live_prob(row.p_model, 15),
                    fair,
                    (fair + row.mid_yes) / 2,
                    move,
                    ds,
                )
            )
    return ticks.merge(
        pd.DataFrame(result, columns=["id", *MODES, "ret3", "slope"]),
        on="id",
        validate="one_to_one",
    ).sort_values(["ts", "id"])


def side_prob(p, side):
    return p if side == "UP" else 1 - p


def trade_row(side, ts, shares, cash, exit_ts, exit_px, fee, outcome):
    hold = shares * ((side == "UP") == bool(outcome)) - cash
    net = hold if exit_px is None else shares * (exit_px - polymarket_fee(exit_px, fee)) - cash
    return dict(
        side=side,
        fill_ts=ts,
        exit_ts=exit_ts,
        shares=shares,
        cost=cash,
        hold=hold,
        net=net,
        stress=net - 0.01 * shares * (1 + int(exit_px is not None)),
    )


def replay_window(rows, mode, outcome):
    trades = []
    position = pending = streak = None
    last_close = last_ts = 0.0
    stopped = False
    for r in rows:
        ts, left, fee = r.ts, r.secs_to_end, r.taker_fee_rate
        prob = getattr(r, mode)
        if ts - last_ts > 15:
            pending = streak = None
        last_ts = ts
        if pending:
            action, side, signal_px, signal_ts = pending
            if ts - signal_ts < 1.2:
                continue
            pending = None
            if action == "entry":
                px = r.yes_ask if side == "UP" else r.no_ask
                unit = px + polymarket_fee(px, fee)
                if (
                    0.22 <= px <= 0.78
                    and px - signal_px <= 0.0105
                    and np.isfinite(r.closed)
                    and side_prob(prob, side) - unit >= 0.008
                ):
                    position = (side, ts, 10 / unit, 10.0)
            else:
                px = r.yes_bid if side == "UP" else r.no_bid
                if 0 < px < 1:
                    trades.append(trade_row(*position, ts, px, fee, outcome))
                    position, last_close, stopped = None, ts, action == "止损"
            continue
        if position:
            side, entered, shares, cost = position
            bid = r.yes_bid if side == "UP" else r.no_bid
            reason = (
                None
                if not (0 < bid < 1)
                else _evaluate_dyn_exit(
                    horizon_min=15,
                    held_s=ts - entered,
                    secs_left=left,
                    cost_px=cost / shares,
                    net_bid=bid - polymarket_fee(bid, fee),
                    p_side=side_prob(r.p_model, side),
                    side_d_slp=r.slope if side == "UP" else -r.slope,
                )
            )
            if reason and streak == reason:
                pending, streak = (reason, side, bid, ts), None
            else:
                streak = reason
            continue
        n = len(trades)
        if (
            stopped
            or n >= 2
            or not (60 <= left <= 870)
            or (n and left < 240)
            or ts - last_close < 90
            or not np.isfinite(r.closed)
            or not np.isfinite(r.yes_ask + r.no_ask)
        ):
            streak = None
            continue
        signal = taker_entry_signal(
            prob, r.yes_ask, r.no_ask, fee, taker_threshold(r.symbol, n > 0), r.ret3
        )
        if signal is None:
            streak = None
            continue
        side, px, _ = signal
        if streak == side:
            pending, streak = ("entry", side, px, ts), None
        else:
            streak = side
    if position:
        trades.append(trade_row(*position, None, None, fee, outcome))
    return trades


def receipt_check(group, receipts):
    """同一笔已有纸成交的条件复核。剔除成交后的重新触发机会另由全窗回放处理。"""
    out = []
    times = group.ts.to_numpy()
    for seq, t in enumerate(receipts.itertuples()):
        if t.fill_cost_usd != 10 or not 1.19 <= t.fill_ts - t.trigger_ts:
            raise ValueError(f"Unexpected stake or delay: {t.id}")
        # ts 是循环开始时间。留出计算延迟，避免同循环尚未发布的快照。
        indices = times.searchsorted(np.array([t.trigger_ts, t.fill_ts]) - 1.2, side="right") - 1
        if min(indices) < 0:
            continue
        q, f = (group.iloc[i] for i in indices)
        if (
            t.trigger_ts - q.ts > 15
            or t.fill_ts - f.ts > 15
            or not np.isfinite(q.closed + f.closed)
        ):
            continue
        fee = q.taker_fee_rate
        trade = trade_row(
            t.side,
            t.fill_ts,
            t.fill_shares,
            t.fill_cost_usd,
            t.exit_ts,
            t.exit_px_1200ms if t.exit_triggered else None,
            fee,
            t.up_won,
        )
        net = t.exit_pnl_usd if t.exit_triggered else t.hold_pnl_usd
        if not np.isclose(trade["net"], net, rtol=0, atol=1e-6):
            raise ValueError(f"Receipt mismatch: {t.id}")
        out.append(("recorded", trade))
        for mode in MODES:
            entry_edge = side_prob(q[mode], t.side) - t.ask_t0 - polymarket_fee(t.ask_t0, fee)
            fill_edge = side_prob(f[mode], t.side) - t.fill_cost_usd / t.fill_shares
            if entry_edge >= taker_threshold(t.symbol, seq > 0) and fill_edge >= 0.008:
                out.append((mode, trade))
    return out


def main():
    print(
        "警告: 这里用交易所事后 K 线重算特征，不是 macmini 当时收到的序列。"
        "因果回放用 scripts/live_series.py --sync-ssh macmini。",
        flush=True,
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path)
    parser.add_argument("inputs", type=Path, help="bars.json.gz, seconds.json.gz, anchors.log")
    parser.add_argument("--models", type=Path, default=Path("data/reactive_models"))
    args = parser.parse_args()
    with sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True) as con:
        ticks = pd.read_sql_query(
            """SELECT m.*,w.start_epoch,w.up_won,w.taker_fee_rate
            FROM market_ticks m JOIN windows w USING(slug) WHERE m.horizon_min=15
            AND w.start_epoch>=? AND w.up_won IS NOT NULL ORDER BY m.ts""",
            con,
            params=[START],
        )
        receipts = pd.read_sql_query(
            """SELECT * FROM taker_trades WHERE settled=1 AND
            run_tag IN ('v3.2','v3.3') ORDER BY fill_ts,id""",
            con,
        )
    ticks = score_ticks(ticks, args.inputs, args.models)
    ledger = []
    windows = []
    for slug, g in ticks.groupby("slug"):
        rows = list(g.itertuples())
        w = rows[0]
        for source, modes in (("quotes", MODES), ("receipts", ("recorded", *MODES))):
            filtered = (
                receipt_check(g, receipts[receipts.slug == slug]) if source == "receipts" else []
            )
            for mode in modes:
                trades = (
                    replay_window(rows, mode, w.up_won)
                    if source == "quotes"
                    else [t for model, t in filtered if model == mode]
                )
                base = dict(
                    source=source,
                    mode=mode,
                    slug=slug,
                    symbol=w.symbol,
                    start=w.start_epoch,
                    period="early" if w.start_epoch < SPLIT else "late",
                )
                ledger.extend({**base, **t} for t in trades)
                windows.append(
                    {
                        **base,
                        "fills": len(trades),
                        **{k: sum(t[k] for t in trades) for k in ("cost", "hold", "net", "stress")},
                    }
                )
    df = pd.DataFrame(windows)
    df.to_csv(args.inputs / "windows.csv", index=False)
    pd.DataFrame(ledger).to_csv(args.inputs / "trades.csv", index=False)
    print(
        df.groupby(["source", "period", "symbol", "mode"])[["fills", "cost", "net", "stress"]]
        .sum()
        .round(2)
    )
    totals = []
    for (source, period), group in df.groupby(["source", "period"]):
        by_time = group.pivot_table(index="start", columns="mode", values="net", aggfunc="sum")
        baseline = "recorded" if source == "receipts" else "rolling"
        for mode in MODES:
            # 同时开盘的 BTC/ETH 放进同一小时块，零收益窗口也参加配对。
            delta = by_time[mode] - by_time[baseline]
            blocks = delta.groupby(delta.index // 3600).agg(["sum", "count"]).to_numpy()
            draw = np.random.default_rng(20261128).integers(len(blocks), size=(10000, len(blocks)))
            samples = blocks[draw].sum(axis=1)
            lo, hi = np.quantile(samples[:, 0] / samples[:, 1], [0.025, 0.975])
            equity = np.r_[0, by_time[mode].cumsum()]
            totals.append(
                dict(
                    source=source,
                    period=period,
                    mode=mode,
                    times=len(delta),
                    hours=len(blocks),
                    net=by_time[mode].sum(),
                    delta=delta.sum(),
                    delta_per_time=delta.mean(),
                    lo=lo,
                    hi=hi,
                    trim3=by_time[mode].sum() - by_time[mode].nlargest(3).sum(),
                    drawdown=(np.maximum.accumulate(equity) - equity).max(),
                )
            )
    paired = pd.DataFrame(totals)
    paired.to_csv(args.inputs / "paired.csv", index=False)
    print(paired.round(2).to_string(index=False))
    print(
        "windows",
        ticks.groupby("symbol").slug.nunique().to_dict(),
        "recorded",
        len(receipts),
        "matched",
        df[df["mode"] == "recorded"].fills.sum(),
    )


if __name__ == "__main__":
    main()
