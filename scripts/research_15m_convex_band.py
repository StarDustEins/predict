"""复现 2026-12-09 BTC 15m Convex 放宽触发价的报价筛查（不撮合、不计算 PnL）。

Usage: uv run python scripts/research_15m_convex_band.py SNAPSHOT.sqlite3 OFFICIAL.csv

使用快照内已结算且有官方标签的窗口。每窗取首个合格报价，方向与官方结果核对。
显示数量门槛取研究配置的 10 股。报价为约 1 Hz，10 秒动量允许历史采样落后至多 3 秒。
存档 fair 可能沿用上个算值。另以同刻 spot/open/sigma 重算作为敏感性检查。
无法重建逐笔 spot 新鲜度、VR/ER、排队或重试。次秒盘口只测可见性，不代表实际到达。
"""

import argparse
import csv
import json
import math
import os
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from pathlib import Path

import psycopg

from poly_mm.db import connect as pg_connect
from poly_mm.db import resolve_dsn
from poly_mm.har_mr_1h import effective_taker_ask
from poly_mm.intel import student_t_cdf_df12

STRATEGY = "POLY-LIVE-CREV15M"
CEILINGS = (0.45, 0.495)
DEFAULT_DSN = os.environ.get("PREDICT_SNAPSHOT_DSN") or resolve_dsn(None)


EPS = 1e-9


def screen(tape, winners, submits, *, recompute):
    selected = {ceiling: {} for ceiling in CEILINGS}
    windows = defaultdict(set)
    grid = Counter()
    observations = 0
    for cid, rows in tape.items():
        times = [r["ts_ms"] for r in rows]
        for i, r in enumerate(rows):
            if not 135 <= r["t_rel"] < 765:
                continue
            if not all((r[k] or 0) > 0 for k in ("up_ask", "up_bid", "dn_ask", "dn_bid")):
                continue
            if abs(r["up_bid"] + r["dn_ask"] - 1) >= 0.015:
                continue
            p_up = r["p_fair_up"]
            if recompute:
                p_up = None
                if all((r[k] or 0) > 0 for k in ("btc_mid", "spot_open", "sigma_1m_bps")):
                    distance = math.log(r["btc_mid"] / r["spot_open"]) * 1e4
                    sigma = r["sigma_1m_bps"] * math.sqrt((900 - r["t_rel"]) / 60)
                    p_up = student_t_cdf_df12(distance / sigma)
            past = bisect_right(times, times[i] - 10_000, 0, i) - 1
            impulse = None
            if past >= 0 and times[i] - times[past] <= 13_000:
                old, current = rows[past]["btc_mid"], r["btc_mid"]
                if (old or 0) > 0 and (current or 0) > 0:
                    impulse = math.log(current / old) * 1e4

            for side, prefix, sign in (("Up", "up_", 1), ("Down", "dn_", -1)):
                ask, bid = r[prefix + "ask"], r[prefix + "bid"]
                if not 0.18 <= ask <= CEILINGS[1] or ask - bid > 0.04 + EPS:
                    continue
                if (r[prefix + "ask_sz"] or 0) < 10:
                    continue
                new_band = ask > CEILINGS[0]
                if new_band:
                    grid[ask] += 1
                    windows["book"].add(cid)
                if p_up is None:
                    continue
                p_side = p_up if side == "Up" else 1 - p_up
                if p_side - effective_taker_ask(ask, 0.05) < 0.06 - EPS:
                    continue
                if new_band:
                    windows["book_ev"].add(cid)
                if impulse is None or sign * impulse < 3.5 - EPS:
                    continue
                if new_band:
                    windows["book_ev_impulse"].add(cid)
                    observations += 1
                for ceiling, trades in selected.items():
                    if ask <= ceiling:
                        trades.setdefault(cid, (i, side, prefix, ask, p_side))

    baseline, wider = selected.values()
    differences = []
    for cid, signal in wider.items():
        if baseline.get(cid) == signal:
            continue
        i, side, prefix, ask, p_side = signal
        rows = tape[cid]
        ts = rows[i]["ts_ms"]
        # 用 2¢ 最大滑点与生产同样的 3¢ 剩余净 EV 条件，检查次秒快照。
        cap = max(
            round(ask + j / 100, 2)
            for j in range(3)
            if effective_taker_ask(ask + j / 100, 0.05) <= p_side - 0.03 + EPS
        )
        arrival = bisect_left([r["ts_ms"] for r in rows], ts + 1_000, i + 1)
        later = (
            rows[arrival] if arrival < len(rows) and rows[arrival]["ts_ms"] - ts <= 2_500 else {}
        )
        differences.append(
            dict(
                market=cid,
                time_ms=ts,
                side=side,
                original_side=baseline[cid][1] if cid in baseline else None,
                official=winners[cid],
                ask=ask,
                cap=cap,
                real_baseline_submits=submits[cid],
                next_ask=later[prefix + "ask"] if later else None,
                next_ask_shares=later[prefix + "ask_sz"] if later else None,
                next_delay_ms=later["ts_ms"] - ts if later else None,
            )
        )
    return dict(
        new_band_side_quotes_by_price=dict(sorted(grid.items())),
        new_band_windows={k: len(v) for k, v in windows.items()},
        new_band_eligible_side_quotes=observations,
        first_signals={
            c: dict(windows=len(s), correct=sum(v[1] == winners[k] for k, v in s.items()))
            for c, s in selected.items()
        },
        differences=sorted(differences, key=lambda d: d["time_ms"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dsn",
        nargs="?",
        default=None,
        help="Ledger DSN (default: PREDICT_SNAPSHOT_DSN / POLY_MM_PG_DSN / local dev PG)",
    )
    parser.add_argument("official_csv", type=Path)
    args = parser.parse_args()
    with args.official_csv.open(newline="") as f:
        official = {
            r["condition_id"]: r["winner"]
            for r in csv.DictReader(f)
            if r["interval_mins"] == "15" and r["winner"] in {"Up", "Down"}
        }
    db = pg_connect(resolve_dsn(args.dsn or DEFAULT_DSN))
    db.row_factory = psycopg.rows.dict_row
    try:
        settled = {
            r["condition_id"]
            for r in db.execute(
                "SELECT condition_id FROM window_results WHERE strategy_id=%s", (STRATEGY,)
            )
        }
        submits = Counter(
            dict(
                db.execute(
                    "SELECT condition_id,COUNT(*) FROM order_events WHERE strategy_id=%s AND "
                    "event_type='SUBMIT_TAKER' GROUP BY condition_id",
                    (STRATEGY,),
                )
            )
        )
        tape = defaultdict(list)
        taped = set()
        for r in db.execute(
            "SELECT * FROM market_tape WHERE strategy_id=%s ORDER BY window_start_sec,ts_ms,id",
            (STRATEGY,),
        ):
            cid = r["condition_id"]
            taped.add(cid)
            if cid in official and cid in settled:
                tape[cid].append(r)
    finally:
        db.close()
    print(
        json.dumps(
            dict(
                taped_windows=len(taped),
                settled_windows=len(settled),
                officially_matched_settled_windows=len(tape),
                rows=sum(map(len, tape.values())),
                stored_fair=screen(tape, official, submits, recompute=False),
                recomputed_fair=screen(tape, official, submits, recompute=True),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
