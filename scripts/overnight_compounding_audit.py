#!/usr/bin/env python3
"""Overnight BTC 5m v5-Chop empirical audit, realistic-latency ablation & Monte Carlo compounding.

Analyzes:
1. Full live SQLite snapshot (legacy 161 BTC 5m windows, 24 POLY-MM-BTC5M windows,
   sibling Sniper-15m/1h windows, 5,345 market_tape rows, and 742 order_events).
2. De-skewed realistic-latency OOS replay on 201 recorded BTC 5m windows under observed
   GCP->CLOB cancel latencies (p50=1s and p75=2s) for both STRICT ask-cross and BID-CLEAR.
3. 5,000-path bootstrap Monte Carlo compounding simulation (24h & 72h from $65 bankroll)
   calling production ``BankrollTracker`` + ``compute_dynamic_sizing`` with explicit
   adverse-fill penalties across Baseline and Candidates A / B / B2 / C.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import psycopg

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from poly_mm.config import StrategyParams, load_params  # noqa: E402
from poly_mm.db import connect as pg_connect  # noqa: E402
from poly_mm.db import resolve_dsn  # noqa: E402
from poly_mm.sizing import BankrollTracker, compute_dynamic_sizing  # noqa: E402

BJ_TZ = timezone(timedelta(hours=8))
DEFAULT_SNAPSHOT_DSN = os.environ.get("PREDICT_SNAPSHOT_DSN") or resolve_dsn(None)
DEFAULT_CANARY_CFG = REPO_ROOT / "config/research/btc_5m_v5_live_canary.json"


@dataclass(frozen=True, slots=True)
class LiveTradeRecord:
    strategy_id: str
    condition_id: str
    settled_at_bj: str
    winner: str
    first_px: float
    build_vwap: float
    build_qty: float
    first_adv: int
    any_adv: int
    t_rel: float
    utc_hr: int
    bj_hr: int
    net_pnl: float
    total_cost: float
    total_fees: float
    win: int
    first_won: int
    sl_bucket: str
    sl_marginal_pnl: float
    hard_sl_marginal_pnl: float
    soft_sl_marginal_pnl: float
    sl_fills_won: int
    sl_fills_lost: int


@dataclass(frozen=True, slots=True)
class CandidateSpec:
    name: str
    short_label: str
    v5_budget_usdc: float
    sniper15_budget_usdc: float
    sniper60_budget_usdc: float
    params: StrategyParams
    trade_prob_per_5m: float
    adverse_rate_base: float
    oos_per_share_pnls: tuple[float, ...]
    oos_clean_per_share: tuple[float, ...]
    oos_adv_per_share: tuple[float, ...]


def _quantile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = max(0, min(len(s) - 1, int(round(q * (len(s) - 1)))))
    return s[idx]


def _pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mx = statistics.mean(xs)
    my = statistics.mean(ys)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    return cov / math.sqrt(vx * vy) if vx > 0.0 and vy > 0.0 else 0.0


def _px_bucket(px: float) -> str:
    if px < 0.53:
        return "<0.53"
    if px < 0.60:
        return "0.53-0.60"
    if px < 0.68:
        return "0.60-0.68"
    if px < 0.75:
        return "0.68-0.75"
    if px <= 0.82:
        return "0.75-0.82"
    return ">0.82"


def _session_name(utc_hr: int) -> str:
    bj_hr = (utc_hr + 8) % 24
    if 8 <= bj_hr <= 20:
        return "Day (08-20 BJ)"
    if bj_hr in (21, 22, 23, 0):
        return "Night (21-00 BJ)"
    return "Late (01-07 BJ)"


def _print_slice_table(title: str, groups: list[tuple[str, list[LiveTradeRecord]]]) -> None:
    print(f"\n--- {title} ---")
    hdr = (
        f"{'Slice':<22} | {'N':>3} {'W/L':>7} {'WR%':>5} {'1stW%':>6} {'AvgPx':>5} | "
        f"{'PnL':>8} {'EV/trd':>7} {'ROI%':>7} {'PnL/sh':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    for label, grp in groups:
        n = len(grp)
        if n == 0:
            continue
        wins = sum(r.win for r in grp)
        losses = n - wins
        fw = sum(r.first_won for r in grp)
        avg_px = statistics.mean(r.build_vwap for r in grp)
        pnl = sum(r.net_pnl for r in grp)
        cost = sum(r.total_cost for r in grp)
        tot_sh = sum(r.build_qty for r in grp)
        roi = (100.0 * pnl / cost) if cost > 0.0 else 0.0
        ev = pnl / n
        pnl_sh = (pnl / tot_sh) if tot_sh > 0.0 else 0.0
        print(
            f"{label:<22} | {n:3d} {f'{wins}/{losses}':>7} {100.0 * wins / n:5.1f} "
            f"{100.0 * fw / n:5.1f}% {avg_px:5.3f} | "
            f"{pnl:+8.2f} {ev:+7.3f} {roi:+6.2f}% {pnl_sh:+7.4f}"
        )


def audit_live_snapshot(
    dsn: str | None,
) -> tuple[list[LiveTradeRecord], list[float], list[float], dict[str, Any]]:
    """Run full empirical audit on the live snapshot ledger and return trade pools."""
    conn = pg_connect(resolve_dsn(dsn))
    conn.row_factory = psycopg.rows.dict_row
    try:
        print("=" * 96)
        print(f"SECTION 1: FULL EMPIRICAL AUDIT OF LIVE SNAPSHOT ({resolve_dsn(dsn)})")
        print("=" * 96)

        # 1A. Strategy-level overview
        print("\n--- 1A. Strategy Summary (window_results, mode='LIVE') ---")
        hdr = (
            f"{'Strategy':<20} {'Int':>4} | {'Win':>3} {'Trd':>3} {'W/L':>7} {'WR%':>5} | "
            f"{'PnL':>8} {'Cost':>8} {'Fees':>6} {'ROI%':>7} | {'Mk/Tk':>7} {'Flp':>3}"
        )
        print(hdr)
        print("-" * len(hdr))
        for r in conn.execute(
            """
            SELECT strategy_id, interval_mins,
                   COUNT(*) n,
                   SUM(CASE WHEN total_cost > 0 THEN 1 ELSE 0 END) trd,
                   SUM(CASE WHEN total_cost > 0 AND net_pnl > 1e-6 THEN 1 ELSE 0 END) w,
                   SUM(CASE WHEN total_cost > 0 AND net_pnl < -1e-6 THEN 1 ELSE 0 END) l,
                   SUM(net_pnl) pnl, SUM(total_cost) cost, SUM(total_fees) fees,
                   SUM(maker_fills) mk, SUM(taker_fills) tk, SUM(flips) flp
            FROM window_results
            WHERE mode = 'LIVE'
            GROUP BY strategy_id, interval_mins
            ORDER BY interval_mins, strategy_id
            """
        ):
            sid = str(r["strategy_id"]) or "LEGACY"
            trd = int(r["trd"])
            w = int(r["w"])
            l_cnt = int(r["l"])
            pnl = float(r["pnl"])
            cost = float(r["cost"])
            wr = (100.0 * w / trd) if trd else 0.0
            roi = (100.0 * pnl / cost) if cost > 0.0 else 0.0
            mk_tk = f"{int(r['mk'])}/{int(r['tk'])}"
            print(
                f"{sid:<20} {int(r['interval_mins']):3d}m | {int(r['n']):3d} {trd:3d} "
                f"{f'{w}/{l_cnt}':>7} {wr:5.1f} | {pnl:+8.2f} {cost:8.2f} "
                f"{float(r['fees']):6.3f} {roi:+6.2f}% | "
                f"{mk_tk:>7} {int(r['flp']):3d}"
            )

        # Build enriched BTC 5m trade records (Legacy + POLY-MM-BTC5M)
        fills_by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for f in conn.execute(
            "SELECT * FROM fills WHERE mode='LIVE' AND symbol='BTC' AND interval_mins=5 ORDER BY id"
        ):
            fills_by_key[(str(f["strategy_id"]), str(f["condition_id"]))].append(f)

        records: list[LiveTradeRecord] = []
        for w in conn.execute(
            """
            SELECT * FROM window_results
            WHERE mode='LIVE' AND symbol='BTC' AND interval_mins=5 AND total_cost > 0
            ORDER BY id
            """
        ):
            sid = str(w["strategy_id"])
            cid = str(w["condition_id"])
            fs = fills_by_key[(sid, cid)]
            builds = [f for f in fs if str(f["intent"]) in ("BUILD", "UNKNOWN")]
            if not builds:
                continue
            b_qty = sum(float(f["qty"]) for f in builds)
            b_not = sum(float(f["notional"]) for f in builds)
            b_vwap = b_not / b_qty if b_qty > 0.0 else 0.0
            first_b = builds[0]
            dt = datetime.fromisoformat(str(first_b["ts_utc"]))
            ts_s = dt.timestamp()
            t_rel = ts_s - (int(ts_s) // 300) * 300
            utc_hr = dt.hour
            bj_hr = (utc_hr + 8) % 24

            sl_fs = [f for f in fs if str(f["intent"]) in ("HARD_SL", "SOFT_SL")]
            intents = {str(f["intent"]) for f in fs}
            sl_mpnl = hsl_mpnl = ssl_mpnl = 0.0
            sl_w = sl_l = 0
            winner = str(w["winner"])
            for f in sl_fs:
                won_leg = str(f["outcome"]) == winner
                pay = float(f["qty"]) if won_leg else 0.0
                mpnl = pay - float(f["notional"]) - float(f["fee"])
                sl_mpnl += mpnl
                if str(f["intent"]) == "HARD_SL":
                    hsl_mpnl += mpnl
                else:
                    ssl_mpnl += mpnl
                if won_leg:
                    sl_w += 1
                else:
                    sl_l += 1

            sl_bucket = (
                "HARD_SL"
                if "HARD_SL" in intents
                else ("SOFT_SL_ONLY" if "SOFT_SL" in intents else "NO_SL")
            )
            records.append(
                LiveTradeRecord(
                    strategy_id=sid or "LEGACY",
                    condition_id=cid,
                    settled_at_bj=str(w["settled_at_bj"]),
                    winner=winner,
                    first_px=float(first_b["price"]),
                    build_vwap=b_vwap,
                    build_qty=b_qty,
                    first_adv=int(first_b["adverse_inflight"]),
                    any_adv=1 if any(int(f["adverse_inflight"]) == 1 for f in builds) else 0,
                    t_rel=t_rel,
                    utc_hr=utc_hr,
                    bj_hr=bj_hr,
                    net_pnl=float(w["net_pnl"]),
                    total_cost=float(w["total_cost"]),
                    total_fees=float(w["total_fees"]),
                    win=1 if float(w["net_pnl"]) > 1e-6 else 0,
                    first_won=1 if str(first_b["outcome"]) == winner else 0,
                    sl_bucket=sl_bucket,
                    sl_marginal_pnl=sl_mpnl,
                    hard_sl_marginal_pnl=hsl_mpnl,
                    soft_sl_marginal_pnl=ssl_mpnl,
                    sl_fills_won=sl_w,
                    sl_fills_lost=sl_l,
                )
            )

        # 1B. Entry price bucket slice
        px_order = ("0.53-0.60", "0.60-0.68", "0.68-0.75", "0.75-0.82", ">0.82")
        _print_slice_table(
            "1B. BTC 5m Performance by Entry Price Bucket (Combined N=123)",
            [(b, [r for r in records if _px_bucket(r.first_px) == b]) for b in px_order],
        )

        # 1C. Adverse-inflight slice
        _print_slice_table(
            "1C. BTC 5m Performance by adverse_inflight (First BUILD Fill)",
            [
                ("ALL: adv=0 (Clean)", [r for r in records if r.first_adv == 0]),
                ("ALL: adv=1 (Adverse)", [r for r in records if r.first_adv == 1]),
                (
                    "LEGACY: adv=0",
                    [r for r in records if r.strategy_id == "LEGACY" and r.first_adv == 0],
                ),
                (
                    "LEGACY: adv=1",
                    [r for r in records if r.strategy_id == "LEGACY" and r.first_adv == 1],
                ),
                (
                    "BTC5M-v5: adv=0",
                    [r for r in records if r.strategy_id == "POLY-MM-BTC5M" and r.first_adv == 0],
                ),
                (
                    "BTC5M-v5: adv=1",
                    [r for r in records if r.strategy_id == "POLY-MM-BTC5M" and r.first_adv == 1],
                ),
            ],
        )

        # 1D. Elapsed time (t_rel) slice
        t_bins = (
            ("0-30s", 0.0, 30.0),
            ("30-60s", 30.0, 60.0),
            ("60-120s", 60.0, 120.0),
            ("120-180s", 120.0, 180.0),
            ("180-240s", 180.0, 240.0),
            ("240-300s", 240.0, 300.1),
        )
        _print_slice_table(
            "1D. BTC 5m Performance by t_rel (First BUILD Elapsed Seconds)",
            [(lbl, [r for r in records if lo <= r.t_rel < hi]) for lbl, lo, hi in t_bins],
        )

        # 1E. Session & UTC Hour slice
        _print_slice_table(
            "1E. BTC 5m Performance by Session",
            [
                (s, [r for r in records if _session_name(r.utc_hr) == s])
                for s in ("Day (08-20 BJ)", "Night (21-00 BJ)", "Late (01-07 BJ)")
            ],
        )
        _print_slice_table(
            "1E-detail. BTC 5m Performance by UTC Hour",
            [
                (f"UTC {hr:02d} (BJ {(hr + 8) % 24:02d})", [r for r in records if r.utc_hr == hr])
                for hr in sorted({r.utc_hr for r in records})
            ],
        )

        # 1F. SL Counterfactual Audit
        print("\n--- 1F. Stop-Loss Counterfactual Audit (Did HARD_SL / SOFT_SL Save EV?) ---")
        sl_hdr = (
            f"{'SL Outcome':<14} | {'N':>3} {'ActualPnL':>10} {'SL_MargPnL':>11} "
            f"{'HardMarg':>9} {'SoftMarg':>9} {'NoSL_PnL':>10} | {'SL_W/L':>7} {'SL_WR%':>6}"
        )
        print(sl_hdr)
        print("-" * len(sl_hdr))
        for k in ("HARD_SL", "SOFT_SL_ONLY", "NO_SL"):
            grp = [r for r in records if r.sl_bucket == k]
            act = sum(r.net_pnl for r in grp)
            sl_m = sum(r.sl_marginal_pnl for r in grp)
            hm = sum(r.hard_sl_marginal_pnl for r in grp)
            sm_p = sum(r.soft_sl_marginal_pnl for r in grp)
            sw = sum(r.sl_fills_won for r in grp)
            sl_l_cnt = sum(r.sl_fills_lost for r in grp)
            swr = (100.0 * sw / (sw + sl_l_cnt)) if (sw + sl_l_cnt) else 0.0
            print(
                f"{k:<14} | {len(grp):3d} {act:+10.2f} {sl_m:+11.2f} {hm:+9.2f} "
                f"{sm_p:+9.2f} {act - sl_m:+10.2f} | {f'{sw}/{sl_l_cnt}':>7} {swr:5.1f}%"
            )

        # 1G. Order Events Latency & Requote Burst Audit
        print("\n--- 1G. Live Execution Latency & Requote Burst Audit (order_events) ---")
        lat_summary: dict[str, dict[str, float]] = {}
        for et in ("ACCEPTED", "CANCELED", "FILLED", "REJECTED"):
            vals = [
                float(r["latency_ms"])
                for r in conn.execute(
                    "SELECT latency_ms FROM order_events "
                    "WHERE event_type = %s AND latency_ms IS NOT NULL",
                    (et,),
                )
            ]
            if vals:
                lat_summary[et] = {
                    "n": float(len(vals)),
                    "p50": _quantile(vals, 0.50),
                    "p75": _quantile(vals, 0.75),
                    "p90": _quantile(vals, 0.90),
                    "max": max(vals),
                }
                print(
                    f"  {et:<10}: n={len(vals):3d} | p50={_quantile(vals, 0.50):6.1f}ms "
                    f"p75={_quantile(vals, 0.75):6.1f}ms p90={_quantile(vals, 0.90):6.1f}ms "
                    f"max={max(vals):6.1f}ms"
                )

        top_cancels = conn.execute(
            """
            SELECT reason, COUNT(*) n FROM order_events
            WHERE event_type IN ('CANCEL_SENT', 'CANCEL_QUEUED') AND intent='BUILD'
            GROUP BY reason ORDER BY n DESC LIMIT 6
            """
        ).fetchall()
        print(
            "  Top BUILD cancel reasons: "
            + ", ".join(f"{r['reason']}={r['n']}" for r in top_cancels)
        )
        burst = conn.execute(
            """
            SELECT condition_id,
                   SUM(CASE WHEN event_type='SUBMIT_MAKER' THEN 1 ELSE 0 END) sub_mk,
                   SUM(
                       CASE WHEN event_type='CANCEL_SENT' AND reason='requote' THEN 1 ELSE 0 END
                   ) req,
                   ROUND((MAX(ts_ms) - MIN(ts_ms))/1000.0, 1) span_s
            FROM order_events WHERE intent='BUILD'
            GROUP BY condition_id ORDER BY req DESC LIMIT 3
            """
        ).fetchall()
        print(
            "  Top requote bursts: "
            + " | ".join(
                f"{str(r['condition_id'])[:10]}: {r['sub_mk']} submits / "
                f"{r['req']} requotes in {r['span_s']}s"
                for r in burst
            )
        )

        # 1H. Market Tape Audit (all 5,345 rows)
        print("\n--- 1H. Market Tape Audit (5,345 rows, POLY-MM-BTC5M) ---")
        mt_stat = conn.execute(
            """
            SELECT COUNT(*) n, COUNT(DISTINCT condition_id) wins,
                   AVG(sigma_1m_bps) avg_sig, MIN(sigma_1m_bps) min_sig, MAX(sigma_1m_bps) max_sig,
                   AVG(up_ask - up_bid) avg_up_spd, AVG(dn_ask - dn_bid) avg_dn_spd,
                   AVG(eth_rel_up_bps) avg_eth_rel, AVG(ABS(eth_rel_up_bps)) abs_eth_rel,
                   SUM(eth_ready) eth_rdy
            FROM market_tape
            """
        ).fetchone()
        assert mt_stat is not None
        print(
            f"  Rows={mt_stat['n']} Windows={mt_stat['wins']} | "
            f"sigma_1m_bps avg={mt_stat['avg_sig']:.2f} "
            f"[{mt_stat['min_sig']:.1f}, {mt_stat['max_sig']:.1f}] | "
            f"spread avg={mt_stat['avg_up_spd']:.4f} | "
            f"eth_ready={100.0 * mt_stat['eth_rdy'] / mt_stat['n']:.1f}% "
            f"|eth_rel|={mt_stat['abs_eth_rel']:.2f}bp"
        )
        cal_rows = conn.execute(
            """
            SELECT mt.p_fair_up, mt.up_bid, mt.up_ask, mt.dn_bid, mt.dn_ask, wr.winner
            FROM market_tape mt
            JOIN window_results wr
              ON mt.condition_id = wr.condition_id AND wr.strategy_id = 'POLY-MM-BTC5M'
            WHERE mt.p_fair_up IS NOT NULL AND mt.up_bid IS NOT NULL AND mt.up_ask IS NOT NULL
            """
        ).fetchall()
        cal_bks: dict[tuple[float, float], list[tuple[float, float, int]]] = defaultdict(list)
        for r in cal_rows:
            pf = float(r["p_fair_up"])
            if pf >= 0.5:
                fav_p = pf
                fav_mid = 0.5 * (float(r["up_bid"]) + float(r["up_ask"]))
                won = 1 if str(r["winner"]) == "Up" else 0
            else:
                fav_p = 1.0 - pf
                fav_mid = 0.5 * (float(r["dn_bid"]) + float(r["dn_ask"]))
                won = 1 if str(r["winner"]) == "Down" else 0
            for lo, hi in ((0.50, 0.55), (0.55, 0.65), (0.65, 0.75), (0.75, 0.85), (0.85, 1.01)):
                if lo <= fav_p < hi:
                    cal_bks[(lo, hi)].append((fav_p, fav_mid, won))
                    break
        print("  Fair-Value Calibration (market_tape joined with settled winners):")
        for (lo, hi), arr in sorted(cal_bks.items()):
            print(
                f"    fair [{lo:.2f}, {hi:.2f}): n={len(arr):4d} | "
                f"avg_fair={statistics.mean(x[0] for x in arr):.3f} | "
                f"avg_mid={statistics.mean(x[1] for x in arr):.3f} | "
                f"realized_wr={statistics.mean(x[2] for x in arr):.3f}"
            )

        # 1I. Live Kelly Fraction Audit
        print("\n--- 1I. Empirical Per-Share Return & Fractional Kelly Audit (Live N=123) ---")
        live_clean_sh = [r.net_pnl / r.build_qty for r in records if r.first_adv == 0]
        live_adv_sh = [r.net_pnl / r.build_qty for r in records if r.first_adv == 1]
        for lbl, grp in (
            ("LIVE ALL (n=123)", records),
            ("LIVE CLEAN (adv=0)", [r for r in records if r.first_adv == 0]),
            ("LIVE ADVERSE (adv=1)", [r for r in records if r.first_adv == 1]),
        ):
            rets = [r.net_pnl / (r.build_qty * r.build_vwap) for r in grp]
            mu = statistics.mean(rets)
            var = statistics.pvariance(rets)
            fk = mu / var if var > 0.0 else 0.0
            print(
                f"  {lbl:<22}: avg_ret={mu * 100:+6.2f}% std={math.sqrt(var) * 100:5.2f}% | "
                f"Full-Kelly={fk * 100:+5.1f}% | Half-Kelly={fk * 50:+5.1f}% | "
                f"Qtr-Kelly={fk * 25:+5.1f}%"
            )

        # Collect sibling Sniper-15m / 1h empirical per-trade PnLs (static 5sh)
        sniper_pnls: dict[int, list[float]] = {15: [], 60: []}
        for r in conn.execute(
            """
            SELECT interval_mins, net_pnl FROM window_results
            WHERE mode='LIVE' AND interval_mins IN (15, 60) AND total_cost > 0
            """
        ):
            sniper_pnls[int(r["interval_mins"])].append(float(r["net_pnl"]))

        meta = {
            "lat_summary": lat_summary,
            "sniper_pnls": sniper_pnls,
            "live_adv_rate": sum(r.first_adv for r in records) / max(1, len(records)),
        }
        return records, live_clean_sh, live_adv_sh, meta
    finally:
        conn.close()


def run_oos_ablation(
    base_params: StrategyParams,
) -> dict[str, dict[str, Any]]:
    """Run realistic-latency (p50=1s, p75=2s) OOS ablation on 201 recorded BTC 5m windows."""
    from btc_5m_v5_backtest import (
        DEFAULT_SECONDARY_DBS,
        load_recorded_dataset,
        run_replay,
        summarize_outcomes,
    )

    if not all(p.exists() for p in DEFAULT_SECONDARY_DBS):
        print("\n[WARN] Recorded macmini sqlite3 datasets not found; skipping OOS replay.")
        return {}

    print("\n" + "=" * 96)
    print(
        "SECTION 2: REALISTIC-LATENCY OOS BACKTEST ABLATION (201 WINDOWS, 1s & 2s CANCEL LATENCY)"
    )
    print("=" * 96)
    ds = load_recorded_dataset()

    variants: list[tuple[str, str, dict[str, Any]]] = [
        ("base", "0. Canary Baseline (ov=-0.015, ssl=0.34/0.74, lq=1)", {}),
        (
            "band_55_80",
            "1. Narrow Band [0.55, 0.80] (neg check)",
            {"entry_min_price": 0.55, "entry_max_price": 0.80},
        ),
        (
            "lq2_only",
            "2. Lazy Requote=2 only",
            {"lazy_requote_max_ticks": 2},
        ),
        (
            "ssl38_lq2_tw0",
            "3. Balanced Upgrade (ssl=0.38/0.76, lq=2, tw_bon=0)",
            {
                "soft_sl_loss_cents": 0.38,
                "soft_sl_opp_price": 0.76,
                "lazy_requote_max_ticks": 2,
                "ma_tailwind_overpay_bonus": 0.0,
            },
        ),
        (
            "ssl38_lq2_ov35",
            "4. Selective Upgrade (+ov=-0.035, tw_bon=0)",
            {
                "soft_sl_loss_cents": 0.38,
                "soft_sl_opp_price": 0.76,
                "lazy_requote_max_ticks": 2,
                "max_fair_overpay": -0.035,
                "ma_tailwind_overpay_bonus": 0.0,
            },
        ),
        (
            "no_sl",
            "5. Disable SL (soft/hard=0.95) [neg check]",
            {
                "soft_sl_loss_cents": 0.95,
                "soft_sl_opp_price": 0.99,
                "hard_sl_loss_cents": 0.95,
                "hard_sl_opp_price": 0.99,
            },
        ),
    ]

    results: dict[str, dict[str, Any]] = {}
    for fill_lbl, bid_clear in (("STRICT", False), ("BID-CLEAR", True)):
        for can_s in (1, 2):
            lat_tag = "p50 1s" if can_s == 1 else "p75 2s"
            print(f"\n--- {fill_lbl} | submit=1s, cancel={lat_tag} ---")
            hdr = (
                f"{'Variant':<52} | {'Trd':>3} {'WR%':>5} {'PnL':>7} {'EV/t':>6} "
                f"{'ROI%':>6} {'MDD':>5} | {'Adv':>3} {'Can':>3} {'PLoss':>5}"
            )
            print(hdr)
            print("-" * len(hdr))
            for key, label, upd in variants:
                prm = base_params.model_copy(update=upd)
                outs, _, _ = run_replay(
                    ds,
                    prm,
                    book_shift_sec=2,
                    submit_delay_sec=1,
                    cancel_exposure_sec=can_s,
                    taker_slip_cents=0.02,
                    bid_clear_fill=bid_clear,
                    realistic_latency=True,
                )
                s = summarize_outcomes(outs)
                ev = (s["pnl"] / s["traded"]) if s["traded"] else 0.0
                print(
                    f"{label:<52} | {s['traded']:3d} {s['wr']:5.1f} {s['pnl']:+7.2f} "
                    f"{ev:+6.3f} {s['roi']:+6.2f} {s['mdd']:5.2f} | "
                    f"{s['adv']:3d} {s['can']:3d} {s['boot_ploss']:4.1f}%"
                )
                if not bid_clear and can_s == 2:
                    traded_outs = [o for o in outs if (o.maker_fills + o.taker_fills) > 0]
                    clean_sh = [o.net_pnl / 5.0 for o in traded_outs if o.adv_cancel_fills == 0]
                    adv_sh = [o.net_pnl / 5.0 for o in traded_outs if o.adv_cancel_fills > 0]
                    results[key] = {
                        "summary": s,
                        "trade_prob": len(traded_outs) / len(outs),
                        "adv_rate": (
                            sum(1 for o in traded_outs if o.adv_cancel_fills > 0)
                            / max(1, len(traded_outs))
                        ),
                        "all_sh": tuple(o.net_pnl / 5.0 for o in traded_outs),
                        "clean_sh": tuple(clean_sh),
                        "adv_sh": tuple(adv_sh),
                    }
    return results


def build_candidates(
    base: StrategyParams,
    oos: dict[str, dict[str, Any]],
) -> list[CandidateSpec]:
    """Construct Baseline and Candidates A / B / B2 / C with production StrategyParams."""
    base_oos = oos.get("base", {})
    bal_oos = oos.get("ssl38_lq2_tw0", base_oos)
    sel_oos = oos.get("ssl38_lq2_ov35", bal_oos)

    def _get(d: dict[str, Any], key: str, fallback: Any) -> Any:
        return d.get(key, fallback)

    p_baseline = base.model_copy()

    # Candidate A: Conservative Compounding (ov=-3.5c, 8.5% on $40 budget -> ~5.2% wallet)
    p_cand_a = base.model_copy(
        update={
            "clip_shares": 5.0,
            "max_net_shares": 5.0,
            "max_fair_overpay": -0.035,
            "ma_tailwind_overpay_bonus": 0.0,
            "lazy_requote_max_ticks": 2,
            "soft_sl_loss_cents": 0.38,
            "soft_sl_opp_price": 0.76,
            "min_free_balance_usdc": 10.0,
            "max_session_loss_usdc": 15.0,
            "dynamic_sizing_enabled": True,
            "dynamic_max_risk_pct": 0.085,
            "dynamic_alpha_high_eq_pct": 0.065,
            "dynamic_alpha_taper_start_usdc": 120.0,
            "dynamic_alpha_taper_end_usdc": 300.0,
            "dynamic_clip_ratio": 1.0,
            "dynamic_min_clip_shares": 5.0,
            "dynamic_max_clip_shares": 20.0,
            "dynamic_max_net_shares_cap": 20.0,
            "dynamic_dd_brake_1_pct": 0.08,
            "dynamic_dd_brake_1_mult": 0.70,
            "dynamic_dd_brake_2_pct": 0.14,
            "dynamic_dd_brake_2_mult": 0.45,
            "dynamic_dd_brake_3_pct": 0.20,
            "dynamic_dd_brake_3_mult": 0.25,
            "dynamic_min_free_reserve_pct": 0.25,
            "dynamic_max_drawdown_stop_pct": 0.30,
        }
    )

    # Candidate B: Balanced Positive-EV Compounding (full flow, improved SL+requote, 11% on $45)
    p_cand_b = base.model_copy(
        update={
            "clip_shares": 5.0,
            "max_net_shares": 5.0,
            "max_fair_overpay": -0.015,
            "ma_tailwind_overpay_bonus": 0.0,
            "lazy_requote_max_ticks": 2,
            "soft_sl_loss_cents": 0.38,
            "soft_sl_opp_price": 0.76,
            "min_free_balance_usdc": 10.0,
            "max_session_loss_usdc": 18.0,
            "dynamic_sizing_enabled": True,
            "dynamic_max_risk_pct": 0.11,
            "dynamic_alpha_high_eq_pct": 0.075,
            "dynamic_alpha_taper_start_usdc": 120.0,
            "dynamic_alpha_taper_end_usdc": 300.0,
            "dynamic_clip_ratio": 1.0,
            "dynamic_min_clip_shares": 5.0,
            "dynamic_max_clip_shares": 25.0,
            "dynamic_max_net_shares_cap": 25.0,
            "dynamic_dd_brake_1_pct": 0.08,
            "dynamic_dd_brake_1_mult": 0.70,
            "dynamic_dd_brake_2_pct": 0.14,
            "dynamic_dd_brake_2_mult": 0.45,
            "dynamic_dd_brake_3_pct": 0.20,
            "dynamic_dd_brake_3_mult": 0.25,
            "dynamic_min_free_reserve_pct": 0.25,
            "dynamic_max_drawdown_stop_pct": 0.35,
        }
    )

    # Candidate B2: Balanced-Selective Compounding (ov=-0.035 + 12.5% on $45 -> higher EV, half MDD)
    p_cand_b2 = p_cand_b.model_copy(
        update={
            "max_fair_overpay": -0.035,
            "dynamic_max_risk_pct": 0.125,
            "dynamic_alpha_high_eq_pct": 0.08,
        }
    )

    # Candidate C: Aggressive Over-Betting (24% on $55, weak brakes, 45sh cap -> unsafe/dominated)
    p_cand_c = base.model_copy(
        update={
            "clip_shares": 5.0,
            "max_net_shares": 5.0,
            "max_fair_overpay": -0.015,
            "ma_tailwind_overpay_bonus": 0.0,
            "lazy_requote_max_ticks": 2,
            "soft_sl_loss_cents": 0.38,
            "soft_sl_opp_price": 0.76,
            "min_free_balance_usdc": 5.0,
            "max_session_loss_usdc": 0.0,
            "dynamic_sizing_enabled": True,
            "dynamic_max_risk_pct": 0.24,
            "dynamic_alpha_high_eq_pct": 0.20,
            "dynamic_alpha_taper_start_usdc": 250.0,
            "dynamic_alpha_taper_end_usdc": 500.0,
            "dynamic_clip_ratio": 1.0,
            "dynamic_min_clip_shares": 5.0,
            "dynamic_max_clip_shares": 45.0,
            "dynamic_max_net_shares_cap": 45.0,
            "dynamic_dd_brake_1_pct": 0.15,
            "dynamic_dd_brake_1_mult": 0.85,
            "dynamic_dd_brake_2_pct": 0.25,
            "dynamic_dd_brake_2_mult": 0.70,
            "dynamic_dd_brake_3_pct": 0.35,
            "dynamic_dd_brake_3_mult": 0.50,
            "dynamic_min_free_reserve_pct": 0.10,
            "dynamic_max_drawdown_stop_pct": 0.60,
        }
    )

    return [
        CandidateSpec(
            name="Baseline (Static 5sh, $25/$25/$25)",
            short_label="Baseline",
            v5_budget_usdc=25.0,
            sniper15_budget_usdc=25.0,
            sniper60_budget_usdc=25.0,
            params=p_baseline,
            trade_prob_per_5m=float(_get(base_oos, "trade_prob", 0.16)),
            adverse_rate_base=0.52,
            oos_per_share_pnls=tuple(_get(base_oos, "all_sh", ())),
            oos_clean_per_share=tuple(_get(base_oos, "clean_sh", ())),
            oos_adv_per_share=tuple(_get(base_oos, "adv_sh", ())),
        ),
        CandidateSpec(
            name="Cand A: Conservative ($40/$15/$10, 8.5%, ov=-3.5c)",
            short_label="Cand A",
            v5_budget_usdc=40.0,
            sniper15_budget_usdc=15.0,
            sniper60_budget_usdc=10.0,
            params=p_cand_a,
            trade_prob_per_5m=float(_get(sel_oos, "trade_prob", 0.10)),
            adverse_rate_base=0.40,
            oos_per_share_pnls=tuple(_get(sel_oos, "all_sh", ())),
            oos_clean_per_share=tuple(_get(sel_oos, "clean_sh", ())),
            oos_adv_per_share=tuple(_get(sel_oos, "adv_sh", ())),
        ),
        CandidateSpec(
            name="Cand B: Balanced ($45/$12/$8, 11%, ssl38+lq2)",
            short_label="Cand B",
            v5_budget_usdc=45.0,
            sniper15_budget_usdc=12.0,
            sniper60_budget_usdc=8.0,
            params=p_cand_b,
            trade_prob_per_5m=float(_get(bal_oos, "trade_prob", 0.16)),
            adverse_rate_base=0.50,
            oos_per_share_pnls=tuple(_get(bal_oos, "all_sh", ())),
            oos_clean_per_share=tuple(_get(bal_oos, "clean_sh", ())),
            oos_adv_per_share=tuple(_get(bal_oos, "adv_sh", ())),
        ),
        CandidateSpec(
            name="Cand B2: Balanced-Sel ($45/$12/$8, 12.5%, ov=-3.5c)",
            short_label="Cand B2",
            v5_budget_usdc=45.0,
            sniper15_budget_usdc=12.0,
            sniper60_budget_usdc=8.0,
            params=p_cand_b2,
            trade_prob_per_5m=float(_get(sel_oos, "trade_prob", 0.10)),
            adverse_rate_base=0.40,
            oos_per_share_pnls=tuple(_get(sel_oos, "all_sh", ())),
            oos_clean_per_share=tuple(_get(sel_oos, "clean_sh", ())),
            oos_adv_per_share=tuple(_get(sel_oos, "adv_sh", ())),
        ),
        CandidateSpec(
            name="Cand C: Aggressive ($55/$5/$5, 24%, weak brakes)",
            short_label="Cand C",
            v5_budget_usdc=55.0,
            sniper15_budget_usdc=5.0,
            sniper60_budget_usdc=5.0,
            params=p_cand_c,
            trade_prob_per_5m=float(_get(bal_oos, "trade_prob", 0.16)),
            adverse_rate_base=0.50,
            oos_per_share_pnls=tuple(_get(bal_oos, "all_sh", ())),
            oos_clean_per_share=tuple(_get(bal_oos, "clean_sh", ())),
            oos_adv_per_share=tuple(_get(bal_oos, "adv_sh", ())),
        ),
    ]


def print_sizing_ladders(candidates: list[CandidateSpec]) -> None:
    """Display exact production compute_dynamic_sizing share ladders and highlight budget trap."""
    print("\n" + "=" * 96)
    print("SECTION 3: PRODUCTION SIZING LADDERS & ALLOCATED-BUDGET RESERVE INTERACTION")
    print("=" * 96)

    # Explicitly demonstrate the $25 budget + $18 min_free trap
    trap_params = load_params(REPO_ROOT / "config/research/btc_5m_v5_candidate.json")
    print("Trap Check: btc_5m_v5_candidate.json (min_free=$18) under allocated_budget=$25:")
    for eq in (25.0, 22.0, 21.0, 17.5):
        dec = compute_dynamic_sizing(
            equity_usdc=eq, free_usdc=eq, peak_equity_usdc=25.0, params=trap_params
        )
        print(
            f"  v5_eq=${eq:5.2f}: clip={dec.clip_shares:.0f}sh pause={dec.pause_build} "
            f"reason={dec.reason} (eff_min_free=${dec.eff_min_free_usdc:.2f})"
        )

    print("\nShare Ladders by v5-Chop Virtual Equity (flat, normal vol, day session):")
    eq_points = (30.0, 40.0, 45.0, 55.0, 65.0, 80.0, 100.0, 125.0)
    hdr = f"{'Candidate':<12} | " + " ".join(f"{f'${e:.0f}':>7}" for e in eq_points)
    print(hdr)
    print("-" * len(hdr))
    for cand in candidates:
        cells = []
        for eq in eq_points:
            dec = compute_dynamic_sizing(
                equity_usdc=eq,
                free_usdc=eq,
                peak_equity_usdc=max(eq, cand.v5_budget_usdc),
                params=cand.params,
                sigma_1m_bps=15.0,
                session_risk_mult=1.0,
            )
            tag = "PAUSE" if dec.pause_build else f"{dec.clip_shares:.0f}sh"
            cells.append(f"{tag:>7}")
        print(f"{cand.short_label:<12} | " + " ".join(cells))


def simulate_compounding_mc(
    cand: CandidateSpec,
    *,
    live_clean_sh: list[float],
    live_adv_sh: list[float],
    horizon_hours: int,
    n_paths: int = 5000,
    start_wallet: float = 65.0,
    adverse_penalty_pp: float = 0.0,
    seed: int = 20261207,
) -> dict[str, float]:
    """Run 5,000-path Monte Carlo compounding simulation using production BankrollTracker.

    - Blends 50% empirical live (N=123) and 50% realistic-latency OOS (201w, cancel=2s)
      clean/adverse per-share return pools.
    - Explicitly enforces an adverse-fill probability ``min(0.85, adverse_rate_base + penalty)``.
    - Models night-session 0.5x throttle (4h/24h = 16.7% of windows) and realistic sigma_1m_bps.
    - Models sibling Sniper-15m and Sniper-1h conservatively as zero-EV variance drag
      (or small positive/flat noise capped by their allocated budgets) so compounding gains
      are NOT inflated by unverified sniper alpha.
    """
    rng = random.Random(seed)
    n_windows = horizon_hours * 12  # 12 five-minute windows per hour

    clean_pool_live = live_clean_sh
    adv_pool_live = live_adv_sh
    clean_pool_oos = list(cand.oos_clean_per_share) or clean_pool_live
    adv_pool_oos = list(cand.oos_adv_per_share) or adv_pool_live

    eff_adv_rate = min(0.85, max(0.05, cand.adverse_rate_base + adverse_penalty_pp))
    # Empirical sniper outcomes (neutralized around 0 mean so we don't invent sniper alpha,
    # while keeping realistic +/-$2.00 variance on 15m/1h legs)
    sniper15_step = (-2.05, -1.40, +0.67, +1.35, +1.43)  # mean = 0.00, realistic variance
    sniper60_step = (-1.80, +1.80)  # mean = 0.00, realistic variance

    end_eqs: list[float] = []
    pnls: list[float] = []
    max_dd_pcts: list[float] = []
    min_eqs: list[float] = []

    for _ in range(n_paths):
        v5_eq = cand.v5_budget_usdc
        # Total wallet starts at $65.00; non-v5 cash is start_wallet - v5_budget
        # (for Baseline $25/$25/$25, v5 starts at $25 while remaining $40 backs snipers)
        other_eq = start_wallet - cand.v5_budget_usdc
        wallet_eq = start_wallet
        wallet_peak = start_wallet
        wallet_min = start_wallet
        max_dd_pct = 0.0

        tracker = BankrollTracker(initial_equity_usdc=v5_eq)
        v5_cum_pnl = 0.0
        session_loss_accum = 0.0

        for w_idx in range(n_windows):
            # Reset daily session loss counter every 24h (288 windows)
            if w_idx > 0 and w_idx % 288 == 0:
                session_loss_accum = 0.0

            # 1. Sibling Sniper-15m (~35% every 3 windows) & Sniper-1h (~40% every 12 windows)
            if w_idx % 3 == 2 and cand.sniper15_budget_usdc >= 5.0 and rng.random() < 0.35:
                if other_eq > 4.0 and wallet_eq > 20.0:
                    s_pnl = rng.choice(sniper15_step)
                    other_eq += s_pnl
                    wallet_eq += s_pnl
            if w_idx % 12 == 11 and cand.sniper60_budget_usdc >= 5.0 and rng.random() < 0.40:
                if other_eq > 4.0 and wallet_eq > 20.0:
                    s_pnl = rng.choice(sniper60_step)
                    other_eq += s_pnl
                    wallet_eq += s_pnl

            # 2. BTC 5m v5-Chop trade check
            if rng.random() < cand.trade_prob_per_5m:
                # Session & vol regime sampling (4h/24h night @ 0.5x; 12% elevated vol @ 30bp)
                hour_of_day = (w_idx // 12) % 24
                sess_mult = (
                    cand.params.session_night_risk_mult
                    if hour_of_day in (13, 14, 15, 16)
                    else 1.0
                )
                sigma = 30.0 if rng.random() < 0.12 else 15.0

                eff_v5_eq = max(0.0, min(wallet_eq, v5_eq))
                eff_v5_free = eff_v5_eq

                # Enforce max_session_loss_usdc circuit breaker
                if (
                    cand.params.max_session_loss_usdc > 0.0
                    and session_loss_accum <= -cand.params.max_session_loss_usdc + 1e-9
                ):
                    continue

                if cand.params.dynamic_sizing_enabled:
                    dec, _ = tracker.evaluate(
                        equity_usdc=eff_v5_eq,
                        free_usdc=eff_v5_free,
                        params=cand.params,
                        sigma_1m_bps=sigma,
                        is_flat=True,
                        cumulative_pnl=v5_cum_pnl,
                        allow_withdrawal_rebase=False,
                        session_risk_mult=sess_mult,
                    )
                    if dec.pause_build:
                        continue
                    shares = dec.clip_shares
                else:
                    # Static mode checks wallet_free >= min_free_balance_usdc & budget headroom
                    if wallet_eq < cand.params.min_free_balance_usdc:
                        continue
                    if eff_v5_free < cand.params.clip_shares * cand.params.dynamic_ref_entry_price:
                        continue
                    shares = cand.params.clip_shares

                # Draw per-share outcome: 50% Live N=123 pool, 50% OOS p75(2s) pool
                is_adv = rng.random() < eff_adv_rate
                use_oos = rng.random() < 0.50
                if is_adv:
                    pnl_per_sh = rng.choice(adv_pool_oos if use_oos else adv_pool_live)
                else:
                    pnl_per_sh = rng.choice(clean_pool_oos if use_oos else clean_pool_live)

                trade_pnl = shares * pnl_per_sh
                v5_eq += trade_pnl
                v5_cum_pnl += trade_pnl
                session_loss_accum += trade_pnl
                wallet_eq += trade_pnl

            if wallet_eq > wallet_peak:
                wallet_peak = wallet_eq
            if wallet_eq < wallet_min:
                wallet_min = wallet_eq
            if wallet_peak > 1e-9:
                dd_pct = (wallet_peak - wallet_eq) / wallet_peak
                if dd_pct > max_dd_pct:
                    max_dd_pct = dd_pct

        end_eqs.append(wallet_eq)
        pnls.append(wallet_eq - start_wallet)
        max_dd_pcts.append(max_dd_pct)
        min_eqs.append(wallet_min)

    return {
        "p_ge_100": 100.0 * sum(1 for x in end_eqs if x >= 100.0) / n_paths,
        "median_end": _quantile(end_eqs, 0.50),
        "median_pnl": _quantile(pnls, 0.50),
        "mean_pnl": statistics.mean(pnls),
        "p05_end": _quantile(end_eqs, 0.05),
        "p95_end": _quantile(end_eqs, 0.95),
        "p_dd_gt_25": 100.0 * sum(1 for d in max_dd_pcts if d > 0.25) / n_paths,
        "p_ruin_lt_30": 100.0 * sum(1 for m in min_eqs if m < 30.0) / n_paths,
        "mean_mdd_pct": 100.0 * statistics.mean(max_dd_pcts),
    }


def run_monte_carlo_suite(
    candidates: list[CandidateSpec],
    live_clean_sh: list[float],
    live_adv_sh: list[float],
    *,
    n_paths: int = 5000,
) -> None:
    """Run and print 24h and 72h Monte Carlo tables for Base Adverse and +10pp Stress."""
    print("\n" + "=" * 96)
    print(f"SECTION 4: MONTE CARLO COMPOUNDING SIMULATION ({n_paths:,} PATHS, START=$65.00)")
    print("=" * 96)

    regimes = (
        ("EMPIRICAL ADVERSE REGIME (50% Live + 50% OOS-p75, Real Adv Rate)", 0.00),
        ("ADVERSE-STRESS REGIME (+10pp Extra Adverse-Fill Latency Penalty)", 0.10),
    )

    for reg_title, adv_pen in regimes:
        print(f"\n>>> {reg_title} <<<")
        for horizon_h in (24, 72):
            print(f"\n--- Horizon: {horizon_h}h ({horizon_h * 12} five-minute windows) ---")
            hdr = (
                f"{'Candidate':<50} | {'P>=100':>6} {'MedPnL':>8} {'MeanPnL':>8} "
                f"{'MedEnd':>7} {'P05End':>7} | {'P(DD>25%)':>9} {'P(<$30)':>7} {'AvgMDD':>6}"
            )
            print(hdr)
            print("-" * len(hdr))
            for idx, cand in enumerate(candidates):
                res = simulate_compounding_mc(
                    cand,
                    live_clean_sh=live_clean_sh,
                    live_adv_sh=live_adv_sh,
                    horizon_hours=horizon_h,
                    n_paths=n_paths,
                    start_wallet=65.0,
                    adverse_penalty_pp=adv_pen,
                    seed=20261207 + horizon_h * 100 + idx,
                )
                print(
                    f"{cand.name:<50} | {res['p_ge_100']:5.1f}% {res['median_pnl']:+8.2f} "
                    f"{res['mean_pnl']:+8.2f} ${res['median_end']:6.2f} ${res['p05_end']:6.2f} | "
                    f"{res['p_dd_gt_25']:8.2f}% {res['p_ruin_lt_30']:6.2f}% "
                    f"{res['mean_mdd_pct']:5.1f}%"
                )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "BTC 5m v5-Chop live audit, realistic-latency ablation, and Monte Carlo compounding"
        )
    )
    parser.add_argument(
        "--db",
        type=str,
        default=None,
        help="Ledger DSN (default: PREDICT_SNAPSHOT_DSN / POLY_MM_PG_DSN / local dev PG)",
    )
    parser.add_argument("--canary", type=Path, default=DEFAULT_CANARY_CFG, help="Canary JSON")
    parser.add_argument("--paths", type=int, default=5000, help="Monte Carlo paths (default 5000)")
    parser.add_argument("--skip-backtest", action="store_true", help="Skip 201-window OOS replay")
    args = parser.parse_args()

    base_params = load_params(args.canary).model_copy(
        update={
            "max_fair_overpay": -0.015,
            "ma_tailwind_overpay_bonus": 0.01,
            "lazy_requote_max_ticks": 1,
            "soft_sl_loss_cents": 0.34,
            "soft_sl_opp_price": 0.74,
        }
    )
    _, live_clean_sh, live_adv_sh, _ = audit_live_snapshot(args.db or DEFAULT_SNAPSHOT_DSN)
    oos = {} if args.skip_backtest else run_oos_ablation(base_params)
    candidates = build_candidates(base_params, oos)
    print_sizing_ladders(candidates)
    run_monte_carlo_suite(candidates, live_clean_sh, live_adv_sh, n_paths=args.paths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
