"""Forensic audit of live GCP BTC 15m & 1h execution, latency, and microstructure.

Reads ``gcp_live.db`` read-only and produces:
1. Horizon-specific CLOB latency percentiles (5m vs 15m vs 1h + concurrent same-process
   natural experiment) and rejection / adverse-inflight rates.
2. Complete window-by-window autopsy of all live BTC 15m and BTC 1h settlements
   across Pure-Poly, MTF-Sniper, and legacy strategies (including flat-window diagnostics).
3. Live ``market_tape`` microstructure for 15m and 1h: spread by tau & favorite odds,
   complement desync, calibrated Binance-vs-Polymarket lag/mispricing & persistence,
   and restart-anchor / strike-mechanics audit.
4. Counterfactual replay of ``PurePolyStateMachine`` on all settled live 15m & 1h tape
   windows (passive shade, timing bounds, tail unlock, lead-hold guard, Capped-FAK Taker,
   and Hybrid Maker + Capped-FAK Taker).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import psycopg

from poly_mm.db import connect as pg_connect
from poly_mm.db import resolve_dsn
from poly_mm.pure_mm import PurePolyParams, PurePolyStateMachine
from poly_mm.state_machine import (
    BookTop,
    CancelOrder,
    OrderIntent,
    PlaceMakerBid,
    PlaceTakerBuy,
)

DEFAULT_DSN = os.environ.get("PREDICT_SNAPSHOT_DSN") or resolve_dsn(None)
_SQRT2 = math.sqrt(2.0)


def percentile(values: list[float], pct: float) -> float | None:
    """Compute linear-interpolated percentile in ``[0, 100]``."""
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct / 100.0
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[int(rank)]
    return ordered[lo] + (rank - lo) * (ordered[hi] - ordered[lo])


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / _SQRT2))


def inv_norm_cdf(p: float) -> float:
    lo, hi = -5.0, 5.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def twap_bs_up(spot: float, spot_open: float, tau: float, sigma_1m_bps: float) -> float:
    """60s TWAP-adjusted Binary Black-Scholes Up probability."""
    tau = max(1.0, tau)
    eff_tau = max(1.0, tau - 40.0) if tau >= 60.0 else max(0.25, (tau**3) / (3.0 * 3600.0))
    sig_1s = (sigma_1m_bps / 10_000.0) / math.sqrt(60.0)
    sig_tau = sig_1s * math.sqrt(eff_tau)
    if sig_tau <= 0.0:
        return 0.5
    d2 = (math.log(spot / spot_open) - 0.5 * sig_tau * sig_tau) / sig_tau
    return max(0.001, min(0.999, norm_cdf(d2)))


def spot_bs_up(spot: float, spot_open: float, tau: float, sigma_1m_bps: float) -> float:
    """Spot-at-expiry Binary Black-Scholes Up probability."""
    tau = max(1.0, tau)
    sig_1s = (sigma_1m_bps / 10_000.0) / math.sqrt(60.0)
    sig_tau = sig_1s * math.sqrt(tau)
    if sig_tau <= 0.0:
        return 0.5
    d2 = (math.log(spot / spot_open) - 0.5 * sig_tau * sig_tau) / sig_tau
    return max(0.001, min(0.999, norm_cdf(d2)))


def summarize_latencies(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "min": None, "p50": None, "p90": None, "p95": None, "max": None}
    return {
        "n": len(values),
        "min": round(min(values), 1),
        "p50": round(percentile(values, 50.0) or 0.0, 1),
        "p90": round(percentile(values, 90.0) or 0.0, 1),
        "p95": round(percentile(values, 95.0) or 0.0, 1),
        "max": round(max(values), 1),
    }


def audit_latency_and_execution(conn: psycopg.Connection) -> dict[str, Any]:
    """Section 1: Horizon & strategy CLOB latency, adverse_inflight, and rejection rates."""
    by_horizon: dict[tuple[int, str], list[float]] = defaultdict(list)
    by_strategy: dict[tuple[int, str, str], list[float]] = defaultdict(list)
    by_concurrent: dict[tuple[int, str, str], list[float]] = defaultdict(list)

    for row in conn.execute(
        """
        SELECT interval_mins, strategy_id, event_type, latency_ms, ts_bj
        FROM order_events
        WHERE event_type IN ('ACCEPTED', 'CANCELED', 'FILLED', 'REJECTED')
          AND latency_ms IS NOT NULL AND latency_ms >= 0
        """
    ):
        iv, sid, et, lat = (
            row["interval_mins"],
            row["strategy_id"],
            row["event_type"],
            float(row["latency_ms"]),
        )
        by_horizon[(iv, et)].append(lat)
        by_strategy[(iv, sid, et)].append(lat)
        if row["ts_bj"] >= "2026-12-07 09:35:00":
            by_concurrent[(iv, sid, et)].append(lat)

    # Submission / rejection / adverse rates per strategy
    exec_quality: list[dict[str, Any]] = []
    strategies = conn.execute(
        """
        SELECT DISTINCT interval_mins, strategy_id FROM (
            SELECT interval_mins, strategy_id FROM order_events
            UNION
            SELECT interval_mins, strategy_id FROM fills
        )
        ORDER BY interval_mins, strategy_id
        """
    ).fetchall()
    for sr in strategies:
        iv, sid = sr["interval_mins"], sr["strategy_id"]
        oe_counts = dict(
            conn.execute(
                """
                SELECT event_type, COUNT(*) FROM order_events
                WHERE interval_mins = %s AND strategy_id = %s
                GROUP BY event_type
                """,
                (iv, sid),
            ).fetchall()
        )
        po_rej = conn.execute(
            """
            SELECT COUNT(*) FROM order_events
            WHERE interval_mins = %s AND strategy_id = %s
              AND event_type = 'REJECTED' AND LOWER(COALESCE(reason, '')) LIKE '%post-only%'
            """,
            (iv, sid),
        ).fetchone()["count"]
        fak_rej = conn.execute(
            """
            SELECT COUNT(*) FROM order_events
            WHERE interval_mins = %s AND strategy_id = %s
              AND event_type = 'REJECTED' AND LOWER(COALESCE(reason, '')) LIKE '%fak%'
            """,
            (iv, sid),
        ).fetchone()["count"]
        fill_stats = conn.execute(
            """
            SELECT COUNT(*) n,
                   SUM(CASE WHEN liquidity='MAKER' THEN 1 ELSE 0 END) maker_n,
                   SUM(CASE WHEN liquidity='TAKER' THEN 1 ELSE 0 END) taker_n,
                   SUM(adverse_inflight) adv_n,
                   SUM(CASE WHEN intent='BUILD' THEN 1 ELSE 0 END) build_n,
                   SUM(CASE WHEN intent='BUILD' AND adverse_inflight=1 THEN 1 ELSE 0 END) build_adv
            FROM fills
            WHERE interval_mins = %s AND strategy_id = %s
            """,
            (iv, sid),
        ).fetchone()
        sub_m = oe_counts.get("SUBMIT_MAKER", 0)
        sub_t = oe_counts.get("SUBMIT_TAKER", 0)
        exec_quality.append(
            {
                "interval_mins": iv,
                "strategy_id": sid or "<legacy>",
                "submit_maker": sub_m,
                "submit_taker": sub_t,
                "accepted": oe_counts.get("ACCEPTED", 0),
                "canceled": oe_counts.get("CANCELED", 0),
                "cancel_queued": oe_counts.get("CANCEL_QUEUED", 0),
                "po_rejected": po_rej,
                "po_rej_rate_pct": round(100.0 * po_rej / sub_m, 2) if sub_m else 0.0,
                "fak_rejected": fak_rej,
                "fak_rej_rate_pct": round(100.0 * fak_rej / sub_t, 2) if sub_t else 0.0,
                "fills_total": fill_stats["n"] or 0,
                "fills_maker": fill_stats["maker_n"] or 0,
                "fills_taker": fill_stats["taker_n"] or 0,
                "adverse_inflight": fill_stats["adv_n"] or 0,
                "adverse_rate_pct": (
                    round(100.0 * (fill_stats["adv_n"] or 0) / fill_stats["n"], 2)
                    if fill_stats["n"]
                    else 0.0
                ),
                "build_adverse_rate_pct": (
                    round(100.0 * (fill_stats["build_adv"] or 0) / fill_stats["build_n"], 2)
                    if fill_stats["build_n"]
                    else 0.0
                ),
            }
        )

    # Taker slippage on 15m/1h/5m fills (compare fill price vs book ask at FILLED event)
    taker_slippage: list[dict[str, Any]] = []
    for row in conn.execute(
        """
        SELECT interval_mins, strategy_id, outcome, intent, price, up_ask, dn_ask, latency_ms
        FROM order_events
        WHERE event_type = 'FILLED' AND order_id IN (
            SELECT order_id FROM order_events WHERE event_type = 'SUBMIT_TAKER'
        )
        ORDER BY interval_mins, strategy_id, ts_ms
        """
    ):
        ask = row["up_ask"] if row["outcome"] == "Up" else row["dn_ask"]
        slip = round(row["price"] - ask, 4) if (row["price"] and ask) else None
        taker_slippage.append(
            {
                "interval_mins": row["interval_mins"],
                "strategy_id": row["strategy_id"],
                "intent": row["intent"],
                "fill_px": row["price"],
                "book_ask": ask,
                "slip": slip,
                "latency_ms": row["latency_ms"],
            }
        )

    return {
        "by_horizon": {
            f"{iv}m|{et}": summarize_latencies(vals)
            for (iv, et), vals in sorted(by_horizon.items())
        },
        "by_strategy": {
            f"{iv}m|{sid or '<legacy>'}|{et}": summarize_latencies(vals)
            for (iv, sid, et), vals in sorted(by_strategy.items())
        },
        "concurrent_same_process": {
            f"{iv}m|{sid}|{et}": summarize_latencies(vals)
            for (iv, sid, et), vals in sorted(by_concurrent.items())
        },
        "execution_quality": exec_quality,
        "taker_slippage_count": len(taker_slippage),
        "taker_slippage_samples": taker_slippage,
    }


def audit_window_autopsy(conn: psycopg.Connection) -> dict[str, Any]:
    """Section 2: Complete window-by-window autopsy for all 15m and 1h settlements."""
    fills_by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for f in conn.execute(
        """
        SELECT strategy_id, condition_id, ts_bj, outcome, intent, liquidity,
               qty, price, notional, fee, adverse_inflight, spot_mid
        FROM fills
        WHERE interval_mins IN (15, 60)
        ORDER BY ts_bj, id
        """
    ):
        fills_by_key[(f["strategy_id"], f["condition_id"])].append(dict(f))

    oe_by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for oe in conn.execute(
        """
        SELECT strategy_id, condition_id, ts_ms, ts_bj, event_type, outcome, intent,
               price, qty, reason, latency_ms
        FROM order_events
        WHERE interval_mins IN (15, 60)
        ORDER BY ts_ms, id
        """
    ):
        oe_by_key[(oe["strategy_id"], oe["condition_id"])].append(dict(oe))

    tape_meta: dict[tuple[str, str], dict[str, Any]] = {}
    for tm in conn.execute(
        """
        SELECT strategy_id, condition_id, window_start_sec, window_end_sec,
               COUNT(*) rows,
               ROUND(MIN(t_rel), 1) first_t, ROUND(MAX(t_rel), 1) last_t,
               ROUND(MAX(up_bid), 3) max_up_bid, ROUND(MAX(dn_bid), 3) max_dn_bid
        FROM market_tape
        WHERE interval_mins IN (15, 60)
        GROUP BY strategy_id, condition_id
        """
    ):
        tape_meta[(tm["strategy_id"], tm["condition_id"])] = dict(tm)

    windows_out: list[dict[str, Any]] = []
    strat_summary: dict[tuple[int, str], dict[str, Any]] = {}

    for w in conn.execute(
        """
        SELECT id, settled_at_bj, strategy_id, interval_mins, condition_id,
               winner, resolution_source, side_traded, spot_open, spot_close,
               up_shares, dn_shares, merged_shares, total_cost, total_fees,
               payout, net_pnl, maker_fills, taker_fills, flips
        FROM window_results
        WHERE interval_mins IN (15, 60)
        ORDER BY interval_mins, strategy_id, settled_at_bj
        """
    ):
        key = (w["strategy_id"], w["condition_id"])
        w_fills = fills_by_key.get(key, [])
        w_oe = oe_by_key.get(key, [])
        tmeta = tape_meta.get(key)
        dur_sec = float(w["interval_mins"] * 60)

        build_fills = [f for f in w_fills if f["intent"] == "BUILD"]
        tp_fills = [f for f in w_fills if f["intent"] == "TP_LOCK"]
        sl_fills = [f for f in w_fills if f["intent"] in ("SOFT_SL", "HARD_SL")]

        entry_px: float | None = None
        entry_liq = ""
        if build_fills:
            tot_q = sum(f["qty"] for f in build_fills)
            entry_px = round(sum(f["qty"] * f["price"] for f in build_fills) / tot_q, 4)
            liqs = sorted({f["liquidity"] for f in build_fills})
            entry_liq = "+".join(liqs)

        # Compute exact t_rel / tau of first fill from order_events or market_tape
        fill_t_rel: float | None = None
        fill_tau: float | None = None
        if tmeta and build_fills:
            ws = tmeta["window_start_sec"]
            first_fill_oe = next(
                (e for e in w_oe if e["event_type"] == "FILLED" and e["intent"] == "BUILD"),
                None,
            )
            if first_fill_oe is not None:
                fill_t_rel = round(first_fill_oe["ts_ms"] / 1000.0 - ws, 1)
                fill_tau = round(dur_sec - fill_t_rel, 1)
        if fill_t_rel is None and build_fills:
            # Estimate from settled_at_bj minus ~8s grace vs fill ts_bj
            row_t = conn.execute(
                """
                SELECT MIN(t_rel) AS min_t_rel FROM market_tape
                WHERE strategy_id = %s AND condition_id = %s AND (up_shares > 0 OR dn_shares > 0)
                """,
                key,
            ).fetchone()["min_t_rel"]
            if row_t is not None:
                fill_t_rel = round(float(row_t), 1)
                fill_tau = round(dur_sec - fill_t_rel, 1)

        exit_mode = "FLAT"
        if w_fills:
            if sl_fills:
                exit_mode = "SL"
            elif tp_fills:
                exit_mode = "TP_LOCK"
            else:
                exit_mode = "HOLD_EXPIRY"

        spot_ret_bps: float | None = None
        if w["spot_open"] and w["spot_close"] and w["spot_open"] > 0:
            spot_ret_bps = round((w["spot_close"] - w["spot_open"]) / w["spot_open"] * 10_000.0, 1)

        sub_cnt = sum(1 for e in w_oe if e["event_type"] in ("SUBMIT_MAKER", "SUBMIT_TAKER"))
        can_cnt = sum(1 for e in w_oe if e["event_type"] == "CANCELED")

        rec = {
            "id": w["id"],
            "settled_at_bj": w["settled_at_bj"],
            "interval_mins": w["interval_mins"],
            "strategy_id": w["strategy_id"] or "<legacy>",
            "cid": w["condition_id"][:12],
            "winner": w["winner"],
            "resolution_source": w["resolution_source"],
            "side_traded": w["side_traded"] or "-",
            "entry_px": entry_px,
            "entry_liq": entry_liq or "-",
            "fill_t_rel": fill_t_rel,
            "fill_tau": fill_tau,
            "exit_mode": exit_mode,
            "up_shares": round(w["up_shares"], 3),
            "dn_shares": round(w["dn_shares"], 3),
            "merged_shares": round(w["merged_shares"], 3),
            "cost": round(w["total_cost"], 3),
            "fees": round(w["total_fees"], 4),
            "net_pnl": round(w["net_pnl"], 4),
            "spot_ret_bps": spot_ret_bps,
            "orders_sub": sub_cnt,
            "orders_can": can_cnt,
            "max_up_bid": tmeta["max_up_bid"] if tmeta else None,
            "max_dn_bid": tmeta["max_dn_bid"] if tmeta else None,
        }
        windows_out.append(rec)

        skey = (w["interval_mins"], w["strategy_id"] or "<legacy>")
        agg = strat_summary.setdefault(
            skey,
            {
                "interval_mins": w["interval_mins"],
                "strategy_id": w["strategy_id"] or "<legacy>",
                "windows": 0,
                "traded": 0,
                "flat": 0,
                "wins": 0,
                "losses": 0,
                "tp_locks": 0,
                "hold_expiry": 0,
                "merged_windows": 0,
                "net_pnl": 0.0,
                "total_fees": 0.0,
                "total_cost": 0.0,
            },
        )
        agg["windows"] += 1
        if w["maker_fills"] + w["taker_fills"] == 0:
            agg["flat"] += 1
        else:
            agg["traded"] += 1
            if w["net_pnl"] > 1e-6:
                agg["wins"] += 1
            elif w["net_pnl"] < -1e-6:
                agg["losses"] += 1
            if exit_mode == "TP_LOCK":
                agg["tp_locks"] += 1
            elif exit_mode == "HOLD_EXPIRY":
                agg["hold_expiry"] += 1
            if w["merged_shares"] > 0:
                agg["merged_windows"] += 1
        agg["net_pnl"] = round(agg["net_pnl"] + w["net_pnl"], 4)
        agg["total_fees"] = round(agg["total_fees"] + w["total_fees"], 4)
        agg["total_cost"] = round(agg["total_cost"] + w["total_cost"], 3)

    return {
        "strategy_summary": list(strat_summary.values()),
        "windows": windows_out,
    }


def _tau_bucket(interval_mins: int, tau: float) -> str:
    if interval_mins == 15:
        if tau >= 600:
            return "600-900s"
        if tau >= 300:
            return "300-600s"
        if tau >= 120:
            return "120-300s"
        if tau >= 60:
            return "60-120s"
        return "0-60s"
    if tau >= 2400:
        return "2400-3600s"
    if tau >= 1200:
        return "1200-2400s"
    if tau >= 600:
        return "600-1200s"
    if tau >= 300:
        return "300-600s"
    return "0-300s"


def _odds_bucket(fav: float) -> str:
    if fav < 0.60:
        return "0.50-0.60"
    if fav < 0.70:
        return "0.60-0.70"
    if fav < 0.80:
        return "0.70-0.80"
    if fav < 0.90:
        return "0.80-0.90"
    if fav < 0.95:
        return "0.90-0.95"
    return "0.95-1.00"


def _ret_bucket(abs_ret_bps: float) -> str:
    if abs_ret_bps < 5.0:
        return "0-5bp"
    if abs_ret_bps < 15.0:
        return "5-15bp"
    if abs_ret_bps < 30.0:
        return "15-30bp"
    if abs_ret_bps < 60.0:
        return "30-60bp"
    return "60bp+"


def _episode_durations(
    series_by_win: dict[str, list[tuple[float, float]]],
    threshold: float,
    gap_sec: float = 10.0,
) -> dict[str, Any]:
    durs: list[float] = []
    for points in series_by_win.values():
        in_ep = False
        ep_sign = 0
        ep_start = 0.0
        prev_t = 0.0
        for t_rel, diff in points:
            sgn = 1 if diff >= threshold else (-1 if diff <= -threshold else 0)
            if sgn != 0 and (not in_ep or sgn != ep_sign or (t_rel - prev_t) > gap_sec):
                if in_ep:
                    durs.append(max(2.0, prev_t - ep_start))
                in_ep, ep_sign, ep_start = True, sgn, t_rel
            elif sgn == 0 and in_ep:
                durs.append(max(2.0, prev_t - ep_start))
                in_ep = False
            prev_t = t_rel
        if in_ep:
            durs.append(max(2.0, prev_t - ep_start))
    if not durs:
        return {"episodes": 0, "p50_s": None, "p90_s": None, "max_s": None}
    return {
        "episodes": len(durs),
        "p50_s": round(percentile(durs, 50.0) or 0.0, 1),
        "p90_s": round(percentile(durs, 90.0) or 0.0, 1),
        "max_s": round(max(durs), 1),
    }


def audit_market_tape_microstructure(conn: psycopg.Connection) -> dict[str, Any]:
    """Section 3: Live market_tape spread, desync, calibrated mispricing, and anchor audit."""
    out: dict[str, Any] = {}
    for iv, cal_sigma in ((15, 11.1), (60, 11.4)):
        rows = conn.execute(
            """
            SELECT m.condition_id, m.strategy_id, m.window_start_sec, m.window_end_sec,
                   m.t_rel, m.btc_mid, m.spot_open, m.up_bid, m.up_ask, m.dn_bid, m.dn_ask,
                   m.sigma_1m_bps, m.p_fair_up, w.winner
            FROM market_tape m
            LEFT JOIN window_results w
              ON w.condition_id = m.condition_id AND w.strategy_id = m.strategy_id
            WHERE m.interval_mins = %s
            ORDER BY m.condition_id, m.t_rel
            """,
            (iv,),
        ).fetchall()

        distinct_cids = {r["condition_id"] for r in rows}
        spreads_tau: dict[str, list[float]] = defaultdict(list)
        spreads_odds: dict[str, list[float]] = defaultdict(list)
        desyncs: list[float] = []

        # Identify clean-anchor windows (started <=5s from open, single spot_open)
        open_sets: dict[str, set[float]] = defaultdict(set)
        min_t_by_cid: dict[str, float] = {}
        for r in rows:
            cid = r["condition_id"]
            if r["spot_open"] is not None:
                open_sets[cid].add(round(float(r["spot_open"]), 1))
                min_t_by_cid[cid] = min(min_t_by_cid.get(cid, 1e9), float(r["t_rel"]))
        corrupted_cids = sorted(
            cid[:12]
            for cid, opens in open_sets.items()
            if len(opens) > 1 or min_t_by_cid[cid] > 5.0
        )
        clean_cids = {
            cid for cid, opens in open_sets.items() if len(opens) == 1 and min_t_by_cid[cid] <= 5.0
        }

        logged_by_tau: dict[str, list[float]] = defaultdict(list)
        cal_by_tau: dict[str, list[float]] = defaultdict(list)
        cal_by_ret: dict[str, list[float]] = defaultdict(list)
        cal_series: dict[str, list[tuple[float, float]]] = defaultdict(list)
        implied_sigs: list[float] = []
        rec_sigs: list[float] = []
        brier_mid: list[float] = []
        brier_logged: list[float] = []
        brier_twap: list[float] = []
        brier_spot: list[float] = []
        edge_cal_3c: list[float] = []
        win_edges_cal: dict[str, list[float]] = defaultdict(list)

        for r in rows:
            dur = float(r["window_end_sec"] - r["window_start_sec"])
            tau = max(0.0, dur - float(r["t_rel"]))
            ub, ua, db, da = r["up_bid"], r["up_ask"], r["dn_bid"], r["dn_ask"]
            tb = _tau_bucket(iv, tau)
            if ub and ua and ua > ub:
                sp = round(ua - ub, 4)
                spreads_tau[tb].append(sp)
                fav = max(ub, db or 0.0)
                spreads_odds[_odds_bucket(fav)].append(sp)
            if ub and da and ub > 0 and da > 0:
                desyncs.append(abs(ub + da - 1.0))

            if (
                r["btc_mid"]
                and r["spot_open"]
                and ub
                and ua
                and db
                and da
                and r["p_fair_up"] is not None
            ):
                mid_up = 0.25 * (ub + ua + 2.0 - db - da)
                logged_by_tau[tb].append(r["p_fair_up"] - mid_up)
                if r["sigma_1m_bps"] is not None:
                    rec_sigs.append(float(r["sigma_1m_bps"]))
                ret_bps = (r["btc_mid"] - r["spot_open"]) / r["spot_open"] * 10_000.0

                if r["condition_id"] in clean_cids:
                    p_twap = twap_bs_up(r["btc_mid"], r["spot_open"], tau, cal_sigma)
                    p_spot = spot_bs_up(r["btc_mid"], r["spot_open"], tau, cal_sigma)
                    p_ref = p_twap if iv == 15 else p_spot
                    diff_cal = p_ref - mid_up
                    cal_by_tau[tb].append(diff_cal)
                    cal_by_ret[_ret_bucket(abs(ret_bps))].append(diff_cal)
                    cal_series[r["condition_id"]].append((float(r["t_rel"]), diff_cal))

                    if 0.15 < mid_up < 0.85 and abs(ret_bps) >= 10.0 and tau >= 30.0:
                        z_mkt = inv_norm_cdf(mid_up)
                        if z_mkt * ret_bps > 0 and abs(z_mkt) > 0.2:
                            imp = abs(ret_bps / z_mkt) / math.sqrt(tau / 60.0)
                            if 0.5 < imp < 100.0:
                                implied_sigs.append(imp)

                    if r["winner"] in ("Up", "Down"):
                        y = 1.0 if r["winner"] == "Up" else 0.0
                        brier_mid.append((mid_up - y) ** 2)
                        brier_logged.append((r["p_fair_up"] - y) ** 2)
                        brier_twap.append((p_twap - y) ** 2)
                        brier_spot.append((p_spot - y) ** 2)
                        if abs(diff_cal) >= 0.03:
                            edge = (1.0 if diff_cal > 0 else -1.0) * (y - mid_up)
                            edge_cal_3c.append(edge)
                            win_edges_cal[r["condition_id"]].append(edge)

        def _fmt_spread(bucket_map: dict[str, list[float]]) -> dict[str, Any]:
            res: dict[str, Any] = {}
            for k, vals in bucket_map.items():
                res[k] = {
                    "n": len(vals),
                    "p50": round(percentile(vals, 50.0) or 0.0, 3),
                    "p90": round(percentile(vals, 90.0) or 0.0, 3),
                    "p95": round(percentile(vals, 95.0) or 0.0, 3),
                    "gt_4c_pct": round(100.0 * sum(x > 0.04 + 1e-9 for x in vals) / len(vals), 2),
                }
            return res

        def _fmt_diff(bucket_map: dict[str, list[float]]) -> dict[str, Any]:
            res: dict[str, Any] = {}
            for k, vals in bucket_map.items():
                av = [abs(x) for x in vals]
                res[k] = {
                    "n": len(vals),
                    "mean": round(statistics.mean(vals), 4),
                    "abs_p50": round(percentile(av, 50.0) or 0.0, 4),
                    "abs_p90": round(percentile(av, 90.0) or 0.0, 4),
                    "abs_p95": round(percentile(av, 95.0) or 0.0, 4),
                    "ge_3c_pct": round(100.0 * sum(x >= 0.03 for x in av) / len(av), 1),
                    "ge_5c_pct": round(100.0 * sum(x >= 0.05 for x in av) / len(av), 1),
                }
            return res

        win_means = [statistics.mean(v) for v in win_edges_cal.values()]
        out[f"{iv}m"] = {
            "total_rows": len(rows),
            "distinct_windows": len(distinct_cids),
            "clean_anchor_windows": len(clean_cids),
            "corrupted_or_late_windows": corrupted_cids,
            "spread_by_tau": _fmt_spread(spreads_tau),
            "spread_by_odds": _fmt_spread(dict(sorted(spreads_odds.items()))),
            "complement_desync": {
                "n": len(desyncs),
                "ge_1_5c_count": sum(x >= 0.015 - 1e-9 for x in desyncs),
                "ge_1_5c_pct": (
                    round(100.0 * sum(x >= 0.015 - 1e-9 for x in desyncs) / len(desyncs), 2)
                    if desyncs
                    else 0.0
                ),
                "p95": round(percentile(desyncs, 95.0) or 0.0, 4),
                "p99": round(percentile(desyncs, 99.0) or 0.0, 4),
                "max": round(max(desyncs), 4) if desyncs else 0.0,
            },
            "vol_calibration": {
                "recorded_sigma_1m_p50": (
                    round(statistics.median(rec_sigs), 2) if rec_sigs else None
                ),
                "market_implied_sigma_1m_p50": (
                    round(statistics.median(implied_sigs), 2) if implied_sigs else None
                ),
                "calibrated_sigma_used": cal_sigma,
            },
            "brier_clean": {
                "market_mid_up": round(statistics.mean(brier_mid), 4) if brier_mid else None,
                "logged_p_fair_up": (
                    round(statistics.mean(brier_logged), 4) if brier_logged else None
                ),
                "twap_bs_cal": round(statistics.mean(brier_twap), 4) if brier_twap else None,
                "spot_bs_cal": round(statistics.mean(brier_spot), 4) if brier_spot else None,
            },
            "logged_mispricing_by_tau": _fmt_diff(logged_by_tau),
            "calibrated_mispricing_by_tau": _fmt_diff(cal_by_tau),
            "calibrated_mispricing_by_ret": _fmt_diff(cal_by_ret),
            "calibrated_persistence": {
                "ge_3c": _episode_durations(cal_series, 0.03),
                "ge_5c": _episode_durations(cal_series, 0.05),
                "ge_8c": _episode_durations(cal_series, 0.08),
            },
            "calibrated_realized_edge_ge_3c": {
                "ticks": len(edge_cal_3c),
                "tick_mean": round(statistics.mean(edge_cal_3c), 4) if edge_cal_3c else None,
                "windows": len(win_means),
                "positive_windows": sum(1 for m in win_means if m > 0),
                "window_mean": round(statistics.mean(win_means), 4) if win_means else None,
            },
        }
    return out


def _load_settled_tape_windows(
    conn: psycopg.Connection, interval_mins: int
) -> dict[str, tuple[list[dict[str, Any]], str]]:
    winners: dict[str, str] = {}
    for w in conn.execute(
        "SELECT condition_id, winner FROM window_results WHERE interval_mins = %s",
        (interval_mins,),
    ):
        if w["winner"] in ("Up", "Down"):
            winners[w["condition_id"]] = w["winner"]

    by_cid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in conn.execute(
        """
        SELECT condition_id, ts_ms, window_start_sec, window_end_sec,
               t_rel, up_bid, up_ask, dn_bid, dn_ask
        FROM market_tape
        WHERE interval_mins = %s AND up_bid IS NOT NULL AND dn_bid IS NOT NULL
        ORDER BY condition_id, ts_ms
        """,
        (interval_mins,),
    ):
        if r["condition_id"] in winners:
            by_cid[r["condition_id"]].append(r)

    settled: dict[str, tuple[list[dict[str, Any]], str]] = {}
    for cid, wrows in by_cid.items():
        dedup: list[dict[str, Any]] = []
        last_ts = -1
        for r in wrows:
            if r["ts_ms"] != last_ts:
                dedup.append(r)
                last_ts = r["ts_ms"]
        if len(dedup) >= 30:
            settled[cid] = (dedup, winners[cid])
    return settled


def _replay_pure_poly(
    windows: dict[str, tuple[list[dict[str, Any]], str]],
    interval_mins: int,
    params_dict: dict[str, Any],
    *,
    clip: float,
    hybrid_taker_min_ask: float | None = None,
    hybrid_taker_max_ask: float = 0.96,
) -> dict[str, Any]:
    """Replay PurePolyStateMachine (plus optional Hybrid Maker + Capped-FAK Taker) on live tape."""
    params = PurePolyParams.for_interval(
        interval_mins, order_size=clip, max_net_shares=clip, **params_dict
    )
    wins = losses = flats = tp_locks = sl_exits = taker_entries = maker_entries = 0
    total_pnl = 0.0
    entry_prices: list[float] = []

    for cid, (wrows, winner) in sorted(windows.items()):
        ws_ns = int(wrows[0]["window_start_sec"]) * 1_000_000_000
        we_ns = int(wrows[0]["window_end_sec"]) * 1_000_000_000
        sm = PurePolyStateMachine(cid, ws_ns, we_ns, params)
        oid_seq = 0

        for r in wrows:
            ts_ns = int(r["ts_ms"]) * 1_000_000
            ub = BookTop(bid=r["up_bid"], ask=r["up_ask"], bid_size=100.0, ask_size=100.0)
            db = BookTop(bid=r["dn_bid"], ask=r["dn_ask"], bid_size=100.0, ask_size=100.0)

            ao = sm.active_order
            if ao is not None:
                sb = ub if ao.outcome == "Up" else db
                if sb.ask <= ao.price + 1e-9:
                    if ao.intent == OrderIntent.BUILD:
                        entry_prices.append(ao.price)
                        maker_entries += 1
                    sm.on_fill(
                        ao.outcome,
                        ao.size,
                        ao.price,
                        False,
                        ts_ns,
                        0.0,
                        ao.client_order_id,
                        ao.intent,
                        True,
                    )

            acts = sm.on_book_update(ts_ns, ub, db)
            for a in acts:
                if isinstance(a, CancelOrder):
                    sm.on_order_canceled(a.client_order_id)
                elif isinstance(a, PlaceMakerBid):
                    oid_seq += 1
                    oid = f"SIM-{oid_seq}"
                    sb = ub if a.outcome == "Up" else db
                    if a.price < sb.ask - 1e-9:
                        sm.on_order_acked(oid, a.outcome, a.price, a.size, a.intent, ts_ns)
                        sm.on_order_venue_accepted(oid, ts_ns + 100_000_000)
                elif isinstance(a, PlaceTakerBuy):
                    sb = ub if a.outcome == "Up" else db
                    if sb.ask <= a.max_price + 1e-9:
                        fee = a.shares * params.taker_fee_theta * sb.ask * (1.0 - sb.ask)
                        if a.intent == OrderIntent.BUILD:
                            entry_prices.append(sb.ask)
                            taker_entries += 1
                        sm.on_fill(
                            a.outcome, a.shares, sb.ask, True, ts_ns, fee, None, a.intent, True
                        )

            # Optional Hybrid Maker -> Capped-FAK Taker promotion when favorite enters strong tail
            if (
                hybrid_taker_min_ask is not None
                and sm.dominant_side is None
                and sm.tp_cycles == 0
                and sm.sl_exits == 0
            ):
                t_rel = (ts_ns - ws_ns) / 1e9
                tau = (we_ns - ts_ns) / 1e9
                if t_rel >= params.entry_start_sec and tau > params.entry_cutoff_sec:
                    side = "Up" if ub.bid >= db.bid else "Down"
                    sb = ub if side == "Up" else db
                    held = (
                        (ts_ns - sm._hold_since_ns) / 1e9
                        if (sm._hold_side == side and sm._hold_since_ns > 0)
                        else 0.0
                    )
                    if (
                        hybrid_taker_min_ask <= sb.ask <= hybrid_taker_max_ask
                        and (sb.ask - sb.bid) <= params.max_book_spread + 1e-9
                        and held >= params.min_lead_hold_sec - 1e-9
                    ):
                        if sm.active_order is not None:
                            sm.on_order_canceled(sm.active_order.client_order_id)
                        fee = clip * params.taker_fee_theta * sb.ask * (1.0 - sb.ask)
                        entry_prices.append(sb.ask)
                        taker_entries += 1
                        sm.on_fill(
                            side, clip, sb.ask, True, ts_ns, fee, None, OrderIntent.BUILD, True
                        )

        cost = sm.up_cost + sm.dn_cost + sm.total_fees
        pay = sm.merged_shares + (sm.up_shares if winner == "Up" else sm.dn_shares)
        pnl = pay - cost
        if sm.maker_fills + sm.taker_fills == 0:
            flats += 1
        else:
            total_pnl += pnl
            tp_locks += sm.tp_cycles
            sl_exits += sm.sl_exits
            if pnl > 1e-6:
                wins += 1
            elif pnl < -1e-6:
                losses += 1

    traded = wins + losses
    return {
        "windows": len(windows),
        "traded": traded,
        "flats": flats,
        "wins": wins,
        "losses": losses,
        "wr_pct": round(100.0 * wins / traded, 1) if traded else 0.0,
        "net_pnl": round(total_pnl, 2),
        "pnl_per_trade": round(total_pnl / traded, 3) if traded else 0.0,
        "tp_locks": tp_locks,
        "sl_exits": sl_exits,
        "maker_entries": maker_entries,
        "taker_entries": taker_entries,
        "avg_entry_px": round(statistics.mean(entry_prices), 3) if entry_prices else None,
    }


def audit_counterfactuals(conn: psycopg.Connection) -> dict[str, Any]:
    """Section 3d: Counterfactual ablation of Pure-15m and Pure-1h on live settled tape."""
    w15 = _load_settled_tape_windows(conn, 15)
    w60 = _load_settled_tape_windows(conn, 60)

    base_15: dict[str, Any] = {
        "entry_start_sec": 360.0,
        "entry_cutoff_sec": 120.0,
        "early_ramp_sec": 0.0,
        "early_cap_frac": 1.0,
        "entry_min_price": 0.70,
        "entry_max_price": 0.92,
        "bid_offset_ticks": 1,
        "lazy_requote_max_ticks": 4,
        "min_order_rest_sec": 10.0,
        "keep_cheap_resting_bid": True,
        "sticky_resting_bid": True,
        "min_lead_hold_sec": 15.0,
        "max_book_spread": 0.04,
        "book_whipsaw_max_crosses": 0,
        "book_shock_cents": 0.0,
        "no_add_higher": True,
        "max_flips": 0,
        "tp_lock_enabled": True,
        "tp_max_opp_price": 0.04,
        "tp_min_lock_profit": 0.05,
        "tp_min_tau_sec": 90.0,
        "post_tp_lockout": True,
        "soft_sl_loss_cents": 0.28,
        "soft_sl_opp_price": 0.65,
        "hard_sl_loss_cents": 0.36,
        "hard_sl_opp_price": 0.72,
        "taker_fee_theta": 0.05,
    }
    specs_15: list[tuple[str, dict[str, Any], float | None]] = [
        ("LIVE_BASE (off=1, 360..780, 0.70-0.92, hold=15s)", {}, None),
        ("off=0 (join best bid)", {"bid_offset_ticks": 0}, None),
        ("off=2 (deeper passive)", {"bid_offset_ticks": 2}, None),
        ("start=240s (earlier)", {"entry_start_sec": 240.0}, None),
        ("start=180s (very early)", {"entry_start_sec": 180.0}, None),
        ("start=450s (later)", {"entry_start_sec": 450.0}, None),
        ("cutoff=60s (extend late)", {"entry_cutoff_sec": 60.0}, None),
        ("max_px=0.96 (unlock tail)", {"entry_max_price": 0.96}, None),
        ("hold=0s (no lead hold)", {"min_lead_hold_sec": 0.0}, None),
        ("taker_fak 0.70-0.92", {"entry_mode": "taker_fak", "bid_offset_ticks": 0}, None),
        (
            "taker_fak 0.85-0.96 (no SL)",
            {
                "entry_mode": "taker_fak",
                "entry_min_price": 0.85,
                "entry_max_price": 0.96,
                "sl_enabled": False,
            },
            None,
        ),
        (
            "taker_fak 0.88-0.96 cut=60 (no SL)",
            {
                "entry_mode": "taker_fak",
                "entry_min_price": 0.88,
                "entry_max_price": 0.96,
                "entry_cutoff_sec": 60.0,
                "sl_enabled": False,
            },
            None,
        ),
        (
            "HYBRID Maker 0.70-0.86 + FAK 0.86-0.96",
            {"entry_max_price": 0.86},
            0.86,
        ),
        (
            "HYBRID Maker 0.70-0.86 + FAK 0.86-0.96 cut=60",
            {"entry_max_price": 0.86, "entry_cutoff_sec": 60.0},
            0.86,
        ),
    ]

    base_60: dict[str, Any] = {
        "entry_start_sec": 1440.0,
        "entry_cutoff_sec": 300.0,
        "early_ramp_sec": 0.0,
        "early_cap_frac": 1.0,
        "entry_min_price": 0.70,
        "entry_max_price": 0.92,
        "bid_offset_ticks": 1,
        "lazy_requote_max_ticks": 4,
        "min_order_rest_sec": 15.0,
        "keep_cheap_resting_bid": True,
        "sticky_resting_bid": True,
        "min_lead_hold_sec": 30.0,
        "max_book_spread": 0.04,
        "book_whipsaw_max_crosses": 0,
        "book_shock_cents": 0.0,
        "no_add_higher": True,
        "max_flips": 0,
        "tp_lock_enabled": True,
        "tp_max_opp_price": 0.04,
        "tp_min_lock_profit": 0.05,
        "tp_min_tau_sec": 300.0,
        "post_tp_lockout": True,
        "soft_sl_loss_cents": 0.28,
        "soft_sl_opp_price": 0.65,
        "hard_sl_loss_cents": 0.36,
        "hard_sl_opp_price": 0.72,
        "taker_fee_theta": 0.01,
    }
    specs_60: list[tuple[str, dict[str, Any], float | None]] = [
        ("LIVE_BASE (off=1, 1440..3300, 0.70-0.92, h=30s)", {}, None),
        ("off=0 (join best bid)", {"bid_offset_ticks": 0}, None),
        ("start=900s (15m in)", {"entry_start_sec": 900.0}, None),
        ("max_px=0.96 (unlock tail)", {"entry_max_price": 0.96}, None),
        (
            "taker_fak 0.80-0.96 (1% fee, no SL)",
            {
                "entry_mode": "taker_fak",
                "entry_min_price": 0.80,
                "entry_max_price": 0.96,
                "sl_enabled": False,
            },
            None,
        ),
        (
            "HYBRID Maker 0.70-0.86 + FAK 0.86-0.96",
            {"entry_max_price": 0.86, "bid_offset_ticks": 0},
            0.86,
        ),
    ]

    return {
        "btc_15m": [
            {"variant": name}
            | _replay_pure_poly(w15, 15, base_15 | ov, clip=8.0, hybrid_taker_min_ask=hyb)
            for name, ov, hyb in specs_15
        ],
        "btc_1h": [
            {"variant": name}
            | _replay_pure_poly(w60, 60, base_60 | ov, clip=5.0, hybrid_taker_min_ask=hyb)
            for name, ov, hyb in specs_60
        ],
    }


def print_report(results: dict[str, Any]) -> None:
    print("=" * 88)
    print("SECTION 1: HORIZON-SPECIFIC CLOB LATENCY & EXECUTION QUALITY")
    print("=" * 88)
    print("\n-- Latency by Horizon (ms) --")
    for k, s in results["latency"]["by_horizon"].items():
        print(
            f"  {k:16s} | n={s['n']:4d} | min={s['min']:6.1f} | p50={s['p50']:6.1f} "
            f"| p90={s['p90']:6.1f} | p95={s['p95']:6.1f} | max={s['max']:7.1f}"
        )

    print("\n-- Concurrent Same-Process Natural Experiment (>= 09:35 BJ, ms) --")
    for k, s in results["latency"]["concurrent_same_process"].items():
        print(
            f"  {k:34s} | n={s['n']:3d} | min={s['min']:6.1f} | p50={s['p50']:6.1f} "
            f"| p90={s['p90']:6.1f} | max={s['max']:7.1f}"
        )

    print("\n-- Execution Quality by Strategy --")
    for eq in results["latency"]["execution_quality"]:
        print(
            f"  {eq['interval_mins']:2d}m {eq['strategy_id']:18s} | subM={eq['submit_maker']:3d} "
            f"subT={eq['submit_taker']:3d} | poRej={eq['po_rejected']:2d} "
            f"({eq['po_rej_rate_pct']:4.1f}%) | fakRej={eq['fak_rejected']:3d} "
            f"({eq['fak_rej_rate_pct']:5.1f}%) | fills={eq['fills_total']:3d} "
            f"(M={eq['fills_maker']:3d}/T={eq['fills_taker']:2d}) "
            f"| adv={eq['adverse_inflight']:2d} ({eq['adverse_rate_pct']:4.1f}%)"
        )

    print("\n" + "=" * 88)
    print("SECTION 2: LIVE 15M & 1H WINDOW AUTOPSY SUMMARY")
    print("=" * 88)
    for ss in results["autopsy"]["strategy_summary"]:
        wr = 100.0 * ss["wins"] / ss["traded"] if ss["traded"] else 0.0
        print(
            f"  {ss['interval_mins']:2d}m {ss['strategy_id']:18s} | w={ss['windows']:2d} "
            f"| tr={ss['traded']:2d} flat={ss['flat']:2d} "
            f"| W/L={ss['wins']}/{ss['losses']} ({wr:5.1f}%) "
            f"| TP={ss['tp_locks']} hold={ss['hold_expiry']} merged={ss['merged_windows']} "
            f"| PnL=${ss['net_pnl']:+6.2f} fees=${ss['total_fees']:.4f}"
        )

    print("\n" + "=" * 88)
    print("SECTION 3: LIVE MARKET_TAPE MICROSTRUCTURE & COUNTERFACTUALS")
    print("=" * 88)
    for iv_key, m in results["microstructure"].items():
        vc = m["vol_calibration"]
        cd = m["complement_desync"]
        br = m["brier_clean"]
        ce = m["calibrated_realized_edge_ge_3c"]
        print(
            f"\n-- {iv_key}: {m['total_rows']} rows, {m['distinct_windows']}w "
            f"(clean_anchor={m['clean_anchor_windows']}w, "
            f"corrupted/late={m['corrupted_or_late_windows']}) --"
        )
        print(
            f"  Desync >=1.5c: {cd['ge_1_5c_count']}/{cd['n']} ({cd['ge_1_5c_pct']}%) "
            f"p99={cd['p99']} max={cd['max']}"
        )
        print(
            f"  Vol: recorded_p50={vc['recorded_sigma_1m_p50']}bp vs "
            f"market_implied_p50={vc['market_implied_sigma_1m_p50']}bp"
        )
        print(
            f"  Brier(clean): mid={br['market_mid_up']} logged_pf={br['logged_p_fair_up']} "
            f"twap_bs={br['twap_bs_cal']} spot_bs={br['spot_bs_cal']}"
        )
        print(
            f"  Calibrated |diff|>=3c edge: tick={ce['tick_mean']} (n={ce['ticks']}), "
            f"win={ce['window_mean']} ({ce['positive_windows']}/{ce['windows']} pos)"
        )
        print(f"  Calibrated persistence: {m['calibrated_persistence']}")

    for key in ("btc_15m", "btc_1h"):
        print(f"\n-- Counterfactual Replay: {key.upper()} --")
        for row in results["counterfactuals"][key]:
            print(
                f"  {row['variant']:48s} | tr={row['traded']:2d}/{row['windows']:2d} "
                f"| W/L={row['wins']:2d}/{row['losses']:2d} ({row['wr_pct']:5.1f}%) "
                f"| PnL=${row['net_pnl']:+6.2f} (${row['pnl_per_trade']:+.3f}/tr) "
                f"| TP={row['tp_locks']:2d} SL={row['sl_exits']} "
                f"M/T={row['maker_entries']:2d}/{row['taker_entries']:2d} "
                f"avgPx={row['avg_entry_px']}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Live GCP BTC 15m & 1h forensic audit")
    parser.add_argument(
        "--db",
        type=str,
        default=None,
        help="Ledger DSN (default: PREDICT_SNAPSHOT_DSN / POLY_MM_PG_DSN / local dev PG)",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    dsn = args.db or DEFAULT_DSN
    conn = pg_connect(resolve_dsn(dsn))
    conn.row_factory = psycopg.rows.dict_row
    try:
        results = {
            "db_path": dsn,
            "latency": audit_latency_and_execution(conn),
            "autopsy": audit_window_autopsy(conn),
            "microstructure": audit_market_tape_microstructure(conn),
            "counterfactuals": audit_counterfactuals(conn),
        }
    finally:
        conn.close()

    print_report(results)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
