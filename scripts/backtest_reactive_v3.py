#!/usr/bin/env python3
"""Comprehensive backtest harness comparing v3.0 / v3.1 / v3.2 on real Polymarket ticks & OOS data.

Runs three complementary validations:
1. Live-trade counterfactual audit on recorded `taker_trades` & `maker_orders` (exact real fills).
2. Full tick-by-tick real Polymarket orderbook replay (`market_ticks` + `windows`).
3. Large-scale 10-day out-of-sample calibration check on `data/*_1m.parquet` (~38k points).
"""

from __future__ import annotations

import argparse
import math
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from predict.strategies.reactive_inplay import (
    compute_asset_feature_frame,
    load_reactive_bundle,
    polymarket_fee,
)
from scripts.reactive_paper_service import _calibrate_live_prob, _evaluate_dyn_exit


def _ll_scalar(p: float, y: int) -> float:
    pc = min(0.9999, max(1e-4, float(p)))
    return -(y * math.log(pc) + (1 - y) * math.log(1.0 - pc))


def _ll_array(p: np.ndarray, y: np.ndarray) -> float:
    pc = np.clip(p, 1e-4, 1.0 - 1e-4)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def _eval_dyn_exit_v32(
    *,
    horizon_min: int,
    held_s: float,
    secs_left: float,
    cost_px: float,
    net_bid: float,
    p_side: float,
    side_d_slp: float,
) -> str | None:
    tp_min_hold = 45.0 if horizon_min >= 15 else 20.0
    cl_min_hold = 60.0 if horizon_min >= 15 else 30.0
    cl_min_left = 120.0 if horizon_min >= 15 else 60.0
    if (
        held_s >= tp_min_hold
        and net_bid >= (cost_px + 0.08)
        and (
            (net_bid > p_side + 0.025)
            or (net_bid > p_side + 0.015 and side_d_slp < -0.20)
        )
    ):
        return "止盈"
    if (
        held_s >= cl_min_hold
        and secs_left >= cl_min_left
        and net_bid >= 0.35
        and net_bid < (cost_px + 0.01)
        and net_bid > (p_side + 0.020)
        and p_side < (cost_px - 0.050)
    ):
        return "止损"
    return None


def run_live_counterfactual(con: sqlite3.Connection, ts_min: float, title: str) -> None:
    print(f"\n=== [BACKTEST 1] LIVE EXECUTED TRADES COUNTERFACTUAL ({title}, $10/trade) ===")
    trows = con.execute(
        """
        SELECT t.*, w.up_won AS w_up_won, w.taker_fee_rate
        FROM taker_trades t JOIN windows w ON t.slug = w.slug
        WHERE t.settled = 1 AND t.trigger_ts >= ?
        ORDER BY t.id
        """,
        (ts_min,),
    ).fetchall()

    # Taker: Compare Hold vs Actual vs v3.2 DynExit vs v3.3 DynExit (same 10s grid & 0.5c slip)
    def eval_taker_set(
        rows: list[sqlite3.Row],
        *,
        slip_cap: float | None,
        knife: float | None,
        cold: float,
        dyn_fn=_evaluate_dyn_exit,
    ) -> tuple[int, int, float, float]:
        n = w_cnt = 0
        hold_tot = dyn_tot = 0.0
        for r in rows:
            elapsed = r["horizon_min"] * 60 - r["secs_to_end_entry"]
            if elapsed < cold:
                continue
            if slip_cap is not None and (r["slip_1200ms_c"] or 0.0) > slip_cap:
                continue
            sgn = 1.0 if r["side"] == "UP" else -1.0
            if knife is not None and ((r["eth_d_slope_5s"] or 0.0) * sgn) < -knife:
                continue
            scale = 10.0 / float(r["fill_cost_usd"])
            hp = float(r["hold_pnl_usd"] or 0.0) * scale
            tks = con.execute(
                "SELECT ts, secs_to_end, p_model, yes_bid, no_bid, eth_d_slope_5s "
                "FROM market_ticks WHERE slug=? AND ts >= ? ORDER BY ts",
                (r["slug"], r["fill_ts"] or r["trigger_ts"]),
            ).fetchall()
            fee_r = float(r["taker_fee_rate"])
            cost_px = float(r["fill_cost_usd"]) / float(r["fill_shares"])
            shares10 = 10.0 / cost_px
            ex_pnl = hp
            for tk in tks:
                bid = tk["yes_bid"] if r["side"] == "UP" else tk["no_bid"]
                if bid is None or bid <= 0.01:
                    continue
                p_raw = float(tk["p_model"])
                p_side = p_raw if r["side"] == "UP" else (1.0 - p_raw)
                net_b = bid - float(polymarket_fee(bid, fee_r))
                side_slp = (tk["eth_d_slope_5s"] or 0.0) * sgn
                reason = dyn_fn(
                    horizon_min=r["horizon_min"],
                    held_s=tk["ts"] - (r["fill_ts"] or r["trigger_ts"]),
                    secs_left=tk["secs_to_end"],
                    cost_px=cost_px,
                    net_bid=net_b,
                    p_side=p_side,
                    side_d_slp=side_slp,
                )
                if reason is not None:
                    ex_b = max(0.01, bid - 0.005)
                    ex_pnl = shares10 * (ex_b - float(polymarket_fee(ex_b, fee_r))) - 10.0
                    break
            n += 1
            if ex_pnl > 0:
                w_cnt += 1
            hold_tot += hp
            dyn_tot += ex_pnl
        return n, w_cnt, hold_tot, dyn_tot

    act_n = len(trows)
    act_w = sum(
        1
        for r in trows
        if ((r["exit_pnl_usd"] if r["exit_pnl_usd"] is not None else r["hold_pnl_usd"]) or 0) > 0
    )
    act_hold = sum(
        float(r["hold_pnl_usd"] or 0) * (10.0 / float(r["fill_cost_usd"])) for r in trows
    )
    act_dyn = sum(
        float((r["exit_pnl_usd"] if r["exit_pnl_usd"] is not None else r["hold_pnl_usd"]) or 0)
        * (10.0 / float(r["fill_cost_usd"]))
        for r in trows
    )
    print(
        f"  TAKER Actual Recorded            | {act_w:2d}/{act_n:2d} "
        f"({act_w / max(1, act_n) * 100:4.1f}%) | Hold=${act_hold:+7.2f} | Dyn=${act_dyn:+7.2f}"
    )
    for lbl, kw in [
        (
            "TAKER v3.2 DynExit (all fills)",
            dict(slip_cap=None, knife=None, cold=0.0, dyn_fn=_eval_dyn_exit_v32),
        ),
        (
            "TAKER v3.3 DynExit (all fills)",
            dict(slip_cap=None, knife=None, cold=0.0, dyn_fn=_evaluate_dyn_exit),
        ),
        (
            "TAKER v3.3 (slip<=1.05c + 30s)",
            dict(slip_cap=1.05, knife=None, cold=30.0, dyn_fn=_evaluate_dyn_exit),
        ),
    ]:
        n, w, hp, dp = eval_taker_set(trows, **kw)
        print(
            f"  {lbl:32s} | {w:2d}/{n:2d} ({w / max(1, n) * 100:4.1f}%) | "
            f"Hold=${hp:+7.2f} | Dyn=${dp:+7.2f}"
        )

    # Maker: Compare Actual Hold vs v3.2 vs v3.3 (TTL 5s/8s + Cut 120s/240s + DynExit)
    mrows = con.execute(
        """
        SELECT m.*, w.up_won AS w_up_won, w.taker_fee_rate
        FROM maker_orders m JOIN windows w ON m.slug = w.slug
        WHERE m.status = 'FILLED' AND m.settled = 1 AND m.post_ts >= ?
        ORDER BY m.slug, m.done_ts
        """,
        (ts_min,),
    ).fetchall()

    def eval_maker_set(
        rows: list[sqlite3.Row],
        *,
        max_per_win: int,
        min_ev_fill: float | None,
        use_dyn: bool,
        dyn_fn=_evaluate_dyn_exit,
        ttl_5: float = 999.0,
        ttl_15: float = 999.0,
        cut_5: float = 0.0,
        cut_15: float = 0.0,
    ) -> tuple[int, int, float, float]:
        seen_win: dict[str, int] = defaultdict(int)
        n = w_cnt = 0
        hold_tot = dyn_tot = 0.0
        for r in rows:
            h = r["horizon_min"]
            delay = float(r["done_ts"] - r["post_ts"])
            if delay > (ttl_5 if h <= 5 else ttl_15):
                continue
            if float(r["secs_to_end_post"]) < (cut_5 if h <= 5 else cut_15):
                continue
            if seen_win[r["slug"]] >= max_per_win:
                continue
            tks = con.execute(
                "SELECT ts, secs_to_end, p_model, yes_bid, no_bid, eth_d_slope_5s "
                "FROM market_ticks WHERE slug=? AND ts >= ? - 3 ORDER BY ts",
                (r["slug"], r["done_ts"]),
            ).fetchall()
            if min_ev_fill is not None and tks:
                tk0 = tks[0]
                p0 = _calibrate_live_prob(tk0["p_model"], h)
                ps0 = p0 if r["side"] == "UP" else (1.0 - p0)
                if (ps0 - r["limit_px"]) < min_ev_fill:
                    continue
            seen_win[r["slug"]] += 1
            scale = 10.0 / float(r["notional_usd"])
            hp = float(r["hold_pnl_usd"] or 0.0) * scale
            dp = hp
            if use_dyn:
                fee_r = float(r["taker_fee_rate"])
                shares10 = 10.0 / float(r["limit_px"])
                sgn = 1.0 if r["side"] == "UP" else -1.0
                for tk in tks:
                    if tk["ts"] < r["done_ts"]:
                        continue
                    bid = tk["yes_bid"] if r["side"] == "UP" else tk["no_bid"]
                    if bid is None or bid <= 0.01:
                        continue
                    p_cal = _calibrate_live_prob(tk["p_model"], h)
                    p_side = p_cal if r["side"] == "UP" else (1.0 - p_cal)
                    net_b = bid - float(polymarket_fee(bid, fee_r))
                    side_slp = (tk["eth_d_slope_5s"] or 0.0) * sgn
                    reason = dyn_fn(
                        horizon_min=h,
                        held_s=tk["ts"] - r["done_ts"],
                        secs_left=tk["secs_to_end"],
                        cost_px=float(r["limit_px"]),
                        net_bid=net_b,
                        p_side=p_side,
                        side_d_slp=side_slp,
                    )
                    if reason is not None:
                        ex_b = max(0.01, bid - 0.005)
                        dp = shares10 * (ex_b - float(polymarket_fee(ex_b, fee_r))) - 10.0
                        break
            n += 1
            if dp > 0:
                w_cnt += 1
            hold_tot += hp
            dyn_tot += dp
        return n, w_cnt, hold_tot, dyn_tot

    for lbl, kw in [
        ("MAKER Actual Recorded (Hold)", dict(max_per_win=99, min_ev_fill=None, use_dyn=False)),
        (
            "MAKER v3.2 (tox2.5c+max1+Dyn)",
            dict(max_per_win=1, min_ev_fill=0.025, use_dyn=True, dyn_fn=_eval_dyn_exit_v32),
        ),
        (
            "MAKER v3.3 FULL (TTL5/8+Cut+Dyn)",
            dict(
                max_per_win=1,
                min_ev_fill=0.025,
                use_dyn=True,
                dyn_fn=_evaluate_dyn_exit,
                ttl_5=5.0,
                ttl_15=8.0,
                cut_5=120.0,
                cut_15=240.0,
            ),
        ),
    ]:
        n, w, hp, dp = eval_maker_set(mrows, **kw)
        print(
            f"  {lbl:32s} | {w:2d}/{n:2d} ({w / max(1, n) * 100:4.1f}%) | "
            f"Hold=${hp:+7.2f} | Dyn=${dp:+7.2f}"
        )


def run_tick_replay(con: sqlite3.Connection, ts_min: float, title: str) -> None:
    print(f"\n=== [BACKTEST 2] TICK-BY-TICK REAL ORDERBOOK REPLAY ({title}) ===")
    rows = con.execute(
        """
        SELECT m.*, w.up_won, w.taker_fee_rate
        FROM market_ticks m JOIN windows w ON m.slug = w.slug
        WHERE w.up_won IS NOT NULL AND m.ts >= ?
        ORDER BY m.slug, m.ts
        """,
        (ts_min,),
    ).fetchall()
    by_slug: dict[str, list[dict]] = defaultdict(list)
    by_sh: dict[tuple[str, int], list[sqlite3.Row]] = defaultdict(list)
    for r in rows:
        by_slug[r["slug"]].append(dict(r))
        by_sh[(r["symbol"], r["horizon_min"])].append(r)

    print("  --- Calibration LogLoss (Raw v3.1 vs Calibrated v3.2 vs Polymarket Mid) ---")
    for (sym, h), rs in sorted(by_sh.items()):
        lmk = sum(_ll_scalar(r["mid_yes"], r["up_won"]) for r in rs) / len(rs)
        l31 = sum(_ll_scalar(r["p_model"], r["up_won"]) for r in rs) / len(rs)
        l32 = sum(
            _ll_scalar(_calibrate_live_prob(r["p_model"], h), r["up_won"]) for r in rs
        ) / len(rs)
        print(
            f"    {sym} {h:2d}m (n={len(rs):4d}) | Mkt={lmk:.4f} | "
            f"v3.1={l31:.4f} -> v3.2={l32:.4f} (dLL={l32 - l31:+.4f})"
        )

    def sim_combined(ver: str) -> tuple[dict, dict]:
        t_res = defaultdict(lambda: {"n": 0, "w": 0, "hold": 0.0, "dyn": 0.0})
        m_res = defaultdict(lambda: {"n": 0, "w": 0, "hold": 0.0, "dyn": 0.0})
        for _, tks in by_slug.items():
            sym, h = tks[0]["symbol"], tks[0]["horizon_min"]
            up_won, fee_r = int(tks[0]["up_won"]), float(tks[0]["taker_fee_rate"])
            cold = 30.0

            # Taker state (15m only)
            t_pos = None
            t_entries = 0
            t_stopped = False
            t_last_close = 0.0

            # Maker state
            m_rest = None
            m_fills: list[list] = []
            m_cnt = 0
            m_last_side = None
            m_last_px = None
            m_last_done = 0.0
            is_v32p = ver in ("v3.2", "v3.3")
            max_mf = 1 if is_v32p else 2
            tox_c = 0.025 if is_v32p else 0.005

            for tk in tks:
                ts, left = float(tk["ts"]), float(tk["secs_to_end"])
                if left < 20.0:
                    continue
                p_raw = float(tk["p_model"])
                p_ent = _calibrate_live_prob(p_raw, h) if is_v32p else p_raw
                d_s5 = float(tk["eth_d_slope_5s"] or 0.0)
                in_win = left <= (h * 60 - cold)

                # --- TAKER (15m) ---
                if h == 15:
                    if t_pos is not None:
                        side, cost_px, sh, fts = t_pos
                        bid = tk["yes_bid"] if side == "UP" else tk["no_bid"]
                        p_s = p_raw if side == "UP" else (1.0 - p_raw)
                        if bid and bid > 0.01:
                            net_b = bid - float(polymarket_fee(bid, fee_r))
                            s_slp = d_s5 if side == "UP" else -d_s5
                            if ver == "v3.0":
                                tp = net_b >= cost_px + 0.04 and (
                                    net_b > p_s + 0.025 or (net_b > p_s + 0.015 and s_slp < -0.20)
                                )
                                cl = (
                                    net_b < cost_px + 0.01
                                    and net_b > p_s + 0.015
                                    and p_s < cost_px - 0.03
                                )
                                reason = "止盈" if tp else ("止损" if cl else None)
                            else:
                                dyn_fn = (
                                    _evaluate_dyn_exit if ver == "v3.3" else _eval_dyn_exit_v32
                                )
                                reason = dyn_fn(
                                    horizon_min=h,
                                    held_s=ts - fts,
                                    secs_left=left,
                                    cost_px=cost_px,
                                    net_bid=net_b,
                                    p_side=p_s,
                                    side_d_slp=s_slp,
                                )
                            if reason is not None:
                                ex_b = max(0.01, bid - 0.005)
                                ex_pnl = sh * (ex_b - float(polymarket_fee(ex_b, fee_r))) - 10.0
                                won = (side == "UP" and up_won == 1) or (
                                    side == "DOWN" and up_won == 0
                                )
                                t_res[(sym, h)]["n"] += 1
                                t_res[(sym, h)]["w"] += 1 if ex_pnl > 0 else 0
                                t_res[(sym, h)]["hold"] += sh * (1.0 if won else 0.0) - 10.0
                                t_res[(sym, h)]["dyn"] += ex_pnl
                                t_pos = None
                                t_last_close = ts
                                if reason == "止损" and ver != "v3.0":
                                    t_stopped = True
                    else:
                        cd = 20.0 if ver == "v3.0" else 90.0
                        if (
                            in_win
                            and not t_stopped
                            and t_entries < 2
                            and left >= 60.0
                            and (t_entries == 0 or left >= 240.0)
                            and (t_last_close == 0.0 or ts - t_last_close >= cd)
                        ):
                            au, ad = tk["yes_ask"], tk["no_ask"]
                            if au and ad:
                                eu = p_ent - au - float(polymarket_fee(au, fee_r))
                                ed = (1.0 - p_ent) - ad - float(polymarket_fee(ad, fee_r))
                                thr = (
                                    0.012
                                    + (0.005 if sym == "BTC" else 0.0)
                                    + (0.010 if (ver != "v3.0" and t_last_close > 0) else 0.0)
                                )
                                side_p, ask_p = (None, None)
                                if eu >= ed and eu >= thr and 0.25 <= au <= 0.75:
                                    side_p, ask_p = "UP", au
                                elif ed > eu and ed >= thr and 0.25 <= ad <= 0.75:
                                    side_p, ask_p = "DOWN", ad
                                if side_p and ask_p is not None:
                                    f_px = min(0.99, ask_p + 0.005)
                                    c_px = f_px + float(polymarket_fee(f_px, fee_r))
                                    p_s = p_ent if side_p == "UP" else (1.0 - p_ent)
                                    min_rev = 0.008 if is_v32p else 0.005
                                    if p_s - c_px >= min_rev:
                                        t_pos = (side_p, c_px, 10.0 / c_px, ts)
                                        t_entries += 1

                # --- MAKER ---
                if m_rest is not None:
                    rs, lim, _, pts = m_rest
                    p_s = p_ent if rs == "UP" else (1.0 - p_ent)
                    b_n = tk["yes_bid"] if rs == "UP" else tk["no_bid"]
                    a_n = tk["yes_ask"] if rs == "UP" else tk["no_ask"]
                    s_slp = d_s5 if rs == "UP" else -d_s5
                    # Ticks are ~10s apart; 12s/15s mirrors 1-tick anti-stale TTL (5s/8s live)
                    ttl_s = (12.0 if h <= 5 else 15.0) if ver == "v3.3" else 45.0
                    cut_s = (120.0 if h <= 5 else 240.0) if ver == "v3.3" else 20.0
                    if ts - pts > ttl_s or left < cut_s:
                        m_rest, m_last_done = None, ts
                    elif (p_s - lim) < tox_c:
                        m_rest, m_last_done = None, ts
                    elif is_v32p and s_slp <= -0.35:
                        m_rest, m_last_done = None, ts
                    elif ver == "v3.3" and b_n is not None and b_n >= lim + 0.02 - 1e-9:
                        m_rest, m_last_done = None, ts
                    elif (a_n is not None and a_n <= lim) or (b_n is not None and b_n < lim):
                        m_fills.append([rs, lim, 10.0 / lim, ts])
                        m_cnt += 1
                        m_last_side, m_last_px = rs, lim
                        m_rest, m_last_done = None, ts

                if is_v32p and m_fills:
                    rem = []
                    m_dyn_fn = _evaluate_dyn_exit if ver == "v3.3" else _eval_dyn_exit_v32
                    for pos in m_fills:
                        side, lim, sh, fts = pos
                        bid = tk["yes_bid"] if side == "UP" else tk["no_bid"]
                        p_s = p_ent if side == "UP" else (1.0 - p_ent)
                        exited = False
                        if bid and bid > 0.01:
                            net_b = bid - float(polymarket_fee(bid, fee_r))
                            s_slp = d_s5 if side == "UP" else -d_s5
                            reason = m_dyn_fn(
                                horizon_min=h,
                                held_s=ts - fts,
                                secs_left=left,
                                cost_px=lim,
                                net_bid=net_b,
                                p_side=p_s,
                                side_d_slp=s_slp,
                            )
                            if reason is not None:
                                ex_b = max(0.01, bid - 0.005)
                                ex_pnl = sh * (ex_b - float(polymarket_fee(ex_b, fee_r))) - 10.0
                                won = (side == "UP" and up_won == 1) or (
                                    side == "DOWN" and up_won == 0
                                )
                                m_res[(sym, h)]["n"] += 1
                                m_res[(sym, h)]["w"] += 1 if ex_pnl > 0 else 0
                                m_res[(sym, h)]["hold"] += sh * (1.0 if won else 0.0) - 10.0
                                m_res[(sym, h)]["dyn"] += ex_pnl
                                exited = True
                        if not exited:
                            rem.append(pos)
                    m_fills = rem

                m_entry_cut = (120.0 if h <= 5 else 240.0) if ver == "v3.3" else 45.0
                m_cd = 5.0 if ver == "v3.3" else 15.0
                if (
                    m_rest is None
                    and (not is_v32p or not m_fills)
                    and m_cnt < max_mf
                    and in_win
                    and left >= m_entry_cut
                    and (ts - m_last_done >= m_cd)
                ):
                    bu, bd = tk["yes_bid"], tk["no_bid"]
                    m_thr = 0.055 if h == 5 else 0.035
                    if bu and bd:
                        eu, ed = p_ent - bu, (1.0 - p_ent) - bd
                        sm, lm, evm = (None, None, None)
                        if eu >= ed and eu >= m_thr and 0.25 <= bu <= 0.75:
                            sm, lm, evm = "UP", bu, eu
                        elif ed > eu and ed >= m_thr and 0.25 <= bd <= 0.75:
                            sm, lm, evm = "DOWN", bd, ed
                        if sm:
                            s_slp = d_s5 if sm == "UP" else -d_s5
                            if s_slp <= -0.35:
                                sm = None
                        if sm and m_cnt >= 1:
                            if not (sm == m_last_side and lm <= (m_last_px - 0.03)):
                                sm = None
                        if sm and lm is not None and evm is not None:
                            m_rest = (sm, lm, evm, ts)

            # Settle remaining open positions at expiry
            if t_pos is not None:
                side, _, sh, _ = t_pos
                won = (side == "UP" and up_won == 1) or (side == "DOWN" and up_won == 0)
                hp = sh * (1.0 if won else 0.0) - 10.0
                t_res[(sym, h)]["n"] += 1
                t_res[(sym, h)]["w"] += 1 if hp > 0 else 0
                t_res[(sym, h)]["hold"] += hp
                t_res[(sym, h)]["dyn"] += hp
            for side, _, sh, _ in m_fills:
                won = (side == "UP" and up_won == 1) or (side == "DOWN" and up_won == 0)
                hp = sh * (1.0 if won else 0.0) - 10.0
                m_res[(sym, h)]["n"] += 1
                m_res[(sym, h)]["w"] += 1 if hp > 0 else 0
                m_res[(sym, h)]["hold"] += hp
                m_res[(sym, h)]["dyn"] += hp
        return t_res, m_res

    print("  --- Combined Replay Summary (Taker + Maker, $10/trade) ---")
    for ver in ("v3.0", "v3.1", "v3.2", "v3.3"):
        tr, mr = sim_combined(ver)
        tn = sum(v["n"] for v in tr.values())
        tw = sum(v["w"] for v in tr.values())
        td = sum(v["dyn"] for v in tr.values())
        mn = sum(v["n"] for v in mr.values())
        mw = sum(v["w"] for v in mr.values())
        md = sum(v["dyn"] for v in mr.values())
        mh = sum(v["hold"] for v in mr.values())
        print(
            f"    {ver} | TAKER {tw:2d}/{tn:2d} ({tw / max(1, tn) * 100:4.1f}%) "
            f"Dyn=${td:+6.2f} | MAKER {mw:2d}/{mn:2d} ({mw / max(1, mn) * 100:4.1f}%) "
            f"Hold=${mh:+6.2f} Dyn=${md:+6.2f} | TOTAL=${td + md:+7.2f}"
        )


def run_oos_parquet_check(data_dir: Path, model_dir: Path, oos_days: int) -> None:
    print(f"\n=== [BACKTEST 3] {oos_days}-DAY OUT-OF-SAMPLE CALIBRATION CHECK (PARQUET) ===")
    if not (data_dir / "btc_1m.parquet").exists():
        print("  Skipped: local parquet data not found.")
        return

    def load_pair(sym: str) -> pd.DataFrame:
        sp = pd.read_parquet(data_dir / f"{sym}_1m.parquet")
        pp = pd.read_parquet(data_dir / f"{sym}_perp_1m.parquet")
        for df in (sp, pp):
            df["ts"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
            df.set_index("ts", inplace=True)
            df.sort_index(inplace=True)
        sp = sp[~sp.index.duplicated(keep="last")].asfreq("1min")
        pp = pp[~pp.index.duplicated(keep="last")].asfreq("1min")
        idx = sp.index.intersection(pp.index)
        out = pd.DataFrame(index=idx)
        for col in ("open", "high", "low", "close", "volume", "taker_buy_base"):
            out[col] = sp.loc[idx, col].astype(float).ffill()
            out[f"p_{col}"] = pp.loc[idx, col].astype(float).ffill()
        return out

    bars_need = oos_days * 1440 + 7000
    btc = load_pair("btc").iloc[-bars_need:]
    eth = load_pair("eth").iloc[-bars_need:]
    idx = btc.index.intersection(eth.index)
    btc, eth = btc.loc[idx], eth.loc[idx]
    v_btc, a_btc = compute_asset_feature_frame(btc, eth)
    v_eth, a_eth = compute_asset_feature_frame(eth, btc)

    for sym_l, sym_u, h, df, v_m, a_m in [
        ("btc", "BTC", 15, btc, v_btc, a_btc),
        ("eth", "ETH", 15, eth, v_eth, a_eth),
        ("eth", "ETH", 5, eth, v_eth, a_eth),
    ]:
        bundle = load_reactive_bundle(model_dir, sym_l, h)
        closes = df["close"].to_numpy()
        ts_s = df.index.astype("int64") // 10**9
        step = h * 60
        p_bs_l, p_raw_l, p_cal_l, y_l = [], [], [], []
        start_i = len(closes) - oos_days * 1440
        for i in range(start_i, len(closes) - h - 1):
            if int(ts_s[i]) % step != 0:
                continue
            op = float(closes[i])
            y = 1.0 if closes[i + h] >= op else 0.0
            for m in range(1, h):
                j = i + m
                pb, _, pm = bundle.predict_point(
                    v_m[j],
                    a_m[j],
                    spot_now=float(closes[j]),
                    spot_open=op,
                    secs_to_end=(h - m) * 60.0,
                )
                p_bs_l.append(pb)
                p_raw_l.append(pm)
                p_cal_l.append(_calibrate_live_prob(pm, h))
                y_l.append(y)
        p_bs_a = np.array(p_bs_l)
        p_raw_a = np.array(p_raw_l)
        p_cal_a = np.array(p_cal_l)
        y_a = np.array(y_l)
        ll_bs = _ll_array(p_bs_a, y_a)
        ll_raw = _ll_array(p_raw_a, y_a)
        ll_cal = _ll_array(p_cal_a, y_a)
        brier_raw = float(np.mean((p_raw_a - y_a) ** 2))
        brier_cal = float(np.mean((p_cal_a - y_a) ** 2))
        print(
            f"  {sym_u} {h:2d}m (n={len(y_a):6,d}) | BS={ll_bs:.5f} | "
            f"v3.1 LL={ll_raw:.5f} -> v3.2 LL={ll_cal:.5f} (dLL={ll_cal - ll_raw:+.5f}) | "
            f"Brier {brier_raw:.5f} -> {brier_cal:.5f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backtest Reactive In-Play v3.0 / v3.1 / v3.2 / v3.3."
    )
    parser.add_argument("--db", type=Path, required=True, help="Path to reactive_paper.sqlite3")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--model-dir", type=Path, default=Path("data/reactive_models"))
    parser.add_argument("--oos-days", type=int, default=10)
    args = parser.parse_args()

    con = sqlite3.connect(str(args.db))
    con.row_factory = sqlite3.Row
    t_v32_row = con.execute("SELECT MIN(post_ts) FROM maker_orders WHERE run_tag='v3.2'").fetchone()
    t_v32 = float(t_v32_row[0] - 60.0) if (t_v32_row and t_v32_row[0]) else None
    t_v3_row = con.execute("SELECT MIN(trigger_ts) FROM taker_trades WHERE run_tag='v3'").fetchone()
    t_v3 = float(t_v3_row[0] - 600.0) if (t_v3_row and t_v3_row[0]) else 0.0

    if t_v32 is not None:
        run_live_counterfactual(con, t_v32, "v3.2 OVERNIGHT")
    run_live_counterfactual(con, t_v3, "v3+ TWAP60")
    run_live_counterfactual(con, 0.0, "ALL HISTORY")
    if t_v32 is not None:
        run_tick_replay(con, t_v32, "v3.2 OVERNIGHT")
    run_tick_replay(con, t_v3, "v3+ TWAP60")
    run_tick_replay(con, 0.0, "ALL HISTORY")
    con.close()

    run_oos_parquet_check(args.data_dir, args.model_dir, args.oos_days)


if __name__ == "__main__":
    main()
