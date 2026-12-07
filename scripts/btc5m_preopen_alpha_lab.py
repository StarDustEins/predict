#!/usr/bin/env python3
"""BTC 5m Pre-Open Entry (t_rel <= 0, cost ~0.50) First-Principles & 2-Year Alpha Lab.

Reproducible, strictly causal quantitative research harness answering whether buying
Polymarket BTC 5m BEFORE the next window opens (t_rel <= 0, entry ~0.49-0.51) is net
positive EV after real 2026 dynamic taker fees (theta = 0.05, 1.25c at p = 0.50) or
0c-fee Post-Only Maker adverse selection.

Data Sources (Strictly Read-Only):
  1. 2-Year 1m Binance Market Data (2024-11-26..2026-11-29, 211,072 contiguous 5m windows):
     - btc_1m.parquet, btc_perp_1m.parquet, eth_1m.parquet, sol_1m.parquet
     - Strict chronological split:
       Train = 2024-11-26..2025-11-30 (106,348 windows)
       OOS   = 2025-12-01..2026-11-29 (104,724 windows)
     - Quarterly stability across all 9/9 quarters (2024Q4..2026Q4).
  2. Real Polymarket BTC 5m Archives (460 deduplicated resolved windows):
     - Latest Dec 7 live DB (gcp_live_latest.db: 145 BTC 5m windows, 29,625 1s tape rows)
     - Nov 28-30 archives (324 deduplicated BTC 5m windows)
  3. Optional Live Pre-Open CLOB Probe JSONL (t_rel = -218s..+19s across a 5m boundary).

Usage:
    python scripts/btc5m_preopen_alpha_lab.py --mode full
    python scripts/btc5m_preopen_alpha_lab.py --mode summary --out-json /tmp/preopen.json
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

DEFAULT_DATA_DIR = Path("/Users/elysioneins/orca/workspaces/predict/predict/data")
DEFAULT_DEC7_DB = Path(
    "/Users/elysioneins/.gemini/antigravity-cli/brain/"
    "7ff9596d-40d0-4f7a-b2a0-6f9e5de7e87a/scratch/gcp_live_latest.db"
)
DEFAULT_PROBE_JSONL = Path(
    "/Users/elysioneins/.gemini/antigravity-cli/brain/"
    "f861a01c-a75d-4e64-9451-ad9f68988969/scratch/live_preopen_probe.jsonl"
)

NOV_DB_PATHS: tuple[tuple[str, Path], ...] = (
    (
        "look-20261128T111220Z",
        Path(
            "/Users/elysioneins/orca/workspaces/predict/predict/data/live_series/"
            "look-20261128T111220Z.sqlite3"
        ),
    ),
    (
        "macmini-20261129T1218Z-tape",
        Path(
            "/Users/elysioneins/orca/workspaces/predict/predict/data/live_series/"
            "macmini-20261129T1218Z-tape.sqlite3"
        ),
    ),
    (
        "macmini-v41-inc-20261129T1424Z",
        Path(
            "/Users/elysioneins/orca/workspaces/predict/predict/data/live_series/"
            "macmini-v41-inc-20261129T1424Z.sqlite3"
        ),
    ),
    (
        "macmini-tonight-20261129T1710Z",
        Path(
            "/Users/elysioneins/orca/workspaces/predict/predict/data/live_series/"
            "macmini-tonight-20261129T1710Z.sqlite3"
        ),
    ),
    (
        "macmini-overnight-20261130T0037Z",
        Path(
            "/Users/elysioneins/orca/workspaces/predict/predict/data/live_series/"
            "macmini-overnight-20261130T0037Z.sqlite3"
        ),
    ),
    (
        "reactive_paper_slim-20261130T0225Z",
        Path(
            "/Users/elysioneins/orca/workspaces/predict/predict/data/research/"
            "macmini-20261130-non-almach/reactive_paper_slim.sqlite3"
        ),
    ),
    (
        "fresh_audit-20261130T1040Z",
        Path(
            "/Users/elysioneins/orca/workspaces/predict/predict/data/research/"
            "macmini-20261130-v316/fresh_audit.sqlite3"
        ),
    ),
)

OOS_SPLIT_UTC = pd.Timestamp("2025-12-01 00:00:00+00:00")
TAKER_THETA_5M = 0.05


def taker_fee_5m(price: float) -> float:
    """Exact 2026 Polymarket 5m dynamic taker fee: ``theta * p * (1 - p)``."""
    return TAKER_THETA_5M * price * (1.0 - price)


def safe_div(num: np.ndarray, den: np.ndarray, fill: float = np.nan) -> np.ndarray:
    out = np.full(num.shape, fill, dtype=np.float64)
    np.divide(num, den, out=out, where=(den > 0.0) & np.isfinite(den) & np.isfinite(num))
    return out


def trail_sum(arr: np.ndarray, end_idx: np.ndarray, k: int) -> np.ndarray:
    """Strictly causal trailing sum of ``k`` bars ending at ``end_idx`` (inclusive)."""
    cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(arr, nan=0.0), dtype=np.float64)])
    return cs[end_idx + 1] - cs[end_idx + 1 - k]


def q5_q1_stats(feat: np.ndarray, y: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Compute Q5-Q1 and D10-D1 binary outcome spread (in cents) and Welch t-stats."""
    f = feat[mask]
    yy = y[mask]
    ok = np.isfinite(f) & np.isfinite(yy)
    f, yy = f[ok], yy[ok]
    if len(f) < 100:
        return {
            "n": float(len(f)),
            "q5_q1_c": 0.0,
            "q5_q1_t": 0.0,
            "d10_d1_c": 0.0,
            "d10_d1_t": 0.0,
            "d1_wr": 50.0,
            "d10_wr": 50.0,
        }
    q20, q80 = np.quantile(f, [0.20, 0.80])
    d10, d90 = np.quantile(f, [0.10, 0.90])
    m1, m5 = f <= q20, f >= q80
    md1, md10 = f <= d10, f >= d90
    diff_q = (float(yy[m5].mean()) - float(yy[m1].mean())) * 100.0
    se_q = (
        math.sqrt(
            float(yy[m5].var(ddof=1)) / max(int(m5.sum()), 1)
            + float(yy[m1].var(ddof=1)) / max(int(m1.sum()), 1)
        )
        * 100.0
    )
    diff_d = (float(yy[md10].mean()) - float(yy[md1].mean())) * 100.0
    se_d = (
        math.sqrt(
            float(yy[md10].var(ddof=1)) / max(int(md10.sum()), 1)
            + float(yy[md1].var(ddof=1)) / max(int(md1.sum()), 1)
        )
        * 100.0
    )
    return {
        "n": float(len(f)),
        "q5_q1_c": diff_q,
        "q5_q1_t": diff_q / (se_q + 1e-12),
        "d10_d1_c": diff_d,
        "d10_d1_t": diff_d / (se_d + 1e-12),
        "d1_wr": float(yy[md1].mean()) * 100.0,
        "d10_wr": float(yy[md10].mean()) * 100.0,
    }


def max_drawdown(pnl_seq: np.ndarray) -> float:
    if len(pnl_seq) == 0:
        return 0.0
    eq = np.cumsum(pnl_seq)
    peak = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    dd = peak - eq
    return float(np.max(dd))


def max_loss_streak(win_seq: np.ndarray) -> int:
    best = 0
    cur = 0
    for w in win_seq:
        if w < 0.5:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def daily_stats(
    pnl_all: np.ndarray,
    days_all: np.ndarray,
    months_all: np.ndarray,
    traded_mask: np.ndarray,
) -> dict[str, float]:
    """Daily-clustered t-stat, annualized Sharpe, and positive day/month ratios."""
    ds = pd.Series(pnl_all).groupby(days_all).sum()
    ms = pd.Series(pnl_all).groupby(months_all).sum()
    n_days = len(ds)
    d_mean = float(ds.mean())
    d_sd = float(ds.std(ddof=1)) if n_days > 1 else 0.0
    d_t = d_mean / (d_sd / math.sqrt(max(n_days, 1)) + 1e-12)
    ann_sh = d_mean / (d_sd + 1e-12) * math.sqrt(365.0)
    tr_pnl = pnl_all[traded_mask]
    return {
        "n_trades": float(len(tr_pnl)),
        "n_days": float(n_days),
        "ev_c": float(tr_pnl.mean() * 100.0) if len(tr_pnl) else 0.0,
        "total_pnl_sh": float(tr_pnl.sum()),
        "daily_t": d_t,
        "ann_sharpe": ann_sh,
        "max_dd_sh": max_drawdown(tr_pnl),
        "pos_day_pct": float((ds > 0.0).mean() * 100.0) if n_days else 0.0,
        "pos_month_cnt": float((ms > 0.0).sum()),
        "total_month_cnt": float(len(ms)),
    }


# =============================================================================
# SECTION 1: SETTLEMENT & PRE-OPEN STRIKE PHYSICS (LIVE DBs + NOV ARCHIVES)
# =============================================================================


def audit_settlement_and_opening_physics(
    dec7_db: Path,
    probe_jsonl: Path | None,
) -> dict[str, Any]:
    """Verify exact 60s TWAP settlement, opening CLOB repricing, and live probe trace."""
    out: dict[str, Any] = {}

    # 1A. Dec 7 gcp_live_latest.db audit
    if dec7_db.exists():
        con = sqlite3.connect(str(dec7_db))
        wr = pd.read_sql_query(
            "SELECT DISTINCT condition_id, winner, resolution_source, spot_open, spot_close "
            "FROM window_results WHERE symbol='BTC' AND interval_mins=5 "
            "AND winner IN ('Up','Down')",
            con,
        )
        tape = pd.read_sql_query(
            "SELECT window_start_sec, condition_id, t_rel, ts_ms, btc_mid, spot_open, "
            "up_bid, up_ask, dn_bid, dn_ask, strategy_id "
            "FROM market_tape WHERE symbol='BTC' AND interval_mins=5 "
            "ORDER BY window_start_sec, t_rel",
            con,
        )
        spot_all = pd.read_sql_query(
            "SELECT ts_ms, btc_mid FROM market_tape "
            "WHERE symbol='BTC' AND btc_mid IS NOT NULL AND btc_mid > 0 ORDER BY ts_ms",
            con,
        )
        con.close()

        spot_all = spot_all.drop_duplicates("ts_ms").sort_values("ts_ms").reset_index(drop=True)
        spot_ts = spot_all["ts_ms"].to_numpy(dtype=np.float64) / 1000.0
        spot_px = spot_all["btc_mid"].to_numpy(dtype=np.float64)

        rows = []
        for ws, grp in tape.groupby("window_start_sec"):
            g_early = grp[grp["t_rel"] <= 5.0]
            if g_early.empty:
                continue
            r0 = g_early.iloc[0]
            wrow = wr[wr["condition_id"] == r0["condition_id"]]
            winner = str(wrow["winner"].iloc[0]) if len(wrow) else None

            m_twap = (spot_ts >= ws - 60.0) & (spot_ts <= ws)
            m_end_twap = (spot_ts >= ws + 240.0) & (spot_ts <= ws + 300.0)
            m_pt_o = (spot_ts >= ws - 2.0) & (spot_ts <= ws + 2.0)
            m_pt_e = (spot_ts >= ws + 298.0) & (spot_ts <= ws + 302.0)

            twap_o = float(spot_px[m_twap].mean()) if m_twap.sum() >= 30 else np.nan
            twap_e = float(spot_px[m_end_twap].mean()) if m_end_twap.sum() >= 30 else np.nan
            pt_o = float(spot_px[m_pt_o].mean()) if m_pt_o.sum() >= 1 else np.nan
            pt_e = float(spot_px[m_pt_e].mean()) if m_pt_e.sum() >= 1 else np.nan
            up_mid = (
                0.5 * (float(r0["up_bid"]) + float(r0["up_ask"]))
                if pd.notna(r0["up_bid"]) and pd.notna(r0["up_ask"])
                else np.nan
            )
            spr = (
                (float(r0["up_ask"]) - float(r0["up_bid"])) * 100.0
                if pd.notna(r0["up_bid"]) and pd.notna(r0["up_ask"])
                else np.nan
            )
            rows.append(
                {
                    "ws": int(ws),
                    "t_rel0": float(r0["t_rel"]),
                    "winner": winner,
                    "btc_mid0": r0["btc_mid"],
                    "spot_open": r0["spot_open"],
                    "twap_o": twap_o,
                    "twap_e": twap_e,
                    "pt_o": pt_o,
                    "pt_e": pt_e,
                    "up_bid0": r0["up_bid"],
                    "up_ask0": r0["up_ask"],
                    "up_mid0": up_mid,
                    "spread_c": spr,
                }
            )

        df_dec = pd.DataFrame(rows)
        vt = df_dec.dropna(subset=["twap_o", "spot_open"])
        vr = df_dec.dropna(subset=["winner", "twap_o", "twap_e", "pt_o", "pt_e"])
        vc = df_dec[df_dec["t_rel0"] <= 2.0].dropna(subset=["up_mid0", "btc_mid0", "twap_o"])

        diff_twap_bps = (vt["spot_open"] - vt["twap_o"]) / vt["twap_o"] * 1e4
        diff_pt_bps = (vt["spot_open"] - vt["pt_o"]) / vt["pt_o"] * 1e4

        y_r = (vr["winner"] == "Up").astype(int)
        y_twap_r = (vr["twap_e"] >= vr["twap_o"]).astype(int)
        y_pt_r = (vr["pt_e"] >= vr["pt_o"]).astype(int)
        dis = vr[y_twap_r != y_pt_r]

        hs_dec = (vc["btc_mid0"] - vc["twap_o"]) / vc["twap_o"] * 1e4
        corr_dec = float(np.corrcoef(hs_dec, vc["up_mid0"] - 0.50)[0, 1]) if len(vc) > 2 else 0.0
        slope_dec = (
            float(np.polyfit(hs_dec, vc["up_mid0"] - 0.50, 1)[0]) if len(vc) > 2 else 0.0
        )

        out["dec7"] = {
            "tape_rows": int(len(tape)),
            "tape_windows": int(tape["window_start_sec"].nunique()),
            "resolved_cids": int(wr["condition_id"].nunique()),
            "n_twap_verify": int(len(vt)),
            "spot_open_vs_twap_mae_bps": float(diff_twap_bps.abs().median()),
            "spot_open_vs_spot_mae_bps": float(diff_pt_bps.abs().median()),
            "n_res_verify": int(len(vr)),
            "twap_agree_pct": float((y_r == y_twap_r).mean() * 100.0) if len(vr) else 0.0,
            "spot_agree_pct": float((y_r == y_pt_r).mean() * 100.0) if len(vr) else 0.0,
            "n_disagree": int(len(dis)),
            "twap_wins_disagree": int((y_r[dis.index] == y_twap_r[dis.index]).sum()),
            "n_early_2s": int(len(vc)),
            "hs_std_bps": float(hs_dec.std()),
            "hs_mae_bps": float(hs_dec.abs().mean()),
            "up_mid0_std_c": float(vc["up_mid0"].std() * 100.0),
            "up_mid0_abs_dev_c": float((vc["up_mid0"] - 0.50).abs().mean() * 100.0),
            "corr_hs_clob": corr_dec,
            "slope_c_per_bp": slope_dec * 100.0,
            "spread_mean_c": float(df_dec["spread_c"].mean()),
            "spread_med_c": float(df_dec["spread_c"].median()),
            "pct_near_50": float(((vc["up_mid0"] >= 0.47) & (vc["up_mid0"] <= 0.53)).mean() * 100),
            "pct_moved_5c": float(((vc["up_mid0"] - 0.50).abs() >= 0.05).mean() * 100),
        }

    # 1B. Nov 28-30 archives audit
    nov_map: dict[int, dict[str, Any]] = {}
    for label, db_path in NOV_DB_PATHS:
        if not db_path.exists():
            continue
        con = sqlite3.connect(str(db_path))
        wins = con.execute(
            "SELECT slug, start_epoch, spot_open, spot_end, up_won, open_source "
            "FROM windows WHERE symbol='BTC' AND horizon_min=5 AND up_won IS NOT NULL"
        ).fetchall()
        early: dict[str, tuple[float, Any, Any, Any, Any]] = {}
        for slug, ts, sp_now, yb, ya in con.execute(
            "SELECT slug, ts, spot_now, yes_bid, yes_ask FROM decision_tape "
            "WHERE symbol='BTC' AND horizon_min=5 ORDER BY ts"
        ):
            if slug not in early and yb is not None and ya is not None:
                early[slug] = (float(ts), sp_now, float(yb), float(ya), label)
        con.close()
        for slug, s_ep, sp_o, sp_e, up_won, o_src in wins:
            if slug not in early:
                continue
            ts0, sp_now, yb, ya, _ = early[slug]
            t_rel = ts0 - float(s_ep)
            if int(s_ep) not in nov_map or t_rel < nov_map[int(s_ep)]["t_rel"]:
                nov_map[int(s_ep)] = {
                    "s_ep": int(s_ep),
                    "t_rel": t_rel,
                    "spot_now": sp_now,
                    "spot_open": sp_o,
                    "spot_end": sp_e,
                    "up_won": int(up_won),
                    "open_source": o_src,
                    "up_bid": yb,
                    "up_ask": ya,
                }

    df_nov = pd.DataFrame(nov_map.values())
    e5 = df_nov[
        (df_nov["t_rel"] <= 5.0)
        & df_nov["spot_now"].notna()
        & df_nov["spot_open"].notna()
        & (df_nov["spot_open"] > 0)
    ]
    hs_nov = (e5["spot_now"] - e5["spot_open"]) / e5["spot_open"] * 1e4
    up_mid_nov = 0.5 * (e5["up_bid"] + e5["up_ask"])
    out["nov29_30"] = {
        "dedup_windows": int(len(df_nov)),
        "open_sources": df_nov["open_source"].value_counts(dropna=False).to_dict(),
        "n_early_5s": int(len(e5)),
        "hs_std_bps": float(hs_nov.std()),
        "hs_mae_bps": float(hs_nov.abs().mean()),
        "up_mid0_std_c": float(up_mid_nov.std() * 100.0),
        "up_mid0_abs_dev_c": float((up_mid_nov - 0.50).abs().mean() * 100.0),
        "corr_hs_clob": float(np.corrcoef(hs_nov, up_mid_nov - 0.50)[0, 1]),
        "twap_res_match_pct": float(
            (e5["up_won"] == (e5["spot_end"] >= e5["spot_open"]).astype(int)).mean() * 100.0
        ),
        "spread_mean_c": float((e5["up_ask"] - e5["up_bid"]).mean() * 100.0),
        "spread_med_c": float((e5["up_ask"] - e5["up_bid"]).median() * 100.0),
        "pct_near_50": float(((up_mid_nov >= 0.47) & (up_mid_nov <= 0.53)).mean() * 100.0),
        "pct_moved_5c": float(((up_mid_nov - 0.50).abs() >= 0.05).mean() * 100.0),
    }

    # 1C. Optional live pre-open probe summary
    if probe_jsonl is not None and probe_jsonl.exists():
        recs = [json.loads(line) for line in probe_jsonl.read_text().splitlines() if line.strip()]
        if recs:
            pre = [r for r in recs if r["t_rel"] <= -65.0]
            mid = [r for r in recs if -65.0 < r["t_rel"] <= -30.0]
            late = [r for r in recs if -30.0 < r["t_rel"] <= 0.0]
            post = [r for r in recs if r["t_rel"] > 0.0]
            out["live_probe"] = {
                "target_start": recs[0]["target_start"],
                "n_snapshots": len(recs),
                "t_min": recs[0]["t_rel"],
                "t_max": recs[-1]["t_rel"],
                "pre_twap_count": len(pre),
                "pre_twap_static_49_50_pct": float(
                    sum(1 for r in pre if r["up_bid"] == 0.49 and r["up_ask"] == 0.50)
                    / max(len(pre), 1)
                    * 100.0
                ),
                "pre_twap_spot_range_bps": float(
                    (max(r["btc_mid"] for r in pre) - min(r["btc_mid"] for r in pre))
                    / min(r["btc_mid"] for r in pre)
                    * 1e4
                )
                if pre
                else 0.0,
                "pre_twap_up_ask_sz_min": float(min(r["up_ask_sz"] for r in pre)) if pre else 0.0,
                "pre_twap_up_ask_sz_med": float(np.median([r["up_ask_sz"] for r in pre]))
                if pre
                else 0.0,
                "pre_twap_up_bid_sz_med": float(np.median([r["up_bid_sz"] for r in pre]))
                if pre
                else 0.0,
                "mid_phase_up_mid_range": [
                    min(0.5 * (r["up_bid"] + r["up_ask"]) for r in mid),
                    max(0.5 * (r["up_bid"] + r["up_ask"]) for r in mid),
                ]
                if mid
                else [],
                "late_phase_up_mid_range": [
                    min(0.5 * (r["up_bid"] + r["up_ask"]) for r in late),
                    max(0.5 * (r["up_bid"] + r["up_ask"]) for r in late),
                ]
                if late
                else [],
                "at_open_snapshot": late[-1] if late else None,
                "post_open_peak_up_mid": max(0.5 * (r["up_bid"] + r["up_ask"]) for r in post)
                if post
                else 0.0,
            }

    # 1D. Break-even hurdle table at p ~ 0.50
    hurdles = []
    for label, entry_px, is_taker, as_c in [
        ("Pre-TWAP Maker (0.49, 0c AS)", 0.49, False, 0.0),
        ("Pre-TWAP Maker (0.49, 1c AS)", 0.49, False, 1.0),
        ("Pre-TWAP Maker (0.50, 0c AS)", 0.50, False, 0.0),
        ("Pre-TWAP Maker (0.50, 1c AS)", 0.50, False, 1.0),
        ("Pre-TWAP Taker (ask=0.50)", 0.50, True, 0.0),
        ("Pre-TWAP Taker (ask=0.505)", 0.505, True, 0.0),
        ("Pre-TWAP Taker (ask=0.51)", 0.51, True, 0.0),
        ("Pre-TWAP Taker (ask=0.52)", 0.52, True, 0.0),
    ]:
        fee = taker_fee_5m(entry_px) if is_taker else 0.0
        tot_cost_c = entry_px * 100.0 + fee * 100.0 + as_c
        hurdles.append(
            {
                "mode": label,
                "entry_c": entry_px * 100.0,
                "fee_c": fee * 100.0,
                "as_c": as_c,
                "breakeven_wr_pct": tot_cost_c,
            }
        )
    out["hurdles"] = hurdles
    return out


# =============================================================================
# SECTION 2: 2-YEAR STRICTLY CAUSAL 5M PRE-OPEN SIGNAL SCAN (211,072 WINDOWS)
# =============================================================================


@dataclass
class TwoYearDataset:
    ts_sec: np.ndarray
    open_times: pd.Series
    o: np.ndarray
    h: np.ndarray
    lo: np.ndarray
    c: np.ndarray
    twap4: np.ndarray
    twap2: np.ndarray
    qv: np.ndarray
    tbq: np.ndarray
    pc: np.ndarray
    pqv: np.ndarray
    ptbq: np.ndarray
    ec: np.ndarray
    sc: np.ndarray
    lr1: np.ndarray
    idx: np.ndarray
    trn_mask: np.ndarray
    oos_mask: np.ndarray
    quarters: np.ndarray
    days: np.ndarray
    months: np.ndarray
    y_spot: np.ndarray
    y_spot_c1: np.ndarray
    y_twap4: np.ndarray
    y_twap2: np.ndarray
    r5m_spot_bps: np.ndarray
    r5m_twap_bps: np.ndarray
    gap_audit: dict[str, float]


def load_two_year_dataset(data_dir: Path) -> TwoYearDataset:
    """Load and align 2 full years of 1m BTC spot/perp + ETH/SOL spot bars."""
    btc = pd.read_parquet(data_dir / "btc_1m.parquet").sort_values("open_time").reset_index(
        drop=True
    )
    perp = pd.read_parquet(data_dir / "btc_perp_1m.parquet").sort_values("open_time").reset_index(
        drop=True
    )
    eth = pd.read_parquet(data_dir / "eth_1m.parquet").sort_values("open_time").reset_index(
        drop=True
    )
    sol = pd.read_parquet(data_dir / "sol_1m.parquet").sort_values("open_time").reset_index(
        drop=True
    )

    cols_btc = ["open_time", "open", "high", "low", "close", "quote_volume", "taker_buy_quote"]
    df = btc[cols_btc].copy()
    df = df.merge(
        perp[["open_time", "close", "quote_volume", "taker_buy_quote"]].rename(
            columns={"close": "p_close", "quote_volume": "p_qv", "taker_buy_quote": "p_tbq"}
        ),
        on="open_time",
        how="left",
    )
    df = df.merge(
        eth[["open_time", "close"]].rename(columns={"close": "e_close"}),
        on="open_time",
        how="left",
    )
    df = df.merge(
        sol[["open_time", "close"]].rename(columns={"close": "s_close"}),
        on="open_time",
        how="left",
    )

    ts_sec = (df["open_time"].astype("int64") // 10**9).to_numpy()
    dt_diff = np.diff(ts_sec, prepend=ts_sec[0] - 60)

    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    lo = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    qv = df["quote_volume"].to_numpy(dtype=np.float64)
    tbq = df["taker_buy_quote"].to_numpy(dtype=np.float64)
    pc = df["p_close"].to_numpy(dtype=np.float64)
    pqv = df["p_qv"].to_numpy(dtype=np.float64)
    ptbq = df["p_tbq"].to_numpy(dtype=np.float64)
    ec = df["e_close"].to_numpy(dtype=np.float64)
    sc = df["s_close"].to_numpy(dtype=np.float64)

    gap_bps = (o[1:] - c[:-1]) / c[:-1] * 1e4
    gap_audit = {
        "n_1m_rows": float(len(df)),
        "missing_minute_gaps": float((dt_diff != 60).sum()),
        "gap_mean_bps": float(gap_bps.mean()),
        "gap_std_bps": float(gap_bps.std()),
        "gap_exact_zero_pct": float((o[1:] == c[:-1]).mean() * 100.0),
        "gap_gt_1bp_pct": float((np.abs(gap_bps) > 1.0).mean() * 100.0),
    }

    bad = (dt_diff != 60).astype(np.int64)
    bad_cs = np.concatenate([[0], np.cumsum(bad)])
    idx_all = np.where(ts_sec % 300 == 0)[0]
    idx = idx_all[(idx_all >= 250) & (idx_all + 4 < len(df))]
    idx = idx[(bad_cs[idx + 5] - bad_cs[idx - 249]) == 0]

    twap4 = 0.25 * (o + h + lo + c)
    twap2 = 0.50 * (o + c)
    lr1 = np.zeros(len(c), dtype=np.float64)
    lr1[1:] = np.log(c[1:] / c[:-1])

    times = df["open_time"].iloc[idx].reset_index(drop=True)
    oos_mask = (times >= OOS_SPLIT_UTC).to_numpy()
    trn_mask = ~oos_mask
    quarters = times.dt.tz_localize(None).dt.to_period("Q").astype(str).to_numpy()
    days = times.dt.strftime("%Y-%m-%d").to_numpy()
    months = times.dt.strftime("%Y-%m").to_numpy()

    return TwoYearDataset(
        ts_sec=ts_sec,
        open_times=times,
        o=o,
        h=h,
        lo=lo,
        c=c,
        twap4=twap4,
        twap2=twap2,
        qv=qv,
        tbq=tbq,
        pc=pc,
        pqv=pqv,
        ptbq=ptbq,
        ec=ec,
        sc=sc,
        lr1=lr1,
        idx=idx,
        trn_mask=trn_mask,
        oos_mask=oos_mask,
        quarters=quarters,
        days=days,
        months=months,
        y_spot=(c[idx + 4] >= o[idx]).astype(np.float64),
        y_spot_c1=(c[idx + 4] >= c[idx - 1]).astype(np.float64),
        y_twap4=(twap4[idx + 4] >= twap4[idx - 1]).astype(np.float64),
        y_twap2=(twap2[idx + 4] >= twap2[idx - 1]).astype(np.float64),
        r5m_spot_bps=np.log(c[idx + 4] / o[idx]) * 1e4,
        r5m_twap_bps=np.log(twap4[idx + 4] / twap4[idx - 1]) * 1e4,
        gap_audit=gap_audit,
    )


def build_feature_dict(ds: TwoYearDataset, ref: np.ndarray) -> dict[str, np.ndarray]:
    """Build strictly causal pre-open features using ONLY bars <= ref."""
    feats: dict[str, np.ndarray] = {}
    for k in (1, 3, 5, 10, 15, 30, 60, 240):
        feats[f"ret_{k}m"] = np.log(ds.c[ref] / ds.c[ref - k]) * 1e4
    for k in (1, 5, 15):
        s_qv = trail_sum(ds.qv, ref, k)
        s_tb = trail_sum(ds.tbq, ref, k)
        feats[f"ofi_{k}m"] = 2.0 * safe_div(s_tb, s_qv) - 1.0
        p_qv = trail_sum(ds.pqv, ref, k)
        p_tb = trail_sum(ds.ptbq, ref, k)
        feats[f"p_ofi_{k}m"] = 2.0 * safe_div(p_tb, p_qv) - 1.0
    basis = (ds.pc[ref] - ds.c[ref]) / ds.c[ref] * 1e4
    basis_prev5 = (ds.pc[ref - 5] - ds.c[ref - 5]) / ds.c[ref - 5] * 1e4
    feats["basis_bps"] = basis
    feats["basis_chg_5m"] = basis - basis_prev5
    for k in (1, 5, 15):
        feats[f"eth_rel_{k}m"] = (
            np.log(ds.ec[ref] / ds.ec[ref - k]) - np.log(ds.c[ref] / ds.c[ref - k])
        ) * 1e4
        feats[f"sol_rel_{k}m"] = (
            np.log(ds.sc[ref] / ds.sc[ref - k]) - np.log(ds.c[ref] / ds.c[ref - k])
        ) * 1e4
    feats["rv_15m"] = np.sqrt(trail_sum(ds.lr1**2, ref, 15) / 15.0) * 1e4
    feats["rv_60m"] = np.sqrt(trail_sum(ds.lr1**2, ref, 60) / 60.0) * 1e4
    return feats


def build_orthogonal_composites(
    ds: TwoYearDataset,
    ref: np.ndarray,
    y_train_target: np.ndarray,
) -> dict[str, Any]:
    """Construct Train-standardized orthogonal MR composites (ZERO OOS leakage)."""
    rv60 = np.maximum(np.sqrt(trail_sum(ds.lr1**2, ref, 60) / 60.0) * 1e4, 0.5)
    raw = {
        "r_0_5m": np.log(ds.c[ref] / ds.c[ref - 5]) * 1e4 / (rv60 * math.sqrt(5.0)),
        "r_5_15m": np.log(ds.c[ref - 5] / ds.c[ref - 15]) * 1e4 / (rv60 * math.sqrt(10.0)),
        "r_15_60m": np.log(ds.c[ref - 15] / ds.c[ref - 60]) * 1e4 / (rv60 * math.sqrt(45.0)),
        "r_60_240m": np.log(ds.c[ref - 60] / ds.c[ref - 240]) * 1e4 / (rv60 * math.sqrt(180.0)),
        "ofi_15m": 2.0 * safe_div(trail_sum(ds.tbq, ref, 15), trail_sum(ds.qv, ref, 15), 0.5) - 1.0,
        "p_ofi_15m": 2.0
        * safe_div(trail_sum(ds.ptbq, ref, 15), trail_sum(ds.pqv, ref, 15), 0.5)
        - 1.0,
        "basis_chg_5m": (
            (ds.pc[ref] - ds.c[ref]) / ds.c[ref]
            - (ds.pc[ref - 5] - ds.c[ref - 5]) / ds.c[ref - 5]
        )
        * 1e4,
        "eth_rel_15m": (
            np.log(ds.ec[ref] / ds.ec[ref - 15]) - np.log(ds.c[ref] / ds.c[ref - 15])
        )
        * 1e4,
    }

    z_map: dict[str, np.ndarray] = {}
    stats_map: dict[str, tuple[float, float]] = {}
    for k, v in raw.items():
        vc = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
        mu = float(vc[ds.trn_mask].mean())
        sd = float(vc[ds.trn_mask].std()) + 1e-12
        stats_map[k] = (mu, sd)
        z_map[k] = np.clip((vc - mu) / sd, -5.0, 5.0)

    # Higher score => predict Up (mean-reversion fade of prior overextension)
    score_mr5 = -(
        0.25 * z_map["r_0_5m"]
        + 0.25 * z_map["r_5_15m"]
        + 0.25 * z_map["r_15_60m"]
        + 0.10 * z_map["r_60_240m"]
        + 0.15 * z_map["p_ofi_15m"]
    )
    score_price4 = -(
        0.30 * z_map["r_0_5m"]
        + 0.30 * z_map["r_5_15m"]
        + 0.30 * z_map["r_15_60m"]
        + 0.10 * z_map["r_60_240m"]
    )

    keys = list(z_map.keys())
    x_all = np.column_stack([z_map[k] for k in keys])
    x_tr = x_all[ds.trn_mask]
    y_tr = y_train_target[ds.trn_mask] - float(y_train_target[ds.trn_mask].mean())
    w_ridge = np.linalg.solve(x_tr.T @ x_tr + 5000.0 * np.eye(len(keys)), x_tr.T @ y_tr)
    score_ridge = x_all @ w_ridge

    return {
        "rv60": rv60,
        "stats": stats_map,
        "ridge_weights": {k: float(w) for k, w in zip(keys, w_ridge, strict=True)},
        "score_mr5": score_mr5,
        "score_price4": score_price4,
        "score_ridge": score_ridge,
    }


def evaluate_score_ladder(
    score: np.ndarray,
    y: np.ndarray,
    ret_bps: np.ndarray,
    ds: TwoYearDataset,
    taker_ask: float = 0.505,
) -> dict[str, Any]:
    """Evaluate Train-frozen quantile ladder, skewness, and 9/9 quarterly stability."""
    cost_tak = taker_ask + taker_fee_5m(taker_ask)
    tiers = [
        ("Q20/Q80 (40%)", 0.20, 0.80),
        ("D10/D90 (20%)", 0.10, 0.90),
        ("P05/P95 (10%)", 0.05, 0.95),
        ("P02/P98 ( 4%)", 0.02, 0.98),
        ("P01/P99 ( 2%)", 0.01, 0.99),
    ]
    ladder: list[dict[str, Any]] = []
    cutoffs: dict[str, tuple[float, float]] = {}

    for label, q_lo, q_hi in tiers:
        lo, hi = (float(x) for x in np.quantile(score[ds.trn_mask], [q_lo, q_hi]))
        cutoffs[label] = (lo, hi)
        row: dict[str, Any] = {"tier": label, "lo": lo, "hi": hi}
        for split_name, mask in (("train", ds.trn_mask), ("oos", ds.oos_mask)):
            sv, yv, rv = score[mask], y[mask], ret_bps[mask]
            m_up, m_dn = sv >= hi, sv <= lo
            tr_m = m_up | m_dn
            wins_vec = np.concatenate([yv[m_up], 1.0 - yv[m_dn]])
            dir_ret = np.concatenate([rv[m_up], -rv[m_dn]])
            pnl_g = np.where(m_up, yv - 0.50, np.where(m_dn, (1.0 - yv) - 0.50, 0.0))
            pnl_t = np.where(m_up, yv - cost_tak, np.where(m_dn, (1.0 - yv) - cost_tak, 0.0))
            st_g = daily_stats(pnl_g, ds.days[mask], ds.months[mask], tr_m)
            st_t = daily_stats(pnl_t, ds.days[mask], ds.months[mask], tr_m)
            row[split_name] = {
                "n": int(tr_m.sum()),
                "wr_pct": float(wins_vec.mean() * 100.0) if len(wins_vec) else 50.0,
                "up_wr_pct": float(yv[m_up].mean() * 100.0) if m_up.sum() else 50.0,
                "dn_wr_pct": float((1.0 - yv[m_dn]).mean() * 100.0) if m_dn.sum() else 50.0,
                "gross_daily_t": st_g["daily_t"],
                "taker_ev_c": st_t["ev_c"],
                "taker_daily_t": st_t["daily_t"],
                "taker_ann_sharpe": st_t["ann_sharpe"],
                "max_dd_sh": st_t["max_dd_sh"],
                "max_loss_streak": max_loss_streak(wins_vec),
                "pos_day_pct": st_t["pos_day_pct"],
                "pos_months": f"{int(st_t['pos_month_cnt'])}/{int(st_t['total_month_cnt'])}",
                "mean_r_bps": float(dir_ret.mean()) if len(dir_ret) else 0.0,
                "med_r_bps": float(np.median(dir_ret)) if len(dir_ret) else 0.0,
            }
        ladder.append(row)

    # Decile skewness table on OOS
    edges = np.quantile(score[ds.trn_mask], np.linspace(0.0, 1.0, 11))
    deciles = []
    sv_o, yv_o, rv_o = score[ds.oos_mask], y[ds.oos_mask], ret_bps[ds.oos_mask]
    for d in range(10):
        lo_e, hi_e = edges[d], edges[d + 1]
        if d == 0:
            dm = sv_o <= hi_e
        elif d == 9:
            dm = sv_o > lo_e
        else:
            dm = (sv_o > lo_e) & (sv_o <= hi_e)
        deciles.append(
            {
                "decile": d + 1,
                "n": int(dm.sum()),
                "p_up_pct": float(yv_o[dm].mean() * 100.0),
                "mean_r_bps": float(rv_o[dm].mean()),
                "med_r_bps": float(np.median(rv_o[dm])),
            }
        )

    # 9/9 Quarterly stability using Train P05/P95 and Q20/Q80 cutoffs
    lo20, hi80 = cutoffs["Q20/Q80 (40%)"]
    lo05, hi95 = cutoffs["P05/P95 (10%)"]
    quarterly = []
    for q in sorted(set(ds.quarters.tolist())):
        qm = ds.quarters == q
        sv, yv = score[qm], y[qm]
        mu20, md20 = sv >= hi80, sv <= lo20
        mu05, md05 = sv >= hi95, sv <= lo05
        n20 = int(mu20.sum() + md20.sum())
        n05 = int(mu05.sum() + md05.sum())
        wr20 = float((yv[mu20].sum() + (1.0 - yv[md20]).sum()) / max(n20, 1) * 100.0)
        wr05 = float((yv[mu05].sum() + (1.0 - yv[md05]).sum()) / max(n05, 1) * 100.0)
        quarterly.append(
            {
                "quarter": q,
                "n_q20": n20,
                "wr_q20_pct": wr20,
                "n_p05": n05,
                "wr_p05_pct": wr05,
                "ev_p05_51c_tak": wr05 - (51.0 + taker_fee_5m(0.51) * 100.0),
            }
        )

    return {
        "cutoffs": cutoffs,
        "ladder": ladder,
        "oos_deciles": deciles,
        "quarterly": quarterly,
    }


def analyze_streaks(ds: TwoYearDataset) -> list[dict[str, Any]]:
    """Consecutive prior 5m candle streaks (Regime 1 Exact Spot, strictly causal)."""
    all_5m_up = (ds.c[ds.idx + 4] >= ds.o[ds.idx]).astype(int)
    streak = np.zeros(len(ds.idx), dtype=int)
    for k in range(1, len(ds.idx)):
        prev_up = all_5m_up[k - 1]
        if prev_up == 1:
            streak[k] = streak[k - 1] + 1 if streak[k - 1] > 0 else 1
        else:
            streak[k] = streak[k - 1] - 1 if streak[k - 1] < 0 else -1

    rows = []
    for s_val in (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5):
        if s_val == -5:
            mt, mo, lbl = ds.trn_mask & (streak <= -5), ds.oos_mask & (streak <= -5), "<=-5 Dn"
        elif s_val == 5:
            mt, mo, lbl = ds.trn_mask & (streak >= 5), ds.oos_mask & (streak >= 5), ">=+5 Up"
        else:
            mt = ds.trn_mask & (streak == s_val)
            mo = ds.oos_mask & (streak == s_val)
            lbl = f"{s_val:+d}"
        pt = float(ds.y_spot[mt].mean() * 100.0)
        po = float(ds.y_spot[mo].mean() * 100.0)
        se_o = math.sqrt(float(ds.y_spot[mo].var(ddof=1)) / max(int(mo.sum()), 1)) * 100.0
        rows.append(
            {
                "streak": lbl,
                "trn_n": int(mt.sum()),
                "trn_p_up": pt,
                "oos_n": int(mo.sum()),
                "oos_p_up": po,
                "oos_t_vs_50": (po - 50.0) / (se_o + 1e-12),
            }
        )
    return rows


# =============================================================================
# SECTION 3: EXECUTION SIMULATION (MAKER AS, TAKER SENSITIVITY, TP VS HOLD)
# =============================================================================


def simulate_execution_and_tp_2yr(
    ds: TwoYearDataset,
    score: np.ndarray,
    rv60: np.ndarray,
    lo_cut: float,
    hi_cut: float,
) -> dict[str, Any]:
    """Run OOS Taker sensitivity, Pre-TWAP Maker vs Resting Maker AS, Calendar, & TP Lock."""
    mu_o = ds.oos_mask & (score >= hi_cut)
    md_o = ds.oos_mask & (score <= lo_cut)
    tr_o = mu_o | md_o
    win_dir = np.concatenate([ds.y_twap4[mu_o], 1.0 - ds.y_twap4[md_o]])
    wr_base = float(win_dir.mean())

    # 3A. Pre-TWAP Capped-FAK Taker sensitivity (ask = 0.50 .. 0.53 + 1.25c fee)
    taker_grid = []
    for ask in (0.50, 0.505, 0.51, 0.515, 0.52, 0.53):
        fee = taker_fee_5m(ask)
        cost = ask + fee
        pnl_all = np.where(mu_o, ds.y_twap4 - cost, np.where(md_o, (1.0 - ds.y_twap4) - cost, 0.0))
        st = daily_stats(
            pnl_all[ds.oos_mask],
            ds.days[ds.oos_mask],
            ds.months[ds.oos_mask],
            tr_o[ds.oos_mask],
        )
        taker_grid.append(
            {
                "ask": ask,
                "fee_c": fee * 100.0,
                "total_cost_c": cost * 100.0,
                "n": int(tr_o.sum()),
                "wr_pct": wr_base * 100.0,
                "ev_c": st["ev_c"],
                "roi_pct": st["ev_c"] / (cost * 100.0) * 100.0,
                "daily_t": st["daily_t"],
                "ann_sharpe": st["ann_sharpe"],
                "max_dd_sh": st["max_dd_sh"],
                "pos_day_pct": st["pos_day_pct"],
                "pos_months": f"{int(st['pos_month_cnt'])}/{int(st['total_month_cnt'])}",
            }
        )

    # 3B. Pre-TWAP Maker cancelled BEFORE t=-65s (generic AS sensitivity 0c/1c/2c)
    maker_pre_cancel = []
    for bid in (0.49, 0.50):
        for as_c in (0.0, 1.0, 2.0):
            eff_wr = wr_base - as_c / 100.0
            ev_c = (eff_wr - bid) * 100.0
            maker_pre_cancel.append(
                {
                    "bid": bid,
                    "as_c": as_c,
                    "eff_wr_pct": eff_wr * 100.0,
                    "ev_c": ev_c,
                    "roi_pct": ev_c / (bid * 100.0) * 100.0,
                }
            )

    # 3C. Naive Resting Maker left open THROUGH [-60s, 0s] TWAP formation
    hs_bps = np.log(ds.c[ds.idx - 1] / ds.twap4[ds.idx - 1]) * 1e4
    p_open_up = norm.cdf(hs_bps / (rv60 * math.sqrt(260.0 / 60.0)))
    p_open_dir = np.concatenate([p_open_up[mu_o], 1.0 - p_open_up[md_o]])

    maker_resting_twap = []
    for bid in (0.49, 0.50):
        adv_fill = p_open_dir <= (bid - 0.005)
        for sym_rate in (0.0, 0.15, 0.30, 0.50):
            w = np.where(adv_fill, 1.0, sym_rate)
            fill_pct = float(w.mean() * 100.0)
            cond_wr = float((w * win_dir).sum() / w.sum())
            maker_resting_twap.append(
                {
                    "bid": bid,
                    "sym_fill_pct": sym_rate * 100.0,
                    "total_fill_pct": fill_pct,
                    "cond_wr_pct": cond_wr * 100.0,
                    "as_cost_c": (wr_base - cond_wr) * 100.0,
                    "ev_c": (cond_wr - bid) * 100.0,
                }
            )

    # 3D. Calendar / Vol / Sub-window robustness
    hrs = ds.open_times.dt.hour.to_numpy()
    mins = ds.open_times.dt.minute.to_numpy()
    sub15 = (mins % 15) // 5
    med_vol = float(np.median(rv60[ds.trn_mask]))
    regimes = []
    for label, filt in [
        ("Funding hrs (00/08/16 UTC)", np.isin(hrs, [0, 8, 16])),
        ("Non-funding hrs", ~np.isin(hrs, [0, 8, 16])),
        ("Asia (00-07 UTC)", (hrs >= 0) & (hrs < 8)),
        ("Europe (08-15 UTC)", (hrs >= 8) & (hrs < 16)),
        ("US (16-23 UTC)", (hrs >= 16) & (hrs < 24)),
        ("Sub15=0 (:00/:15/:30/:45)", sub15 == 0),
        ("Sub15=1 (:05/:20/:35/:50)", sub15 == 1),
        ("Sub15=2 (:10/:25/:40/:55)", sub15 == 2),
        ("Low Vol (rv60 < Train med)", rv60 < med_vol),
        ("High Vol (rv60 >= Train med)", rv60 >= med_vol),
    ]:
        mu_f, md_f = mu_o & filt, md_o & filt
        n_f = int(mu_f.sum() + md_f.sum())
        wr_f = float((ds.y_twap4[mu_f].sum() + (1.0 - ds.y_twap4[md_f]).sum()) / max(n_f, 1) * 100)
        regimes.append(
            {
                "regime": label,
                "n": n_f,
                "wr_pct": wr_f,
                "ev_505_tak_c": wr_f - (50.5 + taker_fee_5m(0.505) * 100.0),
            }
        )

    # 3E. Intra-window TP Lock (0.80..0.96) vs Pure Hold on 2-Year OOS
    m_taus = [
        (0, 260.0 / 60.0),
        (1, 200.0 / 60.0),
        (2, 140.0 / 60.0),
        (3, 80.0 / 60.0),
        (4, 20.0 / 60.0),
    ]
    p_path = np.zeros((len(win_dir), len(m_taus)), dtype=np.float64)
    for j, (m_off, tau_min) in enumerate(m_taus):
        bar_idx = ds.idx + m_off - 1
        z_m = np.log(ds.c[bar_idx] / ds.twap4[ds.idx - 1]) * 1e4 / (rv60 * math.sqrt(tau_min))
        p_up_m = norm.cdf(z_m)
        p_path[:, j] = np.concatenate([p_up_m[mu_o], 1.0 - p_up_m[md_o]])

    entry_cost = 0.505 + taker_fee_5m(0.505)
    pnl_hold = win_dir - entry_cost
    tp_rows = [
        {
            "exit_policy": "Pure Hold",
            "hit_pct": 0.0,
            "hold_wr_if_hit_pct": 0.0,
            "maker_tp_ev_c": float(pnl_hold.mean() * 100.0),
            "maker_tp_sh": float(pnl_hold.mean() / (pnl_hold.std() + 1e-12)),
            "taker_tp_ev_c": float(pnl_hold.mean() * 100.0),
            "taker_tp_sh": float(pnl_hold.mean() / (pnl_hold.std() + 1e-12)),
        }
    ]
    for tp in (0.80, 0.85, 0.90, 0.95, 0.96):
        hit = (p_path >= tp).any(axis=1)
        pnl_m = np.where(hit, tp, win_dir) - entry_cost
        net_tak_tp = tp - 0.005 - taker_fee_5m(tp)
        pnl_t = np.where(hit, net_tak_tp, win_dir) - entry_cost
        tp_rows.append(
            {
                "exit_policy": f"TP={tp:.2f}",
                "hit_pct": float(hit.mean() * 100.0),
                "hold_wr_if_hit_pct": float(win_dir[hit].mean() * 100.0) if hit.any() else 0.0,
                "maker_tp_ev_c": float(pnl_m.mean() * 100.0),
                "maker_tp_sh": float(pnl_m.mean() / (pnl_m.std() + 1e-12)),
                "taker_tp_ev_c": float(pnl_t.mean() * 100.0),
                "taker_tp_sh": float(pnl_t.mean() / (pnl_t.std() + 1e-12)),
            }
        )

    return {
        "taker_grid": taker_grid,
        "maker_pre_cancel": maker_pre_cancel,
        "maker_resting_twap": maker_resting_twap,
        "regimes": regimes,
        "tp_comparison": tp_rows,
    }


def replay_real_polymarket_tape(
    ds: TwoYearDataset,
    stats_map: dict[str, tuple[float, float]],
    price4_cutoffs: dict[str, tuple[float, float]],
    dec7_db: Path,
) -> dict[str, Any]:
    """Validate strictly causal Pre-TWAP MR_Price4 on ALL 460 real Polymarket 5m windows."""
    spot_1m: dict[int, float] = dict(zip(ds.ts_sec.tolist(), ds.c.tolist(), strict=True))
    real_wins: dict[int, dict[str, Any]] = {}

    for _, db_path in NOV_DB_PATHS:
        if not db_path.exists():
            continue
        con = sqlite3.connect(str(db_path))
        for ts_m, sp in con.execute(
            "SELECT CAST(ts/60 AS INT)*60, spot_now FROM decision_tape "
            "WHERE symbol='BTC' AND spot_now IS NOT NULL AND spot_now > 0 ORDER BY ts"
        ):
            spot_1m[int(ts_m)] = float(sp)
        wmap = {
            slug: (int(s), int(up))
            for slug, s, up in con.execute(
                "SELECT slug, start_epoch, up_won FROM windows "
                "WHERE symbol='BTC' AND horizon_min=5 AND up_won IS NOT NULL"
            )
        }
        tmap: dict[str, list[tuple[float, float, float, float, float]]] = {}
        for slug, ts, yb, ya, nb, na in con.execute(
            "SELECT slug, ts, yes_bid, yes_ask, no_bid, no_ask FROM decision_tape "
            "WHERE symbol='BTC' AND horizon_min=5 ORDER BY ts"
        ):
            if slug in wmap and None not in (yb, ya, nb, na):
                t_rel = float(ts) - float(wmap[slug][0])
                if 0.0 <= t_rel <= 301.0:
                    tmap.setdefault(slug, []).append(
                        (t_rel, float(yb), float(ya), float(nb), float(na))
                    )
        con.close()
        for slug, (s_ep, up_won) in wmap.items():
            tks = tmap.get(slug, [])
            if len(tks) >= 20 and (
                s_ep not in real_wins or len(tks) > len(real_wins[s_ep]["ticks"])
            ):
                real_wins[s_ep] = {
                    "s_ep": s_ep,
                    "up_won": up_won,
                    "src": "Nov29-30",
                    "ticks": tks,
                }

    if dec7_db.exists():
        con = sqlite3.connect(str(dec7_db))
        for ts_m, sp in con.execute(
            "SELECT CAST((ts_ms/1000)/60 AS INT)*60, btc_mid FROM market_tape "
            "WHERE symbol='BTC' AND btc_mid IS NOT NULL AND btc_mid > 0 ORDER BY ts_ms"
        ):
            spot_1m[int(ts_m)] = float(sp)
        wr_dec = {
            str(cid): (1 if w == "Up" else 0)
            for cid, w in con.execute(
                "SELECT condition_id, winner FROM window_results "
                "WHERE symbol='BTC' AND interval_mins=5 AND winner IN ('Up','Down')"
            )
        }
        tmap_d: dict[int, list[tuple[float, float, float, float, float]]] = {}
        meta_d: dict[int, int] = {}
        for ws, cid, t_rel, ub, ua, db, da in con.execute(
            "SELECT window_start_sec, condition_id, t_rel, up_bid, up_ask, dn_bid, dn_ask "
            "FROM market_tape WHERE symbol='BTC' AND interval_mins=5 "
            "ORDER BY window_start_sec, t_rel"
        ):
            if str(cid) in wr_dec and None not in (ub, ua, db, da):
                ws_i = int(ws)
                meta_d[ws_i] = wr_dec[str(cid)]
                tmap_d.setdefault(ws_i, []).append(
                    (float(t_rel), float(ub), float(ua), float(db), float(da))
                )
        con.close()
        for ws_i, tks in tmap_d.items():
            if len(tks) >= 20 and (
                ws_i not in real_wins or len(tks) > len(real_wins[ws_i]["ticks"])
            ):
                real_wins[ws_i] = {
                    "s_ep": ws_i,
                    "up_won": meta_d[ws_i],
                    "src": "Dec7",
                    "ticks": tks,
                }

    scored: list[tuple[dict[str, Any], float]] = []
    for s_ep, w in sorted(real_wins.items()):
        ref_ts = s_ep - 120  # bar [s_ep-120, s_ep-60], closes strictly before opening TWAP
        if not all(t in spot_1m for t in (ref_ts, ref_ts - 300, ref_ts - 900, ref_ts - 3600)):
            continue
        lrs = [
            math.log(spot_1m[ref_ts - k * 60] / spot_1m[ref_ts - (k + 1) * 60])
            for k in range(60)
            if (ref_ts - k * 60) in spot_1m and (ref_ts - (k + 1) * 60) in spot_1m
        ]
        if len(lrs) < 30:
            continue
        rv60 = max(float(np.sqrt(np.mean(np.square(lrs))) * 1e4), 0.5)
        r0_5 = math.log(spot_1m[ref_ts] / spot_1m[ref_ts - 300]) * 1e4 / (rv60 * math.sqrt(5.0))
        r5_15 = (
            math.log(spot_1m[ref_ts - 300] / spot_1m[ref_ts - 900])
            * 1e4
            / (rv60 * math.sqrt(10.0))
        )
        r15_60 = (
            math.log(spot_1m[ref_ts - 900] / spot_1m[ref_ts - 3600])
            * 1e4
            / (rv60 * math.sqrt(45.0))
        )
        r60_240 = (
            math.log(spot_1m[ref_ts - 3600] / spot_1m[ref_ts - 14400])
            * 1e4
            / (rv60 * math.sqrt(180.0))
            if (ref_ts - 14400) in spot_1m
            else 0.0
        )
        zs = []
        for k, val in (
            ("r_0_5m", r0_5),
            ("r_5_15m", r5_15),
            ("r_15_60m", r15_60),
            ("r_60_240m", r60_240),
        ):
            mu, sd = stats_map[k]
            zs.append(float(np.clip((val - mu) / sd, -5.0, 5.0)))
        sc = -(0.30 * zs[0] + 0.30 * zs[1] + 0.30 * zs[2] + 0.10 * zs[3])
        scored.append((w, sc))

    entry_cost = 0.505 + taker_fee_5m(0.505)
    summary: dict[str, Any] = {
        "total_dedup_windows": len(real_wins),
        "nov_windows": sum(1 for w in real_wins.values() if w["src"] == "Nov29-30"),
        "dec7_windows": sum(1 for w in real_wins.values() if w["src"] == "Dec7"),
        "scored_windows": len(scored),
        "sessions": {},
    }

    for sess in ("ALL", "Nov29-30", "Dec7"):
        sub = [x for x in scored if sess == "ALL" or x[0]["src"] == sess]
        s_rows = []
        for tier in ("Q20/Q80 (40%)", "D10/D90 (20%)", "P05/P95 (10%)"):
            lo, hi = price4_cutoffs[tier]
            hold_pnl: list[float] = []
            tp85_pnl: list[float] = []
            tp90_pnl: list[float] = []
            tp96_pnl: list[float] = []
            post_pnl: list[float] = []
            cap55_pnl: list[float] = []
            wins_cnt = 0
            for w, sc in sub:
                if sc >= hi:
                    side = "Up"
                elif sc <= lo:
                    side = "Down"
                else:
                    continue
                win = float(w["up_won"] if side == "Up" else (1 - w["up_won"]))
                wins_cnt += int(win)
                hold_pnl.append(win - entry_cost)
                bids = [t[1] if side == "Up" else t[3] for t in w["ticks"] if 5.0 <= t[0] <= 290.0]
                for tp, bucket in ((0.85, tp85_pnl), (0.90, tp90_pnl), (0.96, tp96_pnl)):
                    hit_b = next((b for b in bids if b >= tp), None)
                    if hit_b is not None:
                        bucket.append((hit_b - taker_fee_5m(hit_b)) - entry_cost)
                    else:
                        bucket.append(win - entry_cost)
                t0 = next((t for t in w["ticks"] if 0.0 <= t[0] <= 10.0), None)
                if t0 is not None:
                    a0 = t0[2] if side == "Up" else t0[4]
                    if 0.05 < a0 < 0.95:
                        p0 = win - a0 - taker_fee_5m(a0)
                        post_pnl.append(p0)
                        if a0 <= 0.55:
                            cap55_pnl.append(p0)
            n = len(hold_pnl)
            wr = wins_cnt / n * 100.0 if n else 0.0
            se = math.sqrt((wr / 100.0) * (1.0 - wr / 100.0) / max(n, 1)) * 100.0
            s_rows.append(
                {
                    "tier": tier,
                    "n": n,
                    "wins": wins_cnt,
                    "wr_pct": wr,
                    "t_vs_50": (wr - 50.0) / (se + 1e-12) if n else 0.0,
                    "preopen_hold_c": float(np.mean(hold_pnl) * 100.0) if n else 0.0,
                    "tp85_c": float(np.mean(tp85_pnl) * 100.0) if n else 0.0,
                    "tp90_c": float(np.mean(tp90_pnl) * 100.0) if n else 0.0,
                    "tp96_c": float(np.mean(tp96_pnl) * 100.0) if n else 0.0,
                    "postopen_0_10s_c": float(np.mean(post_pnl) * 100.0) if post_pnl else 0.0,
                    "postopen_n": len(post_pnl),
                    "postopen_cap55_c": float(np.mean(cap55_pnl) * 100.0) if cap55_pnl else 0.0,
                    "postopen_cap55_n": len(cap55_pnl),
                }
            )
        summary["sessions"][sess] = {"n_total": len(sub), "tiers": s_rows}

    return summary


# =============================================================================
# CLI RUNNER & REPORT PRINTING
# =============================================================================


def run_all(data_dir: Path, dec7_db: Path, probe_jsonl: Path | None) -> dict[str, Any]:
    t0 = time.perf_counter()
    results: dict[str, Any] = {}

    # Section 1: Settlement & Opening Physics
    results["section1_physics"] = audit_settlement_and_opening_physics(dec7_db, probe_jsonl)

    # Section 2: Load 2-Year Data
    ds = load_two_year_dataset(data_dir)
    results["dataset_meta"] = {
        **ds.gap_audit,
        "total_5m_windows": int(len(ds.idx)),
        "train_windows": int(ds.trn_mask.sum()),
        "oos_windows": int(ds.oos_mask.sum()),
        "train_range": f"{ds.open_times.iloc[0]}..{ds.open_times[ds.trn_mask].iloc[-1]}",
        "oos_range": f"{ds.open_times[ds.oos_mask].iloc[0]}..{ds.open_times.iloc[-1]}",
        "base_p_up_spot": float(ds.y_spot.mean() * 100.0),
        "base_p_up_twap4": float(ds.y_twap4.mean() * 100.0),
        "agree_spot_vs_twap4_pct": float((ds.y_spot == ds.y_twap4).mean() * 100.0),
        "agree_twap4_vs_twap2_pct": float((ds.y_twap4 == ds.y_twap2).mean() * 100.0),
    }

    # Feature scans across Regimes 1, 2, 3
    f_r1 = build_feature_dict(ds, ds.idx - 1)
    f_r2 = build_feature_dict(ds, ds.idx - 2)
    scan_r1 = []
    scan_r2 = []
    for feat_name in f_r1:
        st_t1 = q5_q1_stats(f_r1[feat_name], ds.y_spot, ds.trn_mask)
        st_o1 = q5_q1_stats(f_r1[feat_name], ds.y_spot, ds.oos_mask)
        scan_r1.append({"feature": feat_name, "train": st_t1, "oos": st_o1})

        st_t2 = q5_q1_stats(f_r2[feat_name], ds.y_twap4, ds.trn_mask)
        st_o2 = q5_q1_stats(f_r2[feat_name], ds.y_twap4, ds.oos_mask)
        scan_r2.append({"feature": feat_name, "train": st_t2, "oos": st_o2})

    # Regime 3: At-Open TWAP head-start + residual when |hs| < 1 bp
    hs_feat = np.log(ds.c[ds.idx - 1] / ds.twap4[ds.idx - 1]) * 1e4
    flat_hs = np.abs(hs_feat) < 1.0
    scan_r3 = [
        {
            "feature": "head_start_60s",
            "train": q5_q1_stats(hs_feat, ds.y_twap4, ds.trn_mask),
            "oos": q5_q1_stats(hs_feat, ds.y_twap4, ds.oos_mask),
        }
    ]
    for fn in ("ret_1m", "ret_5m", "ret_15m", "ret_60m", "ofi_15m"):
        scan_r3.append(
            {
                "feature": fn,
                "train": q5_q1_stats(f_r1[fn], ds.y_twap4, ds.trn_mask),
                "oos": q5_q1_stats(f_r1[fn], ds.y_twap4, ds.oos_mask),
            }
        )
    # Residual MR when |head_start| < 1 bp (book still near 0.50 at t=0)
    res_flat_oos = q5_q1_stats(f_r1["ret_60m"], ds.y_twap4, ds.oos_mask & flat_hs)

    # Composites on Regime 2 (Pre-TWAP t=-60s), Regime 1 (Spot), and Buffers (-120s/-300s)
    comp_r2 = build_orthogonal_composites(ds, ds.idx - 2, ds.y_twap4)
    comp_r1 = build_orthogonal_composites(ds, ds.idx - 1, ds.y_spot)
    comp_m120 = build_orthogonal_composites(ds, ds.idx - 3, ds.y_twap4)
    comp_m300 = build_orthogonal_composites(ds, ds.idx - 6, ds.y_twap4)

    eval_r2_mr5 = evaluate_score_ladder(comp_r2["score_mr5"], ds.y_twap4, ds.r5m_twap_bps, ds)
    eval_r2_price4 = evaluate_score_ladder(comp_r2["score_price4"], ds.y_twap4, ds.r5m_twap_bps, ds)
    eval_r2_ridge = evaluate_score_ladder(comp_r2["score_ridge"], ds.y_twap4, ds.r5m_twap_bps, ds)
    eval_r1_mr5 = evaluate_score_ladder(comp_r1["score_mr5"], ds.y_spot, ds.r5m_spot_bps, ds)
    eval_m120_mr5 = evaluate_score_ladder(comp_m120["score_mr5"], ds.y_twap4, ds.r5m_twap_bps, ds)
    eval_m300_mr5 = evaluate_score_ladder(comp_m300["score_mr5"], ds.y_twap4, ds.r5m_twap_bps, ds)

    # Also test Regime 2 on y_twap2 proxy for robustness
    eval_r2_twap2 = evaluate_score_ladder(comp_r2["score_mr5"], ds.y_twap2, ds.r5m_twap_bps, ds)

    results["section2_signals"] = {
        "scan_regime1_spot": scan_r1,
        "scan_regime2_pretwap": scan_r2,
        "scan_regime3_atopen_twap": scan_r3,
        "residual_flat_hs_ret60m_oos": res_flat_oos,
        "streaks_spot": analyze_streaks(ds),
        "ridge_weights_r2": comp_r2["ridge_weights"],
        "mr5_stats_r2": comp_r2["stats"],
        "eval_r2_mr5": eval_r2_mr5,
        "eval_r2_price4": eval_r2_price4,
        "eval_r2_ridge": eval_r2_ridge,
        "eval_r1_mr5": eval_r1_mr5,
        "eval_m120_mr5": eval_m120_mr5,
        "eval_m300_mr5": eval_m300_mr5,
        "eval_r2_mr5_twap2_check": eval_r2_twap2["ladder"][2],  # P05/P95 row
    }

    # Section 3: Execution & Real Polymarket Tape Replay
    lo05, hi95 = eval_r2_mr5["cutoffs"]["P05/P95 (10%)"]
    results["section3_execution_p05"] = simulate_execution_and_tp_2yr(
        ds, comp_r2["score_mr5"], comp_r2["rv60"], lo05, hi95
    )
    lo10, hi90 = eval_r2_mr5["cutoffs"]["D10/D90 (20%)"]
    results["section3_execution_d10"] = simulate_execution_and_tp_2yr(
        ds, comp_r2["score_mr5"], comp_r2["rv60"], lo10, hi90
    )
    results["section3_real_poly_replay"] = replay_real_polymarket_tape(
        ds, comp_r2["stats"], eval_r2_price4["cutoffs"], dec7_db
    )
    results["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    return results


def print_report(res: dict[str, Any], mode: str) -> None:
    s1 = res["section1_physics"]
    meta = res["dataset_meta"]
    s2 = res["section2_signals"]
    s3 = res["section3_execution_p05"]
    rp = res["section3_real_poly_replay"]

    print("=" * 92)
    print("BTC 5m PRE-OPEN ENTRY (t_rel <= 0, cost ~0.50) FIRST-PRINCIPLES & 2-YEAR LAB")
    print("=" * 92)

    if "dec7" in s1:
        d = s1["dec7"]
        print(
            f"\n[1A] Dec 7 Live DB (gcp_live_latest.db): {d['tape_windows']} windows, "
            f"{d['tape_rows']:,} 1s ticks"
        )
        print(
            f"     spot_open MAE vs 60s TWAP = {d['spot_open_vs_twap_mae_bps']:.3f} bps "
            f"(vs point spot = {d['spot_open_vs_spot_mae_bps']:.3f} bps)"
        )
        print(
            f"     Resolution match (n={d['n_res_verify']}): TWAP = {d['twap_agree_pct']:.2f}%, "
            f"ExactSpot = {d['spot_agree_pct']:.2f}% "
            f"(disagreements: TWAP {d['twap_wins_disagree']}/{d['n_disagree']})"
        )
        print(
            f"     CLOB at t_rel<=2s (n={d['n_early_2s']}): corr(head_start, up_mid-0.50) = "
            f"{d['corr_hs_clob']:+.4f}, |up_mid-0.5|={d['up_mid0_abs_dev_c']:.2f}c, "
            f"std={d['up_mid0_std_c']:.2f}c"
        )
    nv = s1["nov29_30"]
    print(
        f"[1B] Nov 29-30 Archives: {nv['dedup_windows']} dedup windows | "
        f"TWAP res match = {nv['twap_res_match_pct']:.2f}% | "
        f"t<=5s corr(hs, CLOB) = {nv['corr_hs_clob']:+.4f} | "
        f"only {nv['pct_near_50']:.1f}% in [0.47,0.53], {nv['pct_moved_5c']:.1f}% moved >=5c"
    )
    if "live_probe" in s1:
        lp = s1["live_probe"]
        ao = lp["at_open_snapshot"]
        print(
            f"[1C] Live Probe btc-updown-5m-{lp['target_start']} ({lp['n_snapshots']} snaps, "
            f"t={lp['t_min']:+.1f}s..{lp['t_max']:+.1f}s):"
        )
        print(
            f"     t<=-65s: {lp['pre_twap_static_49_50_pct']:.0f}% pinned at 0.49/0.50 "
            f"(med ask_sz={lp['pre_twap_up_ask_sz_med']:.0f}sh) despite "
            f"{lp['pre_twap_spot_range_bps']:.1f}bps BTC move"
        )
        if ao:
            print(
                f"     At t={ao['t_rel']:+.3f}s (14ms before open): "
                f"up={ao['up_bid']}/{ao['up_ask']}, dn={ao['dn_bid']}/{ao['dn_ask']} "
                f"(TWAP already repriced!)"
            )

    print(
        f"\n[2A] 2-Year 1m Dataset: {meta['total_5m_windows']:,} contiguous 5m windows "
        f"(Train={meta['train_windows']:,}, OOS={meta['oos_windows']:,})"
    )
    print(
        f"     Open gap o[i]-c[i-1]: std={meta['gap_std_bps']:.4f}bps, "
        f"exact_zero={meta['gap_exact_zero_pct']:.2f}% | "
        f"y_spot vs y_twap4 agree={meta['agree_spot_vs_twap4_pct']:.2f}%"
    )

    if mode == "full":
        print("\n[2B] Regime 2 Feature Scan (TRUE PRE-TWAP t=-60s -> Real 60s TWAP):")
        print(
            f"{'Feature':14s} | {'Trn Q5-Q1':>9s} {'t':>6s} | "
            f"{'OOS Q5-Q1':>9s} {'t':>6s} | {'OOS D10-D1':>10s} {'t':>6s}"
        )
        for r in s2["scan_regime2_pretwap"]:
            t, o = r["train"], r["oos"]
            print(
                f"{r['feature']:14s} | {t['q5_q1_c']:+8.2f}c {t['q5_q1_t']:+6.2f} | "
                f"{o['q5_q1_c']:+8.2f}c {o['q5_q1_t']:+6.2f} | "
                f"{o['d10_d1_c']:+9.2f}c {o['d10_d1_t']:+6.2f}"
            )

    print("\n[2C] Orthogonal 5-Factor MR_Composite (Regime 2: True Pre-TWAP t=-60s -> y_twap):")
    print(
        f"{'Tier':14s} | {'Trn n':>6s} {'Trn WR':>7s} {'Trn EV':>7s} | "
        f"{'OOS n':>6s} {'OOS WR':>7s} {'OOS EV':>7s} {'Day-t':>6s} {'AnnSh':>6s} | "
        f"{'OOS E[r]':>8s} {'Med[r]':>7s}"
    )
    for r in s2["eval_r2_mr5"]["ladder"]:
        tr, oo = r["train"], r["oos"]
        print(
            f"{r['tier']:14s} | {tr['n']:6d} {tr['wr_pct']:6.2f}% {tr['taker_ev_c']:+6.2f}c | "
            f"{oo['n']:6d} {oo['wr_pct']:6.2f}% {oo['taker_ev_c']:+6.2f}c "
            f"{oo['taker_daily_t']:+6.2f} {oo['taker_ann_sharpe']:+6.2f} | "
            f"{oo['mean_r_bps']:+7.2f}b {oo['med_r_bps']:+6.2f}b"
        )

    print("\n[2D] 9/9 Quarterly Stability (MR_Composite P05/P95, Train-frozen cutoffs):")
    q_line = " | ".join(
        f"{q['quarter']}:{q['wr_p05_pct']:.2f}%(n={q['n_p05']})"
        for q in s2["eval_r2_mr5"]["quarterly"]
    )
    print("    " + q_line)

    print("\n[3A] OOS Pre-TWAP Taker Sensitivity (MR_Composite P05/P95, theta=0.05):")
    for r in s3["taker_grid"]:
        print(
            f"    ask={r['ask']:.3f} (cost={r['total_cost_c']:.2f}c): "
            f"EV={r['ev_c']:+5.2f}c/sh | ROI={r['roi_pct']:+5.2f}% | "
            f"Day-t={r['daily_t']:+5.2f} | AnnSh={r['ann_sharpe']:+5.2f} | "
            f"MaxDD={r['max_dd_sh']:.1f}sh | PosMo={r['pos_months']}"
        )

    print("\n[3B] Naive Resting Maker Through [-60s, 0s] TWAP Formation (OOS P05/P95):")
    for r in s3["maker_resting_twap"]:
        if r["bid"] == 0.49:
            print(
                f"    bid=0.49 (sym={r['sym_fill_pct']:2.0f}%): fill={r['total_fill_pct']:4.1f}% | "
                f"CondWR={r['cond_wr_pct']:5.2f}% | AS={r['as_cost_c']:.2f}c | "
                f"EV={r['ev_c']:+5.2f}c"
            )

    print("\n[3C] OOS Intra-Window TP Lock vs Pure Hold (P05/P95, cost=51.75c):")
    for r in s3["tp_comparison"]:
        print(
            f"    {r['exit_policy']:10s}: hit={r['hit_pct']:4.1f}% "
            f"(holdWR={r['hold_wr_if_hit_pct']:5.2f}%) | "
            f"MakerTP={r['maker_tp_ev_c']:+5.2f}c | TakerTP={r['taker_tp_ev_c']:+5.2f}c"
        )

    print(
        f"\n[3D] Real Polymarket 5m Replay ({rp['scored_windows']}/{rp['total_dedup_windows']} "
        f"scored windows: Nov={rp['nov_windows']}, Dec7={rp['dec7_windows']}):"
    )
    for r in rp["sessions"]["ALL"]["tiers"]:
        print(
            f"    {r['tier']:14s}: n={r['n']:3d} WR={r['wr_pct']:5.2f}% (t={r['t_vs_50']:+5.2f}) | "
            f"PreOpenHold={r['preopen_hold_c']:+6.2f}c | TP90={r['tp90_c']:+6.2f}c | "
            f"PostOpen(0-10s)={r['postopen_0_10s_c']:+6.2f}c"
        )

    print(f"\nCompleted in {res['elapsed_sec']:.2f}s.")


def main() -> None:
    parser = argparse.ArgumentParser(description="BTC 5m Pre-Open Entry Quantitative Lab")
    parser.add_argument("--mode", choices=("summary", "full"), default="full")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--dec7-db", type=Path, default=DEFAULT_DEC7_DB)
    parser.add_argument("--probe-jsonl", type=Path, default=DEFAULT_PROBE_JSONL)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    res = run_all(args.data_dir, args.dec7_db, args.probe_jsonl)
    print_report(res, args.mode)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2, default=str))
        print(f"Wrote JSON artifact to {args.out_json}")


if __name__ == "__main__":
    main()
