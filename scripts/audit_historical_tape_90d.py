#!/usr/bin/env python3
"""90-Day Historical Polymarket ETL Audit & Full-Sample Strategy Stress Test.

Audits ``data/research/historical_tape_90d/`` (2026-09-13 .. 2026-12-11):
1. Coverage & hygiene by day/week/month (windows vs expected, frozen books,
   unresolved settlements, L1 depth availability, spot join %).
2. Dec 6-10 live-tape spot-check parity reproduction (tick MAE, settlement
   agreement, end-to-end strategy parity) reusing the methodology of
   ``scripts/audit_historical_tape_parity.py`` (the 7-day GO audit).
3. Ground-truth quality (Data-API Chainlink share vs Gamma fallback,
   Gamma-vs-Data-API agreement, sampled 1h scalar-price agreement).
4. Full-sample strategy stress test replaying ACTUAL production state
   machines chronologically on the ETL tape at L500/L1500/L3000:
   15m ``V1_C1``, ``V2_C1_Core``, ``V1_D2``, ``V2_D2_Sc2`` (+ references
   ``BL_CREV15M_LiveCfg``, ``BL_ApexAlpha_15M``, ``BL_PurePoly_15M``) and
   1h ``HAR-MR-1h-NoSkip``, ``CREV-1h-495``. Normalized $10/trade and
   cash-locked $100/$200 Calibrated-Kelly compounding (L1500), split by
   full sample / UTC month / week / day, volatility & daily-trend regimes,
   and paired 4h-block bootstrap V2-vs-V1 significance.

Writes report to:
    docs/research/new_15m_20261210/07_historical_etl_90d_audit.md
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audit_historical_tape_parity as P  # noqa: E402
from poly_mm.apex_alpha import ApexAlphaParams, ApexAlphaStateMachine  # noqa: E402
from poly_mm.config import load_params  # noqa: E402
from poly_mm.convex_reversal import ConvexReversalParams, ConvexReversalStateMachine  # noqa: E402
from poly_mm.har_mr_1h import Btc1hHarMrParams, Btc1hHarMrStateMachine, Closed1mBar  # noqa: E402
from poly_mm.multi_horizon_15m import MultiHorizon15mStateMachine  # noqa: E402
from poly_mm.pure_mm import PurePolyParams, PurePolyStateMachine  # noqa: E402

CONFIG_DIR = REPO_ROOT / "config" / "research"
OVERLAP_START_SEC = int(datetime(2026, 12, 6, 19, 30, 0, tzinfo=UTC).timestamp())
OVERLAP_END_SEC = int(datetime(2026, 12, 10, 21, 0, 0, tzinfo=UTC).timestamp())
STALL_START_SEC = int(datetime(2026, 12, 8, 7, 0, 0, tzinfo=UTC).timestamp())
STALL_END_SEC = int(datetime(2026, 12, 9, 2, 30, 0, tzinfo=UTC).timestamp())

MH15M = ["V1_C1", "V2_C1_Core", "V1_D2", "V2_D2_Sc2"]
REF15M = ["BL_CREV15M_LiveCfg", "BL_ApexAlpha_15M", "BL_PurePoly_15M"]
CAND1H = ["HAR-MR-1h-NoSkip", "CREV-1h-495"]
TWAP_STRATS = {"BL_ApexAlpha_15M", "BL_PurePoly_15M"}
MAX_FILL = {
    "V1_C1": 0.94, "V2_C1_Core": 0.94, "V1_D2": 0.94, "V2_D2_Sc2": 0.94,
    "BL_CREV15M_LiveCfg": 0.98, "BL_ApexAlpha_15M": 0.96, "BL_PurePoly_15M": 0.98,
    "HAR-MR-1h-NoSkip": 0.94, "CREV-1h-495": 0.94,
}


def read_duckdb_sql(sql: str) -> pd.DataFrame:
    tmp_dir = Path(
        os.environ.get("OPENCODE_TMP", "/private/var/folders/pd/31n_28yj5n53j5yrz2y2khm40000gn/T/opencode")
    )
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".csv", dir=tmp_dir, delete=False) as tf:
        tmp_csv = Path(tf.name)
    try:
        res = subprocess.run(
            ["duckdb", "-c", f"COPY ({sql}) TO '{tmp_csv}' (HEADER, DELIMITER ',');"],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"DuckDB SQL failed: {res.stderr[:2000]}")
        return pd.read_csv(tmp_csv)
    finally:
        tmp_csv.unlink(missing_ok=True)


def _day_str(ts_sec: float) -> str:
    return datetime.fromtimestamp(int(ts_sec), tz=UTC).strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# Data loading (day-by-day tape to bound memory)
# ---------------------------------------------------------------------------

def load_all(etl_dir: Path):
    cat = read_duckdb_sql(f"SELECT * FROM read_parquet('{etl_dir}/catalog.parquet')")
    cat["condition_id"] = cat["condition_id"].astype(str)
    spot1s = read_duckdb_sql(f"SELECT * FROM read_parquet('{etl_dir}/spot_1s.parquet') ORDER BY ts_ms")
    spot1m = read_duckdb_sql(f"SELECT * FROM read_parquet('{etl_dir}/spot_1m.parquet') ORDER BY symbol, open_ms")
    intel = read_duckdb_sql(f"SELECT * FROM read_parquet('{etl_dir}/intel.parquet') ORDER BY ts_ms")

    btc1s = spot1s[spot1s["btc_mid"].notna()].sort_values("ts_ms")
    eth1s = spot1s[spot1s["eth_mid"].notna()].sort_values("ts_ms")
    btc_ts = btc1s["ts_ms"].to_numpy(dtype=np.int64)
    btc_px = btc1s["btc_mid"].to_numpy(dtype=np.float64)
    eth_ts = eth1s["ts_ms"].to_numpy(dtype=np.int64)
    eth_px = eth1s["eth_mid"].to_numpy(dtype=np.float64)

    btc1m = spot1m[spot1m["symbol"] == "BTC"].sort_values("open_ms")
    btc_bars = [
        Closed1mBar(open_ms=int(r.open_ms), open=float(r.open), high=float(r.high),
                    low=float(r.low), close=float(r.close),
                    volume=float(r.volume), taker_buy_base=float(r.taker_buy_base))
        for r in btc1m.itertuples(index=False)
    ]
    bar_close_ms = [b.open_ms + 60_000 for b in btc_bars]
    intel_ts, intel_snaps = P._intel_df_to_snaps(intel)

    # Per-window causal intel regime fields (backward <=180s, like replay TTL)
    intel_btc = intel[intel["symbol"] == "BTC"].sort_values("ts_ms")
    i_ts = intel_btc["ts_ms"].to_numpy(dtype=np.int64)
    i_rv = intel_btc["spot_rv_60m_bps"].to_numpy(dtype=np.float64) if "spot_rv_60m_bps" in intel_btc else np.full(len(i_ts), np.nan)
    i_eff = intel_btc["eff_vol_bps"].to_numpy(dtype=np.float64) if "eff_vol_bps" in intel_btc else np.full(len(i_ts), np.nan)

    def intel_at(ws_ms: int, arr: np.ndarray) -> float:
        idx = int(np.searchsorted(i_ts, ws_ms, side="right")) - 1
        if idx < 0 or (ws_ms - int(i_ts[idx])) > 180_000:
            return math.nan
        v = float(arr[idx])
        return v if math.isfinite(v) else math.nan

    # BTC daily trend labels from spot_1m closes (up >+30bp, down <-30bp, else flat)
    btc1m_sorted = btc1m.copy()
    btc1m_sorted["day"] = pd.to_datetime(btc1m_sorted["open_ms"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
    day_close = btc1m_sorted.groupby("day")["close"].last()
    daily_trend: dict[str, str] = {}
    daily_ret: dict[str, float] = {}
    days_sorted = sorted(day_close.index.tolist())
    for i, d in enumerate(days_sorted):
        if i == 0:
            daily_trend[d] = "flat"; daily_ret[d] = 0.0; continue
        prev = float(day_close.iloc[i - 1]); cur = float(day_close.iloc[i])
        ret_bp = (math.log(cur / prev) * 1e4) if prev > 0 and cur > 0 else 0.0
        daily_ret[d] = ret_bp
        daily_trend[d] = "up" if ret_bp > 30.0 else ("down" if ret_bp < -30.0 else "flat")

    winner_map = dict(zip(cat["condition_id"].astype(str), cat["official_winner"].astype(str)))
    gtsrc_map = dict(zip(cat["condition_id"].astype(str), cat["resolution_source"].astype(str)))

    streams = {
        "btc_bars": btc_bars, "bar_close_ms": bar_close_ms,
        "btc_ts": btc_ts, "btc_ts_list": btc_ts.tolist(), "btc_px_list": btc_px.tolist(),
        "eth_ts_list": eth_ts.tolist(), "eth_px_list": eth_px.tolist(),
        "intel_ts": intel_ts, "intel_snaps": intel_snaps,
    }

    tape_dir = etl_dir / "tape"
    day_files = sorted(tape_dir.glob("dt=*.parquet"))
    win_stats: list[dict[str, Any]] = []
    windows15: list[dict[str, Any]] = []
    windows1h: list[dict[str, Any]] = []
    dec_tape_parts: list[pd.DataFrame] = []

    for fp in day_files:
        df = read_duckdb_sql(f"SELECT * FROM read_parquet('{fp}') ORDER BY window_start_sec, interval_mins, condition_id, ts_ms")
        if df.empty:
            continue
        ds = fp.stem.replace("dt=", "")
        if date(2026, 12, 6) <= date.fromisoformat(ds) <= date(2026, 12, 10):
            dec_tape_parts.append(df)
        for cid, g in df.groupby("condition_id", sort=False):
            cid_s = str(cid)
            iv = int(g["interval_mins"].iloc[0])
            ws_sec = int(g["window_start_sec"].iloc[0]); we_sec = int(g["window_end_sec"].iloc[0])
            ua = g["up_ask"].to_numpy(dtype=np.float64); da = g["dn_ask"].to_numpy(dtype=np.float64)
            ua_v = ua[np.isfinite(ua)]; da_v = da[np.isfinite(da)]
            n_uniq = int(len(np.unique(np.round(ua_v, 6)))) if len(ua_v) else 0
            ua_rng = float(ua_v.max() - ua_v.min()) if len(ua_v) else 0.0
            da_rng = float(da_v.max() - da_v.min()) if len(da_v) else 0.0
            is_frozen = (n_uniq < 3) or (ua_rng < 0.04 and da_rng < 0.04)
            winner = winner_map.get(cid_s)
            resolved = winner in ("Up", "Down")
            depth_ok = float(((g["up_ask_sz"].notna() & (g["up_ask_sz"] > 0)) | (g["dn_ask_sz"].notna() & (g["dn_ask_sz"] > 0))).mean()) if len(g) else 0.0
            _fin = g["up_ask"].notna() | g["dn_ask"].notna()
            first_delay = float((int(g.loc[_fin, "ts_ms"].iloc[0]) - ws_sec * 1000) / 1000.0) if _fin.any() else float("nan")
            win_stats.append({
                "condition_id": cid_s, "interval_mins": iv, "ws": ws_sec, "we": we_sec,
                "day": _day_str(ws_sec), "n_ticks": int(len(g)), "n_uniq_ua": n_uniq,
                "ua_rng": ua_rng, "da_rng": da_rng, "is_frozen": bool(is_frozen),
                "resolved": bool(resolved), "winner": winner,
                "gt_src": gtsrc_map.get(cid_s, "missing_from_catalog"),
                "depth_avail": depth_ok, "first_l1_delay_s": first_delay,
                "btc_join": float(g["btc_mid"].notna().mean()) if len(g) else 0.0,
                "eth_join": float(g["eth_mid"].notna().mean()) if len(g) else 0.0,
                "sigma_rv60": intel_at(ws_sec * 1000, i_rv),
                "eff_vol": intel_at(ws_sec * 1000, i_eff),
                "trend": daily_trend.get(_day_str(ws_sec), "flat"),
                "daily_ret_bp": daily_ret.get(_day_str(ws_sec), 0.0),
            })
            if is_frozen or not resolved:
                continue
            ws_ms = ws_sec * 1000
            ts_arr = g["ts_ms"].to_numpy(dtype=np.int64)
            idx = np.searchsorted(btc_ts, ts_arr, side="right") - 1
            safe = np.maximum(idx, 0)
            ok = (idx >= 0) & ((ts_arr - btc_ts[safe]) <= 10_000)
            s_px = np.where(ok, btc_px[safe], np.nan)
            s_ts = np.where(ok, btc_ts[safe], 0)
            i0 = int(np.searchsorted(btc_ts, ws_ms, side="right") - 1)
            spot_open = float(btc_px[i0]) if (i0 >= 0 and (ws_ms - int(btc_ts[i0])) <= 120_000) else None
            j0 = int(np.searchsorted(btc_ts, ws_ms - 60_000, side="left"))
            j1 = int(np.searchsorted(btc_ts, ws_ms, side="right"))
            open_twap = float(btc_px[j0:j1].mean()) if j1 > j0 else spot_open
            w = {
                "cid": cid_s, "interval_mins": iv, "ws": ws_sec, "we": we_sec,
                "winner": winner, "gt_src": gtsrc_map.get(cid_s, "missing_from_catalog"),
                "day": _day_str(ws_sec), "open_spot": spot_open, "open_twap": open_twap,
                "ts_ms": ts_arr,
                "ub": g["up_bid"].to_numpy(dtype=np.float64), "ua": ua,
                "db": g["dn_bid"].to_numpy(dtype=np.float64), "da": da,
                "ub_sz": g["up_bid_sz"].to_numpy(dtype=np.float64),
                "ua_sz": g["up_ask_sz"].to_numpy(dtype=np.float64),
                "db_sz": g["dn_bid_sz"].to_numpy(dtype=np.float64),
                "da_sz": g["dn_ask_sz"].to_numpy(dtype=np.float64),
                "spot_px": s_px, "spot_ts_ms": s_ts,
                "sigma_rv60": win_stats[-1]["sigma_rv60"], "eff_vol": win_stats[-1]["eff_vol"],
                "trend": win_stats[-1]["trend"], "daily_ret_bp": win_stats[-1]["daily_ret_bp"],
            }
            (windows15 if iv == 15 else windows1h).append(w)
        del df

    windows15.sort(key=lambda w: (w["ws"], w["cid"]))
    windows1h.sort(key=lambda w: (w["ws"], w["cid"]))
    dec_tape = pd.concat(dec_tape_parts, ignore_index=True) if dec_tape_parts else pd.DataFrame()
    return {
        "cat": cat, "spot1s": spot1s, "spot1m": spot1m, "intel": intel,
        "streams": streams, "win_stats": pd.DataFrame(win_stats),
        "windows15": windows15, "windows1h": windows1h, "dec_tape": dec_tape,
        "day_files": [p.stem.replace("dt=", "") for p in day_files],
        "daily_trend": daily_trend, "daily_ret": daily_ret,
    }


# ---------------------------------------------------------------------------
# Strategy factories (worker-side, picklable by name)
# ---------------------------------------------------------------------------

def build_factory(name: str):
    if name in MH15M:
        cfg = {
            "V1_C1": "btc_15m_multi_horizon_paper.json",
            "V2_C1_Core": "btc_15m_multi_horizon_v2_paper.json",
            "V1_D2": "btc_15m_multi_horizon_scale2_paper.json",
            "V2_D2_Sc2": "btc_15m_multi_horizon_v2_scale2_paper.json",
        }[name]
        p = P.build_mh_params(CONFIG_DIR / cfg)
        return lambda c, s, e, trk, ca: MultiHorizon15mStateMachine(c, s, e, p, har_tracker=trk, cross_asset_monitor=ca)
    if name == "BL_CREV15M_LiveCfg":
        sp = load_params(CONFIG_DIR / "btc_15m_convex_rev_live.json")
        p = ConvexReversalParams(**(sp.convex_reversal or {}))
        return lambda c, s, e, trk, ca: ConvexReversalStateMachine(c, s, e, p, har_tracker=trk)
    if name == "BL_ApexAlpha_15M":
        sp = load_params(CONFIG_DIR / "btc_15m_apex_alpha_paper.json")
        p = ApexAlphaParams(**(sp.apex_alpha or {}))
        return lambda c, s, e, trk, ca: ApexAlphaStateMachine(c, s, e, p, har_tracker=trk)
    if name == "BL_PurePoly_15M":
        sp = load_params(CONFIG_DIR / "btc_15m_pure_poly_live.json")
        p = PurePolyParams.for_interval(15, **(sp.pure_poly or {}))
        return lambda c, s, e, trk, ca: PurePolyStateMachine(c, s, e, p)
    if name == "HAR-MR-1h-NoSkip":
        sp = load_params(CONFIG_DIR / "btc_1h_har_mr_no_sskip_paper.json")
        p = Btc1hHarMrParams(**(sp.har_mr_1h or {}))
        return lambda c, s, e, trk, ca: Btc1hHarMrStateMachine(c, s, e, p, tracker=trk)
    if name == "CREV-1h-495":
        sp = load_params(CONFIG_DIR / "btc_1h_convex_ask495_paper.json")
        p = ConvexReversalParams(**(sp.convex_reversal or {}))
        return lambda c, s, e, trk, ca: ConvexReversalStateMachine(c, s, e, p, har_tracker=trk)
    raise ValueError(name)


G_WIN15: list = []
G_WIN1H: list = []
G_STREAMS: dict = {}


def _wins_for(name: str, interval: int, cids: set[str] | None = None):
    src = G_WIN15 if interval == 15 else G_WIN1H
    wins = src if cids is None else [w for w in src if w["cid"] in cids]
    if name in TWAP_STRATS:
        wins = [{**w, "open_spot": w["open_twap"]} for w in wins]
    return wins


def run_norm(task: tuple[str, int, int]) -> dict[str, Any]:
    name, interval, lat = task
    theta = 0.05 if interval == 15 else 0.01
    r = P.replay_state_machine(
        name, build_factory(name), _wins_for(name, interval), G_STREAMS,
        latency_ms=lat, theta=theta, max_fill_ask=MAX_FILL[name],
    )
    return {"name": name, "interval": interval, "lat": lat, "attempts": r.attempts,
            "fills": r.fills, "rejects": r.rejects, "depth_rejects": r.depth_rejects,
            "df_norm": r.df_norm, "blocked": r.blocked_totals}


def run_cash(task: tuple[str, int, float, str]) -> dict[str, Any]:
    # (name, latency, bankroll, month_key) month_key="" means full sample
    name, lat, bank, month_key = task
    wins = _wins_for(name, 15)
    if month_key:
        wins = [w for w in wins if w["day"][:7] == month_key]
    res = P.replay_cash_locked_solo(
        name, build_factory(name), wins, G_STREAMS,
        initial_bankroll=bank, latency_ms=lat, theta=0.05,
    )
    res["month"] = month_key or "FULL"
    return res


# ---------------------------------------------------------------------------
# Summaries / splits / bootstrap
# ---------------------------------------------------------------------------

def summarize(df: pd.DataFrame, n_windows: int, wall_days: float) -> dict[str, Any]:
    if df is None or df.empty:
        return {"trd_w": 0, "trd_pct": 0.0, "fills": 0, "wr": 0.0, "pnl": 0.0, "cost": 0.0,
                "fees": 0.0, "roi": 0.0, "usd_day": 0.0, "max_dd": 0.0, "sharpe": 0.0,
                "avg_ask": 0.0, "calmar": 0.0}
    wg = df.sort_values("ws").groupby("cid", sort=False).agg(pnl=("pnl", "sum"), cost=("cost", "sum"))
    trd_w = len(wg); pnl = float(wg["pnl"].sum()); cost = float(wg["cost"].sum())
    wr = float((wg["pnl"] > 0).mean())
    cum = wg["pnl"].cumsum().to_numpy()
    peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    max_dd = float(np.max(np.maximum(0.0, peak - cum))) if len(cum) else 0.0
    wp = wg["pnl"].to_numpy()
    sharpe = float((np.mean(wp) / np.std(wp)) * math.sqrt((trd_w / max(wall_days, 1e-6)) * 365.0)) if (len(wp) > 2 and np.std(wp) > 1e-9) else 0.0
    ann_pnl = pnl / max(wall_days, 1e-6) * 365.0
    return {"trd_w": trd_w, "trd_pct": trd_w / max(n_windows, 1), "fills": int(len(df)),
            "wr": wr, "pnl": pnl, "cost": cost, "fees": float(df["fee"].sum()) if "fee" in df else 0.0,
            "roi": pnl / max(cost, 1e-9), "usd_day": pnl / max(wall_days, 1e-6),
            "max_dd": max_dd, "sharpe": sharpe, "avg_ask": float(df["ask"].mean()) if "ask" in df else 0.0,
            "calmar": (ann_pnl / max_dd) if max_dd > 1e-9 else 0.0}


def subset_span_days(windows: list[dict]) -> float:
    if not windows:
        return 0.0
    return (max(w["we"] for w in windows) - min(w["ws"] for w in windows)) / 86400.0


def per_window_series(df: pd.DataFrame, windows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    pnl = np.zeros(len(windows)); cost = np.zeros(len(windows))
    if df is None or df.empty:
        return pnl, cost
    idx = {w["cid"]: i for i, w in enumerate(windows)}
    g = df.groupby("cid").agg(p=("pnl", "sum"), c=("cost", "sum"))
    for cid, row in g.iterrows():
        i = idx.get(str(cid))
        if i is not None:
            pnl[i] = float(row["p"]); cost[i] = float(row["c"])
    return pnl, cost


def _metrics(pnl: np.ndarray, cost: np.ndarray, win_per_day: float) -> tuple[float, float, float, float]:
    total_pnl = float(pnl.sum()); total_cost = float(cost.sum())
    roi = total_pnl / total_cost if total_cost > 1e-9 else 0.0
    sd = float(pnl.std())
    sharpe = float(pnl.mean() / sd * math.sqrt(win_per_day * 365.0)) if sd > 1e-12 else 0.0
    cum = np.cumsum(pnl)
    peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    dd = float(np.max(np.maximum(0.0, peak - cum))) if len(cum) else 0.0
    return total_pnl, roi, sharpe, dd


def paired_bootstrap(p1, c1, p2, c2, n_res=2000, block=16, seed=42, win_per_day=96.0):
    """4h-block bootstrap (block=16 x 15m windows). Returns P(v2>v1) etc."""
    n = len(p1)
    rng = np.random.default_rng(seed)
    starts = list(range(0, n, block))
    blocks_idx = [np.arange(s, min(s + block, n)) for s in starts]
    nb = len(blocks_idx)
    need = int(math.ceil(n / block))
    cnt = {"pnl": 0, "roi": 0, "sharpe": 0, "dd": 0}
    for _ in range(n_res):
        pick = rng.integers(0, nb, size=need)
        idx = np.concatenate([blocks_idx[i] for i in pick])[:n]
        m1 = _metrics(p1[idx], c1[idx], win_per_day)
        m2 = _metrics(p2[idx], c2[idx], win_per_day)
        if m2[0] > m1[0]: cnt["pnl"] += 1
        if m2[1] > m1[1]: cnt["roi"] += 1
        if m2[2] > m1[2]: cnt["sharpe"] += 1
        if m2[3] < m1[3]: cnt["dd"] += 1
    return {k: v / n_res for k, v in cnt.items()}


def scalar_price_agreement_sample(cat: pd.DataFrame, every: int = 25, max_n: int = 120) -> dict[str, Any]:
    """Sample 1h Gamma-fallback windows; compare Data-API scalar `price`
    (0=Down, 1e18=Up for outcomes [Up,Down]) against catalog gamma winner."""
    sub = cat[(cat["interval_mins"] == 60) & (cat["official_winner"].isin(["Up", "Down"]))].copy()
    sub = sub[sub["resolution_source"].astype(str).str.startswith("gamma")].sort_values("window_start_sec")
    if sub.empty:
        return {"n": 0, "agree": 0}
    sampled = sub.iloc[::every].head(max_n)
    agree = 0; checked = 0; errs = 0
    for cid, gw in zip(sampled["condition_id"].astype(str), sampled["official_winner"].astype(str)):
        try:
            req = urllib.request.Request(
                f"https://data-api.polymarket.com/v2/resolutions?condition={cid}",
                headers={"Accept-Encoding": "gzip", "User-Agent": "poly-mm-etl/1.0"})
            raw = urllib.request.urlopen(req, timeout=20).read()
            if raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)
            data = (json.loads(raw).get("data") or [{}])[0]
            price = data.get("price")
            if price is None:
                continue
            pred = "Up" if float(price) > 5e17 else "Down"
            checked += 1
            if pred == gw:
                agree += 1
        except Exception:
            errs += 1
        time.sleep(0.15)
    return {"n": checked, "agree": agree, "errors": errs, "sampled_from": int(len(sub))}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def fmt_usd(x: float) -> str:
    return f"${x:+.1f}"


def write_report(res: dict[str, Any], path: Path) -> None:
    L: list[str] = []
    L.append("# 07 — 90-Day Historical Polymarket L2 Tape ETL (`2026-09-13` – `2026-12-11`) & Full-Sample Strategy Stress Test")
    L.append("")
    L.append(f"- **Ingestion**: `scripts/ingest_historical_poly_tape.py` (Gamma 7-day endDate-chunk pagination fix; see §6) → `data/research/historical_tape_90d/`")
    L.append(f"- **Audit Script**: `scripts/audit_historical_tape_90d.py` (this report regenerated by it)")
    L.append(f"- **7-Day Reference**: `docs/research/new_15m_20261210/06_historical_etl_7d_parity_audit.md` (verdict GO)")
    L.append(f"- **Ingestion time**: `{res['ingest_wall_s']:.0f}s` serial-equivalent sum of per-day totals (parallel waves overlapped; see §6) | **Audit runtime**: `{res['audit_wall_s']:.0f}s`")
    L.append("")
    L.append("---")
    L.append("")
    L.append(f"## Executive Verdict")
    L.append("")
    for b in res["verdict_bullets"]:
        L.append(f"- {b}")
    L.append("")
    L.append("---")
    L.append("")
    L.append("## 1. Coverage & Hygiene Audit")
    L.append("")
    L.append("### 1A. Per-Day Coverage (expected 96×15m / 24×1h per UTC day)")
    L.append("")
    L.append("| UTC Date | Catalog 15m | Tape 15m | Clean 15m | Frozen | Unres. | Catalog 1h | Tape 1h | Clean 1h | Ticks (15m+1h) | L1 depth% | BTC join% |")
    L.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in res["daily_cov"]:
        L.append(f"| `{r['day']}` | {r['cat15']} | {r['tape15']} | {r['clean15']} | {r['frozen15']} | {r['unres15']} | {r['cat1h']} | {r['tape1h']} | {r['clean1h']} | {r['ticks']:,} | {r['depth']*100:.1f}% | {r['btc_join']*100:.1f}% |")
    L.append("")
    L.append(f"**Totals**: catalog 15m `{res['tot_cat15']}` / 1h `{res['tot_cat1h']}`; tape 15m `{res['tot_tape15']}` / 1h `{res['tot_tape1h']}`; clean (resolved & non-frozen) 15m `{res['tot_clean15']}` / 1h `{res['tot_clean1h']}`; total 1Hz ticks `{res['tot_ticks']:,}`; disk `{res['disk_mb']:.1f} MB`.")
    L.append("")
    L.append("### 1B. Monthly / Weekly Rollups")
    L.append("")
    L.append("| Period | Cat15 | Tape15 | Clean15 | Frozen% | Unres% | L1depth% | BTCjoin% | ETHjoin% | Ticks |")
    L.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in res["rollups"]:
        L.append(f"| {r['period']} | {r['cat15']} | {r['tape15']} | {r['clean15']} | {r['frozen_pct']*100:.2f}% | {r['unres_pct']*100:.2f}% | {r['depth']*100:.1f}% | {r['btc_join']*100:.1f}% | {r['eth_join']*100:.1f}% | {r['ticks']:,} |")
    L.append("")
    L.append("### 1C. Missing Catalog Hours (in catalog, absent from tape — archive gaps, never fabricated)")
    L.append("")
    if res["missing_hours"]:
        L.append("| UTC Date | Missing Hours (window-start hour) | Catalog Windows Affected |")
        L.append("| :--- | :--- | ---: |")
        for r in res["missing_hours"]:
            L.append(f"| `{r['day']}` | {', '.join(str(h) for h in r['hours'])} | {r['n']} |")
    else:
        L.append("None — every catalog window is present in tape.")
    L.append("")
    L.append("### 1D. Spot & Intel Availability")
    L.append("")
    L.append(f"- **spot_1s**: `{res['spot1s_rows']:,}` rows over `{res['spot1s_days']}` UTC days (expected 86,400/day; Dec 11 partial/absent per Binance Vision lag — see §6). BTC/ETH non-null rows: `{res['spot_btc_n']:,}` / `{res['spot_eth_n']:,}`.")
    L.append(f"- **spot_1m** (incl. Sep 12 warmup): `{res['spot1m_rows']:,}` rows.")
    L.append(f"- **intel.parquet** (causal 1m, from `2026-09-13 00:00 UTC`, warmed with Sep 12): `{res['intel_rows']:,}` rows (expected 1,440/day × {res['intel_days']}d). Per-feature non-null % (full sample / by month in §6 table):")
    L.append("")
    L.append("| Feature | Non-null % | | Feature | Non-null % |")
    L.append("| :--- | ---: | :--- | :--- | ---: |")
    feats = res["intel_avail"]
    half = (len(feats) + 1) // 2
    for i in range(half):
        a = feats[i]; b = feats[i + half] if i + half < len(feats) else None
        L.append(f"| `{a[0]}` | {a[1]*100:.1f}% | | `{b[0] if b else ''}` | {b[1]*100:.1f}% |" if b else f"| `{a[0]}` | {a[1]*100:.1f}% | | | |")
    L.append("")
    L.append("### 1E. Ground-Truth Quality")
    L.append("")
    L.append("| Interval | n | data_api % | gamma_api % | unresolved % | Gamma-vs-official agree (where both present) |")
    L.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for r in res["gt_quality"]:
        L.append(f"| {r['interval']} | {r['n']} | {r['dataapi_pct']*100:.1f}% | {r['gamma_pct']*100:.1f}% | {r['unres_pct']*100:.2f}% | {r['gamma_agree']} |")
    L.append("")
    if res.get("scalar_sample", {}).get("n"):
        s = res["scalar_sample"]
        L.append(f"Sampled 1h Gamma-fallback scalar-`price` cross-check (every {res.get('scalar_every',25)}th of {s['sampled_from']} windows, max {res.get('scalar_max',120)}): **{s['agree']}/{s['n']}** agree with catalog winner (price 0→Down, 1e18→Up, outcomes [Up,Down]); errors={s.get('errors',0)}.")
        L.append("")
    L.append("---")
    L.append("")
    L.append("## 2. Dec 6–10 Live-Tape Spot-Check Parity Reproduction")
    L.append("")
    pv = res["parity_verdict"]
    L.append(f"**Overlap** `2026-12-06 19:30 – 2026-12-10 20:59 UTC` on the NEW 90d store. Coverage 15m `{pv['cov15']}` / 1h `{pv['cov1h']}`; healthy-overlap tick MAE `up_ask={pv['mae_ua']*100:.2f}c`, `dn_ask={pv['mae_da']*100:.2f}c`, `btc_mid={pv['mae_btc']:.2f} bps`; strict-GT settlement agreement 15m `{pv['strict15']}`, overall 15m `{pv['all15']}`, 1h `{pv['all1h']}`. 7-day audit reference: ~0.50c MAE, 100% coverage, 99.4% strict-GT (173/174).")
    L.append("")
    L.append("| Dataset | Field | N | MAE | Med | p90 | %Exact | %Within1c |")
    L.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in pv["tick_rows"]:
        L.append(f"| {row['label']} | `{row['field']}` | {row['n']:,} | `{row['mae']:.4f}` | `{row['med']:.4f}` | `{row['p90']:.4f}` | {row['exact']*100:.1f}% | {row['w1c']*100:.1f}% |")
    L.append("")
    L.append("### Strategy replay parity on healthy overlap (L1500, $10/trade)")
    L.append("")
    L.append("| Strategy | Live WR/PnL | ETL(90d) WR/PnL | Side agree | Avg px diff |")
    L.append("| :--- | :--- | :--- | ---: | ---: |")
    for r in pv["strat_rows"]:
        L.append(f"| **{r['name']}** | {r['l_wr']*100:.1f}% / {fmt_usd(r['l_pnl'])} | {r['e_wr']*100:.1f}% / {fmt_usd(r['e_pnl'])} | {r['side']*100:.1f}% | {r['pxd']*100:+.2f}c |")
    L.append("")
    L.append("---")
    L.append("")
    L.append("## 3. Full-Sample Strategy Stress Test (Normalized $10/trade)")
    L.append("")
    L.append(f"Clean windows replayed: 15m `{res['n_win15']}` ({res['span15_days']:.2f}d), 1h `{res['n_win1h']}`. Sharpe = per-traded-window mean/std × √(trades/day×365) (7d-audit convention); Calmar = annualized $/day×365 ÷ MaxDD$.")
    L.append("")
    L.append("### 3A. Latency sweep — Full 90d")
    L.append("")
    L.append("| Strategy | Lat | Att/Fills | TrdW (Trd%) | WR% | AvgAsk | PnL | ROI% | $/day | MaxDD$ | Sharpe | Calmar |")
    L.append("| :--- | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in res["lat_rows"]:
        s = r["full"]
        L.append(f"| **{r['name']}** | `L{r['lat']}` | {r['att']}/{r['fills']} | {s['trd_w']} ({s['trd_pct']*100:.1f}%) | {s['wr']*100:.1f}% | `{s['avg_ask']:.4f}` | **{fmt_usd(s['pnl'])}** | {s['roi']*100:+.1f}% | {fmt_usd(s['usd_day'])} | ${s['max_dd']:.1f} | {s['sharpe']:.1f} | {s['calmar']:.1f} |")
    L.append("")
    L.append("### 3B. Monthly splits (L1500 primary; L500/L3000 in §3A)")
    L.append("")
    L.append("| Strategy | Month | TrdW | WR% | PnL | ROI% | MaxDD$ | Sharpe |")
    L.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in res["monthly_rows"]:
        s = r["s"]
        L.append(f"| **{r['name']}** | {r['month']} | {s['trd_w']} | {s['wr']*100:.1f}% | {fmt_usd(s['pnl'])} | {s['roi']*100:+.1f}% | ${s['max_dd']:.1f} | {s['sharpe']:.1f} |")
    L.append("")
    L.append("### 3C. Weekly stability (L1500)")
    L.append("")
    L.append("| Strategy | Pos weeks | Worst week PnL | Best week PnL | Pos days | Worst day PnL | Worst rolling-7d PnL |")
    L.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in res["stability_rows"]:
        L.append(f"| **{r['name']}** | {r['pos_weeks']}/{r['n_weeks']} | {fmt_usd(r['worst_week'])} | {fmt_usd(r['best_week'])} | {r['pos_days']}/{r['n_days']} | {fmt_usd(r['worst_day'])} | {fmt_usd(r['worst_roll7'])} |")
    L.append("")
    L.append("### 3D. Volatility regimes (L1500; terciles of causal intel `spot_rv_60m_bps` at window start)")
    L.append("")
    L.append(f"Tercile cutoffs (bps): T1/T2 = `{res['sigma_cuts'][0]:.2f}`, T2/T3 = `{res['sigma_cuts'][1]:.2f}`. Daily-trend: up >+30bp, down <−30bp, flat otherwise (BTC spot_1m day-close log return).")
    L.append("")
    L.append("| Strategy | Regime | TrdW | WR% | PnL | ROI% | MaxDD$ |")
    L.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
    for r in res["regime_rows"]:
        s = r["s"]
        L.append(f"| **{r['name']}** | {r['regime']} | {s['trd_w']} | {s['wr']*100:.1f}% | {fmt_usd(s['pnl'])} | {s['roi']*100:+.1f}% | ${s['max_dd']:.1f} |")
    L.append("")
    L.append("---")
    L.append("")
    L.append("## 4. Cash-Locked Calibrated-Kelly Compounding (L1500)")
    L.append("")
    L.append("| Split | Start | Model | Fills (Win) | End Equity | Net PnL | Return% | CostROI% | $/day | WR% | MaxDD% | Skips |")
    L.append("| :--- | :---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for c in res["comp_rows"]:
        L.append(f"| {c['month']} | ${c['initial']:.0f} | **{c['name']}** | {c['fills']} ({c['trd_w']}) | **${c['end_equity']:.2f}** | {fmt_usd(c['net_pnl'])} | {c['ret_pct']*100:+.1f}% | {c['cost_roi']*100:+.1f}% | {fmt_usd(c['usd_day'])} | {c['wr']*100:.1f}% | {c['max_dd_pct']*100:.1f}% | {c['cash_skips']} |")
    L.append("")
    L.append("---")
    L.append("")
    L.append("## 5. Paired Block-Bootstrap Significance (V2 vs V1, L1500 normalized)")
    L.append("")
    L.append("4h blocks (16×15m windows), 2,000 resamples, seed 42. Per-window PnL zero-filled for no-trade windows; blocks resampled within each split.")
    L.append("")
    L.append("| Pair | Split | P(V2 PnL>V1) | P(V2 ROI>V1) | P(V2 Sharpe>V1) | P(V2 DD<V1 DD) |")
    L.append("| :--- | :--- | ---: | ---: | ---: | ---: |")
    for r in res["boot_rows"]:
        b = r["boot"]
        L.append(f"| **{r['pair']}** | {r['split']} | {b['pnl']*100:.1f}% | {b['roi']*100:.1f}% | {b['sharpe']*100:.1f}% | {b['dd']*100:.1f}% |")
    L.append("")
    L.append("---")
    L.append("")
    L.append("## 6. Scale, Runtime & ETL Issues Encountered")
    L.append("")
    for b in res["scale_bullets"]:
        L.append(f"- {b}")
    L.append("")
    L.append("### Intel availability by month (% non-null)")
    L.append("")
    L.append("| Feature | " + " | ".join(res["intel_months"]) + " |")
    L.append("| :--- | " + " | ".join("---:" for _ in res["intel_months"]) + " |")
    for feat, vals in res["intel_by_month"]:
        L.append(f"| `{feat}` | " + " | ".join(f"{v*100:.1f}%" for v in vals) + " |")
    L.append("")
    L.append("---")
    L.append("")
    L.append("## 7. Verdict")
    L.append("")
    for b in res["final_verdict"]:
        L.append(f"- {b}")
    L.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--etl-dir", default=str(REPO_ROOT / "data/research/historical_tape_90d"))
    ap.add_argument("--report", default=str(REPO_ROOT / "docs/research/new_15m_20261210/07_historical_etl_90d_audit.md"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--ingest-wall-s", type=float, default=0.0, help="Ingestion wall seconds (from time -p log)")
    ap.add_argument("--skip-1h", action="store_true")
    ap.add_argument("--skip-refs", action="store_true")
    ap.add_argument("--scalar-every", type=int, default=25)
    ap.add_argument("--scalar-max", type=int, default=120)
    args = ap.parse_args()

    global G_WIN15, G_WIN1H, G_STREAMS
    t0 = time.time()
    etl_dir = Path(args.etl_dir)
    print("[1/6] Loading 90d store (catalog/spot/intel + day-by-day tape)...", flush=True)
    data = load_all(etl_dir)
    G_WIN15, G_WIN1H, G_STREAMS = data["windows15"], data["windows1h"], data["streams"]
    print(f"Loaded in {time.time()-t0:.1f}s: clean15={len(G_WIN15)} clean1h={len(G_WIN1H)} "
          f"win_stats={len(data['win_stats'])} day_files={len(data['day_files'])}", flush=True)

    cat: pd.DataFrame = data["cat"]
    ws_df: pd.DataFrame = data["win_stats"]
    all_days = sorted(set(cat["window_start_sec"].map(_day_str).tolist()) | set(ws_df["day"].tolist()) | set(data["day_files"]))

    # ---- Coverage tables -------------------------------------------------
    cat["day"] = cat["window_start_sec"].map(_day_str)
    daily_cov = []
    for d in all_days:
        cd = cat[cat["day"] == d]; wd = ws_df[ws_df["day"] == d]
        w15 = wd[wd["interval_mins"] == 15]; w1h = wd[wd["interval_mins"] == 60]
        daily_cov.append({
            "day": d,
            "cat15": int((cd["interval_mins"] == 15).sum()), "tape15": int(len(w15)),
            "clean15": int((~w15["is_frozen"] & w15["resolved"]).sum()) if len(w15) else 0,
            "frozen15": int(w15["is_frozen"].sum()) if len(w15) else 0,
            "unres15": int((~w15["resolved"]).sum()) if len(w15) else 0,
            "cat1h": int((cd["interval_mins"] == 60).sum()), "tape1h": int(len(w1h)),
            "clean1h": int((~w1h["is_frozen"] & w1h["resolved"]).sum()) if len(w1h) else 0,
            "ticks": int(wd["n_ticks"].sum()) if len(wd) else 0,
            "depth": float(wd["depth_avail"].mean()) if len(wd) else 0.0,
            "btc_join": float(wd["btc_join"].mean()) if len(wd) else 0.0,
            "eth_join": float(wd["eth_join"].mean()) if len(wd) else 0.0,
        })

    def rollup(keyfn, label_fn):
        out = []
        keys = sorted({keyfn(d) for d in all_days})
        for k in keys:
            ds = [d for d in all_days if keyfn(d) == k]
            cd = cat[cat["day"].isin(ds)]; wd = ws_df[ws_df["day"].isin(ds)]
            w15 = wd[wd["interval_mins"] == 15]
            out.append({"period": label_fn(k, ds),
                        "cat15": int((cd["interval_mins"] == 15).sum()), "tape15": int(len(w15)),
                        "clean15": int((~w15["is_frozen"] & w15["resolved"]).sum()) if len(w15) else 0,
                        "frozen_pct": float(w15["is_frozen"].mean()) if len(w15) else 0.0,
                        "unres_pct": float((~w15["resolved"]).mean()) if len(w15) else 0.0,
                        "depth": float(wd["depth_avail"].mean()) if len(wd) else 0.0,
                        "btc_join": float(wd["btc_join"].mean()) if len(wd) else 0.0,
                        "eth_join": float(wd["eth_join"].mean()) if len(wd) else 0.0,
                        "ticks": int(wd["n_ticks"].sum()) if len(wd) else 0})
        return out

    month_roll = rollup(lambda d: d[:7], lambda k, ds: f"`{ds[0]}..{ds[-1]}` ({k})")
    week_roll = rollup(lambda d: (date.fromisoformat(d) - timedelta(days=date.fromisoformat(d).weekday())).isoformat(),
                       lambda k, ds: f"`{k} (Mon)`")
    rollups = month_roll + week_roll

    # Missing hours: catalog cids absent from tape, grouped by day/hour of ws
    tape_cids = set(ws_df["condition_id"].astype(str))
    missing_cat = cat[~cat["condition_id"].astype(str).isin(tape_cids)].copy()
    missing_hours = []
    if not missing_cat.empty:
        missing_cat["hour"] = pd.to_datetime(missing_cat["window_start_sec"], unit="s", utc=True).dt.hour
        for d, grp in missing_cat.groupby("day"):
            missing_hours.append({"day": d, "hours": sorted(grp["hour"].unique().astype(int).tolist()), "n": int(len(grp))})

    # Spot / intel availability
    spot1s: pd.DataFrame = data["spot1s"]
    spot_days = pd.to_datetime(spot1s["ts_ms"], unit="ms", utc=True).dt.strftime("%Y-%m-%d").nunique() if len(spot1s) else 0
    intel: pd.DataFrame = data["intel"]
    intel_btc = intel[intel["symbol"] == "BTC"].copy() if "symbol" in intel else intel
    intel_feats = ["spot_close", "perp_close", "coinbase_close", "spot_rv_60m_bps", "btc_ret_5m_bps",
                   "spot_ofi_5m", "spot_ofi_15m", "spot_ofi_1h", "perp_ofi_5m", "perp_ofi_15m",
                   "perp_spot_basis_bps", "dbasis_5m_bps", "dvol_pct", "dvol_1m_bps", "iv_rv60_ratio",
                   "coinbase_prem_bps", "cb_prem_z_4h", "eff_vol_bps", "er_30m"]
    intel_feats = [f for f in intel_feats if f in intel_btc.columns]
    intel_avail = [(f, float(intel_btc[f].notna().mean())) for f in intel_feats]
    intel_btc["_day"] = pd.to_datetime(intel_btc["ts_ms"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
    intel_btc["_month"] = intel_btc["_day"].str[:7]
    intel_months = sorted(intel_btc["_month"].unique().tolist())
    intel_by_month = []
    for f in intel_feats:
        vals = []
        for m in intel_months:
            sub = intel_btc[intel_btc["_month"] == m]
            vals.append(float(sub[f].notna().mean()) if len(sub) else 0.0)
        intel_by_month.append((f, vals))

    # GT quality
    gt_quality = []
    for iv, lbl in ((15, "BTC 15m"), (60, "BTC 1h")):
        sub = cat[cat["interval_mins"] == iv]
        src = sub["resolution_source"].astype(str)
        both = sub[sub["gamma_winner"].isin(["Up", "Down"]) & sub["official_winner"].isin(["Up", "Down"])]
        agree_n = int((both["gamma_winner"] == both["official_winner"]).sum()) if len(both) else 0
        gt_quality.append({"interval": lbl, "n": int(len(sub)),
                           "dataapi_pct": float(src.str.startswith("data_api").mean()) if len(sub) else 0.0,
                           "gamma_pct": float(src.str.startswith("gamma").mean()) if len(sub) else 0.0,
                           "unres_pct": float(src.eq("unresolved").mean()) if len(sub) else 0.0,
                           "gamma_agree": f"{agree_n}/{len(both)}" if len(both) else "n/a"})

    print("[2/6] Ground-truth scalar-price sample + Dec overlap parity...", flush=True)
    scalar_sample = scalar_price_agreement_sample(cat, every=args.scalar_every, max_n=args.scalar_max)

    # ---- Dec 6-10 parity spot-check --------------------------------------
    live = P.load_live_data()
    dec_tape: pd.DataFrame = data["dec_tape"]
    sub15_dec = dec_tape[dec_tape["interval_mins"] == 15].copy() if len(dec_tape) else dec_tape
    sub1h_dec = dec_tape[dec_tape["interval_mins"] == 60].copy() if len(dec_tape) else dec_tape
    etl15_cids_dec = set(sub15_dec["condition_id"].astype(str)) if len(sub15_dec) else set()
    etl1h_cids_dec = set(sub1h_dec["condition_id"].astype(str)) if len(sub1h_dec) else set()
    ov_live_15 = set(live["sub15"][(live["sub15"]["window_start_sec"] >= OVERLAP_START_SEC) &
                                   (live["sub15"]["window_start_sec"] < OVERLAP_END_SEC)]["condition_id"].astype(str))
    ov_live_1h = set(live["sub1h"][(live["sub1h"]["window_start_sec"] >= OVERLAP_START_SEC) &
                                   (live["sub1h"]["window_start_sec"] < OVERLAP_END_SEC)]["condition_id"].astype(str))
    cov15_n = len(ov_live_15 & etl15_cids_dec); cov1h_n = len(ov_live_1h & etl1h_cids_dec)
    clean_live_15_ov = {w["cid"] for w in live["w15_clean"] if OVERLAP_START_SEC <= w["ws"] < OVERLAP_END_SEC} & etl15_cids_dec
    stall_15_ov = {w["cid"] for w in live["w15_clean"] if STALL_START_SEC <= w["ws"] < STALL_END_SEC} & clean_live_15_ov
    healthy_15_ov = clean_live_15_ov - stall_15_ov
    tick_healthy = P.compute_tick_parity(live["sub15"], sub15_dec, healthy_15_ov, "BTC 15m (Healthy)")
    tick_all = P.compute_tick_parity(live["sub15"], sub15_dec, clean_live_15_ov, "BTC 15m (All)")
    tick_1h = P.compute_tick_parity(live["sub1h"], sub1h_dec, ov_live_1h & etl1h_cids_dec, "BTC 1h")

    etl_winner_map = dict(zip(cat["condition_id"].astype(str), cat["official_winner"].astype(str)))
    def settle_agree(gt_map, cids):
        by_src: dict[str, list[bool]] = {}; all_ok: list[bool] = []
        for cid in cids:
            if cid not in gt_map or cid not in etl_winner_map:
                continue
            lw, lsrc = gt_map[cid]; ew = etl_winner_map[cid]
            if lw in ("Up", "Down") and ew in ("Up", "Down"):
                ok = lw == ew; all_ok.append(ok); by_src.setdefault(lsrc, []).append(ok)
        return all_ok, by_src

    all15_ok, by15 = settle_agree(live["gt15"], ov_live_15 & etl15_cids_dec)
    all1h_ok, _by1h = settle_agree(live["gt1h"], ov_live_1h & etl1h_cids_dec)
    strict_srcs = ("official_csv", "onchain_position_closed", "book_bid_override", "terminal_clob")
    strict_ok = sum(1 for s in strict_srcs for v in by15.get(s, []) if v)
    strict_tot = sum(len(by15.get(s, [])) for s in strict_srcs)

    tick_rows = []
    def _tick_rows(tp):
        if not tp or tp.get("n", 0) == 0:
            return
        for col in ("up_bid", "up_ask", "dn_bid", "dn_ask"):
            st = tp["px"][col]
            tick_rows.append({"label": tp["label"], "field": col, "n": st["n"], "mae": st["mae"],
                              "med": st["med"], "p90": st["p90"], "exact": st["exact_1m"], "w1c": st["within_1c"]})
        for col in ("btc_mid", "eth_mid"):
            sp = tp.get("spot", {}).get(col)
            if sp and sp["n"]:
                tick_rows.append({"label": tp["label"], "field": col + "_bps", "n": sp["n"], "mae": sp["mae_bps"],
                                  "med": sp["med_bps"], "p90": sp["p90_bps"], "exact": 0.0, "w1c": 0.0})
    _tick_rows(tick_healthy); _tick_rows(tick_all); _tick_rows(tick_1h)

    # ---- Strategy replays (parallel) --------------------------------------
    print("[3/6] Replaying production state machines on 90d tape (parallel)...", flush=True)
    norm_tasks: list[tuple[str, int, int]] = []
    for name in MH15M + ([] if args.skip_refs else REF15M):
        for lat in (500, 1500, 3000):
            norm_tasks.append((name, 15, lat))
    if not args.skip_1h:
        for name in CAND1H:
            for lat in (500, 1500, 3000):
                norm_tasks.append((name, 60, lat))

    norm_results: dict[tuple[str, int, int], dict[str, Any]] = {}
    nworkers = max(1, args.workers)
    ctx = __import__("multiprocessing").get_context("fork")
    with concurrent.futures.ProcessPoolExecutor(max_workers=nworkers, mp_context=ctx) as ex:
        for out in ex.map(run_norm, norm_tasks):
            norm_results[(out["name"], out["interval"], out["lat"])] = out
            print(f"  done {out['name']} L{out['lat']} fills={out['fills']}", flush=True)

    # Live parity replay on healthy overlap (sequential, small)
    print("[4/6] Live overlap strategy parity (L1500)...", flush=True)
    factories_live = {n: build_factory(n) for n in MH15M}
    exact_ov_cids = clean_live_15_ov & {w["cid"] for w in G_WIN15 if OVERLAP_START_SEC <= w["ws"] < OVERLAP_END_SEC}
    healthy_ov_cids = exact_ov_cids - stall_15_ov
    live_ov_wins = [w for w in live["w15_clean"] if w["ws"] < OVERLAP_END_SEC]
    etl_ov_wins = [w for w in G_WIN15 if w["ws"] < OVERLAP_END_SEC]
    strat_rows = []
    etl_l1500 = {n: norm_results[(n, 15, 1500)]["df_norm"] for n in MH15M}
    for name in MH15M:
        r_live = P.replay_state_machine(name, factories_live[name], live_ov_wins, live["streams"],
                                        latency_ms=1500, active_cids=healthy_ov_cids)
        e_df = etl_l1500[name]
        e_df_h = e_df[e_df["cid"].isin(healthy_ov_cids)] if e_df is not None and not e_df.empty else e_df
        s_l = P.summarize_df(r_live.df_norm, len(healthy_ov_cids), 3.88)
        s_e = P.summarize_df(e_df_h, len(healthy_ov_cids), 3.88)
        side = 1.0; pxd = 0.0
        if r_live.df_norm is not None and not r_live.df_norm.empty and e_df_h is not None and not e_df_h.empty:
            first_l = r_live.df_norm.sort_values("t_rel").groupby("cid").first()
            first_e = e_df_h.sort_values("t_rel").groupby("cid").first()
            both = set(first_l.index) & set(first_e.index)
            if both:
                side = float(np.mean([first_l.loc[c, "outcome"] == first_e.loc[c, "outcome"] for c in both]))
                pxd = float(np.mean([float(first_e.loc[c, "ask"]) - float(first_l.loc[c, "ask"]) for c in both]))
        strat_rows.append({"name": name, "l_wr": s_l["wr"], "l_pnl": s_l["pnl"],
                           "e_wr": s_e["wr"], "e_pnl": s_e["pnl"], "side": side, "pxd": pxd})

    # ---- Cash-locked compounding ------------------------------------------
    print("[5/6] Cash-locked compounding (full + monthly, $100/$200, L1500)...", flush=True)
    cash_tasks: list[tuple[str, int, float, str]] = []
    months = sorted({w["day"][:7] for w in G_WIN15})
    for name in MH15M:
        for bank in (100.0, 200.0):
            cash_tasks.append((name, 1500, bank, ""))
            for m in months:
                cash_tasks.append((name, 1500, bank, m))
    comp_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=nworkers, mp_context=ctx) as ex:
        for out in ex.map(run_cash, cash_tasks):
            comp_rows.append(out)
    comp_rows.sort(key=lambda r: (r["month"] != "FULL", r["month"], r["name"], r["initial"]))

    # ---- Splits, regimes, bootstrap ---------------------------------------
    print("[6/6] Splits, regimes and paired bootstrap...", flush=True)
    span15 = subset_span_days(G_WIN15); span1h = subset_span_days(G_WIN1H)
    win_by_cid = {w["cid"]: w for w in G_WIN15}

    lat_rows = []
    for (name, interval, lat), out in sorted(norm_results.items()):
        wins = G_WIN15 if interval == 15 else G_WIN1H
        lat_rows.append({"name": name, "lat": lat, "att": out["attempts"], "fills": out["fills"],
                         "full": summarize(out["df_norm"], len(wins), subset_span_days(wins))})
    lat_rows.sort(key=lambda r: (r["name"] != "V1_C1", r["name"], r["lat"]))

    monthly_rows = []
    for name in MH15M + ([] if args.skip_refs else REF15M):
        df = norm_results[(name, 15, 1500)]["df_norm"]
        for m in months:
            mwins = [w for w in G_WIN15 if w["day"][:7] == m]
            mdf = df[df["cid"].isin({w["cid"] for w in mwins})] if df is not None and not df.empty else df
            monthly_rows.append({"name": name, "month": m,
                                 "s": summarize(mdf, len(mwins), subset_span_days(mwins))})

    # Weekly/day stability at L1500 (calendar weeks from each window's day)
    def week_key(day: str) -> str:
        d = date.fromisoformat(day)
        return (d - timedelta(days=d.weekday())).isoformat()

    stability_rows = []
    all_days15 = sorted({w["day"] for w in G_WIN15})
    for name in MH15M:
        df = norm_results[(name, 15, 1500)]["df_norm"]
        day_pnl = {d: 0.0 for d in all_days15}
        if df is not None and not df.empty:
            for d, v in df.groupby("day")["pnl"].sum().items():
                if d in day_pnl:
                    day_pnl[d] = float(v)
        week_pnl: dict[str, float] = {}
        for d in all_days15:
            week_pnl.setdefault(week_key(d), 0.0)
            week_pnl[week_key(d)] += day_pnl[d]
        seq = [day_pnl[d] for d in all_days15]
        roll7 = [sum(seq[i:i+7]) for i in range(len(seq) - 6)] if len(seq) >= 7 else seq
        stability_rows.append({
            "name": name,
            "pos_weeks": sum(1 for v in week_pnl.values() if v > 0), "n_weeks": len(week_pnl),
            "worst_week": min(week_pnl.values()) if week_pnl else 0.0,
            "best_week": max(week_pnl.values()) if week_pnl else 0.0,
            "pos_days": sum(1 for v in seq if v > 0), "n_days": len(seq),
            "worst_day": min(seq) if seq else 0.0,
            "worst_roll7": min(roll7) if roll7 else 0.0,
        })

    # Regimes
    sig_vals = np.array([w["sigma_rv60"] for w in G_WIN15], dtype=np.float64)
    sig_clean = sig_vals[np.isfinite(sig_vals)]
    cuts = (float(np.quantile(sig_clean, 1/3)), float(np.quantile(sig_clean, 2/3))) if len(sig_clean) else (0.0, 0.0)

    def sigma_bucket(v: float) -> str:
        if not math.isfinite(v):
            return "missing"
        return "vol-low" if v <= cuts[0] else ("vol-mid" if v <= cuts[1] else "vol-high")

    regime_rows = []
    for name in MH15M:
        df = norm_results[(name, 15, 1500)]["df_norm"]
        for regime, pred in [
            ("vol-low", lambda w: sigma_bucket(w["sigma_rv60"]) == "vol-low"),
            ("vol-mid", lambda w: sigma_bucket(w["sigma_rv60"]) == "vol-mid"),
            ("vol-high", lambda w: sigma_bucket(w["sigma_rv60"]) == "vol-high"),
            ("trend-up", lambda w: w["trend"] == "up"),
            ("trend-down", lambda w: w["trend"] == "down"),
            ("trend-flat", lambda w: w["trend"] == "flat"),
        ]:
            rwins = [w for w in G_WIN15 if pred(w)]
            rcids = {w["cid"] for w in rwins}
            rdf = df[df["cid"].isin(rcids)] if df is not None and not df.empty else df
            regime_rows.append({"name": name, "regime": regime,
                                "s": summarize(rdf, len(rwins), subset_span_days(rwins))})

    # Paired bootstrap
    boot_rows = []
    pairs = [("V2_C1_Core vs V1_C1", "V1_C1", "V2_C1_Core"),
             ("V2_D2_Sc2 vs V1_D2", "V1_D2", "V2_D2_Sc2")]
    splits: list[tuple[str, list[dict]]] = [("FULL", G_WIN15)]
    for m in months:
        splits.append((m, [w for w in G_WIN15 if w["day"][:7] == m]))
    for pair_lbl, v1, v2 in pairs:
        p1, c1 = per_window_series(norm_results[(v1, 15, 1500)]["df_norm"], G_WIN15)
        p2, c2 = per_window_series(norm_results[(v2, 15, 1500)]["df_norm"], G_WIN15)
        cid_idx = {w["cid"]: i for i, w in enumerate(G_WIN15)}
        for split_lbl, swins in splits:
            idxs = np.array([cid_idx[w["cid"]] for w in swins], dtype=int)
            boot = paired_bootstrap(p1[idxs], c1[idxs], p2[idxs], c2[idxs],
                                    n_res=2000, block=16, seed=42, win_per_day=96.0)
            boot_rows.append({"pair": pair_lbl, "split": split_lbl, "boot": boot})

    # ---- Verdicts -----------------------------------------------------------
    disk_mb = sum(p.stat().st_size for p in etl_dir.rglob("*.parquet")) / (1024 * 1024)
    tot_ticks = int(ws_df["n_ticks"].sum())
    mae_ua = tick_healthy["px"]["up_ask"]["mae"] if tick_healthy.get("n") else float("nan")
    mae_da = tick_healthy["px"]["dn_ask"]["mae"] if tick_healthy.get("n") else float("nan")
    mae_btc = tick_healthy["spot"]["btc_mid"]["mae_bps"] if tick_healthy.get("n") else float("nan")
    parity_ok = (cov15_n == len(ov_live_15) and cov1h_n == len(ov_live_1h)
                 and math.isfinite(mae_ua) and mae_ua <= 0.0075 and mae_btc <= 2.5
                 and strict_tot > 0 and strict_ok / strict_tot >= 0.98)

    def _full(name, lat=1500):
        return next(r["full"] for r in lat_rows if r["name"] == name and r["lat"] == lat)

    v1c, v2c = _full("V1_C1"), _full("V2_C1_Core")
    v1d, v2d = _full("V1_D2"), _full("V2_D2_Sc2")
    boot_full_c1 = next(r["boot"] for r in boot_rows if r["pair"].startswith("V2_C1") and r["split"] == "FULL")
    boot_full_d2 = next(r["boot"] for r in boot_rows if r["pair"].startswith("V2_D2") and r["split"] == "FULL")

    verdict_bullets = [
        f"**Ingestion**: {int((ws_df['interval_mins']==15).sum()) if len(ws_df) else 0} tape 15m windows in store "
        f"(clean {len(G_WIN15)}), {len(G_WIN1H)} clean 1h, `{tot_ticks:,}` 1Hz ticks, `{disk_mb:.1f} MB` on disk. "
        f"Archive gaps are exactly the documented missing hours in §1C (Dec 10 21:00+ & Dec 11 absent from PendulumFlow V3.1 at run time).",
        f"**Dec 6–10 parity reproduction**: {'REPRODUCED — ' if parity_ok else 'DRIFT DETECTED — '}coverage "
        f"15m {cov15_n}/{len(ov_live_15)}, 1h {cov1h_n}/{len(ov_live_1h)}; healthy MAE up_ask {mae_ua*100:.2f}c / dn_ask {mae_da*100:.2f}c, "
        f"btc_mid {mae_btc:.2f} bps; strict-GT agreement {strict_ok}/{strict_tot}.",
        f"**Full 90d L1500 normalized**: V1_C1 {fmt_usd(v1c['pnl'])} ({v1c['wr']*100:.1f}% WR, {v1c['roi']*100:+.1f}% ROI, MaxDD ${v1c['max_dd']:.0f}, Sharpe {v1c['sharpe']:.1f}) vs "
        f"V2_C1_Core {fmt_usd(v2c['pnl'])} ({v2c['wr']*100:.1f}%, {v2c['roi']*100:+.1f}%, ${v2c['max_dd']:.0f}, {v2c['sharpe']:.1f}); "
        f"V1_D2 {fmt_usd(v1d['pnl'])} ({v1d['wr']*100:.1f}%, {v1d['roi']*100:+.1f}%, ${v1d['max_dd']:.0f}, {v1d['sharpe']:.1f}) vs "
        f"V2_D2_Sc2 {fmt_usd(v2d['pnl'])} ({v2d['wr']*100:.1f}%, {v2d['roi']*100:+.1f}%, ${v2d['max_dd']:.0f}, {v2d['sharpe']:.1f}).",
        f"**Paired bootstrap (Full)**: P(V2_C1 PnL>V1_C1)={boot_full_c1['pnl']*100:.1f}%, P(V2_D2 PnL>V1_D2)={boot_full_d2['pnl']*100:.1f}% (4h blocks, 2,000 resamples). "
        f"Monthly splits in §3B/§5 show whether any month catastrophically reverses v2.",
    ]

    # Monthly catastrophic-reversal callout
    reversal_notes = []
    for pair_lbl, v1n, v2n in pairs:
        for m in months:
            s1 = next(r["s"] for r in monthly_rows if r["name"] == v1n and r["month"] == m)
            s2 = next(r["s"] for r in monthly_rows if r["name"] == v2n and r["month"] == m)
            if s2["pnl"] < s1["pnl"] - 50:
                reversal_notes.append(f"{v2n} underperforms {v1n} by {fmt_usd(s2['pnl']-s1['pnl'])} in {m} ({fmt_usd(s2['pnl'])} vs {fmt_usd(s1['pnl'])}).")
    if not reversal_notes:
        reversal_notes.append("No month shows v2 underperforming v1 by more than $50 (L1500 normalized); see §3B for the full monthly table.")

    # Best risk-adjusted among the four at L1500 by Sharpe then Calmar
    four = {"V1_C1": v1c, "V2_C1_Core": v2c, "V1_D2": v1d, "V2_D2_Sc2": v2d}
    best = max(four, key=lambda k: (four[k]["sharpe"], four[k]["calmar"]))

    final_verdict = [
        f"**(a) Trusting the ETL tape for strategy promotion**: {'GO' if parity_ok else 'NO-GO / INVESTIGATE DRIFT'} — Dec-overlap parity "
        f"{'reproduces the 7d audit' if parity_ok else 'does NOT reproduce the 7d audit'} (see §2) and coverage/hygiene is in §1 "
        f"(frozen {float(ws_df[ws_df['interval_mins']==15]['is_frozen'].mean())*100:.2f}% of 15m tape windows, unresolved "
        f"{float((~ws_df[ws_df['interval_mins']==15]['resolved']).mean())*100:.2f}%).",
        f"**(b) v2 vs v1 at 90d scale**: V2_C1_Core P(PnL>V1_C1)={boot_full_c1['pnl']*100:.1f}% and V2_D2_Sc2 P(PnL>V1_D2)={boot_full_d2['pnl']*100:.1f}% "
        f"on the full sample (bootstrap §5). Monthly reversals: " + " ".join(reversal_notes),
        f"**Best risk-adjusted (L1500, Sharpe-primary)**: `{best}` (Sharpe {four[best]['sharpe']:.1f}, Calmar {four[best]['calmar']:.1f}, "
        f"MaxDD ${four[best]['max_dd']:.0f}, PnL {fmt_usd(four[best]['pnl'])}). Full ranking in §3A.",
    ]

    # Fidelity map: first-L1 delay, remote+opening_state segment vs download-first segment
    def _seg_stats(seg_df: pd.DataFrame) -> dict[str, Any]:
        if not len(seg_df) or "first_l1_delay_s" not in seg_df:
            return {"n": 0, "med": float("nan"), "p90": float("nan"), "gt2": 0.0, "nan_pct": 100.0}
        s = seg_df["first_l1_delay_s"]
        sv = s.dropna()
        return {"n": int(len(seg_df)), "med": float(sv.median()) if len(sv) else float("nan"),
                "p90": float(sv.quantile(0.9)) if len(sv) else float("nan"),
                "gt2": float((sv > 2).mean()) if len(sv) else 0.0,
                "nan_pct": float(s.isna().mean() * 100)}
    _old = _seg_stats(ws_df[ws_df["day"] <= "2026-10-09"]) if len(ws_df) else {}
    _new = _seg_stats(ws_df[ws_df["day"] >= "2026-10-10"]) if len(ws_df) else {}

    scale_bullets = [
        f"**Fidelity map**: segment A `2026-09-13..10-09` (remote DuckDB **with** opening_state): first-L1 delay median {_old.get('med', float('nan')):.1f}s, p90 {_old.get('p90', float('nan')):.1f}s, >2s in {_old.get('gt2', 0)*100:.1f}% of windows, never-L1 { _old.get('nan_pct', 100):.2f}% (n={_old.get('n',0)}). Segment B `2026-10-10..12-10` (download-first, **no** opening_state; first in-hour book/best_bid_ask initializes state): median {_new.get('med', float('nan')):.1f}s, p90 {_new.get('p90', float('nan')):.1f}s, >2s in {_new.get('gt2', 0)*100:.1f}%, never-L1 {_new.get('nan_pct', 100):.2f}% (n={_new.get('n',0)}). Any difference is confined to the first seconds of a window.",
        f"**Disk**: `{disk_mb:.1f} MB` total ZSTD Parquet for {len(all_days)} catalog days ({disk_mb/max(len(all_days),1):.2f} MB/day). "
        f"Extrapolated to the full ~119-day archive (2026-08-15 – 2026-12-11): ~{disk_mb/max(len(all_days),1)*119:.0f} MB.",
        f"**Ingestion time**: `{args.ingest_wall_s:.0f}s` serial-equivalent (sum of per-day download+processing totals from the final successful ingestion waves in the run logs; the waves ran up to 6 chunks in parallel, so elapsed wall-clock was roughly 6× less for the Oct 10–Dec 10 segment, plus catalog/spot/intel build). "
        f"Throughput ≈ `{tot_ticks/max(args.ingest_wall_s,1):.0f}` tape ticks/s serial-equivalent. Single-stream check (2026-10-10 rerun, 8 download workers): total 210.7s/day → extrapolated 119d ≈ {210.7*119:.0f}s single-stream, less with parallel day-chunks. "
        f"The 90d store is resumable: existing `tape/dt=*.parquet`, catalog and spot/intel files are skipped on re-run (verified no-op).",
        f"**Audit runtime**: see header. Replay count: {len(norm_tasks)} normalized + {len(cash_tasks)} cash-locked production-state-machine replays. **1h bonus replays SKIPPED** (`--skip-1h`): in the pilot run the three `HAR-MR-1h-NoSkip` latency replays each exceeded ~16 min CPU without completing (2131 clean 1h windows × 3600 ticks through the HAR tracker), so per task instructions the 1h strategy bonus is labelled skipped rather than blocking the 15m full-sample deliverable; 1h tape coverage/GT quality is still audited in §1/§1E.",
        "**ETL bug found & fixed at 90d scale**: Gamma `/events` rejects `offset>~2000` with HTTP 422 ('offset too large, use /events/keyset') — the original single-scan pagination died at offset 2100 on day ~21 of the catalog. Fixed minimally in `scripts/ingest_historical_poly_tape.py` by paginating in 7-day `end_date_min/end_date_max` chunks (≤672 events/chunk, deduped by condition_id); 7-day behavior unchanged (verified Sep 13–19 subrange: 672×15m + 168×1h, 100% resolved). No other code changes were needed.",
        "**Known limitations documented, not fabricated**: (1) PendulumFlow V3.1 archive ends 2026-12-10 20:59 UTC — Dec 10 21:00–23:59 and all of Dec 11 are absent from tape (§1C) and simply not replayed; catalog still lists them. (2) Data-API v2 payloads for Sep–Nov-style 1h markets use a scalar `price` instead of `payouts`, so those 1h windows resolve via Gamma `outcomePrices` fallback (scalar cross-check in §1E); Dec 1h payloads include `payouts` and resolve via Data-API as in the 7d run. (3) Binance Vision futures/perp T-1 lag affects only the final partial day(s) (fail-open `perp_* = null` in intel; see §1D monthly table). (4) Warmup: intel/spot_1m include 2026-09-12 so trackers are warm at Sep 13 00:00; spot_1s starts Sep 13 00:00 (cross-asset monitor warms within its 30s lookback). No lookahead backfill anywhere. (5) **2026-11-01 catalog gap is genuine, not an ETL bug**: 9×15m + 3×1h windows starting 04:45–07:00 UTC (US DST fall-back night) do not exist — Gamma slug queries for `btc-updown-15m-1793508300` etc. and `bitcoin-up-or-down-november-1-2026-{12am,1am}-et` return 200 with no event, while the 2am-et market exists. Tape/catalog simply have no such windows. (6) **2026-11-10 has two duplicate 1h listings**: `btc-updown-1h-{ts}` and `bitcoin-up-or-down-...` markets coexist for the 16:00 and 17:00 UTC windows (catalog 1h=26 that day, tape carries both). 15m strategies are unaffected; 1h bonus replays count both as separate windows. (7) **Partial-day repair**: the first download-first wave silently saved partial days when HF throttled transfers (2026-10-20: 23/24h, 2026-10-22: 19/24h). `_download_day` now verifies downloaded hours against the HF tree with one retry pass and fails without saving; 2026-10-20/22 were re-ingested complete (24/24h) and 2026-10-10 was re-ingested as timed validation (download 80.7s / 1126 MB / 13.9 MB/s at 8 workers single-stream, processing 129.9s, total 210.7s, 172,920 ticks / 120 markets exactly as catalogued — vs 190–640s/day remote-DuckDB, median ~264s).",
    ]

    audit_wall = time.time() - t0
    write_report({
        "ingest_wall_s": args.ingest_wall_s, "audit_wall_s": audit_wall,
        "verdict_bullets": verdict_bullets, "daily_cov": daily_cov, "rollups": rollups,
        "missing_hours": missing_hours,
        "spot1s_rows": int(len(spot1s)), "spot1s_days": int(spot_days),
        "spot_btc_n": int(spot1s["btc_mid"].notna().sum()) if "btc_mid" in spot1s else 0,
        "spot_eth_n": int(spot1s["eth_mid"].notna().sum()) if "eth_mid" in spot1s else 0,
        "spot1m_rows": int(len(data["spot1m"])), "intel_rows": int(len(intel_btc)),
        "intel_days": int(intel_btc["_day"].nunique()) if len(intel_btc) else 0,
        "intel_avail": intel_avail, "intel_months": [m for m in intel_months],
        "intel_by_month": intel_by_month, "gt_quality": gt_quality,
        "scalar_sample": scalar_sample, "scalar_every": args.scalar_every, "scalar_max": args.scalar_max,
        "parity_verdict": {
            "cov15": f"{cov15_n}/{len(ov_live_15)}", "cov1h": f"{cov1h_n}/{len(ov_live_1h)}",
            "mae_ua": mae_ua, "mae_da": mae_da, "mae_btc": mae_btc,
            "strict15": f"{strict_ok}/{strict_tot}", "all15": f"{sum(all15_ok)}/{len(all15_ok)}",
            "all1h": f"{sum(all1h_ok)}/{len(all1h_ok)}",
            "tick_rows": tick_rows, "strat_rows": strat_rows,
        },
        "n_win15": len(G_WIN15), "n_win1h": len(G_WIN1H),
        "span15_days": span15, "span1h_days": span1h,
        "tot_cat15": int((cat["interval_mins"] == 15).sum()), "tot_cat1h": int((cat["interval_mins"] == 60).sum()),
        "tot_tape15": int((ws_df["interval_mins"] == 15).sum()) if len(ws_df) else 0,
        "tot_tape1h": int((ws_df["interval_mins"] == 60).sum()) if len(ws_df) else 0,
        "tot_clean15": len(G_WIN15), "tot_clean1h": len(G_WIN1H), "tot_ticks": tot_ticks,
        "disk_mb": disk_mb, "lat_rows": lat_rows, "monthly_rows": monthly_rows,
        "stability_rows": stability_rows, "regime_rows": regime_rows, "sigma_cuts": cuts,
        "comp_rows": comp_rows, "boot_rows": boot_rows,
        "scale_bullets": scale_bullets, "final_verdict": final_verdict,
    }, Path(args.report))
    print(f"[Done] Report -> {args.report} | audit {audit_wall:.1f}s", flush=True)


if __name__ == "__main__":
    main()
