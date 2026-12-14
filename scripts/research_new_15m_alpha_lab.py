#!/usr/bin/env python3
"""New BTC 15m Max-PnL Strategy Discovery Lab (Balancing Win Rate & Trade Frequency).

Evaluates existing production baselines head-to-head against four orthogonal new
strategy families (Families A-D) on the fresh snapshot
``data/research/pg_snapshot_20261210_1330/`` + ``data/research/convex495_20261209/official.csv``.

Strict scientific & execution realism:
1. Zero lookahead: causal spot returns, EWMA/HAR/Blend(65% RV60 + 35% DVOL)+t(12),
   causal 1h candle open, causal ETH lead-lag, and backward asof MarketIntelSnapshot
   (intel.ts <= tick.ts, max staleness 180s).
2. Canonical settlement hierarchy: official.csv > onchain_position_closed >
   book_bid_override > decisive terminal CLOB (>=0.85/<=0.15) > twap_close > book_bid.
3. Frozen-book exclusion (n_uniq_ask < 3 or ask_range < 0.04) + causal 20s stale-quote
   guard + spread <= 0.045 + complement sum in [0.94, 1.08] + fill_ask in [0.14, 0.94].
4. Exact Polymarket 15m taker fee: qty * 0.05 * p * (1 - p).
5. Latency stress at L500, L1500 (primary, with EV-capped FAK slip cap + L1 ask_sz
   depth verification), and L3000. Strict book-through verification for Maker test.
6. Chronological Train (first 60%) / OOS (last 40%), Per-UTC-Day PnL (Dec 6-10),
   Parameter Plateau sweep, Cash-Locked $100 & $200 Calibrated Kelly + 2,000-path
   30-day block bootstrap.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from poly_mm.apex_alpha import ApexAlphaParams, ApexAlphaStateMachine
from poly_mm.config import load_params
from poly_mm.convex_reversal import ConvexReversalParams, ConvexReversalStateMachine
from poly_mm.har_mr_1h import Closed1mBar, HarMr1hTracker, MS_PER_MIN, NS_PER_MS, NS_PER_SEC
from poly_mm.intel import MarketIntelSnapshot, compute_calibrated_kelly_shares
from poly_mm.pricing import compute_ev_capped_taker_limit
from poly_mm.pure_mm import PurePolyParams, PurePolyStateMachine
from poly_mm.state_machine import BookTop, PlaceTakerBuy

DATA_DIR = REPO_ROOT / "data" / "research" / "pg_snapshot_20261210_1330"
OFFICIAL_CSV = REPO_ROOT / "data" / "research" / "convex495_20261209" / "official.csv"
CONFIG_DIR = REPO_ROOT / "config" / "research"

TAKER_THETA = 0.05
MIN_FILL_ASK = 0.14
MAX_FILL_ASK = 0.94
STAKE_FIXED = 10.0

GT_PRIORITY = {
    "official_csv": 0,
    "onchain_position_closed": 1,
    "book_bid_override": 2,
    "terminal_clob": 3,
    "twap_close": 4,
    "book_bid": 5,
    "book_mid": 6,
}

_T12_COEFFS = (1.0, 0.5, 0.375, 0.3125, 0.2734375, 0.24609375)


def vnorm_cdf(x: np.ndarray) -> np.ndarray:
    ax = np.abs(x) / math.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = t * (
        0.254829592
        + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))
    )
    erf = np.sign(x) * (1.0 - poly * np.exp(-0.5 * x * x))
    return 0.5 * (1.0 + erf)


def vt12_cdf(t: np.ndarray) -> np.ndarray:
    nu = 12.0
    t2 = t * t
    x = 1.0 / (1.0 + t2 / nu)
    acc = np.zeros_like(t, dtype=np.float64)
    px = np.ones_like(t, dtype=np.float64)
    for c in _T12_COEFFS:
        acc += c * px
        px *= x
    return np.clip(0.5 + (t / (2.0 * np.sqrt(t2 + nu))) * acc, 0.0, 1.0)


def safe_sz(val: float) -> float:
    return float(val) if (math.isfinite(val) and val > 0.0) else 0.0


def build_causal_spot_stream(df_spot: pd.DataFrame, col: str) -> pd.DataFrame:
    s = df_spot.sort_values("ts_ms").drop_duplicates("ts_ms").reset_index(drop=True)
    ts = s["ts_ms"].to_numpy(dtype=np.int64)
    px = s[col].to_numpy(dtype=np.float64)
    logp = np.log(px)
    idx10 = np.searchsorted(ts, ts - 10_000, side="right") - 1
    s10 = np.maximum(idx10, 0)
    dt10 = (ts - ts[s10]) / 1000.0
    v10 = (idx10 >= 0) & (dt10 >= 5.0) & (dt10 <= 20.0)
    var1s = np.full(len(ts), np.nan, dtype=np.float64)
    var1s[v10] = ((logp[v10] - logp[s10[v10]]) ** 2) / dt10[v10]
    s["sigma_1s"] = np.sqrt(
        pd.Series(var1s).ewm(halflife=300, min_periods=20).mean().clip(lower=(1e-5) ** 2).to_numpy()
    )
    for sec in (10, 30, 60):
        ix = np.searchsorted(ts, ts - sec * 1000, side="right") - 1
        sx = np.maximum(ix, 0)
        ok = (ix >= 0) & ((ts - ts[sx]) <= (sec + 10) * 1000)
        r = np.full(len(ts), np.nan, dtype=np.float64)
        r[ok] = (px[ok] / px[sx[ok]] - 1.0) * 1e4
        s[f"ret_{sec}s"] = r
    return s


def load_dataset() -> tuple[
    list[dict[str, Any]],
    dict[str, Any],
    list[Closed1mBar],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[MarketIntelSnapshot],
]:
    tape = pd.read_csv(DATA_DIR / "market_tape.csv.gz")
    wr = pd.read_csv(DATA_DIR / "window_results.csv.gz")
    intel = pd.read_csv(DATA_DIR / "intel_snapshots.csv.gz")
    off = pd.read_csv(OFFICIAL_CSV)

    # Causal spot streams
    btc_raw = tape[tape["btc_mid"] > 10_000][["ts_ms", "btc_mid"]].copy()
    eth_raw1 = tape[(tape["symbol"] == "ETH") & (tape["btc_mid"] > 500) & (tape["btc_mid"] < 10_000)][
        ["ts_ms", "btc_mid"]
    ].rename(columns={"btc_mid": "eth_mid"})
    eth_raw2 = tape[tape["eth_mid"] > 500][["ts_ms", "eth_mid"]]
    btc_s = build_causal_spot_stream(btc_raw, "btc_mid")
    eth_s = build_causal_spot_stream(pd.concat([eth_raw1, eth_raw2], ignore_index=True), "eth_mid")

    # Closed 1m bars for causal HarMr1hTracker
    df_b = pd.DataFrame({"ts_ms": btc_s["ts_ms"], "px": btc_s["btc_mid"]})
    df_b["open_ms"] = (df_b["ts_ms"] // MS_PER_MIN) * MS_PER_MIN
    agg = df_b.groupby("open_ms", sort=True)["px"].agg(["first", "max", "min", "last"])
    btc_bars = [
        Closed1mBar(
            open_ms=int(oms),
            open=float(r["first"]),
            high=float(r["max"]),
            low=float(r["min"]),
            close=float(r["last"]),
        )
        for oms, r in agg.iterrows()
    ]

    # Causal MarketIntelSnapshot list
    idf = intel.sort_values("ts_ms").drop_duplicates("ts_ms").reset_index(drop=True)
    intel_ts = idf["ts_ms"].to_numpy(dtype=np.int64)

    def fv(x: Any) -> float | None:
        if x is None:
            return None
        v = float(x)
        return v if math.isfinite(v) else None

    intel_snaps: list[MarketIntelSnapshot] = []
    for r in idf.itertuples(index=False):
        tns = int(r.ts_ms) * NS_PER_MS
        rv60 = fv(r.spot_rv_60m_bps)
        dvol1m = fv(r.dvol_1m_bps)
        cbz = fv(r.cb_prem_z_4h)
        intel_snaps.append(
            MarketIntelSnapshot(
                ts_ns=tns,
                symbol="BTC",
                binance_ts_ns=tns if rv60 is not None else 0,
                dvol_ts_ns=tns if dvol1m is not None else 0,
                coinbase_ts_ns=tns if cbz is not None else 0,
                spot_close=fv(r.spot_close),
                perp_close=fv(r.perp_close),
                coinbase_close=fv(r.coinbase_close),
                spot_rv_60m_bps=rv60,
                btc_ret_5m_bps=fv(r.btc_ret_5m_bps),
                spot_ofi_5m=fv(r.spot_ofi_5m),
                spot_ofi_15m=fv(r.spot_ofi_15m),
                spot_ofi_1h=fv(r.spot_ofi_1h),
                perp_ofi_5m=fv(r.perp_ofi_5m),
                perp_ofi_15m=fv(r.perp_ofi_15m),
                perp_spot_basis_bps=fv(r.perp_spot_basis_bps),
                dbasis_5m_bps=fv(r.dbasis_5m_bps),
                dvol_pct=fv(r.dvol_pct),
                dvol_1m_bps=dvol1m,
                iv_rv60_ratio=fv(r.iv_rv60_ratio),
                coinbase_prem_bps=fv(r.coinbase_prem_bps),
                cb_prem_z_4h=cbz,
            )
        )

    # Optional cross-horizon 1h CLOB book (to quantify incremental lift separately)
    btc1h_clob = (
        tape[(tape["symbol"] == "BTC") & (tape["interval_mins"] == 60) & (tape["t_rel"] >= 0)][
            ["ts_ms", "up_ask", "dn_ask"]
        ]
        .sort_values("ts_ms")
        .drop_duplicates("ts_ms")
        .rename(columns={"up_ask": "h1_up_ask", "dn_ask": "h1_dn_ask"})
    )

    # Deduplicate BTC 15m tape keeping rows with depth
    sub = tape[(tape["symbol"] == "BTC") & (tape["interval_mins"] == 15) & (tape["t_rel"] >= 0)].copy()
    n_raw_cids = int(sub["condition_id"].nunique())
    sub["has_depth"] = sub["up_ask_sz"].notna().astype(int) + sub["dn_ask_sz"].notna().astype(int)
    sub = sub.sort_values(["condition_id", "ts_ms", "has_depth"], ascending=[True, True, False])
    sub = sub.drop_duplicates(["condition_id", "ts_ms"], keep="first")

    # Ground-truth settlement table
    term = sub[sub["t_rel"] >= 840].groupby("condition_id").last().reset_index()
    term_rows = []
    for _, r in term.iterrows():
        if r["up_bid"] >= 0.85 and r["dn_bid"] <= 0.15:
            term_rows.append(("BTC", 15, str(r["condition_id"]), "Up", "terminal_clob"))
        elif r["dn_bid"] >= 0.85 and r["up_bid"] <= 0.15:
            term_rows.append(("BTC", 15, str(r["condition_id"]), "Down", "terminal_clob"))
    term_df = pd.DataFrame(
        term_rows, columns=["symbol", "interval_mins", "condition_id", "winner", "resolution_source"]
    )
    off_df = pd.DataFrame(
        {
            "symbol": "BTC",
            "interval_mins": off["interval_mins"].astype(int),
            "condition_id": off["condition_id"].astype(str),
            "winner": off["winner"].astype(str),
            "resolution_source": "official_csv",
        }
    )
    wr_valid = wr[
        (wr["symbol"] == "BTC") & (wr["interval_mins"] == 15) & (wr["winner"].isin(["Up", "Down"]))
    ][["symbol", "interval_mins", "condition_id", "winner", "resolution_source"]].copy()
    comb = pd.concat([off_df, wr_valid, term_df], ignore_index=True)
    comb["prio"] = comb["resolution_source"].map(GT_PRIORITY).fillna(99).astype(int)
    gt: dict[str, tuple[str, str]] = {}
    for cid, grp in comb.groupby("condition_id"):
        mp = int(grp["prio"].min())
        top = grp[grp["prio"] == mp]
        gt[str(cid)] = (str(top["winner"].mode().iloc[0]), str(top["resolution_source"].iloc[0]))

    # Frozen-book filter
    wg = (
        sub.groupby("condition_id")
        .agg(
            n_uniq=("up_ask", "nunique"),
            ua_rng=("up_ask", lambda s: float(s.max() - s.min())),
            da_rng=("dn_ask", lambda s: float(s.max() - s.min())),
            ws=("window_start_sec", "first"),
            we=("window_end_sec", "first"),
        )
        .reset_index()
    )
    is_frozen = (wg["n_uniq"] < 3) | ((wg["ua_rng"] < 0.04) & (wg["da_rng"] < 0.04))
    n_frozen = int(is_frozen.sum())
    wg = wg[~is_frozen].copy()
    wg["winner"] = wg["condition_id"].map(lambda c: gt.get(str(c), (None, None))[0])
    wg["gt_src"] = wg["condition_id"].map(lambda c: gt.get(str(c), (None, None))[1])
    wg = wg[wg["winner"].isin(["Up", "Down"])].sort_values("ws").reset_index(drop=True)
    wg["y_up"] = (wg["winner"] == "Up").astype(int)
    n_tot = len(wg)
    n_tr = int(n_tot * 0.60)
    wg["is_oos"] = np.arange(n_tot) >= n_tr
    wg["day"] = pd.to_datetime(wg["ws"], unit="s", utc=True).dt.strftime("%Y-%m-%d")

    tr_df = wg.iloc[:n_tr]
    oo_df = wg.iloc[n_tr:]
    meta = {
        "raw_windows": n_raw_cids,
        "frozen_excluded": n_frozen,
        "clean_gt_windows": n_tot,
        "train_windows": n_tr,
        "oos_windows": n_tot - n_tr,
        "train_wall_days": float((tr_df["we"].max() - tr_df["ws"].min()) / 86400.0),
        "oos_wall_days": float((oo_df["we"].max() - oo_df["ws"].min()) / 86400.0),
        "full_wall_days": float((wg["we"].max() - wg["ws"].min()) / 86400.0),
        "train_start": str(pd.to_datetime(tr_df["ws"].min(), unit="s", utc=True)),
        "train_end": str(pd.to_datetime(tr_df["we"].max(), unit="s", utc=True)),
        "oos_start": str(pd.to_datetime(oo_df["ws"].min(), unit="s", utc=True)),
        "oos_end": str(pd.to_datetime(oo_df["we"].max(), unit="s", utc=True)),
        "gt_sources": wg["gt_src"].value_counts().to_dict(),
        "up_rate_train": float(tr_df["y_up"].mean()),
        "up_rate_oos": float(oo_df["y_up"].mean()),
        "days_counts": wg.groupby(["day", "is_oos"]).size().to_dict(),
    }

    # Causal joins onto tape
    sub = sub.merge(wg[["condition_id", "y_up", "is_oos", "day", "gt_src", "winner"]], on="condition_id", how="inner")
    sub = sub.sort_values("ts_ms").reset_index(drop=True)
    sub = pd.merge_asof(
        sub, btc_s.rename(columns={c: f"b_{c}" if c != "ts_ms" else c for c in btc_s.columns}),
        on="ts_ms", direction="backward", tolerance=5000,
    )
    sub = pd.merge_asof(
        sub, eth_s.rename(columns={c: f"e_{c}" if c != "ts_ms" else c for c in eth_s.columns}),
        on="ts_ms", direction="backward", tolerance=5000,
    )
    sub = pd.merge_asof(
        sub,
        idf[[
            "ts_ms", "spot_rv_60m_bps", "dvol_1m_bps", "spot_ofi_5m", "spot_ofi_15m",
            "perp_ofi_15m", "perp_spot_basis_bps", "dbasis_5m_bps", "iv_rv60_ratio", "cb_prem_z_4h",
        ]],
        on="ts_ms", direction="backward", tolerance=180_000,
    )
    sub = pd.merge_asof(sub, btc1h_clob, on="ts_ms", direction="backward", tolerance=10_000)

    spot_ts = btc_s["ts_ms"].to_numpy(dtype=np.int64)
    spot_px = btc_s["btc_mid"].to_numpy(dtype=np.float64)
    r60_arr = btc_s["ret_60s"].to_numpy(dtype=np.float64)

    open_rows = []
    for _, r in wg.iterrows():
        ws = int(r["ws"])
        ws_ms = ws * 1000
        i0 = int(np.searchsorted(spot_ts, ws_ms, side="right")) - 1
        s0 = float(spot_px[i0]) if (i0 >= 0 and ws_ms - spot_ts[i0] <= 15_000) else np.nan
        r_prev60 = float(r60_arr[i0]) if (i0 >= 0 and ws_ms - spot_ts[i0] <= 15_000 and math.isfinite(r60_arr[i0])) else 0.0
        j0 = int(np.searchsorted(spot_ts, ws_ms - 60_000, side="left"))
        j1 = int(np.searchsorted(spot_ts, ws_ms, side="right"))
        t0 = float(spot_px[j0:j1].mean()) if j1 > j0 else s0
        hr_ms = (ws // 3600) * 3600 * 1000
        ih = int(np.searchsorted(spot_ts, hr_ms, side="right")) - 1
        sh = float(spot_px[ih]) if (ih >= 0 and hr_ms - spot_ts[ih] <= 60_000) else np.nan
        open_rows.append((r["condition_id"], s0, t0, sh, r_prev60))
    sub = sub.merge(
        pd.DataFrame(open_rows, columns=["condition_id", "open_spot", "open_twap", "hour_open", "r_prev60"]),
        on="condition_id", how="left",
    )
    sub = sub.sort_values(["condition_id", "ts_ms"]).reset_index(drop=True)

    # Precompute causal HarMr1hTracker sigma_1m_bps + fair probabilities
    tracker = HarMr1hTracker()
    bar_idx = 0
    windows: list[dict[str, Any]] = []
    for cid, g in sub.groupby("condition_id", sort=False):
        ts_a = g["ts_ms"].to_numpy(dtype=np.int64)
        ub = g["up_bid"].to_numpy(dtype=np.float64)
        ua = g["up_ask"].to_numpy(dtype=np.float64)
        db = g["dn_bid"].to_numpy(dtype=np.float64)
        da = g["dn_ask"].to_numpy(dtype=np.float64)
        fresh_ok = np.zeros(len(ts_a), dtype=bool)
        har_sig = np.empty(len(ts_a), dtype=np.float64)
        last_b = None
        last_chg = 0
        cnt = 0
        for k in range(len(ts_a)):
            tms = int(ts_a[k])
            while bar_idx < len(btc_bars) and (btc_bars[bar_idx].open_ms + MS_PER_MIN) <= tms:
                tracker.seed_closed_1m_bars(
                    [btc_bars[bar_idx]], now_ns=(btc_bars[bar_idx].open_ms + MS_PER_MIN) * NS_PER_MS
                )
                bar_idx += 1
            har_sig[k] = tracker.estimate_sigma_1m_bps(
                tms * NS_PER_MS, min_sigma_1m_bps=4.0, max_sigma_1m_bps=45.0, default_sigma_1m_bps=8.0
            )
            cur = (round(ub[k], 4), round(ua[k], 4), round(db[k], 4), round(da[k], 4))
            if cur != last_b:
                last_b = cur
                last_chg = tms
                cnt += 1
            if cnt >= 2 and (tms - last_chg) <= 20_000:
                fresh_ok[k] = True

        t_rel = g["t_rel"].to_numpy(dtype=np.float64)
        sp = g["b_btc_mid"].to_numpy(dtype=np.float64)
        sp_ts = np.where(np.isfinite(sp) & (sp > 0), ts_a, 0)
        sig_1s = g["b_sigma_1s"].to_numpy(dtype=np.float64)
        rv60 = g["spot_rv_60m_bps"].to_numpy(dtype=np.float64)
        dvol = g["dvol_1m_bps"].to_numpy(dtype=np.float64)
        open_spot = float(g["open_spot"].iloc[0])
        open_twap = float(g["open_twap"].iloc[0])
        hour_open = float(g["hour_open"].iloc[0]) if math.isfinite(g["hour_open"].iloc[0]) else np.nan
        tau = np.maximum(1.0, 900.0 - t_rel)
        sp_ok = np.isfinite(sp) & (sp > 0)

        # Fair prob models (all 100% causal)
        # 1) Blend(65% RV60 + 35% DVOL, HAR fallback) + Student-t(12) + open_spot
        sig_bl = np.where(
            np.isfinite(rv60) & np.isfinite(dvol),
            0.65 * rv60 + 0.35 * dvol,
            np.where(np.isfinite(rv60), rv60, har_sig),
        )
        sig_bl = np.clip(sig_bl, 4.0, 45.0)
        for key, mult in (("pf_bl100", 1.0), ("pf_bl090", 0.90), ("pf_bl110", 1.10), ("pf_bl080", 0.80), ("pf_bl120", 1.20)):
            st = (sig_bl * mult / 1e4) * np.sqrt(tau / 60.0)
            z = np.where(
                sp_ok & (open_spot > 0) & (st > 0),
                (np.log(sp / open_spot) - 0.5 * st * st) / np.maximum(st, 1e-9),
                0.0,
            )
            g_pf = vt12_cdf(z)
            g_pf = np.clip(g_pf, 0.001, 0.999)
            if key == "pf_bl100":
                pf_bl100 = g_pf
            elif key == "pf_bl090":
                pf_bl090 = g_pf
            elif key == "pf_bl110":
                pf_bl110 = g_pf
            elif key == "pf_bl080":
                pf_bl080 = g_pf
            elif key == "pf_bl120":
                pf_bl120 = g_pf

        # 2) EWMA Normal + open_spot
        st_e = sig_1s * np.sqrt(tau)
        d2_e = np.where(
            sp_ok & (open_spot > 0) & (st_e > 0),
            (np.log(sp / open_spot) - 0.5 * st_e * st_e) / np.maximum(st_e, 1e-9),
            0.0,
        )
        pf_ewma_spot = np.clip(vnorm_cdf(d2_e), 0.001, 0.999)

        b_r10 = g["b_ret_10s"].to_numpy(dtype=np.float64)
        b_r30 = g["b_ret_30s"].to_numpy(dtype=np.float64)
        b_r60 = g["b_ret_60s"].to_numpy(dtype=np.float64)
        e_r30 = g["e_ret_30s"].to_numpy(dtype=np.float64)
        eth_lead30 = np.where(np.isfinite(e_r30) & np.isfinite(b_r30), e_r30 - b_r30, 0.0)
        r1h_up = np.where(
            sp_ok & math.isfinite(hour_open) & (hour_open > 0),
            np.log(sp / hour_open) * 1e4,
            0.0,
        )

        windows.append(
            {
                "cid": str(cid),
                "ws": int(g["window_start_sec"].iloc[0]),
                "we": int(g["window_end_sec"].iloc[0]),
                "winner": str(g["winner"].iloc[0]),
                "y_up": int(g["y_up"].iloc[0]),
                "is_oos": bool(g["is_oos"].iloc[0]),
                "day": str(g["day"].iloc[0]),
                "gt_src": str(g["gt_src"].iloc[0]),
                "open_spot": open_spot,
                "open_twap": open_twap,
                "r_prev60": float(g["r_prev60"].iloc[0]),
                "ts_ms": ts_a,
                "t_rel": t_rel,
                "ub": ub,
                "ua": ua,
                "db": db,
                "da": da,
                "ub_sz": g["up_bid_sz"].to_numpy(dtype=np.float64),
                "ua_sz": g["up_ask_sz"].to_numpy(dtype=np.float64),
                "db_sz": g["dn_bid_sz"].to_numpy(dtype=np.float64),
                "da_sz": g["dn_ask_sz"].to_numpy(dtype=np.float64),
                "fresh_ok": fresh_ok,
                "sp": sp,
                "sp_ts": sp_ts,
                "b_r10": b_r10,
                "b_r60": b_r60,
                "eth_lead30": eth_lead30,
                "r1h_up": r1h_up,
                "sofi15": g["spot_ofi_15m"].to_numpy(dtype=np.float64),
                "basis": g["perp_spot_basis_bps"].to_numpy(dtype=np.float64),
                "h1_ua": g["h1_up_ask"].to_numpy(dtype=np.float64),
                "h1_da": g["h1_dn_ask"].to_numpy(dtype=np.float64),
                "pf_bl100": pf_bl100,
                "pf_bl090": pf_bl090,
                "pf_bl110": pf_bl110,
                "pf_bl080": pf_bl080,
                "pf_bl120": pf_bl120,
                "pf_ewma_spot": pf_ewma_spot,
            }
        )

    windows.sort(key=lambda w: w["ws"])
    return windows, meta, btc_bars, spot_ts, spot_px, intel_ts, intel_snaps


def replay_production_baseline(
    name: str,
    sm_factory: Callable[[str, int, int, HarMr1hTracker], Any],
    windows: list[dict[str, Any]],
    btc_bars: list[Closed1mBar],
    spot_ts: np.ndarray,
    spot_px: np.ndarray,
    intel_ts: np.ndarray,
    intel_snaps: list[MarketIntelSnapshot],
    *,
    latency_ms: int = 1500,
    use_twap_open: bool = True,
    stake: float = STAKE_FIXED,
) -> pd.DataFrame:
    tracker = HarMr1hTracker()
    bar_idx = 0
    rows: list[dict[str, Any]] = []
    order_seq = 0
    for w in windows:
        ws_ns = w["ws"] * NS_PER_SEC
        we_ns = w["we"] * NS_PER_SEC
        while bar_idx < len(btc_bars) and (btc_bars[bar_idx].open_ms + MS_PER_MIN) * NS_PER_MS <= ws_ns:
            tracker.seed_closed_1m_bars(
                [btc_bars[bar_idx]], now_ns=(btc_bars[bar_idx].open_ms + MS_PER_MIN) * NS_PER_MS
            )
            bar_idx += 1
        sm = sm_factory(w["cid"], ws_ns, we_ns, tracker)
        if hasattr(sm, "set_bankroll_context"):
            sm.set_bankroll_context(100.0, 100.0, 100.0)
        op = w["open_twap"] if use_twap_open else w["open_spot"]
        if op is not None and math.isfinite(op):
            sm.set_spot_open(op, clean=True)
        pre_lo = int(np.searchsorted(spot_ts, w["ws"] * 1000 - 20_000, side="left"))
        pre_hi = int(np.searchsorted(spot_ts, w["ws"] * 1000, side="right"))
        for k in range(pre_lo, pre_hi):
            sm.on_spot_tick(float(spot_px[k]), int(spot_ts[k]) * NS_PER_MS)

        ts_arr = w["ts_ms"]
        n_ticks = len(ts_arr)
        for i in range(n_ticks):
            t_ms = int(ts_arr[i])
            t_ns = t_ms * NS_PER_MS
            while bar_idx < len(btc_bars) and (btc_bars[bar_idx].open_ms + MS_PER_MIN) <= t_ms:
                tracker.seed_closed_1m_bars(
                    [btc_bars[bar_idx]], now_ns=(btc_bars[bar_idx].open_ms + MS_PER_MIN) * NS_PER_MS
                )
                bar_idx += 1
            spx = float(w["sp"][i])
            if math.isfinite(spx) and spx > 0.0:
                sm.on_spot_tick(spx, t_ns)
            if hasattr(sm, "set_intel_snapshot"):
                i_idx = int(np.searchsorted(intel_ts, t_ms, side="right") - 1)
                sm.set_intel_snapshot(
                    intel_snaps[i_idx] if (i_idx >= 0 and t_ms - int(intel_ts[i_idx]) <= 180_000) else None
                )
            ub, ua, db, da = float(w["ub"][i]), float(w["ua"][i]), float(w["db"][i]), float(w["da"][i])
            if not (math.isfinite(ub) and math.isfinite(ua) and math.isfinite(db) and math.isfinite(da)):
                continue
            b_up = BookTop(bid=ub, ask=ua, bid_size=safe_sz(w["ub_sz"][i]), ask_size=safe_sz(w["ua_sz"][i]))
            b_dn = BookTop(bid=db, ask=da, bid_size=safe_sz(w["db_sz"][i]), ask_size=safe_sz(w["da_sz"][i]))
            acts = sm.on_book_update(t_ns, b_up, b_dn)
            if not acts or not w["fresh_ok"][i]:
                continue
            for act in acts:
                if not isinstance(act, PlaceTakerBuy):
                    continue
                order_seq += 1
                cid_ord = f"BL-{order_seq}"
                if hasattr(sm, "on_taker_submitted"):
                    sm.on_taker_submitted(cid_ord, t_ns, shares=act.shares, intent=act.intent)
                j = int(np.searchsorted(ts_arr, t_ms + latency_ms, side="left"))
                if j >= n_ticks:
                    sm.on_order_rejected(cid_ord, reason="eof", ts_ns=t_ns + latency_ms * NS_PER_MS)
                    continue
                ex_ns = int(ts_arr[j]) * NS_PER_MS
                ex_ask = float(w["ua"][j] if act.outcome == "Up" else w["da"][j])
                ex_sz = safe_sz(w["ua_sz"][j] if act.outcome == "Up" else w["da_sz"][j])
                if (
                    not math.isfinite(ex_ask)
                    or ex_ask < MIN_FILL_ASK
                    or ex_ask > MAX_FILL_ASK
                    or ex_ask > act.max_price + 1e-9
                ):
                    sm.on_order_rejected(cid_ord, reason="fak_no_match", ts_ns=ex_ns)
                    continue
                c_eff = ex_ask + TAKER_THETA * ex_ask * (1.0 - ex_ask)
                sh = stake / c_eff
                if ex_sz > 0.0:
                    sh = min(sh, ex_sz)
                    if sh * c_eff < 1.0:
                        sm.on_order_rejected(cid_ord, reason="depth", ts_ns=ex_ns)
                        continue
                fee = sh * TAKER_THETA * ex_ask * (1.0 - ex_ask)
                cost = sh * ex_ask + fee
                won = act.outcome == w["winner"]
                pnl = (sh if won else 0.0) - cost
                sm.on_fill(
                    act.outcome, act.shares, ex_ask, True, ex_ns,
                    fee=fee, client_order_id=cid_ord, intent=act.intent, order_closed=True,
                )
                rows.append(
                    {
                        "strategy": name,
                        "cid": w["cid"],
                        "ws": w["ws"],
                        "is_oos": w["is_oos"],
                        "day": w["day"],
                        "outcome": act.outcome,
                        "won": won,
                        "ask": ex_ask,
                        "shares": sh,
                        "cost": cost,
                        "pnl": pnl,
                    }
                )
    return pd.DataFrame(rows)


def make_candidate_fn(
    *,
    fk: str = "pf_bl100",
    lo: float = 0.45,
    hi: float = 0.84,
    ev: float = 0.05,
    t0: float = 20.0,
    t1: float = 780.0,
    te: float = 0.0,
    tb: float = 0.0,
    t1h: float = 0.0,
    th1b: float = 0.0,
    b60_cap: float | None = None,
    udog_lo: float | None = None,
    udog_ev: float = 0.09,
    late_conv: bool = False,
    open_fade_only: bool = False,
    drop: float = 0.14,
    tr2_ev: float = 0.07,
) -> Callable[[dict[str, Any], int, int, str | None, float | None], tuple[str, float, float] | None]:
    def fn(w: dict[str, Any], i: int, ent: int, ls: str | None, lfa: float | None) -> tuple[str, float, float] | None:
        t = float(w["t_rel"][i])
        if open_fade_only:
            if t < 5.0 or t > 150.0:
                return None
            r60 = w["r_prev60"]
            if abs(r60) < 4.0:
                return None
            side = "Down" if r60 > 0 else "Up"
            ask = float(w["ua"][i] if side == "Up" else w["da"][i])
            if ask < 0.38 or ask > 0.56:
                return None
            pf = float(w["pf_ewma_spot"][i] if side == "Up" else (1.0 - w["pf_ewma_spot"][i]))
            c_eff = ask + TAKER_THETA * ask * (1.0 - ask)
            if pf - c_eff < 0.02:
                return None
            return (side, pf - c_eff, pf)

        if t < t0 or t > t1:
            return None

        if ent > 0:
            assert ls is not None and lfa is not None
            side = ls
            sgn = 1.0 if side == "Up" else -1.0
            ask = float(w["ua"][i] if side == "Up" else w["da"][i])
            if ask > lfa - drop or ask < 0.25 or ask > 0.78:
                return None
            b10 = float(w["b_r10"][i])
            if not math.isfinite(b10) or sgn * b10 < 1.5:
                return None
            pf = float(w[fk][i] if side == "Up" else (1.0 - w[fk][i]))
            c_eff = ask + TAKER_THETA * ask * (1.0 - ask)
            edge = pf - c_eff
            return (side, edge, pf) if edge >= tr2_ev else None

        best: tuple[str, float, float] | None = None
        for side in ("Up", "Down"):
            sgn = 1.0 if side == "Up" else -1.0
            ask = float(w["ua"][i] if side == "Up" else w["da"][i])
            if b60_cap is not None and math.isfinite(w["b_r60"][i]) and sgn * float(w["b_r60"][i]) > b60_cap:
                continue
            pf = float(w[fk][i] if side == "Up" else (1.0 - w[fk][i]))
            adj = 0.0
            if te != 0.0:
                adj += te * max(-1.0, min(1.0, (sgn * float(w["eth_lead30"][i])) / 15.0))
            if tb != 0.0 and math.isfinite(w["basis"][i]):
                adj += tb * max(-1.0, min(1.0, (sgn * float(w["basis"][i])) / 6.0))
            if t1h != 0.0:
                adj += t1h * max(-1.0, min(1.0, (sgn * float(w["r1h_up"][i])) / 30.0))
            if th1b != 0.0:
                h1a = float(w["h1_ua"][i] if side == "Up" else w["h1_da"][i])
                if math.isfinite(h1a):
                    adj += th1b * max(-1.0, min(1.0, (h1a - 0.50) / 0.30))
            p_mod = max(0.01, min(0.99, pf + adj))
            c_eff = ask + TAKER_THETA * ask * (1.0 - ask)
            edge = p_mod - c_eff
            ok = False
            if lo <= ask <= hi and edge >= ev:
                ok = True
            elif late_conv and t >= 480.0 and 0.65 <= ask <= 0.86 and edge >= 0.03 and (pf - c_eff) >= 0.02:
                ok = True
            elif udog_lo is not None and udog_lo <= ask < lo and 120.0 <= t <= 760.0 and (pf - c_eff) >= udog_ev:
                b10 = float(w["b_r10"][i])
                sofi = float(w["sofi15"][i])
                if math.isfinite(b10) and sgn * b10 >= 2.0 and not (math.isfinite(sofi) and sgn * sofi > 0.02):
                    ok = True
            if ok and (best is None or edge > best[1]):
                best = (side, edge, p_mod)
        return best

    return fn


def run_candidate(
    name: str,
    windows: list[dict[str, Any]],
    pick_fn: Callable[[dict[str, Any], int, int, str | None, float | None], tuple[str, float, float] | None],
    *,
    latency_ms: int = 1500,
    slip_cap: float = 0.03,
    slip_ev_frac: float = 0.45,
    min_post_slip_ev: float = 0.03,
    max_entries: int = 1,
    stake: float = STAKE_FIXED,
    maker_mode: bool = False,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for w in windows:
        ts_a = w["ts_ms"]
        n = len(ts_a)
        entries = 0
        last_side: str | None = None
        last_fill_ask: float | None = None
        i = 0
        while i < n and entries < max_entries:
            if not w["fresh_ok"][i]:
                i += 1
                continue
            ua, da, ub, db = float(w["ua"][i]), float(w["da"][i]), float(w["ub"][i]), float(w["db"][i])
            if not (math.isfinite(ua) and math.isfinite(da) and math.isfinite(ub) and math.isfinite(db)):
                i += 1
                continue
            if (ua - ub) > 0.045 or (da - db) > 0.045 or not (0.94 <= ua + da <= 1.08):
                i += 1
                continue
            res = pick_fn(w, i, entries, last_side, last_fill_ask)
            if res is None:
                i += 1
                continue
            side, edge, p_mod = res
            sig_ask = ua if side == "Up" else da
            sig_bid = ub if side == "Up" else db

            if maker_mode:
                # Strict Maker: post at best_bid (or bid+1tick if spread>=0.02)
                # Require 500ms order-accept latency AND persistent book-through (future_ask <= limit - 0.01)
                lim = round(sig_bid + 0.01 if (sig_ask - sig_bid) >= 0.02 else sig_bid, 4)
                if lim < MIN_FILL_ASK or lim > MAX_FILL_ASK:
                    i += 1
                    continue
                j_start = int(np.searchsorted(ts_a, int(ts_a[i]) + 500, side="left"))
                filled_j = None
                for j in range(j_start, n):
                    if int(ts_a[j]) - int(ts_a[i]) > 30_000:
                        break
                    f_ask = float(w["ua"][j] if side == "Up" else w["da"][j])
                    if math.isfinite(f_ask) and f_ask <= lim - 0.01 + 1e-9:
                        filled_j = j
                        break
                if filled_j is None:
                    i = j_start + 1
                    continue
                ex_ask = lim
                fee_per_sh = 0.0
                ex_sz = safe_sz(w["ua_sz"][filled_j] if side == "Up" else w["da_sz"][filled_j])
                j = filled_j
            else:
                slip = min(slip_cap, slip_ev_frac * max(0.0, edge))
                lim = compute_ev_capped_taker_limit(sig_ask, p_mod, min_post_slip_ev, slip, MAX_FILL_ASK, TAKER_THETA)
                if lim <= 0.0:
                    i += 1
                    continue
                j = int(np.searchsorted(ts_a, int(ts_a[i]) + latency_ms, side="left"))
                if j >= n:
                    break
                ex_ask = float(w["ua"][j] if side == "Up" else w["da"][j])
                ex_sz = safe_sz(w["ua_sz"][j] if side == "Up" else w["da_sz"][j])
                if (
                    not math.isfinite(ex_ask)
                    or ex_ask < MIN_FILL_ASK
                    or ex_ask > MAX_FILL_ASK
                    or ex_ask > lim + 1e-9
                ):
                    i = j + 1
                    continue
                fee_per_sh = TAKER_THETA * ex_ask * (1.0 - ex_ask)

            c_eff = ex_ask + fee_per_sh
            sh = stake / c_eff
            if ex_sz > 0.0:
                sh = min(sh, ex_sz)
                if sh * c_eff < 1.0:
                    i = j + 1
                    continue
            fee = sh * fee_per_sh
            cost = sh * ex_ask + fee
            won = side == w["winner"]
            pnl = (sh if won else 0.0) - cost
            entries += 1
            last_side = side
            last_fill_ask = ex_ask
            rows.append(
                {
                    "strategy": name,
                    "cid": w["cid"],
                    "ws": w["ws"],
                    "is_oos": w["is_oos"],
                    "day": w["day"],
                    "outcome": side,
                    "won": won,
                    "ask": ex_ask,
                    "shares": sh,
                    "ask_sz": ex_sz,
                    "cost": cost,
                    "pnl": pnl,
                    "tranche": entries,
                }
            )
            i = j + 1
    return pd.DataFrame(rows)


def summarize_split(df: pd.DataFrame, n_windows: int, wall_days: float) -> dict[str, Any]:
    if df.empty:
        return {
            "trd_w": 0, "trd_pct": 0.0, "fills": 0, "wr": 0.0, "pnl": 0.0,
            "cost": 0.0, "roi": 0.0, "usd_day": 0.0, "max_dd": 0.0,
            "sharpe": 0.0, "calmar": 0.0, "avg_ask": 0.0,
        }
    w_grp = df.sort_values("ws").groupby("cid", sort=False).agg(pnl=("pnl", "sum"), cost=("cost", "sum"))
    trd_w = len(w_grp)
    pnl = float(w_grp["pnl"].sum())
    cost = float(w_grp["cost"].sum())
    wr = float((w_grp["pnl"] > 0.0).mean())
    cum = w_grp["pnl"].cumsum().to_numpy()
    peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    max_dd = float(np.max(np.maximum(0.0, peak - cum)))
    wp = w_grp["pnl"].to_numpy()
    if len(wp) > 2 and np.std(wp) > 1e-9:
        trades_per_year = (trd_w / max(wall_days, 1e-6)) * 365.0
        sharpe = float((np.mean(wp) / np.std(wp)) * math.sqrt(trades_per_year))
    else:
        sharpe = 0.0
    ann_pnl = (pnl / max(wall_days, 1e-6)) * 365.0
    calmar = float(ann_pnl / max(max_dd, 1.0)) if max_dd > 0 else float("inf")
    return {
        "trd_w": trd_w,
        "trd_pct": trd_w / max(n_windows, 1),
        "fills": len(df),
        "wr": wr,
        "pnl": pnl,
        "cost": cost,
        "roi": pnl / max(cost, 1e-9),
        "usd_day": pnl / max(wall_days, 1e-6),
        "max_dd": max_dd,
        "sharpe": sharpe,
        "calmar": calmar,
        "avg_ask": float(df["ask"].mean()),
    }


def run_cash_locked_kelly(
    windows: list[dict[str, Any]],
    pick_fn: Callable[[dict[str, Any], int, int, str | None, float | None], tuple[str, float, float] | None],
    *,
    bankroll: float,
    latency_ms: int = 1500,
    slip_cap: float = 0.03,
    slip_ev_frac: float = 0.45,
    min_post_slip_ev: float = 0.03,
    max_entries: int = 1,
    kelly_fraction: float = 0.30,
    edge_shrink: float = 0.65,
    edge_cap: float = 0.09,
    max_single_risk_pct: float = 0.12,
    min_order_shares: float = 5.0,
    max_order_shares: float = 60.0,
    oos_only: bool = False,
) -> dict[str, Any]:
    eq = bankroll
    free = bankroll
    peak = bankroll
    max_dd_pct = 0.0
    trades: list[dict[str, Any]] = []
    for w in windows:
        if oos_only and not w["is_oos"]:
            continue
        ts_a = w["ts_ms"]
        n = len(ts_a)
        entries = 0
        last_side = None
        last_fill_ask = None
        w_trades = []
        i = 0
        while i < n and entries < max_entries:
            if not w["fresh_ok"][i]:
                i += 1
                continue
            ua, da, ub, db = float(w["ua"][i]), float(w["da"][i]), float(w["ub"][i]), float(w["db"][i])
            if not (math.isfinite(ua) and math.isfinite(da) and math.isfinite(ub) and math.isfinite(db)):
                i += 1
                continue
            if (ua - ub) > 0.045 or (da - db) > 0.045 or not (0.94 <= ua + da <= 1.08):
                i += 1
                continue
            res = pick_fn(w, i, entries, last_side, last_fill_ask)
            if res is None:
                i += 1
                continue
            side, edge, p_mod = res
            sig_ask = ua if side == "Up" else da
            sig_sz_raw = float(w["ua_sz"][i] if side == "Up" else w["da_sz"][i])
            sig_sz_arg = sig_sz_raw if (math.isfinite(sig_sz_raw) and sig_sz_raw > 0) else None
            sh = compute_calibrated_kelly_shares(
                equity_usdc=eq,
                free_usdc=free,
                peak_equity_usdc=peak,
                ask=sig_ask,
                ask_size=sig_sz_arg,
                p_model=p_mod,
                taker_fee_theta=TAKER_THETA,
                kelly_fraction=kelly_fraction,
                edge_shrink=edge_shrink,
                edge_cap=edge_cap,
                max_single_risk_pct=max_single_risk_pct,
                free_reserve_pct=0.05,
                min_order_shares=min_order_shares,
                max_order_shares=max_order_shares,
                cppi_enabled=True,
            )
            if sh < min_order_shares - 1e-9:
                i += 1
                continue
            slip = min(slip_cap, slip_ev_frac * max(0.0, edge))
            lim = compute_ev_capped_taker_limit(sig_ask, p_mod, min_post_slip_ev, slip, MAX_FILL_ASK, TAKER_THETA)
            if lim <= 0.0:
                i += 1
                continue
            j = int(np.searchsorted(ts_a, int(ts_a[i]) + latency_ms, side="left"))
            if j >= n:
                break
            ex_ask = float(w["ua"][j] if side == "Up" else w["da"][j])
            ex_sz = safe_sz(w["ua_sz"][j] if side == "Up" else w["da_sz"][j])
            if (
                not math.isfinite(ex_ask)
                or ex_ask < MIN_FILL_ASK
                or ex_ask > MAX_FILL_ASK
                or ex_ask > lim + 1e-9
            ):
                i = j + 1
                continue
            if ex_sz > 0.0:
                sh = min(sh, float(math.floor(ex_sz + 1e-9)))
            c_eff_ex = ex_ask + TAKER_THETA * ex_ask * (1.0 - ex_ask)
            sh = min(sh, float(math.floor(free / max(c_eff_ex, 1e-9) + 1e-9)))
            if sh < min_order_shares - 1e-9:
                i = j + 1
                continue
            fee = sh * TAKER_THETA * ex_ask * (1.0 - ex_ask)
            cost = sh * ex_ask + fee
            won = side == w["winner"]
            payout = sh if won else 0.0
            pnl = payout - cost
            free -= cost
            entries += 1
            last_side = side
            last_fill_ask = ex_ask
            t_rec = {"cid": w["cid"], "day": w["day"], "cost": cost, "payout": payout, "pnl": pnl, "ask": ex_ask, "sh": sh}
            w_trades.append(t_rec)
            trades.append(t_rec)
            i = j + 1
        for tr_r in w_trades:
            free += tr_r["payout"]
        eq = free
        if eq > peak:
            peak = eq
        dd = (peak - eq) / max(peak, 1e-9)
        if dd > max_dd_pct:
            max_dd_pct = dd
    df = pd.DataFrame(trades)
    sub_w = [w for w in windows if (not oos_only or w["is_oos"])]
    wall_days = (max(w["we"] for w in sub_w) - min(w["ws"] for w in sub_w)) / 86400.0
    w_wr = float(df.groupby("cid")["pnl"].sum().gt(0).mean()) if not df.empty else 0.0
    return {
        "start": bankroll,
        "end": eq,
        "net_pnl": eq - bankroll,
        "ret_pct": (eq / bankroll - 1.0),
        "usd_day": (eq - bankroll) / max(wall_days, 1e-6),
        "fills": len(df),
        "wins_traded": int(df["cid"].nunique()) if not df.empty else 0,
        "w_wr": w_wr,
        "max_dd_pct": max_dd_pct,
        "cost_roi": float(df["pnl"].sum() / max(df["cost"].sum(), 1e-9)) if not df.empty else 0.0,
    }


def block_bootstrap_30d(
    df_trades: pd.DataFrame,
    all_windows: list[dict[str, Any]],
    *,
    bankroll: float = 100.0,
    kelly_fraction: float = 0.25,
    edge_shrink: float = 0.65,
    edge_cap: float = 0.085,
    max_single_risk_pct: float = 0.10,
    max_order_shares: float = 40.0,
    n_paths: int = 2500,
    block_windows: int = 16,  # 4-hour blocks
    oos_only: bool = False,
    seed: int = 20261210,
) -> dict[str, float]:
    """Liquidity-capped chronological block-bootstrap 30-day projection (2,880 15m windows)."""
    rng = np.random.default_rng(seed)
    sub_wins = [w for w in all_windows if (not oos_only or w["is_oos"])]
    tr_by_cid: dict[str, list[tuple[float, bool, float]]] = {}
    for r in df_trades.itertuples(index=False):
        if oos_only and not r.is_oos:
            continue
        sz_cap = float(r.ask_sz) if (math.isfinite(r.ask_sz) and r.ask_sz > 0) else max_order_shares
        tr_by_cid.setdefault(r.cid, []).append((float(r.ask), bool(r.won), sz_cap))
    win_seq = [tr_by_cid.get(w["cid"], []) for w in sub_wins]
    n_w = len(win_seq)
    n_blocks_30d = 2880 // block_windows  # 180 blocks of 4h = 30 days
    starts = rng.integers(0, max(1, n_w - block_windows + 1), size=(n_paths, n_blocks_30d))

    end_eqs = np.empty(n_paths, dtype=np.float64)
    max_dds = np.empty(n_paths, dtype=np.float64)
    for p in range(n_paths):
        eq = bankroll
        peak = bankroll
        mdd = 0.0
        for b_start in starts[p]:
            for offset in range(block_windows):
                evts = win_seq[int(b_start) + offset]
                if not evts:
                    continue
                for ask, won, sz_cap in evts:
                    c_eff = ask + TAKER_THETA * ask * (1.0 - ask)
                    raw_edge = 0.085
                    eff_edge = min(edge_cap, edge_shrink * raw_edge)
                    f_star = eff_edge / max(1.0 - c_eff, 0.01)
                    dd = max(0.0, 1.0 - eq / peak)
                    dd_mult = 0.40 if dd >= 0.22 else (0.65 if dd >= 0.14 else (0.85 if dd >= 0.08 else 1.0))
                    stake = min(max_single_risk_pct * eq, kelly_fraction * dd_mult * f_star * eq, 0.95 * eq)
                    sh = min(float(math.floor(stake / c_eff)), max_order_shares, float(math.floor(sz_cap)))
                    if sh < 5.0:
                        if 5.0 * c_eff <= min(max_single_risk_pct * eq, 0.95 * eq) and sz_cap >= 5.0:
                            sh = 5.0
                        else:
                            continue
                    cost = sh * c_eff
                    payout = sh if won else 0.0
                    eq += payout - cost
                if eq > peak:
                    peak = eq
                dd_now = (peak - eq) / max(peak, 1e-9)
                if dd_now > mdd:
                    mdd = dd_now
        end_eqs[p] = eq
        max_dds[p] = mdd
    pnls = end_eqs - bankroll
    return {
        "p10_pnl": float(np.percentile(pnls, 10)),
        "med_pnl": float(np.percentile(pnls, 50)),
        "mean_pnl": float(np.mean(pnls)),
        "p90_pnl": float(np.percentile(pnls, 90)),
        "p90_dd": float(np.percentile(max_dds, 90)),
        "prob_profit": float(np.mean(pnls > 0.0)),
        "prob_2x": float(np.mean(end_eqs >= 2.0 * bankroll)),
        "prob_dd30": float(np.mean(max_dds >= 0.30)),
    }


def main() -> None:
    t0 = time.time()
    windows, meta, btc_bars, spot_ts, spot_px, intel_ts, intel_snaps = load_dataset()
    print(f"Loaded dataset in {time.time()-t0:.1f}s: {meta}")

    # Load production baseline configs
    p_crev = ConvexReversalParams(**load_params(CONFIG_DIR / "btc_15m_convex_rev_live.json").convex_reversal)
    p_495 = ConvexReversalParams(**load_params(CONFIG_DIR / "btc_15m_convex_ask495_paper.json").convex_reversal)
    p_apex = ApexAlphaParams(**load_params(CONFIG_DIR / "btc_15m_apex_alpha_paper.json").apex_alpha)
    p_pure = PurePolyParams(**load_params(CONFIG_DIR / "btc_15m_pure_poly_live.json").pure_poly)

    baselines: list[tuple[str, Callable[[int], pd.DataFrame]]] = [
        ("BL_CREV15M_LiveCfg", lambda lat: replay_production_baseline("BL_CREV15M_LiveCfg", lambda c, s, e, tr: ConvexReversalStateMachine(c, s, e, p_crev, har_tracker=tr), windows, btc_bars, spot_ts, spot_px, intel_ts, intel_snaps, latency_ms=lat, use_twap_open=False)),
        ("BL_CREV495_PaperCfg", lambda lat: replay_production_baseline("BL_CREV495_PaperCfg", lambda c, s, e, tr: ConvexReversalStateMachine(c, s, e, p_495, har_tracker=tr), windows, btc_bars, spot_ts, spot_px, intel_ts, intel_snaps, latency_ms=lat, use_twap_open=False)),
        ("BL_ApexAlpha_BTC15M", lambda lat: replay_production_baseline("BL_ApexAlpha_BTC15M", lambda c, s, e, tr: ApexAlphaStateMachine(c, s, e, p_apex, har_tracker=tr), windows, btc_bars, spot_ts, spot_px, intel_ts, intel_snaps, latency_ms=lat, use_twap_open=True)),
        ("BL_PurePoly_15M", lambda lat: replay_production_baseline("BL_PurePoly_15M", lambda c, s, e, tr: PurePolyStateMachine(c, s, e, p_pure), windows, btc_bars, spot_ts, spot_px, intel_ts, intel_snaps, latency_ms=lat, use_twap_open=True)),
    ]

    candidates: list[tuple[str, Callable[[int], pd.DataFrame]]] = [
        ("A1_MidFav_Core", lambda lat: run_candidate("A1_MidFav_Core", windows, make_candidate_fn(fk="pf_bl100", lo=0.45, hi=0.84, ev=0.05), latency_ms=lat)),
        ("A1b_MidFav_HiFreq", lambda lat: run_candidate("A1b_MidFav_HiFreq", windows, make_candidate_fn(fk="pf_bl090", lo=0.46, hi=0.84, ev=0.05), latency_ms=lat)),
        ("A1c_EWMA_AntiChase", lambda lat: run_candidate("A1c_EWMA_AntiChase", windows, make_candidate_fn(fk="pf_ewma_spot", lo=0.45, hi=0.84, ev=0.05, b60_cap=15.0), latency_ms=lat)),
        ("A2_DualZone_Gated", lambda lat: run_candidate("A2_DualZone_Gated", windows, make_candidate_fn(fk="pf_bl100", lo=0.45, hi=0.84, ev=0.05, te=0.012, tb=0.012, t1h=0.010, udog_lo=0.34, udog_ev=0.09), latency_ms=lat)),
        ("B1_OpenFade_Solo", lambda lat: run_candidate("B1_OpenFade_Solo", windows, make_candidate_fn(open_fade_only=True), latency_ms=lat, min_post_slip_ev=0.01)),
        ("B2_MidFav_LateConv", lambda lat: run_candidate("B2_MidFav_LateConv", windows, make_candidate_fn(fk="pf_bl100", lo=0.45, hi=0.84, ev=0.05, te=0.012, tb=0.012, t1h=0.010, late_conv=True), latency_ms=lat)),
        ("C1_MultiHorizon_Core", lambda lat: run_candidate("C1_MultiHorizon_Core", windows, make_candidate_fn(fk="pf_bl100", lo=0.45, hi=0.84, ev=0.05, te=0.012, tb=0.012, t1h=0.010), latency_ms=lat)),
        ("C2_MultiHorizon_H1Bk", lambda lat: run_candidate("C2_MultiHorizon_H1Bk", windows, make_candidate_fn(fk="pf_bl100", lo=0.45, hi=0.84, ev=0.05, te=0.012, tb=0.012, t1h=0.010, th1b=0.012), latency_ms=lat)),
        ("D1_C1_Maker_BookThru", lambda lat: run_candidate("D1_C1_Maker_BookThru", windows, make_candidate_fn(fk="pf_bl100", lo=0.45, hi=0.84, ev=0.05, te=0.012, tb=0.012, t1h=0.010), latency_ms=lat, maker_mode=True)),
        ("D2_MultiHorizon_Sc2", lambda lat: run_candidate("D2_MultiHorizon_Sc2", windows, make_candidate_fn(fk="pf_bl100", lo=0.45, hi=0.84, ev=0.05, te=0.012, tb=0.012, t1h=0.010, drop=0.14), latency_ms=lat, max_entries=2)),
        ("D3_Core_Sc2", lambda lat: run_candidate("D3_Core_Sc2", windows, make_candidate_fn(fk="pf_bl100", lo=0.45, hi=0.84, ev=0.05, drop=0.14), latency_ms=lat, max_entries=2)),
    ]

    print("\n=== PARETO COMPARISON MATRIX (L1500 PRIMARY + L500 & L3000 OOS) ===")
    all_items = baselines + candidates
    l1500_dfs: dict[str, pd.DataFrame] = {}
    for name, fn in all_items:
        df500 = fn(500)
        df1500 = fn(1500)
        df3000 = fn(3000)
        l1500_dfs[name] = df1500

        tr15 = summarize_split(df1500[~df1500["is_oos"]] if not df1500.empty else df1500, meta["train_windows"], meta["train_wall_days"])
        oo15 = summarize_split(df1500[df1500["is_oos"]] if not df1500.empty else df1500, meta["oos_windows"], meta["oos_wall_days"])
        oo500 = summarize_split(df500[df500["is_oos"]] if not df500.empty else df500, meta["oos_windows"], meta["oos_wall_days"])
        oo3000 = summarize_split(df3000[df3000["is_oos"]] if not df3000.empty else df3000, meta["oos_windows"], meta["oos_wall_days"])

        day_pnls = {}
        for d in ("2026-12-06", "2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10"):
            day_pnls[d] = float(df1500[df1500["day"] == d]["pnl"].sum()) if not df1500.empty else 0.0
        pos_days = sum(1 for v in day_pnls.values() if v > 0)
        d_str = " ".join(f"{d[-2:]}:{day_pnls[d]:+5.0f}" for d in sorted(day_pnls))
        print(
            f"{name:22s} | TR {tr15['trd_w']:3d} ({tr15['trd_pct']:4.0%}) WR={tr15['wr']:5.1%} {tr15['pnl']:+6.1f}({tr15['roi']:+5.1%}) | "
            f"OOS1500 {oo15['trd_w']:3d} ({oo15['trd_pct']:4.0%}) WR={oo15['wr']:5.1%} {oo15['pnl']:+6.1f}({oo15['roi']:+5.1%}) $/d={oo15['usd_day']:+5.1f} DD={oo15['max_dd']:5.1f} Sh={oo15['sharpe']:4.1f} Cal={oo15['calmar']:5.1f} | "
            f"L500={oo500['pnl']:+6.1f} L3000={oo3000['pnl']:+6.1f} | Days({pos_days}/5): {d_str}"
        )

    # Parameter Plateau Heatmap for #1 Recommended Strategy (C1_MultiHorizon_Core)
    print("\n=== PARAMETER PLATEAU: C1_MultiHorizon_Core (L1500) ===")
    print("A. Grid: min_taker_ev x entry_min_price")
    for ev_v in (0.040, 0.045, 0.050, 0.055, 0.060, 0.065):
        for lo_v in (0.42, 0.44, 0.45, 0.46, 0.48, 0.50):
            df_p = run_candidate(
                "grid", windows,
                make_candidate_fn(fk="pf_bl100", lo=lo_v, hi=0.84, ev=ev_v, te=0.012, tb=0.012, t1h=0.010),
                latency_ms=1500,
            )
            tr_p = summarize_split(df_p[~df_p["is_oos"]], meta["train_windows"], meta["train_wall_days"])
            oo_p = summarize_split(df_p[df_p["is_oos"]], meta["oos_windows"], meta["oos_wall_days"])
            pos_d = sum(1 for d in ("2026-12-06", "2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10") if df_p[df_p["day"] == d]["pnl"].sum() > 0)
            print(f"  ev={ev_v:.3f} lo={lo_v:.2f} | TR {tr_p['trd_pct']:4.0%} WR={tr_p['wr']:5.1%} {tr_p['pnl']:+6.1f}({tr_p['roi']:+5.1%}) | OOS {oo_p['trd_pct']:4.0%} WR={oo_p['wr']:5.1%} {oo_p['pnl']:+6.1f}({oo_p['roi']:+5.1%}) | {pos_d}/5d")

    print("\nB. Grid: vol_mult x tilt_scale (multiplier on te=0.012, tb=0.012, t1h=0.010)")
    for fk_v, vm in (("pf_bl080", 0.80), ("pf_bl090", 0.90), ("pf_bl100", 1.00), ("pf_bl110", 1.10), ("pf_bl120", 1.20)):
        for ts_m in (0.0, 0.5, 0.8, 1.0, 1.25, 1.5):
            df_p = run_candidate(
                "grid2", windows,
                make_candidate_fn(fk=fk_v, lo=0.45, hi=0.84, ev=0.05, te=0.012 * ts_m, tb=0.012 * ts_m, t1h=0.010 * ts_m),
                latency_ms=1500,
            )
            tr_p = summarize_split(df_p[~df_p["is_oos"]], meta["train_windows"], meta["train_wall_days"])
            oo_p = summarize_split(df_p[df_p["is_oos"]], meta["oos_windows"], meta["oos_wall_days"])
            pos_d = sum(1 for d in ("2026-12-06", "2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10") if df_p[df_p["day"] == d]["pnl"].sum() > 0)
            print(f"  vm={vm:.2f} tilt={ts_m:.2f}x | TR {tr_p['trd_pct']:4.0%} WR={tr_p['wr']:5.1%} {tr_p['pnl']:+6.1f}({tr_p['roi']:+5.1%}) | OOS {oo_p['trd_pct']:4.0%} WR={oo_p['wr']:5.1%} {oo_p['pnl']:+6.1f}({oo_p['roi']:+5.1%}) | {pos_d}/5d")

    print("\nC. Grid: entry_start_sec x slip_cap")
    for t0_v in (10.0, 20.0, 45.0, 90.0):
        for sc_v in (0.015, 0.02, 0.03, 0.04, 0.05):
            df_p = run_candidate(
                "grid3", windows,
                make_candidate_fn(fk="pf_bl100", lo=0.45, hi=0.84, ev=0.05, t0=t0_v, te=0.012, tb=0.012, t1h=0.010),
                latency_ms=1500, slip_cap=sc_v,
            )
            tr_p = summarize_split(df_p[~df_p["is_oos"]], meta["train_windows"], meta["train_wall_days"])
            oo_p = summarize_split(df_p[df_p["is_oos"]], meta["oos_windows"], meta["oos_wall_days"])
            print(f"  t0={t0_v:4.0f}s sc={sc_v:.3f} | TR {tr_p['trd_pct']:4.0%} WR={tr_p['wr']:5.1%} {tr_p['pnl']:+6.1f} | OOS {oo_p['trd_pct']:4.0%} WR={oo_p['wr']:5.1%} {oo_p['pnl']:+6.1f}({oo_p['roi']:+5.1%})")

    # Cash-Locked $100 & $200 Kelly Replay + 2,500-Path Block Bootstrap
    print("\n=== CASH-LOCKED $100 & $200 CALIBRATED KELLY REPLAY (L1500) ===")
    kelly_specs = [
        ("A1_MidFav_Core", make_candidate_fn(fk="pf_bl100", lo=0.45, hi=0.84, ev=0.05), 1),
        ("C1_MultiHorizon_Core", make_candidate_fn(fk="pf_bl100", lo=0.45, hi=0.84, ev=0.05, te=0.012, tb=0.012, t1h=0.010), 1),
        ("D2_MultiHorizon_Sc2", make_candidate_fn(fk="pf_bl100", lo=0.45, hi=0.84, ev=0.05, te=0.012, tb=0.012, t1h=0.010, drop=0.14), 2),
    ]
    for cname, cfn, ment in kelly_specs:
        for split_lbl, oos_only in [("FULL", False), ("OOS", True)]:
            for bk in (100.0, 200.0):
                res = run_cash_locked_kelly(
                    windows, cfn, bankroll=bk, latency_ms=1500, max_entries=ment, oos_only=oos_only,
                )
                print(
                    f"  {cname:22s} | {split_lbl:4s} ${bk:.0f}->${res['end']:7.2f} ({res['ret_pct']:+6.1%}) | "
                    f"$/d={res['usd_day']:+6.2f} | trd={res['wins_traded']} ({res['fills']} fills) wWR={res['w_wr']:5.1%} | "
                    f"MaxDD={res['max_dd_pct']:5.1%} | CostROI={res['cost_roi']:+5.1%}"
                )

    print("\n=== 2,500-PATH 30-DAY BLOCK BOOTSTRAP (4h Blocks, Liquidity-Capped max 40sh Kelly) ===")
    for cname in ("A1_MidFav_Core", "C1_MultiHorizon_Core", "D2_MultiHorizon_Sc2"):
        for src_lbl, oos_b in [("FULL", False), ("OOS_ONLY", True)]:
            for bk in (100.0, 200.0):
                bs = block_bootstrap_30d(l1500_dfs[cname], windows, bankroll=bk, oos_only=oos_b)
                print(
                    f"  {cname:22s} ({src_lbl:8s}, ${bk:.0f}): Med=${bs['med_pnl']:+7.1f} | P10=${bs['p10_pnl']:+7.1f} | "
                    f"P90=${bs['p90_pnl']:+7.1f} | P90_DD={bs['p90_dd']:5.1%} | P(2x)={bs['prob_2x']:5.1%} | P(DD>=30%)={bs['prob_dd30']:5.1%}"
                )


if __name__ == "__main__":
    main()
