#!/usr/bin/env python3
"""Short-Horizon (BTC 5m, BTC 15m, ETH 5m) Alpha Mining & Realistic CLOB Execution Lab.

Strict simulation realism:
1. Ground-truth settlement table from window_results.csv.gz + official.csv, prioritizing
   official/onchain/book_bid_override > twap_close > book_bid > book_mid.
2. Frozen/disconnected CLOB feed detection & exclusion (window-level + tick-level stale guard).
3. Exact 2026 Polymarket taker fee formula: qty * 0.05 * p * (1 - p). Maker exits only
   counted when strictly book-through verified (0% maker fee).
4. Four execution latency profiles on real tape ticks: L0 (0ms), L500 (500ms),
   L1500 (1500ms + 0.01 slip cap + depth check), L3000 (3000ms).
5. Strict chronological walk-forward split: Train = first 60% of windows, OOS = last 40%,
   plus per-UTC-day PnL breakdown and $100 bankroll equity simulation.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "research" / "pg_snapshot_20261210"
OFFICIAL_CSV = ROOT / "data" / "research" / "convex495_20261209" / "official.csv"

TAKER_THETA = 0.05
SLIP_CAP = 0.01
MIN_FILL_ASK = 0.14
MAX_FILL_ASK = 0.95
STALE_GUARD_SEC = 20.0
STAKE_FIXED = 10.0

GT_PRIORITY = {
    "official_csv": 0,
    "onchain_position_closed": 1,
    "book_bid_override": 2,
    "twap_close": 3,
    "book_bid": 4,
    "book_mid": 5,
}


def taker_fee_per_share(price: np.ndarray | float) -> np.ndarray | float:
    """Exact 2026 Polymarket taker fee per share: 0.05 * p * (1 - p)."""
    return TAKER_THETA * price * (1.0 - price)


def vnorm_cdf(x: np.ndarray) -> np.ndarray:
    """Vectorized standard normal CDF (Abramowitz & Stegun 7.1.26, max err < 1.5e-7)."""
    ax = np.abs(x) / math.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = t * (
        0.254829592
        + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))
    )
    erf = np.sign(x) * (1.0 - poly * np.exp(-0.5 * x * x))
    return 0.5 * (1.0 + erf)


def build_ground_truth(wr: pd.DataFrame, off: pd.DataFrame) -> pd.DataFrame:
    """Build clean (symbol, interval_mins, condition_id) -> winner ground-truth table."""
    off_df = pd.DataFrame(
        {
            "symbol": "BTC",
            "interval_mins": off["interval_mins"].astype(int),
            "condition_id": off["condition_id"].astype(str),
            "winner": off["winner"].astype(str),
            "resolution_source": "official_csv",
        }
    )
    wr_valid = wr[wr["winner"].isin(["Up", "Down"])][
        ["symbol", "interval_mins", "condition_id", "winner", "resolution_source"]
    ].copy()
    wr_valid["interval_mins"] = wr_valid["interval_mins"].astype(int)
    combined = pd.concat([off_df, wr_valid], ignore_index=True)
    combined["prio"] = combined["resolution_source"].map(GT_PRIORITY).fillna(99).astype(int)

    rows = []
    for (sym, iv, cid), grp in combined.groupby(["symbol", "interval_mins", "condition_id"]):
        min_p = int(grp["prio"].min())
        top = grp[grp["prio"] == min_p]
        winner = str(top["winner"].mode().iloc[0])
        src = str(top["resolution_source"].iloc[0])
        is_official = src in ("official_csv", "onchain_position_closed", "book_bid_override")
        rows.append((sym, int(iv), cid, winner, 1 if winner == "Up" else 0, src, is_official))
    return pd.DataFrame(
        rows,
        columns=[
            "symbol",
            "interval_mins",
            "condition_id",
            "winner",
            "y_up",
            "gt_source",
            "is_official",
        ],
    )


def build_causal_spot_stream(df_spot: pd.DataFrame, col: str) -> pd.DataFrame:
    """Build strictly causal spot stream with multi-horizon returns and EWMA sigma_1s."""
    s = df_spot.sort_values("ts_ms").drop_duplicates("ts_ms").reset_index(drop=True)
    ts = s["ts_ms"].to_numpy(dtype=np.int64)
    px = s[col].to_numpy(dtype=np.float64)
    for sec in (5, 10, 15, 30, 60):
        idx = np.searchsorted(ts, ts - sec * 1000, side="right") - 1
        safe_idx = np.maximum(idx, 0)
        valid = (idx >= 0) & ((ts - ts[safe_idx]) <= (sec + 5) * 1000)
        ret = np.full(len(ts), np.nan, dtype=np.float64)
        ret[valid] = (px[valid] / px[safe_idx[valid]] - 1.0) * 1e4
        s[f"ret_{sec}s"] = ret

    # Causal EWMA realized volatility (10s sampled log returns, halflife ~300 ticks)
    logp = np.log(px)
    idx10 = np.searchsorted(ts, ts - 10_000, side="right") - 1
    safe10 = np.maximum(idx10, 0)
    dt10 = (ts - ts[safe10]) / 1000.0
    v10 = (idx10 >= 0) & (dt10 >= 5.0) & (dt10 <= 20.0)
    var1s = np.full(len(ts), np.nan, dtype=np.float64)
    var1s[v10] = ((logp[v10] - logp[safe10[v10]]) ** 2) / dt10[v10]
    ewm_var = pd.Series(var1s).ewm(halflife=300, min_periods=20).mean().clip(lower=(1e-5) ** 2)
    s["sigma_1s"] = np.sqrt(ewm_var.to_numpy(dtype=np.float64))
    return s


def prepare_markets(
    tape: pd.DataFrame,
    gt: pd.DataFrame,
    intel: pd.DataFrame,
) -> tuple[dict[tuple[str, int], list[dict]], dict[tuple[str, int], dict]]:
    """Build clean, frozen-filtered, strictly causal window arrays for BTC 5m, BTC 15m, ETH 5m."""
    btc_raw = tape[(tape["symbol"] == "BTC") & (tape["btc_mid"] > 10_000)][["ts_ms", "btc_mid"]]
    eth_raw1 = tape[(tape["symbol"] == "ETH") & (tape["btc_mid"] > 500) & (tape["btc_mid"] < 10_000)][
        ["ts_ms", "btc_mid"]
    ].rename(columns={"btc_mid": "eth_mid"})
    eth_raw2 = tape[tape["eth_mid"] > 500][["ts_ms", "eth_mid"]]
    btc_s = build_causal_spot_stream(btc_raw, "btc_mid")
    eth_s = build_causal_spot_stream(pd.concat([eth_raw1, eth_raw2], ignore_index=True), "eth_mid")

    btc5_clob = (
        tape[(tape["symbol"] == "BTC") & (tape["interval_mins"] == 5) & (tape["t_rel"] >= 0)][
            ["ts_ms", "window_start_sec", "up_ask", "dn_ask"]
        ]
        .sort_values("ts_ms")
        .drop_duplicates("ts_ms")
        .rename(columns={"up_ask": "btc5_ua", "dn_ask": "btc5_da", "window_start_sec": "btc5_ws"})
    )

    intel_s = (
        intel[
            ["ts_ms", "spot_ofi_5m", "perp_ofi_5m", "iv_rv60_ratio", "coinbase_prem_bps", "dbasis_5m_bps"]
        ]
        .sort_values("ts_ms")
        .drop_duplicates("ts_ms")
    )

    markets: dict[tuple[str, int], list[dict]] = {}
    meta: dict[tuple[str, int], dict] = {}

    for sym, iv in (("BTC", 5), ("BTC", 15), ("ETH", 5)):
        sub = tape[(tape["symbol"] == sym) & (tape["interval_mins"] == iv) & (tape["t_rel"] >= 0)].copy()
        n_raw_wins = int(sub["condition_id"].nunique())
        # Deduplicate overlapping strategies on same (condition_id, ts_ms), keeping rows with ask_sz
        sub = sub.sort_values(["condition_id", "ts_ms", "up_ask_sz"], na_position="last")
        sub = sub.drop_duplicates(subset=["condition_id", "ts_ms"], keep="first")

        wg = (
            sub.groupby("condition_id")
            .agg(
                n_uniq=("up_ask", "nunique"),
                rng=("up_ask", lambda s: float(s.max() - s.min())),
                ws=("window_start_sec", "first"),
                we=("window_end_sec", "first"),
                n_ticks=("ts_ms", "count"),
            )
            .reset_index()
        )
        n_frozen = int(((wg["n_uniq"] < 3) | (wg["rng"] < 0.04)).sum())
        wg_live = wg[(wg["n_uniq"] >= 3) & (wg["rng"] >= 0.04)].copy()
        wg_gt = (
            wg_live.merge(
                gt[(gt["symbol"] == sym) & (gt["interval_mins"] == iv)],
                on="condition_id",
                how="inner",
            )
            .sort_values("ws")
            .reset_index(drop=True)
        )
        n_tot = len(wg_gt)
        n_tr = int(n_tot * 0.60)
        wg_gt["split"] = ["TRAIN"] * n_tr + ["OOS"] * (n_tot - n_tr)
        wg_gt["day"] = pd.to_datetime(wg_gt["ws"], unit="s", utc=True).dt.strftime("%Y-%m-%d")

        tr_df = wg_gt.iloc[:n_tr]
        oo_df = wg_gt.iloc[n_tr:]
        tr_wall_days = float((tr_df["we"].max() - tr_df["ws"].min()) / 86400.0)
        oo_wall_days = float((oo_df["we"].max() - oo_df["ws"].min()) / 86400.0)
        oo_active_days = float(len(oo_df) * iv / 1440.0)

        meta[(sym, iv)] = {
            "raw_windows": n_raw_wins,
            "frozen_excluded": n_frozen,
            "live_gt_windows": n_tot,
            "train_windows": n_tr,
            "oos_windows": n_tot - n_tr,
            "train_wall_days": tr_wall_days,
            "oos_wall_days": oo_wall_days,
            "oos_active_days": oo_active_days,
            "oos_start_utc": str(pd.to_datetime(oo_df["ws"].min(), unit="s", utc=True)),
            "oos_end_utc": str(pd.to_datetime(oo_df["we"].max(), unit="s", utc=True)),
            "gt_sources": wg_gt["gt_source"].value_counts().to_dict(),
            "official_count": int(wg_gt["is_official"].sum()),
            "up_rate_all": float(wg_gt["y_up"].mean()),
            "up_rate_train": float(tr_df["y_up"].mean()),
            "up_rate_oos": float(oo_df["y_up"].mean()),
        }

        sub = sub.merge(
            wg_gt[["condition_id", "y_up", "split", "day", "gt_source", "is_official"]],
            on="condition_id",
            how="inner",
        )
        sub = sub.sort_values("ts_ms").reset_index(drop=True)
        sub = pd.merge_asof(
            sub,
            btc_s.rename(columns={c: f"btc_{c}" if c != "ts_ms" else c for c in btc_s.columns}),
            on="ts_ms",
            direction="backward",
            tolerance=5000,
        )
        sub = pd.merge_asof(
            sub,
            eth_s.rename(columns={c: f"eth_{c}" if c != "ts_ms" else c for c in eth_s.columns}),
            on="ts_ms",
            direction="backward",
            tolerance=5000,
        )
        sub = pd.merge_asof(sub, intel_s, on="ts_ms", direction="backward", tolerance=60_000)
        if sym == "ETH" and iv == 5:
            sub = pd.merge_asof(sub, btc5_clob, on="ts_ms", direction="backward", tolerance=3000)

        # Causal open_spot (spot at t=0) and open_twap (TWAP over [-60s, 0s])
        sp_st = btc_s if sym == "BTC" else eth_s
        sp_ts = sp_st["ts_ms"].to_numpy(dtype=np.int64)
        sp_px = sp_st["btc_mid" if sym == "BTC" else "eth_mid"].to_numpy(dtype=np.float64)
        open_rows = []
        for _, r in wg_gt.iterrows():
            ws_ms = int(r["ws"]) * 1000
            i0 = int(np.searchsorted(sp_ts, ws_ms, side="right")) - 1
            s0 = float(sp_px[i0]) if (i0 >= 0 and ws_ms - sp_ts[i0] <= 15_000) else np.nan
            j0 = int(np.searchsorted(sp_ts, ws_ms - 60_000, side="left"))
            j1 = int(np.searchsorted(sp_ts, ws_ms, side="right"))
            t0 = float(sp_px[j0:j1].mean()) if j1 > j0 else s0
            open_rows.append((r["condition_id"], s0, t0))
        sub = sub.merge(
            pd.DataFrame(open_rows, columns=["condition_id", "open_spot", "open_twap"]),
            on="condition_id",
            how="left",
        )

        # Causal Black-Scholes fair probabilities (standard, fat-tail 1.35x, TWAP-adjusted)
        dur = iv * 60.0
        tau = np.maximum(1.0, dur - sub["t_rel"].to_numpy(dtype=np.float64))
        eff_tau = np.where(tau >= 60.0, np.maximum(1.0, tau - 40.0), np.maximum(0.25, (tau**3) / (3.0 * 3600.0)))
        spot_col = "btc_btc_mid" if sym == "BTC" else "eth_eth_mid"
        sig_col = "btc_sigma_1s" if sym == "BTC" else "eth_sigma_1s"
        sp_now = sub[spot_col].to_numpy(dtype=np.float64)
        sig = sub[sig_col].to_numpy(dtype=np.float64)

        for col_name, op_col, t_arr, vmult in (
            ("pf_spot_bs", "open_spot", tau, 1.0),
            ("pf_spot_fat", "open_spot", tau, 1.35),
            ("pf_twap_bs", "open_twap", eff_tau, 1.0),
            ("pf_twap_fat", "open_twap", eff_tau, 1.35),
        ):
            op = sub[op_col].to_numpy(dtype=np.float64)
            st = vmult * sig * np.sqrt(t_arr)
            valid = (sp_now > 0) & (op > 0) & (st > 0) & np.isfinite(sp_now) & np.isfinite(op) & np.isfinite(st)
            d2 = np.full(len(sub), np.nan, dtype=np.float64)
            d2[valid] = (np.log(sp_now[valid] / op[valid]) - 0.5 * st[valid] ** 2) / st[valid]
            pf = np.full(len(sub), np.nan, dtype=np.float64)
            pf[valid] = np.clip(vnorm_cdf(d2[valid]), 0.001, 0.999)
            sub[col_name] = pf

        sub = sub.sort_values(["condition_id", "ts_ms"]).reset_index(drop=True)
        wins = []
        for cid, g in sub.groupby("condition_id", sort=False):
            ts = g["ts_ms"].to_numpy(dtype=np.int64)
            ua = g["up_ask"].to_numpy(dtype=np.float64)
            da = g["dn_ask"].to_numpy(dtype=np.float64)
            ub = g["up_bid"].to_numpy(dtype=np.float64)
            db = g["dn_bid"].to_numpy(dtype=np.float64)
            ua_sz = g["up_ask_sz"].to_numpy(dtype=np.float64)
            da_sz = g["dn_ask_sz"].to_numpy(dtype=np.float64)
            ub_sz = g["up_bid_sz"].to_numpy(dtype=np.float64)
            db_sz = g["dn_bid_sz"].to_numpy(dtype=np.float64)

            # Tick-level stale quote detector (seconds since any best bid/ask changed)
            q_chg = np.ones(len(ts), dtype=bool)
            if len(ts) > 1:
                q_chg[1:] = (ua[1:] != ua[:-1]) | (da[1:] != da[:-1]) | (ub[1:] != ub[:-1]) | (db[1:] != db[:-1])
            stale = (ts - np.maximum.accumulate(np.where(q_chg, ts, ts[0]))) / 1000.0

            # Causal running spot rebound from window extreme
            sc = pd.Series(g[spot_col].to_numpy(dtype=np.float64)).ffill().to_numpy(dtype=np.float64)
            run_hi = np.maximum.accumulate(np.where(np.isnan(sc), -1e18, sc))
            run_lo = np.minimum.accumulate(np.where(np.isnan(sc), 1e18, sc))
            reb_up = np.where((run_lo < 1e17) & (sc > 0), (sc / run_lo - 1.0) * 1e4, np.nan)
            reb_dn = np.where((run_hi > -1e17) & (sc > 0), (run_hi / sc - 1.0) * 1e4, np.nan)

            # Order-book imbalance (OBI) without divide-by-zero warnings
            u_tot = ub_sz + ua_sz
            d_tot = db_sz + da_sz
            up_obi = np.full(len(ts), np.nan, dtype=np.float64)
            dn_obi = np.full(len(ts), np.nan, dtype=np.float64)
            u_ok = np.isfinite(u_tot) & (u_tot > 0)
            d_ok = np.isfinite(d_tot) & (d_tot > 0)
            up_obi[u_ok] = (ub_sz[u_ok] - ua_sz[u_ok]) / u_tot[u_ok]
            dn_obi[d_ok] = (db_sz[d_ok] - da_sz[d_ok]) / d_tot[d_ok]

            w = {
                "sym": sym,
                "iv": iv,
                "cid": cid,
                "ws": int(g["window_start_sec"].iloc[0]),
                "we": int(g["window_end_sec"].iloc[0]),
                "split": str(g["split"].iloc[0]),
                "day": str(g["day"].iloc[0]),
                "gt_source": str(g["gt_source"].iloc[0]),
                "is_official": bool(g["is_official"].iloc[0]),
                "y_up": int(g["y_up"].iloc[0]),
                "ts": ts,
                "t_rel": g["t_rel"].to_numpy(dtype=np.float64),
                "stale": stale,
                "ua": ua,
                "da": da,
                "ub": ub,
                "db": db,
                "ua_sz": ua_sz,
                "da_sz": da_sz,
                "up_obi": up_obi,
                "dn_obi": dn_obi,
                "reb_up": reb_up,
                "reb_dn": reb_dn,
                "pf_tape": g["p_fair_up"].to_numpy(dtype=np.float64),
                "pf_spot_bs": g["pf_spot_bs"].to_numpy(dtype=np.float64),
                "pf_spot_fat": g["pf_spot_fat"].to_numpy(dtype=np.float64),
                "pf_twap_bs": g["pf_twap_bs"].to_numpy(dtype=np.float64),
                "pf_twap_fat": g["pf_twap_fat"].to_numpy(dtype=np.float64),
                "btc_r5": g["btc_ret_5s"].to_numpy(dtype=np.float64),
                "btc_r10": g["btc_ret_10s"].to_numpy(dtype=np.float64),
                "btc_r15": g["btc_ret_15s"].to_numpy(dtype=np.float64),
                "btc_r30": g["btc_ret_30s"].to_numpy(dtype=np.float64),
                "btc_r60": g["btc_ret_60s"].to_numpy(dtype=np.float64),
                "eth_r5": g["eth_ret_5s"].to_numpy(dtype=np.float64),
                "eth_r10": g["eth_ret_10s"].to_numpy(dtype=np.float64),
                "eth_r15": g["eth_ret_15s"].to_numpy(dtype=np.float64),
                "eth_r30": g["eth_ret_30s"].to_numpy(dtype=np.float64),
                "eth_r60": g["eth_ret_60s"].to_numpy(dtype=np.float64),
                "perp_ofi": g["perp_ofi_5m"].to_numpy(dtype=np.float64),
                "spot_ofi": g["spot_ofi_5m"].to_numpy(dtype=np.float64),
                "iv_rv": g["iv_rv60_ratio"].to_numpy(dtype=np.float64),
                "cb_prem": g["coinbase_prem_bps"].to_numpy(dtype=np.float64),
            }
            if sym == "ETH" and iv == 5:
                same_w = g["btc5_ws"].to_numpy() == g["window_start_sec"].to_numpy()
                w["btc5_ua"] = np.where(same_w, g["btc5_ua"].to_numpy(dtype=np.float64), np.nan)
                w["btc5_da"] = np.where(same_w, g["btc5_da"].to_numpy(dtype=np.float64), np.nan)
            wins.append(w)
        wins.sort(key=lambda x: x["ws"])
        markets[(sym, iv)] = wins

    return markets, meta


def first_signal(mask_u: np.ndarray, mask_d: np.ndarray) -> tuple[int, bool] | None:
    """Return earliest (index, is_up) where either side triggers."""
    idx = np.flatnonzero(mask_u | mask_d)
    if len(idx) == 0:
        return None
    i = int(idx[0])
    return (i, bool(mask_u[i]))


@dataclass(frozen=True)
class StrategySpec:
    id: str
    market: tuple[str, int]
    family: str
    name: str
    n_params: int
    formula: str
    sig_fn: Callable[[dict], tuple[int, bool] | None]
    exit_mode: str = "hold"
    tp_delta: float = 0.25
    lock_margin: float = 0.20
    scale_dip: float | None = None
    min_fill: float = MIN_FILL_ASK
    max_fill: float = MAX_FILL_ASK


def simulate_strategy(
    wins: list[dict],
    spec: StrategySpec,
    lat_ms: int,
    stake: float = STAKE_FIXED,
) -> list[dict]:
    """Replay strategy chronologically on real CLOB ticks with exact fees, latency, and depth."""
    trades: list[dict] = []
    for w in wins:
        sig = spec.sig_fn(w)
        if sig is None:
            continue
        i, su = sig
        ts = w["ts"]
        asks = w["ua"] if su else w["da"]
        bids = w["ub"] if su else w["db"]
        opp_asks = w["da"] if su else w["ua"]
        szs = w["ua_sz"] if su else w["da_sz"]
        sig_ask = float(asks[i])
        if not (spec.min_fill <= sig_ask <= spec.max_fill):
            continue

        j = i if lat_ms == 0 else int(np.searchsorted(ts, ts[i] + lat_ms))
        if j >= len(ts):
            continue
        fa = float(asks[j])
        fsz = float(szs[j])
        if fa > sig_ask + SLIP_CAP + 1e-9 or fa < spec.min_fill or fa > spec.max_fill:
            continue
        eff_p = fa + float(taker_fee_per_share(fa))
        qty = stake / eff_p
        if not math.isnan(fsz) and fsz < qty:
            continue

        cost = stake
        fees = qty * float(taker_fee_per_share(fa))
        n_legs = 1
        won = w["y_up"] if su else (1 - w["y_up"])

        # Optional 2nd tranche scaling on deeper dip
        if spec.scale_dip is not None and j + 1 < len(ts):
            dip_mask = (
                (asks[j + 1 :] <= fa - spec.scale_dip + 1e-9)
                & (asks[j + 1 :] >= spec.min_fill)
                & (w["stale"][j + 1 :] <= STALE_GUARD_SEC)
            )
            dip_hits = np.flatnonzero(dip_mask)
            if len(dip_hits) > 0:
                k2s = j + 1 + int(dip_hits[0])
                k2f = k2s if lat_ms == 0 else int(np.searchsorted(ts, ts[k2s] + lat_ms))
                if k2f < len(ts):
                    fa2 = float(asks[k2f])
                    fsz2 = float(szs[k2f])
                    if fa2 <= float(asks[k2s]) + SLIP_CAP + 1e-9 and fa2 >= spec.min_fill:
                        q2 = stake / (fa2 + float(taker_fee_per_share(fa2)))
                        if math.isnan(fsz2) or fsz2 >= q2:
                            qty += q2
                            cost += stake
                            fees += q2 * float(taker_fee_per_share(fa2))
                            n_legs = 2

        eff_entry = cost / qty
        pnl = qty * won - cost
        exit_type = "settle"
        exit_ts = w["we"] * 1000

        if spec.exit_mode == "taker_tp" and j + 1 < len(ts):
            hit = np.flatnonzero(bids[j + 1 :] >= eff_entry + spec.tp_delta - 1e-9)
            if len(hit) > 0:
                ks = j + 1 + int(hit[0])
                kf = ks if lat_ms == 0 else int(np.searchsorted(ts, ts[ks] + lat_ms))
                if kf < len(ts) and bids[kf] > 0.01:
                    sb = float(bids[kf])
                    exit_fee = qty * float(taker_fee_per_share(sb))
                    pnl = qty * sb - exit_fee - cost
                    fees += exit_fee
                    exit_type = "taker_tp"
                    exit_ts = int(ts[kf])
        elif spec.exit_mode == "maker_tp" and j + 1 < len(ts):
            target = min(0.98, round(eff_entry + spec.tp_delta, 2))
            # Book-through check: require future bid strictly >= target + 0.01
            hit = np.flatnonzero(bids[j + 1 :] >= target + 0.01 - 1e-9)
            if len(hit) > 0:
                kf = j + 1 + int(hit[0])
                pnl = qty * target - cost
                exit_type = "maker_tp"
                exit_ts = int(ts[kf])
        elif spec.exit_mode == "taker_lock" and j + 1 < len(ts):
            opp_eff = opp_asks[j + 1 :] + taker_fee_per_share(opp_asks[j + 1 :])
            hit = np.flatnonzero(eff_entry + opp_eff <= 1.0 - spec.lock_margin + 1e-9)
            if len(hit) > 0:
                ks = j + 1 + int(hit[0])
                kf = ks if lat_ms == 0 else int(np.searchsorted(ts, ts[ks] + lat_ms))
                if kf < len(ts) and opp_asks[kf] < 0.99:
                    of = float(opp_asks[kf])
                    l2_fee = qty * float(taker_fee_per_share(of))
                    pnl = qty * 1.0 - cost - (qty * of + l2_fee)
                    fees += l2_fee
                    exit_type = "taker_lock"
                    exit_ts = int(ts[kf])
        elif spec.exit_mode == "maker_lock" and j + 1 < len(ts):
            target_opp = round(1.0 - eff_entry - spec.lock_margin, 2)
            if target_opp >= 0.02:
                # Book-through check: require future opp_ask <= target_opp - 0.01
                hit = np.flatnonzero(opp_asks[j + 1 :] <= target_opp - 0.01 + 1e-9)
                if len(hit) > 0:
                    kf = j + 1 + int(hit[0])
                    pnl = qty * 1.0 - cost - qty * target_opp
                    exit_type = "maker_lock"
                    exit_ts = int(ts[kf])

        ev1 = pnl / qty
        trades.append(
            {
                "strat_id": spec.id,
                "sym": w["sym"],
                "iv": w["iv"],
                "cid": w["cid"],
                "ws": w["ws"],
                "we": w["we"],
                "entry_ts": int(ts[j]),
                "exit_ts": exit_ts,
                "t_rel": float(w["t_rel"][j]),
                "split": w["split"],
                "day": w["day"],
                "gt_source": w["gt_source"],
                "is_official": w["is_official"],
                "side": "Up" if su else "Down",
                "sig_ask": sig_ask,
                "fill_ask": fa,
                "has_depth": not math.isnan(fsz),
                "qty": qty,
                "cost": cost,
                "fees": fees,
                "won": int(pnl > 0),
                "settle_won": won,
                "pnl": pnl,
                "ev1": ev1,
                "exit_type": exit_type,
                "n_legs": n_legs,
            }
        )
    return trades


def summarize_trades(
    trades: list[dict],
    wall_days: float,
    init_bankroll: float = 100.0,
    bankroll_frac: float = 0.05,
    max_bet_100: float = 10.0,
) -> dict:
    """Compute fixed-$10 and cash-locked $100-bankroll metrics, Sharpe, Calmar, MaxDD, daily PnL."""
    if not trades:
        return {
            "n": 0,
            "net_pnl": 0.0,
            "usd_per_day_10": 0.0,
            "usd_per_day_100": 0.0,
            "end_eq_100": init_bankroll,
            "skipped_cash_100": 0,
            "roi_pct": 0.0,
            "wr_pct": 0.0,
            "ev1": 0.0,
            "avg_fill": 0.0,
            "sharpe_ann": 0.0,
            "max_dd_10": 0.0,
            "max_dd_100_pct": 0.0,
            "calmar_100": 0.0,
            "by_day": {},
        }

    df = pd.DataFrame(trades).sort_values("entry_ts").reset_index(drop=True)
    n = len(df)
    net_pnl = float(df["pnl"].sum())
    tot_cost = float(df["cost"].sum())
    roi_pct = (net_pnl / tot_cost * 100.0) if tot_cost > 0 else 0.0
    wr_pct = float(df["won"].mean() * 100.0)
    ev1 = float(df["ev1"].mean())
    avg_fill = float(df["fill_ask"].mean())
    usd_per_day_10 = net_pnl / max(wall_days, 1e-6)

    # Fixed-$10 equity curve & MaxDD
    eq10 = np.cumsum(df["pnl"].to_numpy(dtype=np.float64))
    peak10 = np.maximum.accumulate(np.concatenate([[0.0], eq10]))[1:]
    max_dd_10 = float(np.max(peak10 - eq10))

    # Annualized Sharpe from per-trade return scaled by trade frequency (trades/day * 365)
    rets = (df["pnl"] / df["cost"]).to_numpy(dtype=np.float64)
    if n >= 3 and np.std(rets, ddof=1) > 1e-9:
        trades_per_day = n / max(wall_days, 1e-6)
        sharpe_ann = float(np.mean(rets) / np.std(rets, ddof=1) * math.sqrt(trades_per_day * 365.0))
    else:
        sharpe_ann = 0.0

    # Live-realistic $100 bankroll simulation with chronological cash-locking across open windows:
    # Size = 5% of current total equity (capped at $10/trade), funded strictly from free cash.
    free_cash = init_bankroll
    open_pos: list[tuple[int, float, float]] = []  # (exit_ts, locked_cost, payout)
    peak_eq = init_bankroll
    max_dd_pct = 0.0
    skipped_cash = 0

    for row in df.itertuples(index=False):
        now_ts = int(row.entry_ts)
        # Settle all positions that exited on or before now_ts
        still_open = []
        for ex_ts, locked, payout in open_pos:
            if ex_ts <= now_ts:
                free_cash += payout
            else:
                still_open.append((ex_ts, locked, payout))
        open_pos = still_open

        total_eq = free_cash + sum(p[1] for p in open_pos)
        if total_eq > peak_eq:
            peak_eq = total_eq
        dd_pct = (peak_eq - total_eq) / peak_eq if peak_eq > 0 else 0.0
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct

        target_bet = min(max_bet_100, max(2.0, total_eq * bankroll_frac))
        if free_cash < 2.0:
            skipped_cash += 1
            continue
        bet = min(target_bet, free_cash)
        ret = float(row.pnl / row.cost)
        free_cash -= bet
        open_pos.append((int(row.exit_ts), bet, bet * (1.0 + ret)))

    # Settle all remaining open positions
    for _, _, payout in open_pos:
        free_cash += payout
    end_eq = free_cash
    if end_eq > peak_eq:
        peak_eq = end_eq
    final_dd = (peak_eq - end_eq) / peak_eq if peak_eq > 0 else 0.0
    if final_dd > max_dd_pct:
        max_dd_pct = final_dd

    usd_per_day_100 = (end_eq - init_bankroll) / max(wall_days, 1e-6)
    ann_ret_100 = ((end_eq - init_bankroll) / init_bankroll) * (365.0 / max(wall_days, 1e-6))
    calmar_100 = (ann_ret_100 / max_dd_pct) if max_dd_pct > 1e-6 else 0.0

    by_day = {}
    for d, g in df.groupby("day"):
        by_day[str(d)] = {
            "n": int(len(g)),
            "pnl": round(float(g["pnl"].sum()), 2),
            "roi_pct": round(float(g["pnl"].sum() / g["cost"].sum() * 100.0), 1),
            "wr_pct": round(float(g["won"].mean() * 100.0), 1),
            "ev1": round(float(g["ev1"].mean()), 4),
        }

    return {
        "n": n,
        "net_pnl": round(net_pnl, 2),
        "usd_per_day_10": round(usd_per_day_10, 2),
        "usd_per_day_100": round(usd_per_day_100, 2),
        "end_eq_100": round(end_eq, 2),
        "skipped_cash_100": skipped_cash,
        "roi_pct": round(roi_pct, 2),
        "wr_pct": round(wr_pct, 1),
        "ev1": round(ev1, 4),
        "avg_fill": round(avg_fill, 3),
        "sharpe_ann": round(sharpe_ann, 2),
        "max_dd_10": round(max_dd_10, 2),
        "max_dd_100_pct": round(max_dd_pct * 100.0, 2),
        "calmar_100": round(calmar_100, 2),
        "by_day": by_day,
    }


def compute_calibration_tables(markets: dict[tuple[str, int], list[dict]]) -> dict:
    """Compute leak-free fixed-clock calibration curves (ask buckets and p_fair-ask edge buckets)."""
    out = {}
    ask_bins = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
    edge_bins = [-0.25, -0.08, -0.03, 0.0, 0.04, 0.08, 0.12, 0.20, 0.50]

    for (sym, iv), wins in markets.items():
        marks = [30, 90, 150, 210, 260] if iv == 5 else [60, 180, 360, 540, 720, 810]
        rows = []
        for w in wins:
            t = w["t_rel"]
            for m in marks:
                idx = int(np.searchsorted(t, m))
                if idx < len(t) and t[idx] - m <= 10.0 and w["stale"][idx] <= STALE_GUARD_SEC:
                    pf = float(w["pf_spot_fat"][idx])
                    rows.append((w["split"], m, float(w["ua"][idx]), w["y_up"], pf - float(w["ua"][idx])))
                    rows.append((w["split"], m, float(w["da"][idx]), 1 - w["y_up"], (1.0 - pf) - float(w["da"][idx])))
        df = pd.DataFrame(rows, columns=["split", "t_mark", "ask", "won", "edge"])
        df["ev"] = df["won"] - df["ask"] - taker_fee_per_share(df["ask"])

        ask_table = []
        df["ab"] = pd.cut(df["ask"], bins=ask_bins)
        for b, g in df.groupby("ab", observed=True):
            if len(g) < 20:
                continue
            gtr, gte = g[g["split"] == "TRAIN"], g[g["split"] == "OOS"]
            ask_table.append(
                {
                    "bucket": str(b),
                    "n": int(len(g)),
                    "avg_ask": round(float(g["ask"].mean()), 3),
                    "win_pct": round(float(g["won"].mean() * 100.0), 1),
                    "raw_edge": round(float((g["won"] - g["ask"]).mean()), 4),
                    "ev_all": round(float(g["ev"].mean()), 4),
                    "ev_train": round(float(gtr["ev"].mean()), 4) if len(gtr) else None,
                    "ev_oos": round(float(gte["ev"].mean()), 4) if len(gte) else None,
                }
            )

        edge_table = []
        df_e = df.dropna(subset=["edge"]).copy()
        df_e["eb"] = pd.cut(df_e["edge"], bins=edge_bins)
        for b, g in df_e.groupby("eb", observed=True):
            if len(g) < 20:
                continue
            gtr, gte = g[g["split"] == "TRAIN"], g[g["split"] == "OOS"]
            edge_table.append(
                {
                    "bucket": str(b),
                    "n": int(len(g)),
                    "avg_ask": round(float(g["ask"].mean()), 3),
                    "win_pct": round(float(g["won"].mean() * 100.0), 1),
                    "ev_all": round(float(g["ev"].mean()), 4),
                    "ev_train": round(float(gtr["ev"].mean()), 4) if len(gtr) else None,
                    "ev_oos": round(float(gte["ev"].mean()), 4) if len(gte) else None,
                }
            )

        out[f"{sym}_{iv}m"] = {"ask_calibration": ask_table, "edge_calibration": edge_table}
    return out


def build_candidate_strategies() -> list[StrategySpec]:
    """Define clean, low-parameter (<=5 params) candidate strategies across Families A, B, C, D."""
    return [
        # --- Family C: Dynamic Fair-Value Dislocation (BTC 15m & BTC 5m) ---
        StrategySpec(
            id="S1_BTC15M_BS_UDOG",
            market=("BTC", 15),
            family="C: Fair-Value Dislocation",
            name="BTC 15m Spot-BS Dislocation (Underdog <=0.55)",
            n_params=4,
            formula="t in [30,810]s, ask in [0.15,0.55], pf_spot_bs - ask >= 0.08, HOLD",
            sig_fn=lambda w: first_signal(
                (w["stale"] <= STALE_GUARD_SEC) & (w["t_rel"] >= 30) & (w["t_rel"] <= 810)
                & (w["ua"] >= 0.15) & (w["ua"] <= 0.55) & (w["pf_spot_bs"] - w["ua"] >= 0.08),
                (w["stale"] <= STALE_GUARD_SEC) & (w["t_rel"] >= 30) & (w["t_rel"] <= 810)
                & (w["da"] >= 0.15) & (w["da"] <= 0.55) & ((1.0 - w["pf_spot_bs"]) - w["da"] >= 0.08),
            ),
        ),
        StrategySpec(
            id="S2_BTC15M_FATBS_UDOG",
            market=("BTC", 15),
            family="C: Fair-Value Dislocation",
            name="BTC 15m Fat-Tail BS (1.35x vol, ask <=0.55)",
            n_params=5,
            formula="t in [30,810]s, ask in [0.15,0.55], pf_spot_fat(1.35x) - ask >= 0.08, HOLD",
            sig_fn=lambda w: first_signal(
                (w["stale"] <= STALE_GUARD_SEC) & (w["t_rel"] >= 30) & (w["t_rel"] <= 810)
                & (w["ua"] >= 0.15) & (w["ua"] <= 0.55) & (w["pf_spot_fat"] - w["ua"] >= 0.08),
                (w["stale"] <= STALE_GUARD_SEC) & (w["t_rel"] >= 30) & (w["t_rel"] <= 810)
                & (w["da"] >= 0.15) & (w["da"] <= 0.55) & ((1.0 - w["pf_spot_fat"]) - w["da"] >= 0.08),
            ),
        ),
        StrategySpec(
            id="S2S_BTC15M_FATBS_SCALE",
            market=("BTC", 15),
            family="C: Fair-Value Dislocation (2x Scale)",
            name="BTC 15m Fat-Tail BS + 2nd Tranche Dip (-10c)",
            n_params=6,
            formula="S2 entry + 2nd $10 tranche if ask drops <= fill_ask - 0.10, HOLD",
            scale_dip=0.10,
            sig_fn=lambda w: first_signal(
                (w["stale"] <= STALE_GUARD_SEC) & (w["t_rel"] >= 30) & (w["t_rel"] <= 810)
                & (w["ua"] >= 0.15) & (w["ua"] <= 0.55) & (w["pf_spot_fat"] - w["ua"] >= 0.08),
                (w["stale"] <= STALE_GUARD_SEC) & (w["t_rel"] >= 30) & (w["t_rel"] <= 810)
                & (w["da"] >= 0.15) & (w["da"] <= 0.55) & ((1.0 - w["pf_spot_fat"]) - w["da"] >= 0.08),
            ),
        ),
        StrategySpec(
            id="S3_BTC15M_FATBS_ALLPX",
            market=("BTC", 15),
            family="C: Fair-Value Dislocation",
            name="BTC 15m Fat-Tail BS All-Price (0.15-0.85, e>=10c)",
            n_params=5,
            formula="t in [30,810]s, ask in [0.15,0.85], pf_spot_fat(1.35x) - ask >= 0.10, HOLD",
            sig_fn=lambda w: first_signal(
                (w["stale"] <= STALE_GUARD_SEC) & (w["t_rel"] >= 30) & (w["t_rel"] <= 810)
                & (w["ua"] >= 0.15) & (w["ua"] <= 0.85) & (w["pf_spot_fat"] - w["ua"] >= 0.10),
                (w["stale"] <= STALE_GUARD_SEC) & (w["t_rel"] >= 30) & (w["t_rel"] <= 810)
                & (w["da"] >= 0.15) & (w["da"] <= 0.85) & ((1.0 - w["pf_spot_fat"]) - w["da"] >= 0.10),
            ),
        ),
        StrategySpec(
            id="S4_BTC5M_TWAPBS_UDOG",
            market=("BTC", 5),
            family="C: Fair-Value Dislocation",
            name="BTC 5m TWAP-BS Dislocation (ask <=0.50)",
            n_params=4,
            formula="t in [30,265]s, ask in [0.15,0.50], pf_twap_bs - ask >= 0.08, HOLD",
            sig_fn=lambda w: first_signal(
                (w["stale"] <= STALE_GUARD_SEC) & (w["t_rel"] >= 30) & (w["t_rel"] <= 265)
                & (w["ua"] >= 0.15) & (w["ua"] <= 0.50) & (w["pf_twap_bs"] - w["ua"] >= 0.08),
                (w["stale"] <= STALE_GUARD_SEC) & (w["t_rel"] >= 30) & (w["t_rel"] <= 265)
                & (w["da"] >= 0.15) & (w["da"] <= 0.50) & ((1.0 - w["pf_twap_bs"]) - w["da"] >= 0.08),
            ),
        ),
        # --- Family A: Enhanced Convex Reversal (Underdog Bounce) ---
        StrategySpec(
            id="S5_BTC5M_CREV_BOUNCE",
            market=("BTC", 5),
            family="A: Convex Reversal",
            name="BTC 5m Underdog Rebound (reb>=8bp, r10>=3bp)",
            n_params=5,
            formula="t in [40,230]s, ask in [0.15,0.42], reb>=8bp & btc_r10>=3bp, HOLD",
            sig_fn=lambda w: first_signal(
                (w["stale"] <= STALE_GUARD_SEC) & (w["t_rel"] >= 40) & (w["t_rel"] <= 230)
                & (w["ua"] >= 0.15) & (w["ua"] <= 0.42) & (w["reb_up"] >= 8.0) & (w["btc_r10"] >= 3.0),
                (w["stale"] <= STALE_GUARD_SEC) & (w["t_rel"] >= 40) & (w["t_rel"] <= 230)
                & (w["da"] >= 0.15) & (w["da"] <= 0.42) & (w["reb_dn"] >= 8.0) & (w["btc_r10"] <= -3.0),
            ),
        ),
        StrategySpec(
            id="S6_BTC5M_CREV_R30",
            market=("BTC", 5),
            family="A: Convex Reversal",
            name="BTC 5m Underdog 30s Flip (ask<=0.45, r30>=10bp)",
            n_params=4,
            formula="t in [40,220]s, ask in [0.15,0.45], btc_r30>=10bp, HOLD",
            sig_fn=lambda w: first_signal(
                (w["stale"] <= STALE_GUARD_SEC) & (w["t_rel"] >= 40) & (w["t_rel"] <= 220)
                & (w["ua"] >= 0.15) & (w["ua"] <= 0.45) & (w["btc_r30"] >= 10.0),
                (w["stale"] <= STALE_GUARD_SEC) & (w["t_rel"] >= 40) & (w["t_rel"] <= 220)
                & (w["da"] >= 0.15) & (w["da"] <= 0.45) & (w["btc_r30"] <= -10.0),
            ),
        ),
        # --- Family B: Cross-Asset Lead-Lag (ETH <-> BTC) ---
        StrategySpec(
            id="S7_BTC5M_ETH_LEAD",
            market=("BTC", 5),
            family="B: Cross-Asset Lead-Lag",
            name="BTC 5m ETH-BTC Relative Lead (r15 gap>=8bp)",
            n_params=4,
            formula="t in [15,250]s, ask in [0.15,0.60], (eth_r15 - btc_r15)>=8bp, HOLD",
            sig_fn=lambda w: first_signal(
                (w["stale"] <= STALE_GUARD_SEC) & (w["t_rel"] >= 15) & (w["t_rel"] <= 250)
                & (w["ua"] >= 0.15) & (w["ua"] <= 0.60) & ((w["eth_r15"] - w["btc_r15"]) >= 8.0),
                (w["stale"] <= STALE_GUARD_SEC) & (w["t_rel"] >= 15) & (w["t_rel"] <= 250)
                & (w["da"] >= 0.15) & (w["da"] <= 0.60) & ((w["eth_r15"] - w["btc_r15"]) <= -8.0),
            ),
        ),
        StrategySpec(
            id="S8_BTC15M_ETH_LEAD",
            market=("BTC", 15),
            family="B: Cross-Asset Lead-Lag",
            name="BTC 15m ETH-BTC Relative Lead (r30 gap>=10bp)",
            n_params=4,
            formula="t in [60,750]s, ask in [0.15,0.60], (eth_r30 - btc_r30)>=10bp, HOLD",
            sig_fn=lambda w: first_signal(
                (w["stale"] <= STALE_GUARD_SEC) & (w["t_rel"] >= 60) & (w["t_rel"] <= 750)
                & (w["ua"] >= 0.15) & (w["ua"] <= 0.60) & ((w["eth_r30"] - w["btc_r30"]) >= 10.0),
                (w["stale"] <= STALE_GUARD_SEC) & (w["t_rel"] >= 60) & (w["t_rel"] <= 750)
                & (w["da"] >= 0.15) & (w["da"] <= 0.60) & ((w["eth_r30"] - w["btc_r30"]) <= -10.0),
            ),
        ),
        StrategySpec(
            id="S9_ETH5M_BTC_CLOB",
            market=("ETH", 5),
            family="B: Cross-Asset Lead-Lag",
            name="ETH 5m Cross-CLOB Confirm (BTC5m>=0.65, ETH 0.55-0.78)",
            n_params=4,
            formula="t in [10,240]s, btc5_ask>=0.65 & eth5_ask in [0.55,0.78], HOLD",
            sig_fn=lambda w: first_signal(
                (w["stale"] <= STALE_GUARD_SEC) & (w["t_rel"] >= 10) & (w["t_rel"] <= 240)
                & (w["btc5_ua"] >= 0.65) & (w["ua"] >= 0.55) & (w["ua"] <= 0.78),
                (w["stale"] <= STALE_GUARD_SEC) & (w["t_rel"] >= 10) & (w["t_rel"] <= 240)
                & (w["btc5_da"] >= 0.65) & (w["da"] >= 0.55) & (w["da"] <= 0.78),
            ),
        ),
        StrategySpec(
            id="S10_ETH5M_BTC_IMPULSE",
            market=("ETH", 5),
            family="B: Cross-Asset Lead-Lag",
            name="ETH 5m BTC-15s Impulse Lead (btc_r15>=10bp, 0.45-0.80)",
            n_params=4,
            formula="t in [10,220]s, ask in [0.45,0.80], btc_r15>=10bp, HOLD",
            sig_fn=lambda w: first_signal(
                (w["stale"] <= STALE_GUARD_SEC) & (w["t_rel"] >= 10) & (w["t_rel"] <= 220)
                & (w["ua"] >= 0.45) & (w["ua"] <= 0.80) & (w["btc_r15"] >= 10.0),
                (w["stale"] <= STALE_GUARD_SEC) & (w["t_rel"] >= 10) & (w["t_rel"] <= 220)
                & (w["da"] >= 0.45) & (w["da"] <= 0.80) & (w["btc_r15"] <= -10.0),
            ),
        ),
        # --- Family D: Window-Open & Endgame Regimes ---
        StrategySpec(
            id="S11_ETH5M_OPEN_FAV",
            market=("ETH", 5),
            family="D: Open / Endgame",
            name="ETH 5m Open Favorite Continuation (0-15s, 0.55-0.72)",
            n_params=3,
            formula="t in [0,15]s, ask in [0.55,0.72], HOLD",
            sig_fn=lambda w: first_signal(
                (w["stale"] <= STALE_GUARD_SEC) & (w["t_rel"] <= 15) & (w["ua"] >= 0.55) & (w["ua"] <= 0.72),
                (w["stale"] <= STALE_GUARD_SEC) & (w["t_rel"] <= 15) & (w["da"] >= 0.55) & (w["da"] <= 0.72),
            ),
        ),
        StrategySpec(
            id="S12_BTC5M_ENDGAME_UDOG",
            market=("BTC", 5),
            family="D: Open / Endgame",
            name="BTC 5m Endgame Fat-BS Underdog (195-276s, 0.15-0.35)",
            n_params=5,
            formula="t in [195,276]s, ask in [0.15,0.35], pf_spot_fat - ask >= 0.06, HOLD",
            sig_fn=lambda w: first_signal(
                (w["stale"] <= STALE_GUARD_SEC) & (w["t_rel"] >= 195) & (w["t_rel"] <= 276)
                & (w["ua"] >= 0.15) & (w["ua"] <= 0.35) & (w["pf_spot_fat"] - w["ua"] >= 0.06),
                (w["stale"] <= STALE_GUARD_SEC) & (w["t_rel"] >= 195) & (w["t_rel"] <= 276)
                & (w["da"] >= 0.15) & (w["da"] <= 0.35) & ((1.0 - w["pf_spot_fat"]) - w["da"] >= 0.06),
            ),
        ),
    ]


def run_active_exit_ablation(markets: dict, meta: dict, specs: list[StrategySpec]) -> list[dict]:
    """Compare HOLD vs Taker Swing-TP, Maker Book-Through TP, Taker Lock, Maker Book-Through Lock."""
    target_ids = {"S1_BTC15M_BS_UDOG", "S2_BTC15M_FATBS_UDOG", "S5_BTC5M_CREV_BOUNCE", "S11_ETH5M_OPEN_FAV"}
    variants = [
        ("HOLD", "hold", 0.0, 0.0),
        ("TAKER_TP +20c", "taker_tp", 0.20, 0.0),
        ("TAKER_TP +30c", "taker_tp", 0.30, 0.0),
        ("MAKER_TP +25c (book-thru)", "maker_tp", 0.25, 0.0),
        ("TAKER_LOCK +15c", "taker_lock", 0.0, 0.15),
        ("MAKER_LOCK +20c (book-thru)", "maker_lock", 0.0, 0.20),
    ]
    rows = []
    for base in specs:
        if base.id not in target_ids:
            continue
        wins = markets[base.market]
        m = meta[base.market]
        for vname, emode, tp, lm in variants:
            sp = StrategySpec(
                id=f"{base.id}_{vname}",
                market=base.market,
                family=base.family,
                name=f"{base.id} | {vname}",
                n_params=base.n_params,
                formula=base.formula,
                sig_fn=base.sig_fn,
                exit_mode=emode,
                tp_delta=tp,
                lock_margin=lm,
            )
            tr_l15 = simulate_strategy(wins, sp, lat_ms=1500)
            tr_sum = summarize_trades([t for t in tr_l15 if t["split"] == "TRAIN"], m["train_wall_days"])
            oo_sum = summarize_trades([t for t in tr_l15 if t["split"] == "OOS"], m["oos_wall_days"])
            early_exit_pct = (
                sum(1 for t in tr_l15 if t["split"] == "OOS" and t["exit_type"] != "settle")
                / max(1, sum(1 for t in tr_l15 if t["split"] == "OOS"))
                * 100.0
            )
            rows.append(
                {
                    "base_id": base.id,
                    "exit_variant": vname,
                    "tr_pnl": tr_sum["net_pnl"],
                    "tr_roi": tr_sum["roi_pct"],
                    "oos_n": oo_sum["n"],
                    "oos_pnl": oo_sum["net_pnl"],
                    "oos_usd_day": oo_sum["usd_per_day_10"],
                    "oos_roi": oo_sum["roi_pct"],
                    "oos_wr": oo_sum["wr_pct"],
                    "oos_sharpe": oo_sum["sharpe_ann"],
                    "early_exit_pct": round(early_exit_pct, 1),
                }
            )
    return rows


def run_portfolio_simulation(
    all_trades_by_lat: dict[int, dict[str, list[dict]]],
    portfolio_ids: list[str],
    oos_wall_days: float,
    train_wall_days: float,
) -> dict:
    """Combine selected non-overlapping strategies into a unified cash-locked $100 bankroll portfolio."""
    res = {}
    for lat_ms in (0, 500, 1500, 3000):
        tr_all, oo_all = [], []
        for sid in portfolio_ids:
            for t in all_trades_by_lat[lat_ms][sid]:
                (tr_all if t["split"] == "TRAIN" else oo_all).append(t)
        res[f"L{lat_ms}"] = {
            "TRAIN": summarize_trades(tr_all, train_wall_days, init_bankroll=100.0, bankroll_frac=0.05, max_bet_100=10.0),
            "OOS": summarize_trades(oo_all, oos_wall_days, init_bankroll=100.0, bankroll_frac=0.05, max_bet_100=10.0),
        }
    return res


def run_btc15m_plateau_check(markets: dict, meta: dict) -> list[dict]:
    """Verify parameter plateau stability (anti-overfitting check) on BTC 15m Fair-Value Dislocation."""
    wins = markets[("BTC", 15)]
    m = meta[("BTC", 15)]
    rows = []
    for pf_col, label in (("pf_spot_bs", "BS_1.00x"), ("pf_spot_fat", "FatBS_1.35x")):
        for edge_thr in (0.06, 0.08, 0.10, 0.12):
            for ask_cap in (0.45, 0.55, 0.65, 0.85):
                sp = StrategySpec(
                    id=f"P_{label}_{edge_thr}_{ask_cap}",
                    market=("BTC", 15),
                    family="Plateau",
                    name=f"{label} e>={edge_thr:.2f} cap<={ask_cap:.2f}",
                    n_params=4,
                    formula="",
                    sig_fn=lambda w, pf_col=pf_col, edge_thr=edge_thr, ask_cap=ask_cap: first_signal(
                        (w["stale"] <= STALE_GUARD_SEC) & (w["t_rel"] >= 30) & (w["t_rel"] <= 810)
                        & (w["ua"] >= 0.15) & (w["ua"] <= ask_cap) & (w[pf_col] - w["ua"] >= edge_thr),
                        (w["stale"] <= STALE_GUARD_SEC) & (w["t_rel"] >= 30) & (w["t_rel"] <= 810)
                        & (w["da"] >= 0.15) & (w["da"] <= ask_cap) & ((1.0 - w[pf_col]) - w["da"] >= edge_thr),
                    ),
                )
                tr15 = simulate_strategy(wins, sp, lat_ms=1500)
                tr_s = summarize_trades([t for t in tr15 if t["split"] == "TRAIN"], m["train_wall_days"])
                oo_s = summarize_trades([t for t in tr15 if t["split"] == "OOS"], m["oos_wall_days"])
                oo30 = summarize_trades(
                    [t for t in simulate_strategy(wins, sp, lat_ms=3000) if t["split"] == "OOS"],
                    m["oos_wall_days"],
                )
                rows.append(
                    {
                        "model": label,
                        "edge_thr": edge_thr,
                        "ask_cap": ask_cap,
                        "tr_n": tr_s["n"],
                        "tr_roi": tr_s["roi_pct"],
                        "oos_n": oo_s["n"],
                        "oos_pnl": oo_s["net_pnl"],
                        "oos_roi": oo_s["roi_pct"],
                        "oos_wr": oo_s["wr_pct"],
                        "l3000_pnl": oo30["net_pnl"],
                    }
                )
    return rows


def main() -> None:
    t0 = time.time()
    print("=" * 96)
    print("SHORT-HORIZON (BTC 5m, BTC 15m, ETH 5m) ALPHA MINING & REALISTIC CLOB EXECUTION LAB")
    print("=" * 96)

    tape = pd.read_csv(DATA_DIR / "market_tape.csv.gz")
    wr = pd.read_csv(DATA_DIR / "window_results.csv.gz")
    off = pd.read_csv(OFFICIAL_CSV)
    intel = pd.read_csv(DATA_DIR / "intel_snapshots.csv.gz")

    gt = build_ground_truth(wr, off)
    markets, meta = prepare_markets(tape, gt, intel)

    print("\n[1] DATASET & GROUND-TRUTH AUDIT (FROZEN CLOB WINDOWS EXCLUDED)")
    for (sym, iv), m in meta.items():
        print(
            f"  {sym:3s} {iv:2d}m | raw={m['raw_windows']:3d} | frozen_excl={m['frozen_excluded']:2d} "
            f"| live+GT={m['live_gt_windows']:3d} (TR={m['train_windows']:3d}, OOS={m['oos_windows']:3d}) "
            f"| OOS_span={m['oos_wall_days']:.2f}d ({m['oos_start_utc'][:16]} -> {m['oos_end_utc'][:16]}) "
            f"| official/override={m['official_count']:2d} | sources={m['gt_sources']}"
        )

    print("\n[2] STRUCTURAL CALIBRATION (LEAK-FREE FIXED-CLOCK SNAPSHOTS, POST-FEE EV PER $1 SHARE)")
    cal = compute_calibration_tables(markets)
    for mkey, tables in cal.items():
        print(f"\n  --- {mkey} Ask Price Calibration (FLB vs Underdog Convexity) ---")
        print(f"  {'Bucket':12s} {'N':>5s} {'AvgAsk':>7s} {'Win%':>6s} {'RawEdge':>8s} {'EV_All':>8s} {'EV_TR':>8s} {'EV_OOS':>8s}")
        for r in tables["ask_calibration"]:
            print(
                f"  {r['bucket']:12s} {r['n']:5d} {r['avg_ask']:7.3f} {r['win_pct']:5.1f}% "
                f"{r['raw_edge']:+8.4f} {r['ev_all']:+8.4f} {r['ev_train']:+8.4f} {r['ev_oos']:+8.4f}"
            )
        print(f"\n  --- {mkey} Fair-Value Dislocation Calibration (pf_spot_fat - ask) ---")
        print(f"  {'EdgeBucket':14s} {'N':>5s} {'AvgAsk':>7s} {'Win%':>6s} {'EV_All':>8s} {'EV_TR':>8s} {'EV_OOS':>8s}")
        for r in tables["edge_calibration"]:
            print(
                f"  {r['bucket']:14s} {r['n']:5d} {r['avg_ask']:7.3f} {r['win_pct']:5.1f}% "
                f"{r['ev_all']:+8.4f} {r['ev_train']:+8.4f} {r['ev_oos']:+8.4f}"
            )

    # Evaluate all candidate strategies across L0, L500, L1500, L3000
    specs = build_candidate_strategies()
    all_trades_by_lat: dict[int, dict[str, list[dict]]] = {0: {}, 500: {}, 1500: {}, 3000: {}}
    results_table = []

    print("\n[3] CANDIDATE STRATEGY MATRIX ACROSS LATENCIES (L0 / L500 / L1500 / L3000, $10/TRADE & $100 BANKROLL)")
    header = (
        f"{'ID':24s} {'Mkt':6s} {'P':>1s} | {'TR_L1500':>15s} | {'OOS_L0':>9s} {'OOS_L500':>9s} "
        f"{'OOS_L1500':>18s} {'OOS_L3000':>9s} | {'$/d($10)':>8s} {'$/d($100)':>9s} {'WR%':>5s} {'Shrp':>5s} {'DD100%':>6s} {'Ret15/5':>7s}"
    )
    print(header)
    print("-" * len(header))

    for sp in specs:
        wins = markets[sp.market]
        m = meta[sp.market]
        lat_sums = {}
        for lat_ms in (0, 500, 1500, 3000):
            trades = simulate_strategy(wins, sp, lat_ms=lat_ms)
            all_trades_by_lat[lat_ms][sp.id] = trades
            lat_sums[lat_ms] = {
                "TRAIN": summarize_trades([t for t in trades if t["split"] == "TRAIN"], m["train_wall_days"]),
                "OOS": summarize_trades([t for t in trades if t["split"] == "OOS"], m["oos_wall_days"]),
            }

        tr15 = lat_sums[1500]["TRAIN"]
        oo0 = lat_sums[0]["OOS"]
        oo5 = lat_sums[500]["OOS"]
        oo15 = lat_sums[1500]["OOS"]
        oo30 = lat_sums[3000]["OOS"]
        ret_15_5 = (oo15["net_pnl"] / oo5["net_pnl"]) if abs(oo5["net_pnl"]) > 1.0 else np.nan
        ret_30_15 = (oo30["net_pnl"] / oo15["net_pnl"]) if abs(oo15["net_pnl"]) > 1.0 else np.nan

        # Depth-verified OOS subset (ticks where ask_sz was explicitly logged)
        l15_oos_trades = [t for t in all_trades_by_lat[1500][sp.id] if t["split"] == "OOS"]
        depth_ver_pct = (
            sum(1 for t in l15_oos_trades if t["has_depth"]) / max(1, len(l15_oos_trades)) * 100.0
        )

        row = {
            "id": sp.id,
            "market": f"{sp.market[0]}{sp.market[1]}m",
            "family": sp.family,
            "name": sp.name,
            "n_params": sp.n_params,
            "formula": sp.formula,
            "train_l1500": tr15,
            "oos_l0": oo0,
            "oos_l500": oo5,
            "oos_l1500": oo15,
            "oos_l3000": oo30,
            "ret_1500_vs_500": round(ret_15_5, 2) if not math.isnan(ret_15_5) else None,
            "ret_3000_vs_1500": round(ret_30_15, 2) if not math.isnan(ret_30_15) else None,
            "oos_depth_verified_pct": round(depth_ver_pct, 1),
        }
        results_table.append(row)

        tr_str = f"n={tr15['n']:3d} ${tr15['net_pnl']:+6.1f}"
        oo15_str = f"n={oo15['n']:3d} ${oo15['net_pnl']:+6.1f}({oo15['roi_pct']:+4.0f}%)"
        ret_str = f"{ret_15_5:6.2f}x" if not math.isnan(ret_15_5) else "    n/a"
        print(
            f"{sp.id:24s} {row['market']:6s} {sp.n_params:1d} | {tr_str:>15s} | "
            f"${oo0['net_pnl']:+8.1f} ${oo5['net_pnl']:+8.1f} {oo15_str:>18s} ${oo30['net_pnl']:+8.1f} | "
            f"${oo15['usd_per_day_10']:+7.1f} ${oo15['usd_per_day_100']:+8.1f} "
            f"{oo15['wr_pct']:4.1f}% {oo15['sharpe_ann']:+5.1f} {oo15['max_dd_100_pct']:5.1f}% {ret_str:>7s}"
        )

    print("\n[4] PER-UTC-DAY BREAKDOWN AT L1500 ($10/TRADE NORMALIZED, FULL SAMPLE TRAIN+OOS)")
    for row in results_table:
        trades_15 = all_trades_by_lat[1500][row["id"]]
        full_sum = summarize_trades(trades_15, wall_days=3.3)
        day_parts = [f"{d}: n={v['n']:2d} ${v['pnl']:+6.1f} ({v['roi_pct']:+4.0f}%)" for d, v in sorted(full_sum["by_day"].items())]
        print(f"  {row['id']:24s} | " + " | ".join(day_parts))

    print("\n[5] ACTIVE EXIT ABLATION AT L1500 (HOLD vs SWING-TP vs PROFIT-LOCK HEDGE)")
    ablation = run_active_exit_ablation(markets, meta, specs)
    print(f"  {'Base Strategy':22s} {'Exit Mode':28s} | {'TR_PnL':>8s} {'TR_ROI':>7s} | {'OOS_N':>5s} {'OOS_PnL':>8s} {'$/day':>7s} {'OOS_ROI':>8s} {'WR%':>5s} {'Shrp':>6s} {'Early%':>6s}")
    for r in ablation:
        print(
            f"  {r['base_id']:22s} {r['exit_variant']:28s} | ${r['tr_pnl']:+7.1f} {r['tr_roi']:+6.1f}% | "
            f"{r['oos_n']:5d} ${r['oos_pnl']:+7.1f} ${r['oos_usd_day']:+6.1f} {r['oos_roi']:+7.1f}% "
            f"{r['oos_wr']:4.1f}% {r['oos_sharpe']:+6.1f} {r['early_exit_pct']:5.1f}%"
        )

    print("\n[6] BTC 15m FAIR-VALUE DISLOCATION PARAMETER PLATEAU CHECK AT L1500 (ANTI-OVERFIT PROOF)")
    plateau = run_btc15m_plateau_check(markets, meta)
    n_pos_both = sum(1 for r in plateau if r["tr_roi"] > 0 and r["oos_roi"] > 0 and r["l3000_pnl"] > 0)
    print(f"  Grid cells positive in TRAIN L1500 + OOS L1500 + OOS L3000: {n_pos_both}/{len(plateau)} ({n_pos_both/len(plateau)*100:.1f}%)")
    print(f"  {'Model':12s} {'Edge':>5s} {'Cap':>5s} | {'TR_N':>4s} {'TR_ROI':>7s} | {'OOS_N':>5s} {'OOS_PnL':>8s} {'OOS_ROI':>8s} {'WR%':>5s} | {'L3000_PnL':>9s}")
    for r in plateau:
        print(
            f"  {r['model']:12s} {r['edge_thr']:5.2f} {r['ask_cap']:5.2f} | {r['tr_n']:4d} {r['tr_roi']:+6.1f}% | "
            f"{r['oos_n']:5d} ${r['oos_pnl']:+7.1f} {r['oos_roi']:+7.1f}% {r['oos_wr']:4.1f}% | ${r['l3000_pnl']:+8.1f}"
        )

    print("\n[7] MULTI-ENGINE SHORT-HORIZON PORTFOLIO SIMULATION (CASH-LOCKED $100 BANKROLL, 5% FRAC / $10 CAP)")
    # Combine top orthogonal, latency-smooth, Train+OOS-validated engines across all 3 markets:
    #   Portfolio A (SMOOTH_4_ENGINE): S1_BTC15M_BS_UDOG + S12_BTC5M_ENDGAME_UDOG + S11_ETH5M_OPEN_FAV + S9_ETH5M_BTC_CLOB
    #   Portfolio B (MAX_PROFIT_5_ENGINE): S2S_BTC15M_FATBS_SCALE + S4_BTC5M_TWAPBS_UDOG + S12_BTC5M_ENDGAME_UDOG + S11_ETH5M_OPEN_FAV + S9_ETH5M_BTC_CLOB
    port_smooth = ["S1_BTC15M_BS_UDOG", "S12_BTC5M_ENDGAME_UDOG", "S11_ETH5M_OPEN_FAV", "S9_ETH5M_BTC_CLOB"]
    port_max = [
        "S2S_BTC15M_FATBS_SCALE",
        "S4_BTC5M_TWAPBS_UDOG",
        "S12_BTC5M_ENDGAME_UDOG",
        "S11_ETH5M_OPEN_FAV",
        "S9_ETH5M_BTC_CLOB",
    ]
    shared_oos_days = meta[("BTC", 15)]["oos_wall_days"]
    shared_tr_days = meta[("BTC", 15)]["train_wall_days"]

    for pname, pids in (("SMOOTH_4_ENGINE", port_smooth), ("MAX_PROFIT_5_ENGINE", port_max)):
        ps = run_portfolio_simulation(all_trades_by_lat, pids, shared_oos_days, shared_tr_days)
        print(f"\n  === Portfolio: {pname} ({', '.join(pids)}) ===")
        for lk in ("L0", "L500", "L1500", "L3000"):
            tr = ps[lk]["TRAIN"]
            oo = ps[lk]["OOS"]
            print(
                f"    {lk:5s} | TRAIN: n={tr['n']:3d} pnl=${tr['net_pnl']:+7.1f} roi={tr['roi_pct']:+5.1f}% "
                f"| OOS: n={oo['n']:3d} pnl=${oo['net_pnl']:+7.1f} ($10/tr: ${oo['usd_per_day_10']:+6.1f}/d | "
                f"$100 eq->${oo['end_eq_100']:6.1f}, ${oo['usd_per_day_100']:+6.1f}/d) "
                f"roi={oo['roi_pct']:+5.1f}% wr={oo['wr_pct']:4.1f}% shrp={oo['sharpe_ann']:+5.1f} dd100={oo['max_dd_100_pct']:4.1f}% calmar={oo['calmar_100']:+5.1f}"
            )
        oo_days = ps["L1500"]["OOS"]["by_day"]
        tr_days = ps["L1500"]["TRAIN"]["by_day"]
        print("    L1500 Daily (TRAIN): " + " | ".join(f"{d}: n={v['n']} ${v['pnl']:+.1f}" for d, v in sorted(tr_days.items())))
        print("    L1500 Daily (OOS)  : " + " | ".join(f"{d}: n={v['n']} ${v['pnl']:+.1f}" for d, v in sorted(oo_days.items())))

    # Rank top 10 OOS-validated strategies (require positive TRAIN & positive OOS at L1500)
    print("\n[8] TOP CANDIDATE RANKING BY REALIZABLE OOS $/DAY AT L1500 ($10/TRADE NORMALIZED & CASH-LOCKED $100 BANKROLL)")
    ranked = sorted(
        results_table,
        key=lambda r: (r["train_l1500"]["net_pnl"] > 0 and r["oos_l1500"]["net_pnl"] > 0, r["oos_l1500"]["usd_per_day_10"]),
        reverse=True,
    )
    for rank, r in enumerate(ranked[:10], 1):
        oo = r["oos_l1500"]
        tr = r["train_l1500"]
        pass_flag = "PASS" if (tr["net_pnl"] > 0 and oo["net_pnl"] > 0 and r["oos_l3000"]["net_pnl"] > 0) else "WARN"
        print(
            f"  #{rank:2d} [{pass_flag}] {r['id']:24s} ({r['market']}) | OOS L1500: ${oo['usd_per_day_10']:+6.1f}/d ($10) "
            f"| ${oo['usd_per_day_100']:+6.1f}/d ($100->${oo['end_eq_100']:.1f}) | ROI={oo['roi_pct']:+5.1f}% | "
            f"WR={oo['wr_pct']:4.1f}% | Shrp={oo['sharpe_ann']:+5.1f} | DD100={oo['max_dd_100_pct']:4.1f}% | "
            f"TR=${tr['net_pnl']:+6.1f} | L500=${r['oos_l500']['net_pnl']:+6.1f} | L3000=${r['oos_l3000']['net_pnl']:+6.1f} | "
            f"DepthVer={r['oos_depth_verified_pct']:.0f}%"
        )

    print(f"\nCompleted in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
