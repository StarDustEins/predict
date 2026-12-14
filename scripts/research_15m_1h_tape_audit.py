#!/usr/bin/env python3
"""Deep 15m & 1h Data, Live/Paper Forensics & Tape Microstructure Audit.

Audits the full PostgreSQL snapshot ``data/research/pg_snapshot_20261210_1330/``
and ``data/research/convex495_20261209/`` end-to-end.

Usage:
    uv run python scripts/research_15m_1h_tape_audit.py
"""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PG_DIR = Path("data/research/pg_snapshot_20261210_1330")
CONVEX_DIR = Path("data/research/convex495_20261209")
EPOCH = pd.Timestamp("1970-01-01", tz="UTC")
SQRT_2 = math.sqrt(2.0)


def to_ms(series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(series, utc=True, format="mixed")
    return ((dt - EPOCH) // pd.Timedelta("1ms")).astype("int64")


def norm_cdf(x: np.ndarray | float) -> np.ndarray | float:
    if isinstance(x, np.ndarray):
        return 0.5 * (1.0 + np.vectorize(math.erf)(x / SQRT_2))
    return 0.5 * (1.0 + math.erf(x / SQRT_2))


def taker_fee(shares: float, price: float, theta: float) -> float:
    if shares <= 0.0 or theta <= 0.0 or price <= 0.0 or price >= 1.0:
        return 0.0
    return shares * theta * price * (1.0 - price)


def taker_fee_vec(price: np.ndarray, theta: float) -> np.ndarray:
    p = np.clip(price, 0.0, 1.0)
    return np.where((p > 0.0) & (p < 1.0), theta * p * (1.0 - p), 0.0)


def map_strategy_family(strategy_id: str, mode: str, interval_mins: int) -> str:
    sid = (strategy_id or "").strip()
    if not sid or sid == "(empty)":
        if mode == "PAPER" and interval_mins == 15:
            return "convex_ask495"
        return "classic/favorite_mm"
    u = sid.upper()
    if "CREV" in u or "CONVEX" in u:
        return "convex_reversal"
    if "APEX" in u:
        return "apex_alpha"
    if "C1FLB" in u:
        return "pure_poly_c1flb"
    if "PURE" in u:
        return "pure_poly"
    if "RGMM" in u:
        return "regime_mm"
    if "HAR-" in u:
        return "har_mr_1h"
    if "ALM" in u:
        return "almach"
    if "SNIPER" in u:
        return "mtf_sniper"
    if "TWAP" in u:
        return "twap_endgame"
    if "PO2" in u or "PO3" in u or "PREOPEN" in u:
        return "preopen_mr_5m"
    if "CLASSIC" in u or "DEC6AM" in u or u == "POLY-MM-BTC5M":
        return "classic/favorite_mm"
    return f"other({sid})"


def banner(title: str) -> None:
    print("\n" + "=" * 116)
    print(f"  {title}")
    print("=" * 116)


# ---------------------------------------------------------------------------
# Canonical Ground-Truth Resolution Hierarchy
# ---------------------------------------------------------------------------
def build_canonical_winners(
    wr: pd.DataFrame,
    mt: pd.DataFrame,
    off: pd.DataFrame,
) -> tuple[dict[str, tuple[str, str]], pd.DataFrame]:
    """Precedence:
    official.csv > onchain_position_closed > book_bid_override >
    decisive terminal CLOB (>=0.85/<=0.15) > twap_close > book_bid > book_mid.
    """
    mt_late = mt[
        (mt["t_rel"] >= mt["interval_mins"] * 60.0 * 0.80)
        & mt["up_bid"].notna()
        & mt["dn_bid"].notna()
    ].sort_values("ts_ms")
    term = mt_late.groupby("condition_id").last()

    clob_strict: dict[str, tuple[str, str]] = {}
    clob_lean: dict[str, tuple[str, str]] = {}
    for cid, row in term.iterrows():
        c = str(cid)
        if row["up_bid"] >= 0.85 and row["dn_bid"] <= 0.15:
            clob_strict[c] = ("Up", "terminal_clob")
        elif row["dn_bid"] >= 0.85 and row["up_bid"] <= 0.15:
            clob_strict[c] = ("Down", "terminal_clob")
        elif row["up_bid"] >= 0.58 and row["dn_bid"] <= 0.42:
            clob_lean[c] = ("Up", "terminal_clob_lean")
        elif row["dn_bid"] >= 0.58 and row["up_bid"] <= 0.42:
            clob_lean[c] = ("Down", "terminal_clob_lean")

    off_map: dict[str, tuple[str, str]] = {}
    for _, row in off.iterrows():
        if row["winner"] in ("Up", "Down"):
            off_map[str(row["condition_id"])] = (str(row["winner"]), "official_csv")

    onchain_map: dict[str, tuple[str, str]] = {}
    for _, row in wr[wr["resolution_source"] == "onchain_position_closed"].iterrows():
        if row["winner"] in ("Up", "Down"):
            onchain_map[str(row["condition_id"])] = (str(row["winner"]), "onchain_position_closed")

    override_map: dict[str, tuple[str, str]] = {}
    for _, row in wr[wr["resolution_source"] == "book_bid_override"].iterrows():
        if row["winner"] in ("Up", "Down"):
            override_map[str(row["condition_id"])] = (str(row["winner"]), "book_bid_override")

    twap_map: dict[str, tuple[str, str]] = {}
    tw_rows = wr[(wr["resolution_source"] == "twap_close") & wr["winner"].isin(["Up", "Down"])]
    for cid, grp in tw_rows.groupby("condition_id"):
        c = str(cid)
        vc = grp["winner"].value_counts()
        if len(vc) == 1 or vc.iloc[0] > vc.iloc[1]:
            twap_map[c] = (str(vc.index[0]), "twap_close")
        elif c in clob_lean:
            twap_map[c] = (clob_lean[c][0], "twap_tie_clob_lean")

    book_bid_map: dict[str, tuple[str, str]] = {}
    bb_rows = wr[(wr["resolution_source"] == "book_bid") & wr["winner"].isin(["Up", "Down"])]
    for cid, grp in bb_rows.groupby("condition_id"):
        c = str(cid)
        vc = grp["winner"].value_counts()
        if len(vc) == 1 or vc.iloc[0] > vc.iloc[1]:
            book_bid_map[c] = (str(vc.index[0]), "book_bid")
        elif c in clob_lean:
            book_bid_map[c] = (clob_lean[c][0], "book_tie_clob_lean")

    book_mid_map: dict[str, tuple[str, str]] = {}
    bm_rows = wr[(wr["resolution_source"] == "book_mid") & wr["winner"].isin(["Up", "Down"])]
    for cid, grp in bm_rows.groupby("condition_id"):
        c = str(cid)
        vc = grp["winner"].value_counts()
        if len(vc) == 1 or vc.iloc[0] > vc.iloc[1]:
            book_mid_map[c] = (str(vc.index[0]), "book_mid")

    all_cids = set(wr["condition_id"].astype(str)) | set(mt["condition_id"].astype(str)) | set(off_map)
    canon: dict[str, tuple[str, str]] = {}
    for cid in all_cids:
        for m in (off_map, onchain_map, override_map, clob_strict, twap_map, book_bid_map, book_mid_map):
            if cid in m:
                canon[cid] = m[cid]
                break
    return canon, term


def recompute_pnl(df: pd.DataFrame, winner_col: str) -> pd.Series:
    unmerged = np.where(
        df[winner_col] == "Up",
        df["up_shares"],
        np.where(df[winner_col] == "Down", df["dn_shares"], np.nan),
    )
    return df["merged_shares"] + unmerged - df["total_cost"]


def compute_strategy_metrics(g: pd.DataFrame, f_sub: pd.DataFrame) -> dict[str, Any]:
    g = g.sort_values("settled_ts_ms")
    n_obs = len(g)
    trd = g[g["traded"]]
    n_trd = len(trd)

    # Reported wins/losses
    wins_rep = int((trd["net_pnl"] > 1e-6).sum())
    losses_rep = int((trd["net_pnl"] < -1e-6).sum())
    # Canonical wins/losses
    canon_pnl_s = trd["canon_pnl"]
    wins = int((canon_pnl_s > 1e-6).sum())
    losses = int((canon_pnl_s < -1e-6).sum())
    wr_pct = (wins / n_trd * 100.0) if n_trd > 0 else float("nan")

    cost = float(trd["total_cost"].sum())
    fees = float(trd["total_fees"].sum())
    rep_pnl = float(trd["net_pnl"].sum())
    canon_pnl = float(canon_pnl_s.sum())
    rep_roi = (rep_pnl / cost * 100.0) if cost > 0 else float("nan")
    canon_roi = (canon_pnl / cost * 100.0) if cost > 0 else float("nan")

    iv_ms = int(g["interval_mins"].iloc[0]) * 60_000 if n_obs > 0 else 900_000
    span_ms = max(int(g["settled_ts_ms"].max() - g["settled_ts_ms"].min()) + iv_ms, iv_ms)
    span_d = span_ms / 86_400_000.0
    rep_usd_d = rep_pnl / span_d if span_d > 0 else 0.0
    canon_usd_d = canon_pnl / span_d if span_d > 0 else 0.0

    if n_trd > 0:
        cum = canon_pnl_s.cumsum()
        peak = cum.cummax().clip(lower=0.0)
        max_dd = float((peak - cum).max())
        gw = float(canon_pnl_s[canon_pnl_s > 1e-6].sum())
        gl = float(abs(canon_pnl_s[canon_pnl_s < -1e-6].sum()))
        pf = (gw / gl) if gl > 1e-9 else (float("inf") if gw > 0 else 0.0)
    else:
        max_dd = 0.0
        pf = float("nan")

    bld = f_sub[f_sub["intent"] == "BUILD"] if len(f_sub) > 0 else f_sub
    avg_bld_px = float(bld["price"].mean()) if len(bld) > 0 else float("nan")
    avg_px = float(f_sub["price"].mean()) if len(f_sub) > 0 else float("nan")
    wrong_res = int(
        (
            trd["winner"].isin(["Up", "Down"])
            & trd["canon_winner"].isin(["Up", "Down"])
            & (trd["winner"] != trd["canon_winner"])
        ).sum()
    )

    return {
        "obs": n_obs,
        "trd": n_trd,
        "trd%": round(n_trd / n_obs * 100.0, 1) if n_obs > 0 else 0.0,
        "W/L": f"{wins}/{losses}",
        "rep_W/L": f"{wins_rep}/{losses_rep}",
        "wr%": round(wr_pct, 1) if not math.isnan(wr_pct) else float("nan"),
        "avg_entry": round(avg_bld_px, 3) if not math.isnan(avg_bld_px) else float("nan"),
        "avg_fill": round(avg_px, 3) if not math.isnan(avg_px) else float("nan"),
        "cost": round(cost, 2),
        "fees": round(fees, 2),
        "rep_pnl": round(rep_pnl, 2),
        "canon_pnl": round(canon_pnl, 2),
        "rep_roi%": round(rep_roi, 2) if not math.isnan(rep_roi) else float("nan"),
        "canon_roi%": round(canon_roi, 2) if not math.isnan(canon_roi) else float("nan"),
        "span_d": round(span_d, 2),
        "usd_day": round(canon_usd_d, 2),
        "rep_usd_day": round(rep_usd_d, 2),
        "max_dd": round(max_dd, 2),
        "pf": round(pf, 2) if not (math.isnan(pf) or math.isinf(pf)) else pf,
        "wrong_res": wrong_res,
        "t0": str(g["settled_at_utc"].min())[5:16],
        "t1": str(g["settled_at_utc"].max())[5:16],
    }


# ---------------------------------------------------------------------------
# Tape Hygiene & Deduplication
# ---------------------------------------------------------------------------
def inspect_tape_hygiene(mt: pd.DataFrame) -> pd.DataFrame:
    """Compute per-cid and per-stream orderbook hygiene across horizons."""
    rows = []
    targets = [
        ("BTC", 15),
        ("BTC", 60),
        ("ETH", 15),
        ("BTC", 5),
        ("ETH", 5),
        ("BTC", 240),
        ("SOL", 5),
        ("BTC", 1440),
    ]
    for sym, iv in targets:
        sub = mt[(mt["symbol"] == sym) & (mt["interval_mins"] == iv)]
        if len(sub) == 0:
            continue
        iv_sec = iv * 60.0
        in_w = sub[(sub["t_rel"] >= 0.0) & (sub["t_rel"] <= iv_sec)].sort_values("ts_ms")
        grp = (
            in_w.groupby(["condition_id", "strategy_id"])
            .agg(
                n=("ts_ms", "count"),
                n_uniq_up=("up_ask", "nunique"),
                n_uniq_dn=("dn_ask", "nunique"),
                rng_up=("up_ask", lambda s: float(s.max() - s.min())),
                rng_dn=("dn_ask", lambda s: float(s.max() - s.min())),
                max_gap_s=("ts_ms", lambda s: float(s.diff().max() / 1000.0) if len(s) > 1 else 999.0),
                has_sz=("up_ask_sz", lambda s: int(s.notna().sum())),
                has_btc=("btc_mid", lambda s: int(s.notna().sum())),
            )
            .reset_index()
        )
        grp["n_uniq_ask"] = np.maximum(grp["n_uniq_up"], grp["n_uniq_dn"])
        grp["ask_range"] = np.maximum(grp["rng_up"], grp["rng_dn"])
        grp["f_uniq"] = grp["n_uniq_ask"] < 3
        grp["f_rng"] = grp["ask_range"] < 0.04
        grp["dead_book"] = grp["f_uniq"] | grp["f_rng"]
        grp["f_gap20"] = grp["max_gap_s"] > 20.0
        grp["strict_frozen"] = grp["dead_book"] | grp["f_gap20"]

        best = (
            grp.sort_values(
                ["dead_book", "f_gap20", "has_sz", "has_btc", "n"],
                ascending=[True, True, False, False, False],
            )
            .groupby("condition_id")
            .first()
        )
        t0 = pd.to_datetime(sub["ts_ms"].min(), unit="ms", utc=True).strftime("%m-%d %H:%M")
        t1 = pd.to_datetime(sub["ts_ms"].max(), unit="ms", utc=True).strftime("%m-%d %H:%M")
        rows.append(
            {
                "market": f"{sym} {iv}m",
                "raw_rows": len(sub),
                "in_win_rows": len(in_w),
                "raw_cids": int(sub["condition_id"].nunique()),
                "in_win_cids": int(len(best)),
                "span_utc": f"{t0} -> {t1}",
                "clean_strict": int((~best["strict_frozen"]).sum()),
                "frozen_strict": int(best["strict_frozen"].sum()),
                "not_dead_book": int((~best["dead_book"]).sum()),
                "dead_book": int(best["dead_book"].sum()),
                "f_uniq<3": int(best["f_uniq"].sum()),
                "f_rng<0.04": int(best["f_rng"].sum()),
                "f_gap>20s": int(best["f_gap20"].sum()),
                "has_L1_sz_cids": int((best["has_sz"] > 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def build_clean_dedup_tape(
    mt: pd.DataFrame,
    btc_spot: pd.DataFrame,
    canon_map: dict[str, tuple[str, str]],
    sym: str,
    iv: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select best non-dead stream per condition_id, enrich btc_mid, attach canonical winner."""
    iv_sec = iv * 60.0
    sub = mt[(mt["symbol"] == sym) & (mt["interval_mins"] == iv) & (mt["t_rel"] >= 0.0) & (mt["t_rel"] <= iv_sec)].copy()
    sub = sub.sort_values("ts_ms")

    grp = (
        sub.groupby(["condition_id", "strategy_id"])
        .agg(
            n=("ts_ms", "count"),
            n_uniq_up=("up_ask", "nunique"),
            n_uniq_dn=("dn_ask", "nunique"),
            rng_up=("up_ask", lambda s: float(s.max() - s.min())),
            rng_dn=("dn_ask", lambda s: float(s.max() - s.min())),
            max_gap_s=("ts_ms", lambda s: float(s.diff().max() / 1000.0) if len(s) > 1 else 999.0),
            has_sz=("up_ask_sz", lambda s: int(s.notna().sum())),
            has_btc=("btc_mid", lambda s: int(s.notna().sum())),
        )
        .reset_index()
    )
    grp["dead_book"] = (np.maximum(grp["n_uniq_up"], grp["n_uniq_dn"]) < 3) | (
        np.maximum(grp["rng_up"], grp["rng_dn"]) < 0.04
    )
    grp["f_gap20"] = grp["max_gap_s"] > 20.0
    best = (
        grp.sort_values(
            ["dead_book", "f_gap20", "has_sz", "has_btc", "n"],
            ascending=[True, True, False, False, False],
        )
        .groupby("condition_id")
        .first()
        .reset_index()
    )
    best["canon_winner"] = best["condition_id"].map(lambda c: canon_map.get(str(c), (None, "unresolved"))[0])
    best["canon_source"] = best["condition_id"].map(lambda c: canon_map.get(str(c), (None, "unresolved"))[1])

    # Keep best stream per cid
    keep_pairs = set(zip(best["condition_id"], best["strategy_id"]))
    mask = pd.Series(list(zip(sub["condition_id"], sub["strategy_id"])), index=sub.index).isin(keep_pairs)
    dedup = sub[mask].copy()

    # Deduplicate identical ts_ms if any, compute quote_age_s within cid
    dedup = dedup.sort_values(["condition_id", "ts_ms"]).drop_duplicates(["condition_id", "ts_ms"])
    dedup["quote_age_s"] = dedup.groupby("condition_id")["ts_ms"].diff().fillna(0.0) / 1000.0

    # Enrich missing btc_mid from global btc_spot (tolerance 5s)
    dedup_sorted = dedup.sort_values("ts_ms")
    merged_spot = pd.merge_asof(
        dedup_sorted[["ts_ms"]],
        btc_spot[["ts_ms", "btc_mid"]].rename(columns={"btc_mid": "btc_global"}),
        on="ts_ms",
        direction="nearest",
        tolerance=5000,
    )
    dedup_sorted["btc_spot"] = np.where(
        dedup_sorted["btc_mid"].notna(), dedup_sorted["btc_mid"], merged_spot["btc_global"].values
    )

    # Attach metadata
    meta_map = best.set_index("condition_id")[["dead_book", "f_gap20", "canon_winner", "canon_source"]]
    dedup_sorted = dedup_sorted.join(meta_map, on="condition_id")

    # Window summary with window_start_sec
    ws_first = dedup_sorted.groupby("condition_id")["window_start_sec"].first()
    best["window_start_sec"] = best["condition_id"].map(ws_first)
    best = best.sort_values("window_start_sec").reset_index(drop=True)
    return dedup_sorted, best


def sample_fixed_clocks(
    tape: pd.DataFrame,
    meta: pd.DataFrame,
    clocks: list[float],
    exclude_strict_gap: bool = False,
) -> pd.DataFrame:
    """Leak-free fixed-clock sampling across non-dead, canonically resolved windows."""
    valid_meta = meta[(~meta["dead_book"]) & (meta["canon_winner"].isin(["Up", "Down"]))].copy()
    if exclude_strict_gap:
        valid_meta = valid_meta[~valid_meta["f_gap20"]]
    valid_meta = valid_meta.sort_values("window_start_sec").reset_index(drop=True)
    n_win = len(valid_meta)
    split_idx = int(round(0.60 * n_win))
    oos_cids = set(valid_meta.iloc[split_idx:]["condition_id"])

    sub = tape[tape["condition_id"].isin(set(valid_meta["condition_id"]))].copy()
    sub = sub[
        (sub["up_bid"] > 0.0)
        & (sub["up_ask"] < 1.0)
        & (sub["dn_bid"] > 0.0)
        & (sub["dn_ask"] < 1.0)
        & (sub["up_ask"] > sub["up_bid"])
        & (sub["dn_ask"] > sub["dn_bid"])
    ].sort_values(["condition_id", "ts_ms"])

    recs = []
    for cid, grp in sub.groupby("condition_id", sort=False):
        t_arr = grp["t_rel"].to_numpy()
        ts_arr = grp["ts_ms"].to_numpy()
        up_bid = grp["up_bid"].to_numpy()
        up_ask = grp["up_ask"].to_numpy()
        dn_bid = grp["dn_bid"].to_numpy()
        dn_ask = grp["dn_ask"].to_numpy()
        up_sz = grp["up_ask_sz"].to_numpy()
        dn_sz = grp["dn_ask_sz"].to_numpy()
        btc_s = grp["btc_spot"].to_numpy()
        spot_open = grp["spot_open"].to_numpy()
        ws = float(grp["window_start_sec"].iloc[0])
        winner = str(grp["canon_winner"].iloc[0])
        is_oos = cid in oos_cids

        idxs = np.searchsorted(t_arr, clocks, side="right") - 1
        for c_t, idx in zip(clocks, idxs):
            if idx < 0:
                continue
            age_s = c_t - float(t_arr[idx])
            if age_s > 20.0:
                continue
            # Also check quote gap right before idx
            if idx > 0 and (ts_arr[idx] - ts_arr[idx - 1]) > 20_000 and age_s > 5.0:
                continue
            recs.append(
                {
                    "condition_id": cid,
                    "window_start_sec": ws,
                    "is_oos": is_oos,
                    "clock_t": c_t,
                    "t_rel": float(t_arr[idx]),
                    "ts_ms": int(ts_arr[idx]),
                    "winner": winner,
                    "up_bid": float(up_bid[idx]),
                    "up_ask": float(up_ask[idx]),
                    "dn_bid": float(dn_bid[idx]),
                    "dn_ask": float(dn_ask[idx]),
                    "up_ask_sz": float(up_sz[idx]) if not np.isnan(up_sz[idx]) else np.nan,
                    "dn_ask_sz": float(dn_sz[idx]) if not np.isnan(dn_sz[idx]) else np.nan,
                    "btc_spot": float(btc_s[idx]) if not np.isnan(btc_s[idx]) else np.nan,
                    "spot_open": float(spot_open[idx]) if not np.isnan(spot_open[idx]) else np.nan,
                }
            )
    return pd.DataFrame(recs)


def stack_sides(df: pd.DataFrame, theta: float) -> pd.DataFrame:
    """Stack Up and Down quotes symmetrically into side-level observations."""
    up = pd.DataFrame(
        {
            "condition_id": df["condition_id"],
            "window_start_sec": df["window_start_sec"],
            "is_oos": df["is_oos"],
            "clock_t": df["clock_t"],
            "t_rel": df["t_rel"],
            "ts_ms": df["ts_ms"],
            "side": "Up",
            "ask": df["up_ask"],
            "bid": df["up_bid"],
            "spread": df["up_ask"] - df["up_bid"],
            "ask_sz": df["up_ask_sz"],
            "won": (df["winner"] == "Up").astype(float),
        }
    )
    dn = pd.DataFrame(
        {
            "condition_id": df["condition_id"],
            "window_start_sec": df["window_start_sec"],
            "is_oos": df["is_oos"],
            "clock_t": df["clock_t"],
            "t_rel": df["t_rel"],
            "ts_ms": df["ts_ms"],
            "side": "Down",
            "ask": df["dn_ask"],
            "bid": df["dn_bid"],
            "spread": df["dn_ask"] - df["dn_bid"],
            "ask_sz": df["dn_ask_sz"],
            "won": (df["winner"] == "Down").astype(float),
        }
    )
    s = pd.concat([up, dn], ignore_index=True)
    s["fee"] = taker_fee_vec(s["ask"].to_numpy(), theta)
    s["ev_taker"] = s["won"] - s["ask"] - s["fee"]
    s["ev_maker"] = s["won"] - s["ask"]
    return s


def summarize_ev_group(g: pd.DataFrame) -> dict[str, Any]:
    n = len(g)
    if n == 0:
        return {"n": 0}
    tr = g[~g["is_oos"]]
    oos = g[g["is_oos"]]
    avg_ask = float(g["ask"].mean())
    avg_fee = float(g["fee"].mean())
    ev = float(g["ev_taker"].mean())
    roi = ev / (avg_ask + avg_fee) * 100.0 if (avg_ask + avg_fee) > 0 else float("nan")
    return {
        "n": n,
        "win%": round(float(g["won"].mean()) * 100.0, 2),
        "avg_ask": round(avg_ask, 4),
        "ev_taker": round(ev, 4),
        "ev_maker": round(float(g["ev_maker"].mean()), 4),
        "roi%": round(roi, 2),
        "n_tr": len(tr),
        "ev_tr": round(float(tr["ev_taker"].mean()), 4) if len(tr) else float("nan"),
        "n_oos": len(oos),
        "ev_oos": round(float(oos["ev_taker"].mean()), 4) if len(oos) else float("nan"),
    }


def main() -> None:
    pd.set_option("display.max_rows", 200)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.width", 240)

    # ------------------------------------------------------------------
    # Load all datasets
    # ------------------------------------------------------------------
    wr = pd.read_csv(PG_DIR / "window_results.csv.gz")
    fills = pd.read_csv(PG_DIR / "fills.csv.gz")
    oe = pd.read_csv(PG_DIR / "order_events.csv.gz")
    intel = pd.read_csv(PG_DIR / "intel_snapshots.csv.gz")
    dep = pd.read_csv(PG_DIR / "strategy_config_deployments.csv.gz")
    risk = pd.read_csv(PG_DIR / "strategy_risk_state.csv.gz")
    mt = pd.read_csv(
        PG_DIR / "market_tape.csv.gz",
        usecols=[
            "ts_ms",
            "strategy_id",
            "symbol",
            "interval_mins",
            "condition_id",
            "window_start_sec",
            "window_end_sec",
            "t_rel",
            "btc_mid",
            "eth_mid",
            "spot_open",
            "up_bid",
            "up_ask",
            "dn_bid",
            "dn_ask",
            "up_ask_sz",
            "dn_ask_sz",
            "p_fair_up",
            "sigma_1m_bps",
        ],
    )
    off = pd.read_csv(CONVEX_DIR / "official.csv")
    klines_raw = json.loads((CONVEX_DIR / "BTCUSDT_1m.json").read_text())
    sq_conn = sqlite3.connect(CONVEX_DIR / "convex_tape.sqlite3")
    sq_mt_n = sq_conn.execute("SELECT COUNT(*), COUNT(DISTINCT condition_id) FROM market_tape").fetchone()
    sq_oe_n = sq_conn.execute("SELECT COUNT(*) FROM order_events").fetchone()[0]
    sq_wr_n = sq_conn.execute("SELECT COUNT(*) FROM window_results").fetchone()[0]
    sq_conn.close()

    wr["strategy_id"] = wr["strategy_id"].fillna("(empty)").astype(str)
    fills["strategy_id"] = fills["strategy_id"].fillna("(empty)").astype(str)
    oe["strategy_id"] = oe["strategy_id"].fillna("(empty)").astype(str)
    mt["strategy_id"] = mt["strategy_id"].fillna("(empty)").astype(str)

    wr["settled_ts_ms"] = to_ms(wr["settled_at_utc"])
    fills["ts_ms"] = to_ms(fills["ts_utc"])
    wr["traded"] = (wr["total_cost"] > 0) | ((wr["maker_fills"] + wr["taker_fills"]) > 0)
    wr["family"] = [
        map_strategy_family(s, m, int(iv))
        for s, m, iv in zip(wr["strategy_id"], wr["mode"], wr["interval_mins"])
    ]
    fills["family"] = [
        map_strategy_family(s, m, int(iv))
        for s, m, iv in zip(fills["strategy_id"], fills["mode"], fills["interval_mins"])
    ]

    canon_map, term_clob = build_canonical_winners(wr, mt, off)
    wr["canon_winner"] = wr["condition_id"].map(lambda c: canon_map.get(str(c), (None, "unresolved"))[0])
    wr["canon_source"] = wr["condition_id"].map(lambda c: canon_map.get(str(c), (None, "unresolved"))[1])
    wr["canon_pnl"] = np.where(
        wr["traded"],
        np.where(wr["canon_winner"].isin(["Up", "Down"]), recompute_pnl(wr, "canon_winner"), wr["net_pnl"]),
        0.0,
    )

    # Global BTC spot series (all BTC tape ticks + BTCUSDT_1m closes as fallback)
    btc_tape_spot = (
        mt[(mt["symbol"] == "BTC") & mt["btc_mid"].notna()][["ts_ms", "btc_mid"]]
        .sort_values("ts_ms")
        .drop_duplicates("ts_ms")
    )
    kl_df = pd.DataFrame(
        [
            {"ts_ms": int(r[6]), "btc_mid": float(r[4])}  # close_ms, close
            for r in klines_raw
        ]
    )
    btc_spot = (
        pd.concat([btc_tape_spot, kl_df], ignore_index=True)
        .sort_values("ts_ms")
        .drop_duplicates("ts_ms")
        .reset_index(drop=True)
    )

    # ==================================================================
    # SECTION 1: DATASET INVENTORY, HYGIENE & CANONICAL GROUND TRUTH
    # ==================================================================
    banner("SECTION 1A: COMPLETE DATASET INVENTORY (pg_snapshot_20261210_1330 + convex495_20261209)")
    print(f"window_results            : {len(wr):>7,} rows | {wr['settled_at_utc'].min()} -> {wr['settled_at_utc'].max()}")
    print(f"fills                     : {len(fills):>7,} rows | {fills['ts_utc'].min()} -> {fills['ts_utc'].max()}")
    print(f"order_events              : {len(oe):>7,} rows | ts_bj {oe['ts_bj'].min()} -> {oe['ts_bj'].max()}")
    print(f"intel_snapshots           : {len(intel):>7,} rows | ts_bj {intel['ts_bj'].min()} -> {intel['ts_bj'].max()}")
    print(f"market_tape               : {len(mt):>7,} rows | {mt['condition_id'].nunique():,} unique cids | {pd.to_datetime(mt['ts_ms'].min(), unit='ms', utc=True)} -> {pd.to_datetime(mt['ts_ms'].max(), unit='ms', utc=True)}")
    print(f"strategy_deployments      : {len(dep):>7,} rows")
    print(f"strategy_risk_state       : {len(risk):>7,} rows")
    print(f"convex495 official.csv    : {len(off):>7,} rows (15m BTC) | {off['resolved_at_utc'].min()} -> {off['resolved_at_utc'].max()}")
    print(f"convex_tape.sqlite3       : {sq_mt_n[0]:>7,} tape rows ({sq_mt_n[1]} cids), {sq_oe_n} order_events, {sq_wr_n} window_results (100% subset of pg_snapshot)")
    print(f"BTCUSDT_1m.json           : {len(klines_raw):>7,} bars | {pd.to_datetime(klines_raw[0][0], unit='ms', utc=True)} -> {pd.to_datetime(klines_raw[-1][0], unit='ms', utc=True)}")

    banner("SECTION 1B: MARKET_TAPE HYGIENE BY HORIZON (CLEAN vs FROZEN)")
    hyg = inspect_tape_hygiene(mt)
    print(hyg.to_string(index=False))

    banner("SECTION 1C: CANONICAL GROUND-TRUTH RESOLUTION TABLE & MISGRADED 15m/1h AUDIT")
    for sym, iv in [("BTC", 15), ("BTC", 60), ("ETH", 15)]:
        tape_cids = set(mt[(mt["symbol"] == sym) & (mt["interval_mins"] == iv)]["condition_id"].unique())
        wr_cids = set(wr[(wr["symbol"] == sym) & (wr["interval_mins"] == iv)]["condition_id"].unique())
        all_c = tape_cids | wr_cids
        t_src = pd.Series([canon_map.get(c, (None, "unresolved"))[1] for c in tape_cids]).value_counts().to_dict()
        a_src = pd.Series([canon_map.get(c, (None, "unresolved"))[1] for c in all_c]).value_counts().to_dict()
        print(f"{sym} {iv}m -> tape cids={len(tape_cids)}: {t_src}")
        print(f"{sym} {iv}m -> all (tape|wr) cids={len(all_c)}: {a_src}")

    # Cross-source agreement check
    off_d = {str(r["condition_id"]): r["winner"] for _, r in off.iterrows()}
    onc_d = {str(r["condition_id"]): r["winner"] for _, r in wr[wr["resolution_source"] == "onchain_position_closed"].iterrows() if r["winner"] in ("Up", "Down")}
    ovr_d = {str(r["condition_id"]): r["winner"] for _, r in wr[wr["resolution_source"] == "book_bid_override"].iterrows() if r["winner"] in ("Up", "Down")}
    clob_d = {}
    for cid, row in term_clob.iterrows():
        if row["up_bid"] >= 0.85 and row["dn_bid"] <= 0.15:
            clob_d[str(cid)] = "Up"
        elif row["dn_bid"] >= 0.85 and row["up_bid"] <= 0.15:
            clob_d[str(cid)] = "Down"
    print("\nHigh-authority source cross-agreement:")
    for n1, m1 in [("official_csv", off_d), ("onchain", onc_d), ("override", ovr_d)]:
        for n2, m2 in [("terminal_clob", clob_d), ("onchain", onc_d)]:
            if n1 == n2:
                continue
            common = set(m1) & set(m2)
            dis = sum(1 for c in common if m1[c] != m2[c])
            print(f"  {n1:14s} vs {n2:14s}: {len(common)-dis}/{len(common)} agree ({dis} disagree)")

    # Misgraded 15m and 1h rows in window_results
    wr_15_60 = wr[wr["interval_mins"].isin([15, 60])].copy()
    mis_all = wr_15_60[
        wr_15_60["winner"].isin(["Up", "Down"])
        & wr_15_60["canon_winner"].isin(["Up", "Down"])
        & (wr_15_60["winner"] != wr_15_60["canon_winner"])
    ].copy()
    mis_trd = mis_all[mis_all["traded"]].copy()
    mis_trd["pnl_inflation"] = mis_trd["net_pnl"] - mis_trd["canon_pnl"]
    print(f"\n15m & 1h window_results total rows={len(wr_15_60)}, misgraded rows={len(mis_all)} ({len(mis_all)/len(wr_15_60)*100:.2f}%), traded misgraded={len(mis_trd)}:")
    print(mis_all.groupby(["interval_mins", "symbol", "resolution_source", "canon_source"]).size().to_string())
    if len(mis_trd) > 0:
        print("\nTraded misgraded 15m & 1h rows:")
        print(
            mis_trd[
                [
                    "settled_at_utc",
                    "interval_mins",
                    "strategy_id",
                    "mode",
                    "condition_id",
                    "side_traded",
                    "winner",
                    "canon_winner",
                    "resolution_source",
                    "canon_source",
                    "total_cost",
                    "net_pnl",
                    "canon_pnl",
                    "pnl_inflation",
                ]
            ].to_string(index=False)
        )

    # ==================================================================
    # SECTION 2: FULL PERFORMANCE AUDIT OF ALL 15m & 1h STRATEGIES
    # ==================================================================
    banner("SECTION 2A: ALL 15m & 1h STRATEGIES PERFORMANCE LEADERBOARD (LIVE & PAPER)")
    s_rows = []
    for (iv, sym, sid, fam, mode), grp in wr[wr["interval_mins"].isin([15, 60])].groupby(
        ["interval_mins", "symbol", "strategy_id", "family", "mode"]
    ):
        f_sub = fills[
            (fills["interval_mins"] == iv)
            & (fills["symbol"] == sym)
            & (fills["strategy_id"] == sid)
            & (fills["mode"] == mode)
        ]
        m = compute_strategy_metrics(grp, f_sub)
        disp_sid = "CONVEX-15M-ASK495" if (sid == "(empty)" and mode == "PAPER" and iv == 15) else sid
        s_rows.append({"iv": int(iv), "sym": sym, "strategy_id": disp_sid, "family": fam, "mode": mode, **m})
    df_s = pd.DataFrame(s_rows).sort_values(["iv", "mode", "canon_pnl"], ascending=[True, True, False])
    print(
        df_s[
            [
                "iv",
                "sym",
                "mode",
                "strategy_id",
                "family",
                "obs",
                "trd",
                "trd%",
                "W/L",
                "wr%",
                "avg_entry",
                "cost",
                "fees",
                "rep_pnl",
                "canon_pnl",
                "canon_roi%",
                "usd_day",
                "max_dd",
                "pf",
                "wrong_res",
                "t0",
                "t1",
            ]
        ].to_string(index=False)
    )

    # Also summarize 5m & 4h context briefly
    banner("SECTION 2B: AUXILIARY 5m & 240m FAMILY SUMMARY (CONTEXT)")
    aux_rows = []
    for (iv, sym, fam, mode), grp in wr[~wr["interval_mins"].isin([15, 60])].groupby(
        ["interval_mins", "symbol", "family", "mode"]
    ):
        f_sub = fills[
            (fills["interval_mins"] == iv)
            & (fills["symbol"] == sym)
            & (fills["family"] == fam)
            & (fills["mode"] == mode)
        ]
        m = compute_strategy_metrics(grp, f_sub)
        aux_rows.append({"iv": int(iv), "sym": sym, "family": fam, "mode": mode, **m})
    df_aux = pd.DataFrame(aux_rows).sort_values(["iv", "mode", "canon_pnl"], ascending=[True, True, False])
    print(
        df_aux[
            ["iv", "sym", "mode", "family", "obs", "trd", "trd%", "W/L", "wr%", "cost", "rep_pnl", "canon_pnl", "canon_roi%", "usd_day"]
        ].to_string(index=False)
    )

    # Order events & Missed Alpha Audit
    banner("SECTION 2C: 15m & 1h EXECUTION FUNNEL, LATENCY & FAK MISSED ALPHA (order_events + market_tape)")
    oe15_60 = oe[oe["interval_mins"].isin([15, 60])].copy()
    fun_rows = []
    for (iv, sid), g in oe15_60.groupby(["interval_mins", "strategy_id"]):
        vc = g["event_type"].value_counts().to_dict()
        sub_m = int(vc.get("SUBMIT_MAKER", 0))
        sub_t = int(vc.get("SUBMIT_TAKER", 0))
        acc = int(vc.get("ACCEPTED", 0))
        fld = int(vc.get("FILLED", 0))
        rej = int(vc.get("REJECTED", 0))
        can = int(vc.get("CANCELED", 0))
        lat_acc = g.loc[g["event_type"] == "ACCEPTED", "latency_ms"].dropna()
        lat_fld = g.loc[g["event_type"] == "FILLED", "latency_ms"].dropna()
        lat_rej = g.loc[g["event_type"] == "REJECTED", "latency_ms"].dropna()
        fun_rows.append(
            {
                "iv": int(iv),
                "strategy_id": sid,
                "SUBMIT_M": sub_m,
                "SUBMIT_T": sub_t,
                "ACCEPTED": acc,
                "FILLED": fld,
                "REJECTED": rej,
                "CANCELED": can,
                "FAK_Rej%": round(rej / sub_t * 100.0, 1) if sub_t > 0 else float("nan"),
                "acc_p50": round(float(lat_acc.median()), 1) if len(lat_acc) else float("nan"),
                "fld_p50": round(float(lat_fld.median()), 1) if len(lat_fld) else float("nan"),
                "rej_p50": round(float(lat_rej.median()), 1) if len(lat_rej) else float("nan"),
            }
        )
    print(pd.DataFrame(fun_rows).to_string(index=False))

    # Missed alpha: match REJECTED vs FILLED SUBMIT_TAKER (BUILD)
    st_bld = oe15_60[(oe15_60["event_type"] == "SUBMIT_TAKER") & (oe15_60["intent"] == "BUILD")].copy()
    res_oe = oe15_60[oe15_60["event_type"].isin(["FILLED", "REJECTED"])].sort_values("ts_ms")
    res_map = res_oe.groupby("order_id").last()[["event_type", "latency_ms", "reason"]].to_dict("index")
    st_bld["status"] = st_bld["order_id"].map(lambda o: res_map.get(o, {}).get("event_type", "UNKNOWN"))
    st_bld["res_lat_ms"] = st_bld["order_id"].map(lambda o: res_map.get(o, {}).get("latency_ms", np.nan))
    st_bld["canon_winner"] = st_bld["condition_id"].map(lambda c: canon_map.get(str(c), (None, "none"))[0])
    st_bld["won"] = np.where(
        st_bld["canon_winner"].isin(["Up", "Down"]),
        (st_bld["outcome"] == st_bld["canon_winner"]).astype(float),
        np.nan,
    )
    st_bld["sub_ask"] = np.where(st_bld["outcome"] == "Up", st_bld["up_ask"], st_bld["dn_ask"])

    # Look forward +0.5s, +1.5s, +3.0s, +5.0s in market_tape for same condition_id
    mt_cid_groups = {
        str(cid): grp.sort_values("ts_ms")
        for cid, grp in mt[mt["interval_mins"].isin([15, 60])][
            ["condition_id", "ts_ms", "up_ask", "dn_ask"]
        ].groupby("condition_id")
    }
    for d_ms, lbl in [(500, "d05s"), (1500, "d15s"), (3000, "d30s"), (5000, "d50s")]:
        drifts = []
        for _, r in st_bld.iterrows():
            cid = str(r["condition_id"])
            g = mt_cid_groups.get(cid)
            if g is None or len(g) == 0 or pd.isna(r["sub_ask"]):
                drifts.append(np.nan)
                continue
            ts_arr = g["ts_ms"].to_numpy()
            idx = int(np.searchsorted(ts_arr, int(r["ts_ms"]) + d_ms, side="left"))
            if idx >= len(ts_arr) or (ts_arr[idx] - int(r["ts_ms"])) > d_ms + 5000:
                drifts.append(np.nan)
                continue
            fut_ask = float(g["up_ask"].iloc[idx]) if r["outcome"] == "Up" else float(g["dn_ask"].iloc[idx])
            drifts.append(fut_ask - float(r["sub_ask"]))
        st_bld[lbl] = drifts

    print("\nSUBMIT_TAKER (BUILD) FILLED vs REJECTED — Canonical WR & Post-Submit Ask Drift:")
    ma_rows = []
    for (iv, sid, status), g in st_bld[st_bld["status"].isin(["FILLED", "REJECTED"])].groupby(
        ["interval_mins", "strategy_id", "status"]
    ):
        wr_c = float(g["won"].mean() * 100.0) if g["won"].notna().any() else float("nan")
        avg_ask = float(g["sub_ask"].mean())
        edge = (wr_c / 100.0 - avg_ask) * 100.0 if not math.isnan(wr_c) else float("nan")
        ma_rows.append(
            {
                "iv": int(iv),
                "strategy_id": sid,
                "status": status,
                "orders": len(g),
                "uniq_cids": int(g["condition_id"].nunique()),
                "canon_wr%": round(wr_c, 1),
                "avg_sub_ask": round(avg_ask, 3),
                "avg_limit": round(float(g["price"].mean()), 3),
                "edge_pp": round(edge, 1),
                "drift+0.5s": round(float(g["d05s"].mean()), 4),
                "drift+1.5s": round(float(g["d15s"].mean()), 4),
                "drift+3.0s": round(float(g["d30s"].mean()), 4),
                "drift+5.0s": round(float(g["d50s"].mean()), 4),
            }
        )
    print(pd.DataFrame(ma_rows).to_string(index=False))

    # Time-split & failure diagnosis for CREV15M, ASK495, APEX15M, PURE15M, C1FLB15M
    banner("SECTION 2D: 15m STRATEGY REGIME SPLIT & FAILURE DIAGNOSIS")
    for label, mask in [
        ("CREV15M LIVE Dec 9 (<= Dec 10 00:00)", (wr["strategy_id"] == "POLY-LIVE-CREV15M") & (wr["mode"] == "LIVE") & (wr["settled_at_utc"] < "2026-12-10T00:00:00")),
        ("CREV15M LIVE Dec 10 (>= 00:00 -> 06:30 demotion)", (wr["strategy_id"] == "POLY-LIVE-CREV15M") & (wr["mode"] == "LIVE") & (wr["settled_at_utc"] >= "2026-12-10T00:00:00")),
        ("CREV15M PAPER (Dec 9 16:30 -> Dec 10 13:15)", (wr["strategy_id"] == "POLY-LIVE-CREV15M") & (wr["mode"] == "PAPER")),
        ("CONVEX-ASK495 PAPER Dec 9 (<= Dec 10 00:00)", (wr["strategy_id"] == "(empty)") & (wr["mode"] == "PAPER") & (wr["interval_mins"] == 15) & (wr["settled_at_utc"] < "2026-12-10T00:00:00")),
        ("CONVEX-ASK495 PAPER Dec 10 (>= 00:00 -> 13:15)", (wr["strategy_id"] == "(empty)") & (wr["mode"] == "PAPER") & (wr["interval_mins"] == 15) & (wr["settled_at_utc"] >= "2026-12-10T00:00:00")),
        ("APEX-BTC15M + APEX15M PAPER", wr["strategy_id"].isin(["POLY-PAPER-APEX-BTC15M", "POLY-PAPER-APEX15M"])),
        ("PURE-BTC15M LIVE", (wr["strategy_id"] == "POLY-PURE-BTC15M") & (wr["mode"] == "LIVE")),
        ("PURE-BTC15M PAPER", (wr["strategy_id"] == "POLY-PURE-BTC15M") & (wr["mode"] == "PAPER")),
        ("C1FLB15M PAPER", wr["strategy_id"] == "POLY-PAPER-C1FLB15M"),
    ]:
        g = wr[mask]
        trd = g[g["traded"]]
        w = int((trd["canon_pnl"] > 1e-6).sum())
        l = int((trd["canon_pnl"] < -1e-6).sum())
        c = float(trd["total_cost"].sum())
        p = float(trd["canon_pnl"].sum())
        roi = p / c * 100.0 if c > 0 else 0.0
        print(f"  {label:52s} | obs={len(g):3d} trd={len(trd):2d} ({len(trd)/max(len(g),1)*100:4.1f}%) | {w:2d}W/{l:2d}L ({w/max(len(trd),1)*100:5.1f}%) | cost=${c:6.2f} | canon_pnl=${p:+7.2f} ({roi:+6.1f}%)")

    # ==================================================================
    # SECTION 3: BTC 15m & BTC 1h TAPE CALIBRATION & MICROSTRUCTURE ATLAS
    # ==================================================================
    banner("SECTION 3: PREPARING CLEAN DEDUPLICATED BTC 15m & BTC 1h TAPES")
    tape15, meta15 = build_clean_dedup_tape(mt, btc_spot, canon_map, "BTC", 15)
    tape60, meta60 = build_clean_dedup_tape(mt, btc_spot, canon_map, "BTC", 60)

    valid15 = meta15[(~meta15["dead_book"]) & (meta15["canon_winner"].isin(["Up", "Down"]))].sort_values("window_start_sec").reset_index(drop=True)
    valid60 = meta60[(~meta60["dead_book"]) & (meta60["canon_winner"].isin(["Up", "Down"]))].sort_values("window_start_sec").reset_index(drop=True)
    s15 = int(round(0.60 * len(valid15)))
    s60 = int(round(0.60 * len(valid60)))
    print(f"BTC 15m clean+resolved windows: {len(valid15)} (Train={s15} [{pd.to_datetime(valid15.iloc[0]['window_start_sec'], unit='s', utc=True).strftime('%m-%d %H:%M')} -> {pd.to_datetime(valid15.iloc[s15-1]['window_start_sec'], unit='s', utc=True).strftime('%m-%d %H:%M')}], OOS={len(valid15)-s15} [{pd.to_datetime(valid15.iloc[s15]['window_start_sec'], unit='s', utc=True).strftime('%m-%d %H:%M')} -> {pd.to_datetime(valid15.iloc[-1]['window_start_sec'], unit='s', utc=True).strftime('%m-%d %H:%M')}])")
    print(f"BTC 60m clean+resolved windows: {len(valid60)} (Train={s60}, OOS={len(valid60)-s60})")

    # Up base rate in resolved windows
    up_rate_15 = (valid15["canon_winner"] == "Up").mean() * 100.0
    up_rate_15_tr = (valid15.iloc[:s15]["canon_winner"] == "Up").mean() * 100.0
    up_rate_15_oos = (valid15.iloc[s15:]["canon_winner"] == "Up").mean() * 100.0
    up_rate_60 = (valid60["canon_winner"] == "Up").mean() * 100.0
    print(f"Base Up Win Rate -> BTC 15m: {up_rate_15:.2f}% (TR={up_rate_15_tr:.2f}%, OOS={up_rate_15_oos:.2f}%) | BTC 60m: {up_rate_60:.2f}%")

    clocks_15 = [15.0 + 30.0 * k for k in range(30)]  # 15, 45, ..., 885
    clocks_60 = [60.0 + 120.0 * k for k in range(30)]  # 60, 180, ..., 3540

    fc15 = sample_fixed_clocks(tape15, meta15, clocks_15, exclude_strict_gap=False)
    fc15_strict = sample_fixed_clocks(tape15, meta15, clocks_15, exclude_strict_gap=True)
    fc60 = sample_fixed_clocks(tape60, meta60, clocks_60, exclude_strict_gap=False)

    st15 = stack_sides(fc15, theta=0.05)
    st15_strict = stack_sides(fc15_strict, theta=0.05)
    st60 = stack_sides(fc60, theta=0.01)

    # 3.1 Ask Price Bucket Calibration
    banner("SECTION 3.1: FIXED-CLOCK ASK PRICE BUCKET CALIBRATION (BTC 15m theta=0.05 vs BTC 1h theta=0.01)")
    ask_bins = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.96]
    ask_labels = [
        "0.10-0.20",
        "0.20-0.30",
        "0.30-0.40",
        "0.40-0.50",
        "0.50-0.60",
        "0.60-0.70",
        "0.70-0.80",
        "0.80-0.90",
        "0.90-0.96",
    ]
    st15["ask_bkt"] = pd.cut(st15["ask"], bins=ask_bins, labels=ask_labels, right=False)
    st15_strict["ask_bkt"] = pd.cut(st15_strict["ask"], bins=ask_bins, labels=ask_labels, right=False)
    st60["ask_bkt"] = pd.cut(st60["ask"], bins=ask_bins, labels=ask_labels, right=False)

    cal_rows = []
    for bkt in ask_labels:
        m15 = summarize_ev_group(st15[st15["ask_bkt"] == bkt])
        m15s = summarize_ev_group(st15_strict[st15_strict["ask_bkt"] == bkt])
        m60 = summarize_ev_group(st60[st60["ask_bkt"] == bkt])
        cal_rows.append(
            {
                "ask_bucket": bkt,
                "15m_N": m15["n"],
                "15m_Win%": m15.get("win%"),
                "15m_Ask": m15.get("avg_ask"),
                "15m_EV": m15.get("ev_taker"),
                "15m_TR_EV": m15.get("ev_tr"),
                "15m_OOS_EV": m15.get("ev_oos"),
                "15m_Strict_EV": m15s.get("ev_taker"),
                "1h_N": m60["n"],
                "1h_Win%": m60.get("win%"),
                "1h_Ask": m60.get("avg_ask"),
                "1h_EV": m60.get("ev_taker"),
                "1h_TR_EV": m60.get("ev_tr"),
                "1h_OOS_EV": m60.get("ev_oos"),
            }
        )
    print(pd.DataFrame(cal_rows).to_string(index=False))

    # 3.2 Time-in-Window (t_rel) x Ask Price Band
    banner("SECTION 3.2: BTC 15m TIME-IN-WINDOW (t_rel) x ASK PRICE BAND SURFACE")
    t_bins_15 = [0, 60, 180, 360, 540, 720, 840, 900]
    t_labels_15 = ["0-60s", "60-180s", "180-360s", "360-540s", "540-720s", "720-840s", "840-900s"]
    band_bins = [0.05, 0.45, 0.60, 0.80, 0.92]
    band_labels = ["Udog(<0.45)", "Mid(0.45-0.60)", "Fav(0.60-0.80)", "HvyFav(0.80-0.92)"]

    st15["t_bkt"] = pd.cut(st15["clock_t"], bins=t_bins_15, labels=t_labels_15, right=False)
    st15["band"] = pd.cut(st15["ask"], bins=band_bins, labels=band_labels, right=False)
    surf_rows = []
    sweet_spots = []
    for tb in t_labels_15:
        for bd in band_labels:
            g = st15[(st15["t_bkt"] == tb) & (st15["band"] == bd)]
            m = summarize_ev_group(g)
            row = {"t_rel": tb, "band": bd, **m}
            surf_rows.append(row)
            if m["n"] >= 30 and m["win%"] >= 55.0 and m["ev_taker"] > 0:
                sweet_spots.append(row)
    print(pd.DataFrame(surf_rows).to_string(index=False))

    print("\nSweet spots on BTC 15m (N>=30, Win% >= 55% AND Post-Fee EV > 0):")
    if sweet_spots:
        print(pd.DataFrame(sweet_spots).sort_values("ev_taker", ascending=False).to_string(index=False))
    else:
        print("  (none in coarse bands — checking finer 0.05-0.10 bands below!)")

    # Also check 0.90-0.96 and 0.45-0.92 finer grid by t_rel >= 360s to be 100% thorough
    print("\nFiner 15m check for Late / High-WR bands (ask in [0.55-0.70, 0.70-0.80, 0.80-0.90, 0.90-0.96] by t_rel >= 360s):")
    fine_rows = []
    for tb in ["0-360s", "360-540s", "540-720s", "720-840s", "840-900s"]:
        if tb == "0-360s":
            sub_t = st15[st15["clock_t"] < 360]
        else:
            sub_t = st15[st15["t_bkt"] == tb]
        for lo, hi, lbl in [(0.15, 0.45, "0.15-0.45"), (0.45, 0.55, "0.45-0.55"), (0.55, 0.70, "0.55-0.70"), (0.70, 0.80, "0.70-0.80"), (0.80, 0.90, "0.80-0.90"), (0.90, 0.96, "0.90-0.96")]:
            g = sub_t[(sub_t["ask"] >= lo) & (sub_t["ask"] < hi)]
            m = summarize_ev_group(g)
            fine_rows.append({"t_rel": tb, "ask_band": lbl, **m})
    print(pd.DataFrame(fine_rows).to_string(index=False))

    # Equivalent BTC 1h t_rel x Ask Band
    print("\nBTC 1h Time-in-Window x Ask Band (theta=0.01):")
    t_bins_60 = [0, 600, 1800, 2700, 3300, 3600]
    t_labels_60 = ["0-10m", "10-30m", "30-45m", "45-55m", "55-60m"]
    st60["t_bkt"] = pd.cut(st60["clock_t"], bins=t_bins_60, labels=t_labels_60, right=False)
    st60["band"] = pd.cut(st60["ask"], bins=band_bins, labels=band_labels, right=False)
    surf60 = []
    for tb in t_labels_60:
        for bd in band_labels:
            g = st60[(st60["t_bkt"] == tb) & (st60["band"] == bd)]
            m = summarize_ev_group(g)
            surf60.append({"t_rel": tb, "band": bd, **m})
    print(pd.DataFrame(surf60).to_string(index=False))

    # 3.3 Side Skew (Up vs Down)
    banner("SECTION 3.3: UP vs DOWN SIDE MISPRICING SKEW (BTC 15m & BTC 1h)")
    skew_rows = []
    for mkt_name, sdf in [("BTC 15m", st15), ("BTC 1h", st60)]:
        for bd_lbl, lo, hi in [
            ("ALL(0.05-0.96)", 0.05, 0.96),
            ("Udog(<0.45)", 0.05, 0.45),
            ("Mid(0.45-0.60)", 0.45, 0.60),
            ("Fav(0.60-0.80)", 0.60, 0.80),
            ("Hvy(0.80-0.92)", 0.80, 0.92),
        ]:
            sub_b = sdf[(sdf["ask"] >= lo) & (sdf["ask"] < hi)]
            mu = summarize_ev_group(sub_b[sub_b["side"] == "Up"])
            md = summarize_ev_group(sub_b[sub_b["side"] == "Down"])
            skew_rows.append(
                {
                    "market": mkt_name,
                    "band": bd_lbl,
                    "Up_N": mu["n"],
                    "Up_Win%": mu.get("win%"),
                    "Up_Ask": mu.get("avg_ask"),
                    "Up_EV": mu.get("ev_taker"),
                    "Up_OOS_EV": mu.get("ev_oos"),
                    "Dn_N": md["n"],
                    "Dn_Win%": md.get("win%"),
                    "Dn_Ask": md.get("avg_ask"),
                    "Dn_EV": md.get("ev_taker"),
                    "Dn_OOS_EV": md.get("ev_oos"),
                    "Up_minus_Dn_EV": round((mu.get("ev_taker", 0) or 0) - (md.get("ev_taker", 0) or 0), 4),
                }
            )
    print(pd.DataFrame(skew_rows).to_string(index=False))

    # 3.4 L1 Depth & Spread
    banner("SECTION 3.4: L1 DEPTH (SHARES & USD) & SPREAD DISTRIBUTION ACROSS PRICE BANDS")
    dep_rows = []
    for mkt_name, sdf in [("BTC 15m", st15), ("BTC 1h", st60)]:
        sdf_sz = sdf[sdf["ask_sz"].notna() & (sdf["ask_sz"] > 0)].copy()
        sdf_sz["usd_sz"] = sdf_sz["ask_sz"] * sdf_sz["ask"]
        for bd_lbl, lo, hi in [
            ("0.10-0.25", 0.10, 0.25),
            ("0.25-0.45", 0.25, 0.45),
            ("0.45-0.60", 0.45, 0.60),
            ("0.60-0.80", 0.60, 0.80),
            ("0.80-0.92", 0.80, 0.92),
            ("0.92-0.96", 0.92, 0.96),
        ]:
            g = sdf_sz[(sdf_sz["ask"] >= lo) & (sdf_sz["ask"] < hi)]
            if len(g) == 0:
                continue
            dep_rows.append(
                {
                    "market": mkt_name,
                    "band": bd_lbl,
                    "n_ticks": len(g),
                    "spr_p50": round(float(g["spread"].median()), 3),
                    "spr_p75": round(float(g["spread"].quantile(0.75)), 3),
                    "spr_p90": round(float(g["spread"].quantile(0.90)), 3),
                    "sh_p25": round(float(g["ask_sz"].quantile(0.25)), 1),
                    "sh_p50": round(float(g["ask_sz"].median()), 1),
                    "sh_p75": round(float(g["ask_sz"].quantile(0.75)), 1),
                    "usd_p25": round(float(g["usd_sz"].quantile(0.25)), 1),
                    "usd_p50": round(float(g["usd_sz"].median()), 1),
                    "usd_p75": round(float(g["usd_sz"].quantile(0.75)), 1),
                }
            )
    print(pd.DataFrame(dep_rows).to_string(index=False))

    # 3.5 Post-Signal Ask Drift (+0.5s, +1.5s, +3.0s)
    banner("SECTION 3.5: POST-SIGNAL ASK DRIFT (+0.5s, +1.5s, +3.0s) BY PRICE BAND x t_rel & SIGNAL TYPE")
    # Build fast forward lookup on raw clean tape15 (for fixed clocks fc15)
    t15_by_cid = {
        str(cid): grp.sort_values("ts_ms")
        for cid, grp in tape15[tape15["condition_id"].isin(set(valid15["condition_id"]))].groupby("condition_id")
    }
    # Compute 10s prior ask change & future ask at +500, +1500, +3000ms for fc15 rows
    drift_recs = []
    for _, r in fc15.iterrows():
        cid = str(r["condition_id"])
        g = t15_by_cid.get(cid)
        if g is None:
            continue
        ts_arr = g["ts_ms"].to_numpy()
        ua = g["up_ask"].to_numpy()
        da = g["dn_ask"].to_numpy()
        t0 = int(r["ts_ms"])
        # past 10s
        i_prev = int(np.searchsorted(ts_arr, t0 - 10_000, side="right")) - 1
        prev_ua = float(ua[i_prev]) if i_prev >= 0 else np.nan
        prev_da = float(da[i_prev]) if i_prev >= 0 else np.nan
        fut = {}
        for d_ms in (500, 1500, 3000):
            idx = int(np.searchsorted(ts_arr, t0 + d_ms, side="left"))
            if idx < len(ts_arr) and (ts_arr[idx] - t0) <= d_ms + 5000:
                fut[d_ms] = (float(ua[idx]), float(da[idx]))
            else:
                fut[d_ms] = (np.nan, np.nan)
        for side_idx, side in enumerate(["Up", "Down"]):
            ask_now = float(r["up_ask"]) if side == "Up" else float(r["dn_ask"])
            prev_ask = prev_ua if side == "Up" else prev_da
            won = 1.0 if r["winner"] == side else 0.0
            drift_recs.append(
                {
                    "clock_t": r["clock_t"],
                    "side": side,
                    "ask": ask_now,
                    "won": won,
                    "prior_10s_chg": ask_now - prev_ask if not np.isnan(prev_ask) else np.nan,
                    "d05": fut[500][side_idx] - ask_now if not np.isnan(fut[500][side_idx]) else np.nan,
                    "d15": fut[1500][side_idx] - ask_now if not np.isnan(fut[1500][side_idx]) else np.nan,
                    "d30": fut[3000][side_idx] - ask_now if not np.isnan(fut[3000][side_idx]) else np.nan,
                    "ask_30": fut[3000][side_idx],
                }
            )
    dr_df = pd.DataFrame(drift_recs)
    dr_df["band"] = pd.cut(dr_df["ask"], bins=[0.05, 0.45, 0.60, 0.80, 0.96], labels=["Udog(<0.45)", "Mid(0.45-0.60)", "Fav(0.60-0.80)", "Hvy(0.80-0.96)"], right=False)
    dr_df["t_grp"] = pd.cut(dr_df["clock_t"], bins=[0, 180, 540, 900], labels=["Early(0-180s)", "Mid(180-540s)", "Late(540-900s)"], right=False)

    print("A) Unconditional Post-Signal Ask Drift by Price Band x t_rel (BTC 15m, values in cents):")
    dr_rows = []
    for bd in ["Udog(<0.45)", "Mid(0.45-0.60)", "Fav(0.60-0.80)", "Hvy(0.80-0.96)"]:
        for tg in ["Early(0-180s)", "Mid(180-540s)", "Late(540-900s)"]:
            g = dr_df[(dr_df["band"] == bd) & (dr_df["t_grp"] == tg)].dropna(subset=["d05", "d15", "d30"])
            if len(g) == 0:
                continue
            fee0 = taker_fee_vec(g["ask"].to_numpy(), 0.05)
            fee3 = taker_fee_vec(g["ask_30"].to_numpy(), 0.05)
            ev0 = float((g["won"] - g["ask"] - fee0).mean())
            ev3 = float((g["won"] - g["ask_30"] - fee3).mean())
            dr_rows.append(
                {
                    "band": bd,
                    "t_grp": tg,
                    "n": len(g),
                    "mean_d05c": round(float(g["d05"].mean() * 100), 3),
                    "mean_d15c": round(float(g["d15"].mean() * 100), 3),
                    "mean_d30c": round(float(g["d30"].mean() * 100), 3),
                    "p_jump2c_15s%": round(float((g["d15"] >= 0.02).mean() * 100), 2),
                    "p_drop2c_15s%": round(float((g["d15"] <= -0.02).mean() * 100), 2),
                    "EV_t0": round(ev0, 4),
                    "EV_t3s": round(ev3, 4),
                }
            )
    print(pd.DataFrame(dr_rows).to_string(index=False))

    print("\nB) Conditional on Prior 10s Ask Move (Dip <= -2c vs Flat |chg| < 2c vs Surge >= +2c):")
    cond_rows = []
    for bd in ["Udog(<0.45)", "Mid(0.45-0.60)", "Fav(0.60-0.80)", "Hvy(0.80-0.96)"]:
        for c_lbl, c_mask in [
            ("Dip(<= -2c)", dr_df["prior_10s_chg"] <= -0.02),
            ("Flat(|chg|<2c)", dr_df["prior_10s_chg"].abs() < 0.02),
            ("Surge(>= +2c)", dr_df["prior_10s_chg"] >= 0.02),
        ]:
            g = dr_df[(dr_df["band"] == bd) & c_mask].dropna(subset=["d05", "d15", "d30"])
            if len(g) < 10:
                continue
            fee0 = taker_fee_vec(g["ask"].to_numpy(), 0.05)
            fee3 = taker_fee_vec(g["ask_30"].to_numpy(), 0.05)
            cond_rows.append(
                {
                    "band": bd,
                    "regime": c_lbl,
                    "n": len(g),
                    "win%": round(float(g["won"].mean() * 100), 1),
                    "d05c": round(float(g["d05"].mean() * 100), 3),
                    "d15c": round(float(g["d15"].mean() * 100), 3),
                    "d30c": round(float(g["d30"].mean() * 100), 3),
                    "p_up2c_15s%": round(float((g["d15"] >= 0.02).mean() * 100), 1),
                    "EV_t0": round(float((g["won"] - g["ask"] - fee0).mean()), 4),
                    "EV_t3s": round(float((g["won"] - g["ask_30"] - fee3).mean()), 4),
                }
            )
    print(pd.DataFrame(cond_rows).to_string(index=False))

    # ==================================================================
    # SECTION 4: CROSS-HORIZON 1h <-> 15m & 5m <-> 15m + ETH 15m
    # ==================================================================
    banner("SECTION 4A: CROSS-HORIZON PARENT 1h <-> CHILD 15m STRUCTURAL ANALYSIS")
    # Build causal 10s-sampled btc_spot realized vol (sigma_1s)
    btc_10s = btc_spot.copy()
    btc_10s["sec10"] = (btc_10s["ts_ms"] // 10_000) * 10_000
    btc_10s = btc_10s.groupby("sec10")["btc_mid"].last().reset_index().sort_values("sec10")
    btc_10s["dt_s"] = btc_10s["sec10"].diff() / 1000.0
    btc_10s["logret"] = np.log(btc_10s["btc_mid"] / btc_10s["btc_mid"].shift(1))
    # 60m rolling variance per second where dt_s <= 30s
    valid_lr = np.where((btc_10s["dt_s"] > 0) & (btc_10s["dt_s"] <= 30), (btc_10s["logret"] ** 2) / btc_10s["dt_s"], np.nan)
    btc_10s["var_per_s"] = pd.Series(valid_lr).ewm(halflife=180, min_periods=30).mean()
    btc_10s["sigma_1s"] = np.sqrt(btc_10s["var_per_s"]).fillna(0.00018)  # fallback ~14bp/sqrt(min)
    spot_ts = btc_10s["sec10"].to_numpy()
    spot_px = btc_10s["btc_mid"].to_numpy()
    spot_sig = btc_10s["sigma_1s"].to_numpy()

    def lookup_spot(ts_ms: int) -> tuple[float, float]:
        idx = int(np.searchsorted(spot_ts, ts_ms, side="right")) - 1
        if idx < 0 or (ts_ms - spot_ts[idx]) > 60_000:
            return float("nan"), float("nan")
        return float(spot_px[idx]), float(spot_sig[idx])

    def lookup_twap_60s(end_ms: int) -> float:
        i0 = int(np.searchsorted(spot_ts, end_ms - 60_000, side="left"))
        i1 = int(np.searchsorted(spot_ts, end_ms, side="right"))
        if i1 <= i0:
            return float("nan")
        return float(np.mean(spot_px[i0:i1]))

    # Parent 1h CLOB lookup by parent_1h_start
    tape60_by_ws = {
        int(ws): grp.sort_values("ts_ms")
        for ws, grp in tape60.groupby("window_start_sec")
    }
    # Concurrent 5m CLOB lookup by 5m window_start_sec
    tape5_btc = mt[(mt["symbol"] == "BTC") & (mt["interval_mins"] == 5) & (mt["t_rel"] >= 0) & (mt["t_rel"] <= 300)].copy()
    tape5_by_ws = {
        int(ws): grp.sort_values("ts_ms").drop_duplicates("ts_ms")
        for ws, grp in tape5_btc.groupby("window_start_sec")
    }

    # Build rich 15m fixed-clock rows with 1h & 5m cross-horizon features
    xh_rows = []
    for _, r in fc15.iterrows():
        ws15 = int(r["window_start_sec"])
        p1h_ws = (ws15 // 3600) * 3600
        quarter = int((ws15 - p1h_ws) // 900) + 1  # 1, 2, 3, 4
        t_ms = int(r["ts_ms"])
        tau_15 = max(1.0, (ws15 + 900) - t_ms / 1000.0)
        tau_1h = max(1.0, (p1h_ws + 3600) - t_ms / 1000.0)

        s_now, sig_1s = lookup_spot(t_ms)
        s_open_15 = lookup_twap_60s(ws15 * 1000)
        s_prev_15 = lookup_twap_60s((ws15 - 900) * 1000)
        s_open_1h, _ = lookup_spot(p1h_ws * 1000)
        s_prev_60s, _ = lookup_spot(t_ms - 60_000)
        s_15_start, _ = lookup_spot(ws15 * 1000)
        s_5m_300, _ = lookup_spot((ws15 + 300) * 1000)
        s_5m_600, _ = lookup_spot((ws15 + 600) * 1000)

        ret_1h_bps = (s_now - s_open_1h) / s_open_1h * 10_000.0 if (not np.isnan(s_now) and not np.isnan(s_open_1h) and s_open_1h > 0) else np.nan
        ret_15_bps = (s_now - s_open_15) / s_open_15 * 10_000.0 if (not np.isnan(s_now) and not np.isnan(s_open_15) and s_open_15 > 0) else np.nan
        prior_15m_bps = (s_open_15 - s_prev_15) / s_prev_15 * 10_000.0 if (not np.isnan(s_open_15) and not np.isnan(s_prev_15) and s_prev_15 > 0) else np.nan
        prior_60s_bps = (s_now - s_prev_60s) / s_prev_60s * 10_000.0 if (not np.isnan(s_now) and not np.isnan(s_prev_60s) and s_prev_60s > 0) else np.nan
        sub1_5m_bps = (s_5m_300 - s_15_start) / s_15_start * 10_000.0 if (not np.isnan(s_5m_300) and not np.isnan(s_15_start) and s_15_start > 0) else np.nan
        sub2_5m_bps = (s_5m_600 - s_5m_300) / s_5m_300 * 10_000.0 if (not np.isnan(s_5m_600) and not np.isnan(s_5m_300) and s_5m_300 > 0) else np.nan

        # Causal BS fair prob for 1h and 15m
        if not np.isnan(ret_1h_bps) and not np.isnan(sig_1s) and sig_1s > 0:
            vol_1h = sig_1s * math.sqrt(tau_1h)
            d2_1h = (math.log(s_now / s_open_1h) - 0.5 * vol_1h * vol_1h) / max(vol_1h, 1e-6)
            pf_1h = float(norm_cdf(d2_1h))
        else:
            pf_1h = np.nan

        if not np.isnan(ret_15_bps) and not np.isnan(sig_1s) and sig_1s > 0:
            vol_15 = sig_1s * math.sqrt(tau_15)
            d2_15 = (math.log(s_now / s_open_15) - 0.5 * vol_15 * vol_15) / max(vol_15, 1e-6)
            pf_15 = float(norm_cdf(d2_15))
        else:
            pf_15 = np.nan

        # Parent 1h CLOB up_mid
        g60 = tape60_by_ws.get(p1h_ws)
        clob_1h_mid = np.nan
        if g60 is not None and len(g60) > 0:
            ts60 = g60["ts_ms"].to_numpy()
            j = int(np.searchsorted(ts60, t_ms, side="right")) - 1
            if j >= 0 and (t_ms - ts60[j]) <= 20_000:
                ub, ua = g60["up_bid"].iloc[j], g60["up_ask"].iloc[j]
                db, da = g60["dn_bid"].iloc[j], g60["dn_ask"].iloc[j]
                if 0 < ub < ua < 1 and 0 < db < da < 1:
                    clob_1h_mid = 0.25 * (ub + ua + 2.0 - db - da)

        # Concurrent 5m CLOB up_mid
        ws5 = (int(t_ms // 1000) // 300) * 300
        g5 = tape5_by_ws.get(ws5)
        clob_5m_mid = np.nan
        if g5 is not None and len(g5) > 0:
            ts5 = g5["ts_ms"].to_numpy()
            j5 = int(np.searchsorted(ts5, t_ms, side="right")) - 1
            if j5 >= 0 and (t_ms - ts5[j5]) <= 20_000:
                ub5, ua5 = g5["up_bid"].iloc[j5], g5["up_ask"].iloc[j5]
                db5, da5 = g5["dn_bid"].iloc[j5], g5["dn_ask"].iloc[j5]
                if 0 < ub5 < ua5 < 1 and 0 < db5 < da5 < 1:
                    clob_5m_mid = 0.25 * (ub5 + ua5 + 2.0 - db5 - da5)

        y_up = 1.0 if r["winner"] == "Up" else 0.0
        mid_15 = 0.25 * (r["up_bid"] + r["up_ask"] + 2.0 - r["dn_bid"] - r["dn_ask"])
        xh_rows.append(
            {
                "condition_id": r["condition_id"],
                "window_start_sec": ws15,
                "is_oos": r["is_oos"],
                "quarter": quarter,
                "clock_t": r["clock_t"],
                "tau_1h": tau_1h,
                "y_up": y_up,
                "up_ask": r["up_ask"],
                "dn_ask": r["dn_ask"],
                "mid_15": mid_15,
                "res_up_ask": y_up - r["up_ask"],
                "res_up_mid": y_up - mid_15,
                "ret_1h_bps": ret_1h_bps,
                "clob_1h_mid": clob_1h_mid,
                "disloc_1h": pf_1h - clob_1h_mid if (not np.isnan(pf_1h) and not np.isnan(clob_1h_mid)) else np.nan,
                "pf_15_disloc": pf_15 - mid_15 if not np.isnan(pf_15) else np.nan,
                "prior_15m_bps": prior_15m_bps,
                "prior_60s_bps": prior_60s_bps,
                "clob_5m_mid": clob_5m_mid,
                "ret_15_bps": ret_15_bps,
                "spot_5m_sub_bps": (s_now - s_15_start) / s_15_start * 10_000.0 if (not np.isnan(s_now) and not np.isnan(s_15_start) and s_15_start > 0) else np.nan,
                "sub1_5m_bps": sub1_5m_bps,
                "sub2_5m_bps": sub2_5m_bps,
            }
        )
    xh = pd.DataFrame(xh_rows)

    # Correlations with 15m residual outcome (y_up - up_ask)
    feats = [
        ("ret_1h_bps", "Parent 1h spot ret from hour-open (bps)"),
        ("clob_1h_mid", "Parent 1h CLOB up_mid"),
        ("disloc_1h", "Parent 1h (p_fair_1h - clob_1h_mid)"),
        ("tau_1h", "Parent 1h remaining time (sec)"),
        ("prior_15m_bps", "Prior 15m window spot return (bps)"),
        ("prior_60s_bps", "Prior 60s spot return (bps)"),
        ("pf_15_disloc", "15m causal BS (p_fair_15 - clob_15_mid)"),
        ("clob_5m_mid", "Concurrent 5m CLOB up_mid"),
    ]
    print("1) Feature Correlations with 15m Residual (y_up - up_ask_15m) & Raw Outcome (y_up):")
    corr_rows = []
    for subset_lbl, sub_df in [("At Open (t=15s)", xh[xh["clock_t"] == 15.0]), ("All Clocks (t=15..885s)", xh)]:
        for col, desc in feats:
            v = sub_df[[col, "res_up_ask", "res_up_mid", "y_up"]].dropna()
            if len(v) < 20 or v[col].std() == 0:
                continue
            r_ask = float(v[col].corr(v["res_up_ask"]))
            r_mid = float(v[col].corr(v["res_up_mid"]))
            r_y = float(v[col].corr(v["y_up"]))
            # Window-clustered effective n for t-stat (if all clocks, use n_windows as conservative df)
            n_cids = int(sub_df.loc[v.index, "condition_id"].nunique())
            t_cons = r_ask * math.sqrt(max(n_cids - 2, 1) / max(1e-9, 1.0 - r_ask * r_ask))
            corr_rows.append(
                {
                    "slice": subset_lbl,
                    "feature": col,
                    "n_obs": len(v),
                    "n_win": n_cids,
                    "corr_y": round(r_y, 4),
                    "corr_res_ask": round(r_ask, 4),
                    "corr_res_mid": round(r_mid, 4),
                    "t_win_cons": round(t_cons, 2),
                }
            )
    print(pd.DataFrame(corr_rows).to_string(index=False))

    # By Quarter Q1-Q4
    print("\n2) 15m Performance & Feature Correlations by Parent 1h Quarter (Q1=00-15, Q2=15-30, Q3=30-45, Q4=45-60):")
    q_rows = []
    for q in [1, 2, 3, 4]:
        sub_q = xh[xh["quarter"] == q]
        # Underdog < 0.45 EV, Mid 0.45-0.60 EV, Fav 0.60-0.85 EV
        st_q = st15[st15["condition_id"].isin(set(sub_q["condition_id"]))]
        ud = summarize_ev_group(st_q[st_q["ask"] < 0.45])
        md = summarize_ev_group(st_q[(st_q["ask"] >= 0.45) & (st_q["ask"] < 0.60)])
        fv = summarize_ev_group(st_q[(st_q["ask"] >= 0.60) & (st_q["ask"] < 0.85)])
        v1h = sub_q[["ret_1h_bps", "disloc_1h", "prior_15m_bps", "res_up_ask"]].dropna()
        q_rows.append(
            {
                "Q": f"Q{q}",
                "n_win": int(sub_q["condition_id"].nunique()),
                "Up_win%": round(float(sub_q.groupby("condition_id")["y_up"].first().mean() * 100), 1),
                "udog_EV": ud.get("ev_taker"),
                "udog_WR%": ud.get("win%"),
                "mid_EV": md.get("ev_taker"),
                "fav_EV": fv.get("ev_taker"),
                "fav_WR%": fv.get("win%"),
                "r(ret1h,res)": round(float(v1h["ret_1h_bps"].corr(v1h["res_up_ask"])), 3) if len(v1h) > 20 else float("nan"),
                "r(dis1h,res)": round(float(v1h["disloc_1h"].corr(v1h["res_up_ask"])), 3) if len(v1h) > 20 else float("nan"),
                "r(p15m,res)": round(float(v1h["prior_15m_bps"].corr(v1h["res_up_ask"])), 3) if len(v1h) > 20 else float("nan"),
            }
        )
    print(pd.DataFrame(q_rows).to_string(index=False))

    # Parent 1h alignment test on side-stacked 15m observations
    print("\n3) Parent 1h Direction & Prior-15m Alignment vs 15m Side EV (Post-Fee, theta=0.05):")
    xh_side = pd.concat(
        [
            xh.assign(
                side="Up",
                ask=xh["up_ask"],
                won=xh["y_up"],
                aligned_1h_ret=xh["ret_1h_bps"],
                aligned_1h_mid=xh["clob_1h_mid"] - 0.5,
                aligned_disloc_1h=xh["disloc_1h"],
                aligned_prior_15m=xh["prior_15m_bps"],
                aligned_prior_60s=xh["prior_60s_bps"],
                aligned_pf15_disloc=xh["pf_15_disloc"],
                aligned_5m_sub=xh["spot_5m_sub_bps"],
                aligned_sub1_5m=xh["sub1_5m_bps"],
                aligned_sub2_5m=xh["sub2_5m_bps"],
            ),
            xh.assign(
                side="Down",
                ask=xh["dn_ask"],
                won=1.0 - xh["y_up"],
                aligned_1h_ret=-xh["ret_1h_bps"],
                aligned_1h_mid=0.5 - xh["clob_1h_mid"],
                aligned_disloc_1h=-xh["disloc_1h"],
                aligned_prior_15m=-xh["prior_15m_bps"],
                aligned_prior_60s=-xh["prior_60s_bps"],
                aligned_pf15_disloc=-xh["pf_15_disloc"],
                aligned_5m_sub=-xh["spot_5m_sub_bps"],
                aligned_sub1_5m=-xh["sub1_5m_bps"],
                aligned_sub2_5m=-xh["sub2_5m_bps"],
            ),
        ],
        ignore_index=True,
    )
    xh_side["fee"] = taker_fee_vec(xh_side["ask"].to_numpy(), 0.05)
    xh_side["ev_taker"] = xh_side["won"] - xh_side["ask"] - xh_side["fee"]
    xh_side["ev_maker"] = xh_side["won"] - xh_side["ask"]

    align_rows = []
    for bd_lbl, lo, hi in [
        ("Udog(<0.45)", 0.10, 0.45),
        ("Mid(0.45-0.60)", 0.45, 0.60),
        ("Fav(0.60-0.85)", 0.60, 0.85),
    ]:
        sb = xh_side[(xh_side["ask"] >= lo) & (xh_side["ask"] < hi)]
        for test_name, m_fn in [
            ("1h_ret > +20bps (With 1h)", lambda d: d["aligned_1h_ret"] > 20.0),
            ("1h_ret < -20bps (Counter 1h)", lambda d: d["aligned_1h_ret"] < -20.0),
            ("1h_mid >= 0.62 (With 1h Fav)", lambda d: d["aligned_1h_mid"] >= 0.12),
            ("1h_mid <= 0.38 (Counter 1h Fav)", lambda d: d["aligned_1h_mid"] <= -0.12),
            ("disloc_1h >= +0.05 (1h Underpriced)", lambda d: d["aligned_disloc_1h"] >= 0.05),
            ("prior_15m > +15bps (Follow Prev15m)", lambda d: d["aligned_prior_15m"] > 15.0),
            ("prior_15m < -15bps (Fade Prev15m)", lambda d: d["aligned_prior_15m"] < -15.0),
            ("prior_60s < -5bps (Fade 60s)", lambda d: d["aligned_prior_60s"] < -5.0),
            ("pf15_disloc >= +0.04 (15m BS Value)", lambda d: d["aligned_pf15_disloc"] >= 0.04),
            ("pf15_disloc < -0.02 (15m Overpriced)", lambda d: d["aligned_pf15_disloc"] < -0.02),
        ]:
            g = sb[m_fn(sb)]
            if len(g) < 20:
                continue
            m = summarize_ev_group(g)
            align_rows.append({"band": bd_lbl, "condition": test_name, **m})
    print(pd.DataFrame(align_rows).to_string(index=False))

    # 5m <-> 15m checkpoint analysis at t_rel = 315s and 615s
    banner("SECTION 4B: 5m <-> 15m SUB-WINDOW CHECKPOINT DYNAMICS (t=315s & t=615s, SIDE-SIGNED)")
    sub5_rows = []
    for ck_t, lbl in [(315.0, "After 1st 5m (t=315s)"), (615.0, "After 2nd 5m (t=615s)")]:
        sub_c = xh_side[(xh_side["clock_t"] == ck_t) & (xh_side["ask"] >= 0.10) & (xh_side["ask"] < 0.92)].copy()
        last_5m = sub_c["aligned_sub1_5m"] if ck_t == 315.0 else sub_c["aligned_sub2_5m"]
        sub_c["last_5m"] = last_5m
        for cond_lbl, m_s in [
            ("All", sub_c),
            ("Cum 5m move > +15bps (With 5m)", sub_c[sub_c["aligned_5m_sub"] > 15.0]),
            ("Cum 5m move < -15bps (Fade 5m)", sub_c[sub_c["aligned_5m_sub"] < -15.0]),
            ("Last 5m candle > +10bps (With)", sub_c[sub_c["last_5m"] > 10.0]),
            ("Last 5m candle < -10bps (Fade)", sub_c[sub_c["last_5m"] < -10.0]),
            ("15m BS value >= +0.05", sub_c[sub_c["aligned_pf15_disloc"] >= 0.05]),
            ("5m CLOB - 15m Ask >= +0.10", sub_c[(np.where(sub_c["side"] == "Up", sub_c["clob_5m_mid"], 1.0 - sub_c["clob_5m_mid"]) - sub_c["ask"]) >= 0.10]),
            ("15m Ask < 0.45 & Fade Cum 5m(<-15bp)", sub_c[(sub_c["ask"] < 0.45) & (sub_c["aligned_5m_sub"] < -15.0)]),
            ("15m Ask in [0.60,0.85) & With Cum 5m(>+15bp)", sub_c[(sub_c["ask"] >= 0.60) & (sub_c["ask"] < 0.85) & (sub_c["aligned_5m_sub"] > 15.0)]),
        ]:
            if len(m_s) < 10:
                continue
            m = summarize_ev_group(m_s)
            sub5_rows.append({"checkpoint": lbl, "filter": cond_lbl, **m})
    print(pd.DataFrame(sub5_rows).to_string(index=False))

    # 4D: Combined 1h Alignment + 15m BS Value Matrix across Price Bands (Design Hypotheses)
    banner("SECTION 4D: COMBINED 1h ALIGNMENT x 15m BS VALUE MATRIX (FOR NEW 15m STRATEGY DESIGN)")
    comb_rows = []
    for bd_lbl, lo, hi in [
        ("0.18-0.45 (Udog)", 0.18, 0.45),
        ("0.45-0.60 (Mid)", 0.45, 0.60),
        ("0.60-0.80 (Fav)", 0.60, 0.80),
        ("0.80-0.92 (HvyFav)", 0.80, 0.92),
    ]:
        sb = xh_side[(xh_side["ask"] >= lo) & (xh_side["ask"] < hi)]
        for cond_lbl, m_s in [
            ("Baseline (all ticks)", sb),
            ("1h_ret > +15bps (With 1h)", sb[sb["aligned_1h_ret"] > 15.0]),
            ("1h_ret < -15bps (Counter 1h)", sb[sb["aligned_1h_ret"] < -15.0]),
            ("pf15_disloc >= +0.03", sb[sb["aligned_pf15_disloc"] >= 0.03]),
            ("With 1h (>+15bp) & pf15 >= +0.02", sb[(sb["aligned_1h_ret"] > 15.0) & (sb["aligned_pf15_disloc"] >= 0.02)]),
            ("With 1h (>+15bp) & pf15 >= -0.02", sb[(sb["aligned_1h_ret"] > 15.0) & (sb["aligned_pf15_disloc"] >= -0.02)]),
            ("Not-Counter-1h (>=-15bp) & pf15 >= +0.04", sb[(sb["aligned_1h_ret"] >= -15.0) & (sb["aligned_pf15_disloc"] >= 0.04)]),
        ]:
            if len(m_s) < 20:
                continue
            m = summarize_ev_group(m_s)
            n_win_cov = int(m_s["condition_id"].nunique())
            comb_rows.append({"band": bd_lbl, "filter": cond_lbl, "win_cov": n_win_cov, **m})
    print(pd.DataFrame(comb_rows).to_string(index=False))

    # Also check how actual CREV15M / ASK495 / APEX15M fills fared when With 1h vs Counter 1h!
    banner("SECTION 4E: ACTUAL 15m CONVEX/APEX FILLS SPLIT BY PARENT 1h TREND ALIGNMENT")
    f15_cov = fills[
        (fills["interval_mins"] == 15)
        & (fills["symbol"] == "BTC")
        & (fills["intent"] == "BUILD")
        & (fills["strategy_id"].isin(["POLY-LIVE-CREV15M", "(empty)", "POLY-PAPER-APEX-BTC15M", "POLY-PAPER-APEX15M", "POLY-PAPER-CREV15M"]))
    ].copy()
    f15_cov = f15_cov[f15_cov["mode"].isin(["LIVE", "PAPER"])].copy()
    f15_cov["canon_winner"] = f15_cov["condition_id"].map(lambda c: canon_map.get(str(c), (None, "none"))[0])
    ws15_map = mt[mt["interval_mins"] == 15].groupby("condition_id")["window_start_sec"].first().to_dict()
    f15_rows = []
    for _, fr in f15_cov.iterrows():
        cid = str(fr["condition_id"])
        cw = fr["canon_winner"]
        if cw not in ("Up", "Down"):
            continue
        t_ms = int(fr["ts_ms"])
        ws15 = ws15_map.get(cid)
        if ws15 is None:
            continue
        p1h_ws = (int(ws15) // 3600) * 3600
        s_now, _ = lookup_spot(t_ms)
        s_1h_open, _ = lookup_spot(p1h_ws * 1000)
        if np.isnan(s_now) or np.isnan(s_1h_open) or s_1h_open <= 0:
            continue
        ret1h = (s_now - s_1h_open) / s_1h_open * 10_000.0
        aligned_1h = ret1h if fr["outcome"] == "Up" else -ret1h
        won = 1.0 if fr["outcome"] == cw else 0.0
        pnl = won * float(fr["qty"]) - float(fr["notional"])
        f15_rows.append(
            {
                "strategy": "CONVEX-ASK495" if fr["strategy_id"] == "(empty)" else fr["strategy_id"],
                "mode": fr["mode"],
                "aligned_1h": aligned_1h,
                "won": won,
                "cost": float(fr["notional"]),
                "pnl": pnl,
            }
        )
    f15_df = pd.DataFrame(f15_rows)
    if len(f15_df) > 0:
        f15_df["1h_align"] = np.where(
            f15_df["aligned_1h"] > 15.0,
            "With 1h (>+15bp)",
            np.where(f15_df["aligned_1h"] < -15.0, "Counter 1h (<-15bp)", "Neutral (|1h|<=15bp)"),
        )
        print(
            f15_df.groupby(["strategy", "mode", "1h_align"])
            .agg(n=("won", "count"), wins=("won", "sum"), wr=("won", "mean"), cost=("cost", "sum"), pnl=("pnl", "sum"))
            .assign(wr_pct=lambda d: (d["wins"] / d["n"] * 100).round(1), roi_pct=lambda d: (d["pnl"] / d["cost"] * 100).round(1))
            .to_string()
        )
        print("\nAggregated across ALL 15m Convex/Apex fills:")
        print(
            f15_df.groupby("1h_align")
            .agg(n=("won", "count"), wins=("won", "sum"), cost=("cost", "sum"), pnl=("pnl", "sum"))
            .assign(wr_pct=lambda d: (d["wins"] / d["n"] * 100).round(1), roi_pct=lambda d: (d["pnl"] / d["cost"] * 100).round(1))
            .to_string()
        )

    # ETH 15m context
    banner("SECTION 4C: ETH 15m FEASIBILITY CONTEXT (78 WINDOWS)")
    tape_eth15, meta_eth15 = build_clean_dedup_tape(mt, btc_spot, canon_map, "ETH", 15)
    valid_eth15 = meta_eth15[(~meta_eth15["dead_book"]) & (meta_eth15["canon_winner"].isin(["Up", "Down"]))]
    print(f"ETH 15m windows: total_mt={meta_eth15.shape[0]}, dead_book={int(meta_eth15['dead_book'].sum())}, clean+resolved={len(valid_eth15)}")
    print(f"ETH 15m resolution sources: {valid_eth15['canon_source'].value_counts().to_dict()}")
    fc_eth15 = sample_fixed_clocks(tape_eth15, meta_eth15, clocks_15, exclude_strict_gap=False)
    if len(fc_eth15) > 0:
        st_eth15 = stack_sides(fc_eth15, theta=0.05)
        st_eth15["ask_bkt"] = pd.cut(st_eth15["ask"], bins=[0.10, 0.30, 0.45, 0.60, 0.75, 0.90, 0.96], labels=["0.10-0.30", "0.30-0.45", "0.45-0.60", "0.60-0.75", "0.75-0.90", "0.90-0.96"], right=False)
        eth_rows = []
        for bkt in ["0.10-0.30", "0.30-0.45", "0.45-0.60", "0.60-0.75", "0.75-0.90", "0.90-0.96"]:
            g = st_eth15[st_eth15["ask_bkt"] == bkt]
            m = summarize_ev_group(g)
            spr = round(float(g["spread"].median()), 3) if len(g) else float("nan")
            sz = round(float(g["ask_sz"].dropna().median()), 1) if g["ask_sz"].notna().any() else float("nan")
            eth_rows.append({"ask_bkt": bkt, **m, "med_spr": spr, "med_L1_sh": sz})
        print(pd.DataFrame(eth_rows).to_string(index=False))


if __name__ == "__main__":
    main()
