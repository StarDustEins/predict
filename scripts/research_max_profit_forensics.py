#!/usr/bin/env python3
"""Forensic Audit of All Current Polymarket Strategies & Paper-vs-Live Gap Attribution.

Reproducible analysis over the frozen production PostgreSQL snapshot at
``data/research/pg_snapshot_20261210/``.

Usage:
    uv run python scripts/research_max_profit_forensics.py
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SNAPSHOT_DIR = Path("data/research/pg_snapshot_20261210")
EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def to_ms(series: pd.Series) -> pd.Series:
    """Convert ISO timestamp strings to int64 epoch milliseconds (unit-safe across pandas versions)."""
    dt = pd.to_datetime(series, utc=True, format="mixed")
    return ((dt - EPOCH) // pd.Timedelta("1ms")).astype("int64")


def map_strategy_family(strategy_id: str, mode: str, interval_mins: int) -> str:
    """Map every strategy_id / mode bucket into its canonical strategy family."""
    sid = (strategy_id or "").strip()
    if not sid or sid == "(empty)":
        if mode == "PAPER" and interval_mins == 15:
            return "convex_reversal"  # O-...-CREV15M495 (Convex-15m-Ask495)
        return "classic/favorite_mm"  # Dec 6 legacy BuyOnlyFavoriteMMStrategy
    u = sid.upper()
    if "CREV" in u or "CONVEX" in u:
        return "convex_reversal"
    if "RGMM" in u:
        return "regime_mm"
    if "HAR-" in u:
        return "har_mr_1h"
    if "CLASSIC" in u or u == "POLY-MM-BTC5M":
        return "classic/favorite_mm"
    if "ALM" in u:
        return "almach"
    if "PO2" in u or "PO3" in u or "PREOPEN" in u:
        return "preopen_mr_5m"
    if "PURE" in u or "C1FLB" in u or u in ("POLY-PAPER-ETH5M", "POLY-PAPER-SOL5M"):
        return "pure_poly"
    if "SNIPER" in u:
        return "mtf_sniper"
    if "TWAP" in u:
        return "twap_endgame"
    return f"other({sid})"


def build_canonical_winners(
    wr: pd.DataFrame, mt: pd.DataFrame
) -> tuple[dict[str, tuple[str, str]], pd.DataFrame]:
    """Build highest-authority canonical winner per condition_id (never breaks ties alphabetically).

    Precedence:
      1. ``onchain_position_closed`` (official Polymarket / Nautilus settlement)
      2. Unambiguous terminal Polymarket CLOB book (``t_rel >= 0.80 * win_sec``,
         bid >= 0.85 and opposite bid <= 0.15)
      3. ``book_bid_override``
      4. Strict non-tied majority across rows (or ``twap_close`` over frozen 0.50/0.49 ``book_bid``
         when ``|spot_close - spot_open| >= 5 bps``; or terminal CLOB lead >= 0.58 on ties)
    """
    mt_late = mt[
        (mt["t_rel"] >= mt["interval_mins"] * 60.0 * 0.80)
        & mt["up_bid"].notna()
        & mt["dn_bid"].notna()
    ].sort_values("t_rel")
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

    onchain_map: dict[str, tuple[str, str]] = {}
    for _, row in wr[wr["resolution_source"] == "onchain_position_closed"].iterrows():
        if row["winner"] in ("Up", "Down"):
            onchain_map[str(row["condition_id"])] = (str(row["winner"]), "onchain_position_closed")

    override_map: dict[str, tuple[str, str]] = {}
    for _, row in wr[wr["resolution_source"] == "book_bid_override"].iterrows():
        if row["winner"] in ("Up", "Down"):
            override_map[str(row["condition_id"])] = (str(row["winner"]), "book_bid_override")

    fallback_map: dict[str, tuple[str, str]] = {}
    valid = wr[wr["winner"].isin(["Up", "Down"])]
    for cid, grp in valid.groupby("condition_id"):
        c = str(cid)
        vc = grp["winner"].value_counts()
        if len(vc) == 1:
            fallback_map[c] = (str(vc.index[0]), "wr_unanimous")
        elif vc.iloc[0] > vc.iloc[1]:
            fallback_map[c] = (str(vc.index[0]), "wr_strict_majority")
        else:
            # Tie across rows: prefer terminal CLOB lean if available, else decisive twap_close (>5bps)
            if c in clob_lean:
                fallback_map[c] = clob_lean[c]
            else:
                tw = grp[(grp["resolution_source"] == "twap_close") & grp["spot_open"].notna() & grp["spot_close"].notna()]
                if len(tw) > 0:
                    ret_bps = (tw["spot_close"] - tw["spot_open"]) / tw["spot_open"] * 10_000.0
                    if (ret_bps.abs() >= 5.0).any() and (ret_bps >= 0).nunique() == 1:
                        fallback_map[c] = ("Up" if ret_bps.iloc[0] >= 0 else "Down", "twap_over_frozen_book")

    all_cids = set(wr["condition_id"].astype(str).unique()) | set(clob_strict.keys())
    canon: dict[str, tuple[str, str]] = {}
    for cid in all_cids:
        if cid in onchain_map:
            canon[cid] = onchain_map[cid]
        elif cid in clob_strict:
            canon[cid] = clob_strict[cid]
        elif cid in override_map:
            canon[cid] = override_map[cid]
        elif cid in fallback_map:
            canon[cid] = fallback_map[cid]
    return canon, term


def recompute_pnl(df: pd.DataFrame, winner_col: str) -> pd.Series:
    """Recompute window net_pnl from shares, merged_shares, total_cost, and given winner column."""
    unmerged = np.where(
        df[winner_col] == "Up",
        df["up_shares"],
        np.where(df[winner_col] == "Down", df["dn_shares"], np.nan),
    )
    return df["merged_shares"] + unmerged - df["total_cost"]


def compute_bucket_metrics(
    grp: pd.DataFrame,
    fills_sub: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute comprehensive performance metrics for a window_results group."""
    g = grp.sort_values("settled_ts_ms")
    n_obs = len(g)
    trd = g[g["traded"]]
    n_trd = len(trd)
    wins = int((trd["net_pnl"] > 1e-6).sum())
    losses = int((trd["net_pnl"] < -1e-6).sum())
    win_rate = (wins / n_trd * 100.0) if n_trd > 0 else float("nan")

    cost = float(trd["total_cost"].sum())
    fees = float(trd["total_fees"].sum())
    pnl = float(trd["net_pnl"].sum())
    roi = (pnl / cost * 100.0) if cost > 0 else float("nan")

    # Canonical-winner-corrected PnL
    canon_trd = trd[trd["canon_pnl"].notna()]
    canon_pnl = float(canon_trd["canon_pnl"].sum()) if len(canon_trd) > 0 else pnl
    canon_roi = (canon_pnl / cost * 100.0) if cost > 0 else float("nan")
    n_wrong_res = int((trd["winner"].isin(["Up", "Down"]) & trd["canon_winner"].isin(["Up", "Down"]) & (trd["winner"] != trd["canon_winner"])).sum())

    # Active span in days (floor at 1 window duration to avoid div-by-zero)
    interval_ms = int(g["interval_mins"].iloc[0]) * 60_000 if n_obs > 0 else 300_000
    span_ms = max(int(g["settled_ts_ms"].max() - g["settled_ts_ms"].min()) + interval_ms, interval_ms)
    span_days = span_ms / 86_400_000.0
    usd_per_day = pnl / span_days if span_days > 0 else 0.0
    canon_usd_per_day = canon_pnl / span_days if span_days > 0 else 0.0

    # Max drawdown & Profit factor on chronological traded windows
    if n_trd > 0:
        cum = trd["net_pnl"].cumsum()
        peak = cum.cummax().clip(lower=0.0)
        max_dd = float((peak - cum).max())
        gross_win = float(trd.loc[trd["net_pnl"] > 1e-6, "net_pnl"].sum())
        gross_loss = float(abs(trd.loc[trd["net_pnl"] < -1e-6, "net_pnl"].sum()))
        pf = (gross_win / gross_loss) if gross_loss > 1e-9 else (float("inf") if gross_win > 0 else 0.0)
    else:
        max_dd = 0.0
        pf = float("nan")

    avg_fill_px = float("nan")
    avg_build_px = float("nan")
    if fills_sub is not None and len(fills_sub) > 0:
        avg_fill_px = float(fills_sub["price"].mean())
        bld = fills_sub[fills_sub["intent"] == "BUILD"]
        if len(bld) > 0:
            avg_build_px = float(bld["price"].mean())

    res_counts = g["resolution_source"].value_counts().to_dict()
    official_n = int(res_counts.get("onchain_position_closed", 0))
    twap_n = int(res_counts.get("twap_close", 0))
    book_n = int(
        res_counts.get("book_bid", 0)
        + res_counts.get("book_bid_override", 0)
        + res_counts.get("book_mid", 0)
    )
    unres_n = int(res_counts.get("unresolved", 0))

    return {
        "obs": n_obs,
        "trd": n_trd,
        "trd_rate%": round(n_trd / n_obs * 100.0, 1) if n_obs > 0 else 0.0,
        "wins": wins,
        "losses": losses,
        "wr%": round(win_rate, 1) if not math.isnan(win_rate) else float("nan"),
        "avg_bld_px": round(avg_build_px, 3) if not math.isnan(avg_build_px) else float("nan"),
        "avg_px": round(avg_fill_px, 3) if not math.isnan(avg_fill_px) else float("nan"),
        "cost": round(cost, 2),
        "fees": round(fees, 2),
        "pnl": round(pnl, 2),
        "roi%": round(roi, 2) if not math.isnan(roi) else float("nan"),
        "span_d": round(span_days, 2),
        "usd_day": round(usd_per_day, 2),
        "canon_pnl": round(canon_pnl, 2),
        "canon_roi%": round(canon_roi, 2) if not math.isnan(canon_roi) else float("nan"),
        "canon_usd_day": round(canon_usd_per_day, 2),
        "wrong_res": n_wrong_res,
        "max_dd": round(max_dd, 2),
        "pf": round(pf, 2) if not math.isnan(pf) and not math.isinf(pf) else pf,
        "res_off": official_n,
        "res_twap": twap_n,
        "res_book": book_n,
        "res_unres": unres_n,
    }


def infer_window_start_sec(
    wr: pd.DataFrame, mt: pd.DataFrame
) -> dict[str, float]:
    """Determine exact window_start_sec for every condition_id.

    Uses ``market_tape.window_start_sec`` when available, otherwise snaps
    ``settled_at_utc - interval_sec`` to Polymarket's exact UTC interval grid.
    """
    mt_ws = mt.dropna(subset=["window_start_sec"]).groupby("condition_id")["window_start_sec"].first().to_dict()
    ws_map: dict[str, float] = {str(k): float(v) for k, v in mt_ws.items()}

    # Fallback from window_results settled_at_utc
    wr_u = wr.drop_duplicates("condition_id")
    for _, r in wr_u.iterrows():
        cid = str(r["condition_id"])
        if cid in ws_map:
            continue
        iv_sec = int(r["interval_mins"]) * 60
        settled_sec = r["settled_ts_ms"] / 1000.0
        # Settlement happens ~5-15s after window_end_sec
        approx_end = settled_sec - 8.0
        if iv_sec == 14400:
            # 4h markets start at 01:00, 05:00, 09:00, 13:00, 17:00, 21:00 UTC (mod 14400 == 3600)
            end_sec = round((approx_end - 3600.0) / 14400.0) * 14400.0 + 3600.0
        elif iv_sec == 86400:
            end_sec = round((approx_end - 61200.0) / 86400.0) * 86400.0 + 61200.0
        else:
            end_sec = round(approx_end / iv_sec) * iv_sec
        ws_map[cid] = float(end_sec - iv_sec)
    return ws_map


def section_banner(title: str) -> None:
    print("\n" + "=" * 110)
    print(f"  {title}")
    print("=" * 110)


def main() -> None:
    pd.set_option("display.max_rows", 200)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 240)

    # ------------------------------------------------------------------
    # Load frozen snapshot
    # ------------------------------------------------------------------
    wr = pd.read_csv(SNAPSHOT_DIR / "window_results.csv.gz")
    fills = pd.read_csv(SNAPSHOT_DIR / "fills.csv.gz")
    oe = pd.read_csv(SNAPSHOT_DIR / "order_events.csv.gz")
    intel = pd.read_csv(SNAPSHOT_DIR / "intel_snapshots.csv.gz")
    mt = pd.read_csv(
        SNAPSHOT_DIR / "market_tape.csv.gz",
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
            "spot_open",
            "up_bid",
            "up_ask",
            "dn_bid",
            "dn_ask",
            "sigma_1m_bps",
        ],
    )
    risk = pd.read_csv(SNAPSHOT_DIR / "strategy_risk_state.csv.gz")

    wr["strategy_id"] = wr["strategy_id"].fillna("(empty)").astype(str)
    fills["strategy_id"] = fills["strategy_id"].fillna("(empty)").astype(str)
    oe["strategy_id"] = oe["strategy_id"].fillna("(empty)").astype(str)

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
    fills["oid_prefix"] = fills["order_id"].astype(str).str.split("-").str[0]

    # Build canonical winners & window start times
    canon_map, term_clob = build_canonical_winners(wr, mt)
    wr["canon_winner"] = wr["condition_id"].map(lambda c: canon_map.get(str(c), (None, "none"))[0])
    wr["canon_source"] = wr["condition_id"].map(lambda c: canon_map.get(str(c), (None, "none"))[1])
    wr["canon_pnl"] = np.where(
        wr["traded"],
        np.where(wr["canon_winner"].isin(["Up", "Down"]), recompute_pnl(wr, "canon_winner"), wr["net_pnl"]),
        0.0,
    )

    ws_map = infer_window_start_sec(wr, mt)

    # ==================================================================
    # OVERVIEW
    # ==================================================================
    section_banner("DATASET OVERVIEW (FROZEN PG SNAPSHOT 2026-12-10)")
    print(f"window_results : {len(wr):,} rows | {wr['settled_at_utc'].min()} -> {wr['settled_at_utc'].max()}")
    print(f"  LIVE rows    : {(wr['mode']=='LIVE').sum():,} (traded: {(wr['traded'] & (wr['mode']=='LIVE')).sum():,}) | reported PnL: ${wr.loc[wr['mode']=='LIVE','net_pnl'].sum():+.2f} | canonical PnL: ${wr.loc[wr['mode']=='LIVE','canon_pnl'].sum():+.2f}")
    print(f"  PAPER rows   : {(wr['mode']=='PAPER').sum():,} (traded: {(wr['traded'] & (wr['mode']=='PAPER')).sum():,}) | reported PnL: ${wr.loc[wr['mode']=='PAPER','net_pnl'].sum():+.2f} | canonical PnL: ${wr.loc[wr['mode']=='PAPER','canon_pnl'].sum():+.2f}")
    print(f"fills          : {len(fills):,} rows (LIVE={int((fills['mode']=='LIVE').sum())}, PAPER={int((fills['mode']=='PAPER').sum())})")
    print(f"order_events   : {len(oe):,} rows across {oe['strategy_id'].nunique()} strategies")
    print(f"intel_snapshots: {len(intel):,} rows ({intel['ts_bj'].min()} -> {intel['ts_bj'].max()})")
    print(f"market_tape    : {len(mt):,} rows across {mt['condition_id'].nunique():,} unique condition_ids")
    print(f"risk_state     : {len(risk)} rows")
    print("\n--- strategy_risk_state ---")
    print(risk[["strategy_id", "tier", "allocated_budget_pct", "bet_size_mode", "reason", "demoted_at_utc", "manual_override"]].to_string(index=False))

    # ==================================================================
    # SECTION 1: FULL STRATEGY FAMILY LEADERBOARD (LIVE vs PAPER)
    # ==================================================================
    section_banner("SECTION 1A: STRATEGY FAMILY LEADERBOARD (FAMILY x MODE x SYMBOL x INTERVAL)")
    fam_rows = []
    for (fam, mode, sym, iv), g in wr.groupby(["family", "mode", "symbol", "interval_mins"]):
        f_sub = fills[
            (fills["family"] == fam)
            & (fills["mode"] == mode)
            & (fills["symbol"] == sym)
            & (fills["interval_mins"] == iv)
        ]
        m = compute_bucket_metrics(g, f_sub)
        fam_rows.append({"family": fam, "mode": mode, "sym": sym, "iv": int(iv), **m})
    df_fam = pd.DataFrame(fam_rows).sort_values(["mode", "pnl"], ascending=[True, False])
    print(df_fam.to_string(index=False))

    section_banner("SECTION 1B: GRANULAR STRATEGY_ID LEADERBOARD (TRADED BUCKETS + ZERO-TRADE SUMMARY)")
    sid_rows = []
    for (sid, fam, mode, sym, iv), g in wr.groupby(["strategy_id", "family", "mode", "symbol", "interval_mins"]):
        f_sub = fills[
            (fills["strategy_id"] == sid)
            & (fills["mode"] == mode)
            & (fills["symbol"] == sym)
            & (fills["interval_mins"] == iv)
        ]
        m = compute_bucket_metrics(g, f_sub)
        sid_rows.append({"strategy_id": sid, "family": fam, "mode": mode, "sym": sym, "iv": int(iv), **m})
    df_sid = pd.DataFrame(sid_rows).sort_values(["pnl"], ascending=False)
    print(df_sid[df_sid["trd"] > 0].to_string(index=False))
    zero_df = df_sid[df_sid["trd"] == 0]
    print(f"\nZero-trade buckets ({len(zero_df)} buckets, {int(zero_df['obs'].sum())} total observed windows):")
    print(zero_df[["strategy_id", "family", "mode", "sym", "iv", "obs", "span_d", "res_twap", "res_book"]].to_string(index=False))

    # ==================================================================
    # SECTION 1C: RESOLUTION DISCREPANCY AUDIT (SAME condition_id)
    # ==================================================================
    section_banner("SECTION 1C: SAME-CONDITION_ID RESOLUTION DISCREPANCY & PHANTOM PnL AUDIT")
    valid_w = wr[wr["winner"].isin(["Up", "Down"])]
    cid_n_win = valid_w.groupby("condition_id")["winner"].nunique()
    conflict_cids = set(cid_n_win[cid_n_win > 1].index)
    print(f"Total unique condition_ids with Up/Down winner : {len(cid_n_win):,}")
    print(f"Condition IDs with conflicting winners         : {len(conflict_cids):,} ({len(conflict_cids)/len(cid_n_win)*100:.2f}%)")

    # Classify causes of same-condition_id conflict
    conflict_rows = valid_w[valid_w["condition_id"].isin(conflict_cids)]
    cause_counts: dict[str, int] = {}
    spot_open_drifts = []
    for cid, grp in conflict_rows.groupby("condition_id"):
        srcs = sorted(set(grp["resolution_source"].astype(str)))
        so = grp["spot_open"].dropna()
        if len(so) >= 2:
            drift_bps = (so.max() - so.min()) / so.mean() * 10_000.0
            spot_open_drifts.append((cid, len(grp), drift_bps, float(so.min()), float(so.max()), "+".join(srcs)))
        key = "+".join(srcs)
        cause_counts[key] = cause_counts.get(key, 0) + 1
    print("\nConflict condition_ids by resolution_source combination:")
    for k, v in sorted(cause_counts.items(), key=lambda kv: -kv[1]):
        print(f"  {k:45s}: {v}")

    if spot_open_drifts:
        df_so = pd.DataFrame(spot_open_drifts, columns=["cid", "rows", "drift_bps", "so_min", "so_max", "sources"])
        print(f"\nSame-condition_id spot_open spread among conflicting windows (n={len(df_so)}):")
        print(f"  median={df_so['drift_bps'].median():.2f} bps | mean={df_so['drift_bps'].mean():.2f} bps | p90={df_so['drift_bps'].quantile(0.9):.2f} bps | max={df_so['drift_bps'].max():.2f} bps (${df_so.loc[df_so['drift_bps'].idxmax(),'so_max']-df_so.loc[df_so['drift_bps'].idxmax(),'so_min']:.2f})")

    # Check traded rows where reported winner != canonical winner
    trd_all = wr[wr["traded"]].copy()
    trd_dis = trd_all[
        trd_all["winner"].isin(["Up", "Down"])
        & trd_all["canon_winner"].isin(["Up", "Down"])
        & (trd_all["winner"] != trd_all["canon_winner"])
    ].copy()
    trd_dis["pnl_inflation"] = trd_dis["net_pnl"] - trd_dis["canon_pnl"]
    print(f"\nTraded rows where reported winner != canonical winner: {len(trd_dis)} (total PnL inflation: ${trd_dis['pnl_inflation'].sum():+.2f})")
    if len(trd_dis) > 0:
        print(
            trd_dis[
                [
                    "settled_at_utc",
                    "strategy_id",
                    "mode",
                    "interval_mins",
                    "resolution_source",
                    "canon_source",
                    "side_traded",
                    "winner",
                    "canon_winner",
                    "total_cost",
                    "net_pnl",
                    "canon_pnl",
                    "pnl_inflation",
                ]
            ]
            .sort_values("pnl_inflation", ascending=False)
            .to_string(index=False)
        )

    # Check onchain_position_closed vs spot_close >= spot_open
    onc = wr[wr["resolution_source"] == "onchain_position_closed"].copy()
    onc["spot_dir"] = np.where(onc["spot_close"] >= onc["spot_open"], "Up", "Down")
    onc["agrees_spot"] = onc["winner"] == onc["spot_dir"]
    print(f"\nOfficial onchain_position_closed rows (n={len(onc)}, min_ts={onc['settled_at_utc'].min()}):")
    print(
        onc.groupby(["strategy_id", "interval_mins"]).agg(
            n=("id", "count"),
            agrees_spot=("agrees_spot", "sum"),
            disagrees_spot=("agrees_spot", lambda s: (~s).sum()),
            wins=("net_pnl", lambda s: (s > 1e-6).sum()),
            losses=("net_pnl", lambda s: (s < -1e-6).sum()),
            pnl=("net_pnl", "sum"),
        ).to_string()
    )

    # ==================================================================
    # SECTION 2: PAPER-VS-LIVE DIVERGENCE AUTOPSY
    # ==================================================================
    section_banner("SECTION 2A: HEADLINE LIVE vs PAPER DIVERGENCE PAIRS (TIMELINE, CONFIG & REGIME)")
    div_sids = [
        "POLY-LIVE-RGMM5M",
        "POLY-PAPER-RGMM5M",
        "POLY-LIVE-CREV5M",
        "POLY-PAPER-CREV5M",
        "POLY-LIVE-CREV15M",
        "POLY-PAPER-CREV15M",
        "POLY-LIVE-CLASSIC5M",
        "POLY-PAPER-CLASSIC5M",
        "POLY-ALMACH-BTC5M",
        "POLY-PURE-BTC15M",
        "POLY-PURE-BTC5M-L1",
        "POLY-HAR-BTC60M",
        "POLY-HAR-BTC4H",
    ]
    div_rows = []
    for sid in div_sids:
        sub = wr[wr["strategy_id"] == sid]
        for mode, g in sub.groupby("mode"):
            trd = g[g["traded"]]
            f_sub = fills[(fills["strategy_id"] == sid) & (fills["mode"] == mode)]
            pfx_counts = f_sub["oid_prefix"].value_counts().to_dict() if len(f_sub) else {}
            # Join BTC intel volatility during active window span
            t0_ms, t1_ms = g["settled_ts_ms"].min(), g["settled_ts_ms"].max()
            intel_btc = intel[(intel["symbol"] == "BTC") & (intel["ts_ms"].between(t0_ms, t1_ms))]
            rv60_med = float(intel_btc["spot_rv_60m_bps"].median()) if len(intel_btc) else float("nan")
            btc_open = float(g["spot_open"].dropna().iloc[0]) if g["spot_open"].notna().any() else float("nan")
            btc_close = float(g["spot_close"].dropna().iloc[-1]) if g["spot_close"].notna().any() else float("nan")
            btc_ret = ((btc_close - btc_open) / btc_open * 100.0) if (not math.isnan(btc_open) and btc_open > 0) else float("nan")
            cost = float(trd["total_cost"].sum())
            pnl = float(trd["net_pnl"].sum())
            div_rows.append(
                {
                    "strategy_id": sid,
                    "mode": mode,
                    "n_trd": len(trd),
                    "wr%": round((trd["net_pnl"] > 1e-6).mean() * 100, 1) if len(trd) else float("nan"),
                    "avg_px": round(float(f_sub["price"].mean()), 3) if len(f_sub) else float("nan"),
                    "min_px": round(float(f_sub["price"].min()), 3) if len(f_sub) else float("nan"),
                    "fee%": round(float(trd["total_fees"].sum()) / cost * 100, 2) if cost > 0 else 0.0,
                    "pnl": round(pnl, 2),
                    "roi%": round(pnl / cost * 100, 1) if cost > 0 else float("nan"),
                    "t0_utc": str(g["settled_at_utc"].min())[5:16],
                    "t1_utc": str(g["settled_at_utc"].max())[5:16],
                    "btc_ret%": round(btc_ret, 2) if not math.isnan(btc_ret) else float("nan"),
                    "med_rv60": round(rv60_med, 2) if not math.isnan(rv60_med) else float("nan"),
                    "engine": str(pfx_counts),
                }
            )
    print(pd.DataFrame(div_rows).to_string(index=False))

    # Same-condition_id head-to-head overlaps
    section_banner("SECTION 2B: SAME-WINDOW (SAME condition_id) LIVE vs PAPER HEAD-TO-HEAD")
    live_t = wr[wr["traded"] & (wr["mode"] == "LIVE")].copy()
    paper_t = wr[wr["traded"] & (wr["mode"] == "PAPER")].copy()
    ov = live_t.merge(paper_t, on="condition_id", suffixes=("_L", "_P"))
    print(f"Total LIVE x PAPER traded pairs on identical condition_id: {len(ov)}")
    ov["same_side"] = ov["side_traded_L"] == ov["side_traded_P"]
    ov["win_agree"] = ov["winner_L"] == ov["winner_P"]
    ov["same_fam"] = ov["family_L"] == ov["family_P"]
    ov_grp = (
        ov.groupby(["strategy_id_L", "strategy_id_P", "same_fam"])
        .agg(
            n=("condition_id", "count"),
            same_side=("same_side", "sum"),
            win_agree=("win_agree", "sum"),
            wins_L=("net_pnl_L", lambda s: (s > 1e-6).sum()),
            wins_P=("net_pnl_P", lambda s: (s > 1e-6).sum()),
            cost_L=("total_cost_L", "sum"),
            cost_P=("total_cost_P", "sum"),
            pnl_L=("net_pnl_L", "sum"),
            pnl_P=("net_pnl_P", "sum"),
        )
        .assign(
            roi_L=lambda d: (d["pnl_L"] / d["cost_L"] * 100).round(1),
            roi_P=lambda d: (d["pnl_P"] / d["cost_P"] * 100).round(1),
        )
        .sort_values("n", ascending=False)
    )
    print(ov_grp.to_string())

    # Same-strategy LIVE vs PAPER window overlap check (to prove zero/minimal overlap due to demotion!)
    print("\nSame-strategy_id LIVE vs PAPER condition_id overlap (all observed windows):")
    for sid in ["POLY-LIVE-RGMM5M", "POLY-LIVE-CREV5M", "POLY-LIVE-CREV15M", "POLY-LIVE-CLASSIC5M", "POLY-ALMACH-BTC5M", "POLY-PURE-BTC15M", "POLY-PURE-BTC5M-L1"]:
        c_l = set(wr[(wr["strategy_id"] == sid) & (wr["mode"] == "LIVE")]["condition_id"])
        c_p = set(wr[(wr["strategy_id"] == sid) & (wr["mode"] == "PAPER")]["condition_id"])
        t_l = set(wr[(wr["strategy_id"] == sid) & (wr["mode"] == "LIVE") & wr["traded"]]["condition_id"])
        t_p = set(wr[(wr["strategy_id"] == sid) & (wr["mode"] == "PAPER") & wr["traded"]]["condition_id"])
        print(f"  {sid:22s}: LIVE_obs={len(c_l):3d}, PAPER_obs={len(c_p):3d}, obs_overlap={len(c_l & c_p):2d} | LIVE_trd={len(t_l):2d}, PAPER_trd={len(t_p):3d}, trd_overlap={len(t_l & t_p):2d}")

    # Same-family head-to-head where LIVE submitted an order (even if rejected!) and PAPER traded!
    oe_sub_build = oe[(oe["event_type"] == "SUBMIT_TAKER") & (oe["intent"] == "BUILD")].copy()
    ev_sets = oe.groupby("order_id")["event_type"].apply(set).to_dict()
    oe_sub_build["filled"] = oe_sub_build["order_id"].map(lambda x: "FILLED" in ev_sets.get(x, set()))
    oe_sub_build["rejected"] = oe_sub_build["order_id"].map(lambda x: "REJECTED" in ev_sets.get(x, set()))

    # ==================================================================
    # SECTION 2C: FAK MISS RATE, ADVERSE SELECTION & LIVE LATENCY
    # ==================================================================
    section_banner("SECTION 2C: FAK MISS RATE, ADVERSE FILL SELECTION & LIVE LATENCY (order_events)")
    oe_sub_build["canon_winner"] = oe_sub_build["condition_id"].map(lambda c: canon_map.get(str(c), (None, "none"))[0])
    oe_sub_build["submit_ask"] = np.where(oe_sub_build["outcome"] == "Up", oe_sub_build["up_ask"], oe_sub_build["dn_ask"])
    oe_sub_build["would_win"] = oe_sub_build["outcome"] == oe_sub_build["canon_winner"]

    # Join post-submit book drift from market_tape
    mt_oe = mt[mt["condition_id"].isin(oe_sub_build["condition_id"].unique())].sort_values("ts_ms")
    mt_by_cid = {cid: grp for cid, grp in mt_oe.groupby("condition_id")}

    drift_05, drift_15, drift_50 = [], [], []
    for _, r in oe_sub_build.iterrows():
        grp = mt_by_cid.get(r["condition_id"])
        d05 = d15 = d50 = float("nan")
        if grp is not None and len(grp) > 0:
            ts_arr = grp["ts_ms"].values
            ask_arr = (grp["up_ask"] if r["outcome"] == "Up" else grp["dn_ask"]).values
            for target_ms, idx_out in [(500, 0), (1500, 1), (5000, 2)]:
                pos = int(np.searchsorted(ts_arr, r["ts_ms"] + target_ms))
                val = float("nan")
                if pos < len(ts_arr) and (ts_arr[pos] - (r["ts_ms"] + target_ms)) <= 3000:
                    val = float(ask_arr[pos] - r["submit_ask"])
                if idx_out == 0:
                    d05 = val
                elif idx_out == 1:
                    d15 = val
                else:
                    d50 = val
        drift_05.append(d05)
        drift_15.append(d15)
        drift_50.append(d50)
    oe_sub_build["ask_chg_05s"] = drift_05
    oe_sub_build["ask_chg_15s"] = drift_15
    oe_sub_build["ask_chg_50s"] = drift_50

    valid_sb = oe_sub_build[oe_sub_build["canon_winner"].isin(["Up", "Down"])]
    print("--- Order-Level BUILD Taker FAK: FILLED vs REJECTED ---")
    ord_fak = valid_sb.groupby(["strategy_id", "filled"]).agg(
        orders=("order_id", "count"),
        cids=("condition_id", "nunique"),
        wr=("would_win", "mean"),
        avg_ask=("submit_ask", "mean"),
        avg_limit=("price", "mean"),
        edge_vs_ask=("would_win", lambda s: s.mean() - valid_sb.loc[s.index, "submit_ask"].mean()),
        ask_chg_05s=("ask_chg_05s", "mean"),
        ask_chg_15s=("ask_chg_15s", "mean"),
        ask_chg_50s=("ask_chg_50s", "mean"),
    )
    print(ord_fak.round(4).to_string())

    # Window-level BUILD Taker (filled outcome on filled windows vs first attempt outcome on missed windows)
    win_rows = []
    for (sid, cid), g in valid_sb.groupby(["strategy_id", "condition_id"]):
        g_s = g.sort_values("ts_ms")
        fil_rows = g_s[g_s["filled"]]
        if len(fil_rows) > 0:
            ref = fil_rows.iloc[0]
            any_fil = True
        else:
            ref = g_s.iloc[0]
            any_fil = False
        win_rows.append(
            {
                "strategy_id": sid,
                "condition_id": cid,
                "any_filled": any_fil,
                "attempts": len(g_s),
                "outcome": ref["outcome"],
                "submit_ask": ref["submit_ask"],
                "limit_px": ref["price"],
                "would_win": bool(ref["would_win"]),
                "ask_chg_05s": ref["ask_chg_05s"],
                "ask_chg_15s": ref["ask_chg_15s"],
            }
        )
    df_wfak = pd.DataFrame(win_rows)
    print("\n--- Window-Level BUILD Taker FAK: FILLED windows vs COMPLETELY MISSED windows ---")
    print(
        df_wfak.groupby(["strategy_id", "any_filled"])
        .agg(
            windows=("condition_id", "count"),
            avg_attempts=("attempts", "mean"),
            wr=("would_win", "mean"),
            avg_ask=("submit_ask", "mean"),
            edge_vs_ask=("would_win", lambda s: s.mean() - df_wfak.loc[s.index, "submit_ask"].mean()),
            ask_chg_05s=("ask_chg_05s", "mean"),
            ask_chg_15s=("ask_chg_15s", "mean"),
        )
        .round(4)
        .to_string()
    )

    # Live Latency Distribution vs Paper Hardcoded Latency
    print("\n--- Live Order Latency (ms) by Event Type vs Paper Simulator Defaults (120ms Maker / 200ms Taker) ---")
    lat = oe.dropna(subset=["latency_ms"])
    print(
        lat.groupby("event_type")["latency_ms"]
        .agg(
            n="count",
            mean="mean",
            p50="median",
            p75=lambda s: s.quantile(0.75),
            p90=lambda s: s.quantile(0.90),
            max="max",
        )
        .round(1)
        .to_string()
    )

    # Live Taker Slippage (fill_px vs submit_ask) & Paper Hypothetical Latency Slippage
    oe_fil = oe[oe["event_type"] == "FILLED"][["order_id", "price", "qty", "latency_ms"]].rename(
        columns={"price": "fill_px", "qty": "fill_qty", "latency_ms": "fill_lat_ms"}
    )
    oe_slip = oe[oe["event_type"] == "SUBMIT_TAKER"].merge(oe_fil, on="order_id", how="inner")
    oe_slip["submit_ask"] = np.where(oe_slip["outcome"] == "Up", oe_slip["up_ask"], oe_slip["dn_ask"])
    oe_slip["slip_vs_ask"] = oe_slip["fill_px"] - oe_slip["submit_ask"]
    print("\n--- Live Taker Fill Slippage (fill_px - submit_ask) ---")
    print(
        oe_slip.groupby(["strategy_id", "intent"])
        .agg(
            n=("order_id", "count"),
            med_lat_ms=("fill_lat_ms", "median"),
            mean_lat_ms=("fill_lat_ms", "mean"),
            avg_sub_ask=("submit_ask", "mean"),
            avg_fill_px=("fill_px", "mean"),
            avg_slip=("slip_vs_ask", "mean"),
            pct_worse=("slip_vs_ask", lambda s: (s > 1e-6).mean() * 100),
            pct_better=("slip_vs_ask", lambda s: (s < -1e-6).mean() * 100),
        )
        .round(4)
        .to_string()
    )

    # Paper Taker Fill Markout at +0.5s, +1.5s, +5.0s vs market_tape (shows what real latency would do to paper!)
    paper_taker = fills[(fills["mode"] == "PAPER") & (fills["liquidity"] == "TAKER") & (fills["intent"] == "BUILD")].copy()
    mt_pt = mt[mt["condition_id"].isin(paper_taker["condition_id"].unique())].sort_values("ts_ms")
    mt_pt_by_cid = {cid: grp for cid, grp in mt_pt.groupby("condition_id")}
    pt_rows = []
    for _, r in paper_taker.iterrows():
        grp = mt_pt_by_cid.get(r["condition_id"])
        if grp is None or len(grp) == 0:
            continue
        ts_arr = grp["ts_ms"].values
        ask_arr = (grp["up_ask"] if r["outcome"] == "Up" else grp["dn_ask"]).values
        bid_arr = (grp["up_bid"] if r["outcome"] == "Up" else grp["dn_bid"]).values
        rec: dict[str, Any] = {"strategy_id": r["strategy_id"], "family": r["family"], "fill_px": r["price"]}
        for tag, dms in [("05s", 500), ("15s", 1500), ("50s", 5000)]:
            pos = int(np.searchsorted(ts_arr, r["ts_ms"] + dms))
            if pos < len(ts_arr) and (ts_arr[pos] - (r["ts_ms"] + dms)) <= 3000:
                rec[f"ask_vs_fill_{tag}"] = float(ask_arr[pos] - r["price"])
                rec[f"mid_vs_fill_{tag}"] = float(0.5 * (ask_arr[pos] + bid_arr[pos]) - r["price"])
            else:
                rec[f"ask_vs_fill_{tag}"] = float("nan")
                rec[f"mid_vs_fill_{tag}"] = float("nan")
        pt_rows.append(rec)
    df_pt = pd.DataFrame(pt_rows)
    if len(df_pt) > 0:
        print("\n--- PAPER Taker BUILD Fills: Post-Fill Book Ask & Mid Drift (+0.5s, +1.5s, +5.0s) ---")
        print(
            df_pt.groupby("family")
            .agg(
                n=("fill_px", "count"),
                avg_fill_px=("fill_px", "mean"),
                ask_05s=("ask_vs_fill_05s", "mean"),
                ask_15s=("ask_vs_fill_15s", "mean"),
                ask_50s=("ask_vs_fill_50s", "mean"),
                mid_50s=("mid_vs_fill_50s", "mean"),
                pct_miss_2c_05s=("ask_vs_fill_05s", lambda s: (s > 0.02 + 1e-9).mean() * 100),
                pct_miss_4c_05s=("ask_vs_fill_05s", lambda s: (s > 0.04 + 1e-9).mean() * 100),
            )
            .round(4)
            .to_string()
        )

    # Live-Only Deep-Discount Toxic Fill Anomaly
    section_banner("SECTION 2D: LIVE-ONLY DEEP-DISCOUNT TOXIC FILL ANOMALY (qty > 10 & price < 0.35)")
    live_t_fills = fills[(fills["mode"] == "LIVE") & (fills["liquidity"] == "TAKER")].copy()
    live_t_fills["canon_winner"] = live_t_fills["condition_id"].map(lambda c: canon_map.get(str(c), (None, "none"))[0])
    live_t_fills["won"] = live_t_fills["outcome"] == live_t_fills["canon_winner"]
    tox = live_t_fills[(live_t_fills["qty"] > 10.0) & (live_t_fills["price"] < 0.35)]
    print(f"Count={len(tox)} | Wins={int(tox['won'].sum())} | Losses={int((~tox['won']).sum())} | Total Cost=${tox['notional'].sum():.2f} | Total PnL=${(np.where(tox['won'], tox['qty'], 0.0) - tox['notional']).sum():+.2f}")
    print(tox[["ts_utc", "strategy_id", "interval_mins", "outcome", "qty", "price", "notional", "fee", "canon_winner", "won"]].to_string(index=False))

    # ==================================================================
    # SECTION 3: EDGE ANATOMY OF WINNERS VS LOSERS
    # ==================================================================
    section_banner("SECTION 3: EDGE ANATOMY (ALL FILLS & BUILD-ONLY FILLS, CANONICAL WINNER)")
    f = fills.copy()
    f["canon_winner"] = f["condition_id"].map(lambda c: canon_map.get(str(c), (None, "none"))[0])
    f = f[f["canon_winner"].isin(["Up", "Down"])].copy()
    f["won"] = (f["outcome"] == f["canon_winner"]).astype(float)
    f["fee_sh"] = (f["fee"] / f["qty"].replace(0, np.nan)).fillna(0.0)
    f["ev_sh"] = f["won"] - f["price"] - f["fee_sh"]
    f["dpnl"] = f["qty"] * f["ev_sh"]
    f["win_start_sec"] = f["condition_id"].map(lambda c: ws_map.get(str(c), float("nan")))
    f["t_rel"] = (f["ts_ms"] / 1000.0) - f["win_start_sec"]
    f["t_frac"] = f["t_rel"] / (f["interval_mins"] * 60.0)
    f["utc_hour"] = pd.to_datetime(f["ts_utc"], utc=True, format="mixed").dt.hour
    f["session"] = pd.cut(
        f["utc_hour"],
        bins=[-1, 7, 13, 21, 24],
        labels=["Asia (00-08)", "Europe (08-14)", "US (14-22)", "Late (22-24)"],
    )

    px_bins = [0.0, 0.25, 0.35, 0.45, 0.55, 0.65, 0.80, 1.01]
    px_labels = ["<0.25", "0.25-0.35", "0.35-0.45", "0.45-0.55", "0.55-0.65", "0.65-0.80", ">0.80"]
    f["px_bucket"] = pd.cut(f["price"], bins=px_bins, labels=px_labels, right=False)

    tf_bins = [-10.0, 0.0, 0.20, 0.50, 0.80, 10.0]
    tf_labels = ["pre-open (<0%)", "0-20%", "20-50%", "50-80%", "80-100%"]
    f["t_bucket"] = pd.cut(f["t_frac"], bins=tf_bins, labels=tf_labels, right=False)

    def summarize_edge(df_in: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
        g = df_in.groupby(group_cols, observed=False).agg(
            n=("id", "count"),
            wr=("won", "mean"),
            avg_px=("price", "mean"),
            fee_sh=("fee_sh", "mean"),
            ev_sh=("ev_sh", "mean"),
            cost=("notional", "sum"),
            pnl=("dpnl", "sum"),
        )
        g["roi%"] = g["pnl"] / g["cost"].replace(0, np.nan) * 100.0
        return g.round(4)

    fb = f[f["intent"] == "BUILD"].copy()

    print("\n--- 3A-1. Entry Price Bucket: ALL FILLS (LIVE vs PAPER) ---")
    for mode in ["LIVE", "PAPER"]:
        print(f"\n[{mode} - ALL FILLS, n={(f['mode']==mode).sum()}]")
        print(summarize_edge(f[f["mode"] == mode], ["px_bucket"]).to_string())

    print("\n--- 3A-2. Entry Price Bucket: BUILD-ONLY FILLS (LIVE vs PAPER) ---")
    for mode in ["LIVE", "PAPER"]:
        print(f"\n[{mode} - BUILD ONLY, n={(fb['mode']==mode).sum()}]")
        print(summarize_edge(fb[fb["mode"] == mode], ["px_bucket"]).to_string())

    print("\n--- 3A-3. BUILD-ONLY Entry Price Bucket x Interval Group (LIVE vs PAPER) ---")
    fb["iv_grp"] = np.where(fb["interval_mins"] == 5, "5m", np.where(fb["interval_mins"] == 15, "15m", "60m/240m"))
    for mode in ["LIVE", "PAPER"]:
        print(f"\n[{mode} - BUILD ONLY by Interval x Price Bucket]")
        tbl = summarize_edge(fb[fb["mode"] == mode], ["iv_grp", "px_bucket"])
        print(tbl[tbl["n"] > 0].to_string())

    print("\n--- 3B. Time-in-Window Fraction (t_rel / interval_sec): BUILD-ONLY (LIVE vs PAPER) ---")
    for mode in ["LIVE", "PAPER"]:
        print(f"\n[{mode} - BUILD ONLY by t_rel bucket]")
        print(summarize_edge(fb[fb["mode"] == mode], ["t_bucket"]).to_string())

    print("\n--- 3C. Liquidity (MAKER vs TAKER), Side (Up vs Down), Intent, Session ---")
    print("\n[By Mode x Intent x Liquidity (ALL FILLS)]")
    print(summarize_edge(f, ["mode", "intent", "liquidity"]).to_string())
    print("\n[By Mode x Liquidity (BUILD ONLY)]")
    print(summarize_edge(fb, ["mode", "liquidity"]).to_string())
    print("\n[By Mode x Outcome (BUILD ONLY)]")
    print(summarize_edge(fb, ["mode", "outcome"]).to_string())
    print("\n[By Mode x Trading Session (BUILD ONLY)]")
    print(summarize_edge(fb, ["mode", "session"]).to_string())
    print("\n[By UTC Hour (LIVE BUILD ONLY, hours with n>=5)]")
    hr_l = summarize_edge(fb[fb["mode"] == "LIVE"], ["utc_hour"])
    print(hr_l[hr_l["n"] >= 5].to_string())
    print("\n[By UTC Hour (PAPER BUILD ONLY, hours with n>=10)]")
    hr_p = summarize_edge(fb[fb["mode"] == "PAPER"], ["utc_hour"])
    print(hr_p[hr_p["n"] >= 10].to_string())

    # 3D: Volatility & Intel Regime Join
    section_banner("SECTION 3D: VOLATILITY & INTEL REGIME EDGE ANATOMY (BUILD-ONLY FILLS)")
    # Join nearest market_tape sigma_1m_bps per (symbol, ts_ms) and intel_snapshots per (symbol, ts_ms)
    mt_sig = mt.dropna(subset=["sigma_1m_bps"])[["ts_ms", "symbol", "sigma_1m_bps"]].sort_values("ts_ms")
    fb_s = fb.sort_values("ts_ms").copy()
    fb_sig = pd.merge_asof(
        fb_s,
        mt_sig,
        on="ts_ms",
        by="symbol",
        direction="nearest",
        tolerance=120_000,
    )
    intel_s = intel.sort_values("ts_ms").copy()
    fb_int = pd.merge_asof(
        fb_sig.sort_values("ts_ms"),
        intel_s[
            [
                "ts_ms",
                "symbol",
                "spot_rv_60m_bps",
                "iv_rv60_ratio",
                "perp_spot_basis_bps",
                "spot_ofi_5m",
                "cb_prem_z_4h",
            ]
        ],
        on="ts_ms",
        by="symbol",
        direction="backward",
        tolerance=180_000,
    )

    print(f"BUILD fills joined with market_tape sigma_1m_bps : {fb_int['sigma_1m_bps'].notna().sum():,} / {len(fb_int):,}")
    print(f"BUILD fills joined with intel_snapshots (Dec 8-10): {fb_int['iv_rv60_ratio'].notna().sum():,} / {len(fb_int):,}")

    # Signed directional intel features (positive = aligned with our bet outcome)
    sgn = np.where(fb_int["outcome"] == "Up", 1.0, -1.0)
    fb_int["signed_ofi_5m"] = sgn * fb_int["spot_ofi_5m"]
    fb_int["signed_cb_z"] = sgn * fb_int["cb_prem_z_4h"]

    fb_int["sig_bucket"] = pd.cut(
        fb_int["sigma_1m_bps"],
        bins=[0, 8, 12, 18, 25, 200],
        labels=["<8bp", "8-12bp", "12-18bp", "18-25bp", ">25bp"],
    )
    fb_int["ivrv_bucket"] = pd.cut(
        fb_int["iv_rv60_ratio"],
        bins=[0, 0.90, 1.10, 1.35, 10.0],
        labels=["<0.90 (RV>IV)", "0.90-1.10", "1.10-1.35", ">1.35 (IV>>RV)"],
    )
    fb_int["basis_bucket"] = pd.cut(
        fb_int["perp_spot_basis_bps"],
        bins=[-1000, -5.0, -2.5, 0.0, 1000],
        labels=["<-5bp (deep disc)", "-5 to -2.5bp", "-2.5 to 0bp", ">0bp (prem)"],
    )
    fb_int["ofi_bucket"] = pd.cut(
        fb_int["signed_ofi_5m"],
        bins=[-10, -0.10, -0.02, 0.02, 0.10, 10],
        labels=["strong counter (<-0.10)", "mild counter (-0.10..-0.02)", "neutral", "mild aligned (0.02..0.10)", "strong aligned (>0.10)"],
    )
    fb_int["cbz_bucket"] = pd.cut(
        fb_int["signed_cb_z"],
        bins=[-100, -1.0, -0.3, 0.3, 1.0, 100],
        labels=["counter (z<-1)", "mild counter", "neutral", "mild aligned", "aligned (z>1)"],
    )

    for col, label in [
        ("sig_bucket", "sigma_1m_bps"),
        ("ivrv_bucket", "iv_rv60_ratio"),
        ("basis_bucket", "perp_spot_basis_bps"),
        ("ofi_bucket", "signed spot_ofi_5m (positive = with trade)"),
        ("cbz_bucket", "signed cb_prem_z_4h (positive = with trade)"),
    ]:
        sub = fb_int[fb_int[col].notna()]
        print(f"\n--- BUILD ONLY by {label} (n={len(sub)}) ---")
        for mode in ["LIVE", "PAPER"]:
            sm = sub[sub["mode"] == mode]
            if len(sm) == 0:
                continue
            print(f"  [{mode}, n={len(sm)}]")
            print(summarize_edge(sm, [col]).to_string())

    # ==================================================================
    # SECTION 4: LIVE-SURVIVABLE WINNERS & $/DAY CAPACITY ESTIMATES
    # ==================================================================
    section_banner("SECTION 4: LIVE-SURVIVABLE POSITIVE-EV CANDIDATE BUCKETS & $/DAY CEILING")
    # Show top positive-EV LIVE strategies (reported vs canonical) + key fixed scenarios
    live_fam = df_sid[(df_sid["mode"] == "LIVE") & (df_sid["trd"] > 0)].copy()
    print("--- All LIVE Strategy Buckets Ranked by Canonical $/day ---")
    print(
        live_fam[
            ["strategy_id", "family", "iv", "obs", "trd", "wr%", "avg_bld_px", "cost", "fees", "pnl", "roi%", "usd_day", "canon_pnl", "canon_roi%", "canon_usd_day", "wrong_res", "max_dd", "pf"]
        ]
        .sort_values("canon_usd_day", ascending=False)
        .to_string(index=False)
    )

    # Quantify impact of removing the 5 failure modes in LIVE
    print("\n--- Quantified Dollar Impact of Top Failure Modes in LIVE ---")
    # 1. Toxic sub-0.35 deep-discount fills (qty>10, px<0.35)
    tox_loss = float((np.where(tox["won"], tox["qty"], 0.0) - tox["notional"]).sum())
    # 2. LIVE BUILD in 0.55-0.65 coin-flip zone
    mid_live = fb[(fb["mode"] == "LIVE") & (fb["px_bucket"] == "0.55-0.65")]
    mid_loss = float(mid_live["dpnl"].sum())
    # 3. LIVE BUILD MAKER overall
    mk_live = fb[(fb["mode"] == "LIVE") & (fb["liquidity"] == "MAKER")]
    mk_loss = float(mk_live["dpnl"].sum())
    # 4. LIVE >0.85 late-tail pure_poly / almach losses
    pure_live = wr[(wr["mode"] == "LIVE") & (wr["family"].isin(["pure_poly", "almach"])) & wr["traded"]]
    pure_pnl = float(pure_live["canon_pnl"].sum())
    # 5. Live CREV15M FAK missed alpha (11 completely missed windows)
    crev15_miss = df_wfak[(df_wfak["strategy_id"] == "POLY-LIVE-CREV15M") & (~df_wfak["any_filled"])]
    crev15_miss_ev = float((crev15_miss["would_win"].astype(float) - crev15_miss["submit_ask"] - 0.011).sum() * 6.0) if len(crev15_miss) else 0.0

    print(f"  1. Toxic live deep-discount fills (7 fills, qty>10, px<0.35, 0% WR) : ${tox_loss:+.2f}")
    print(f"  2. Coin-flip zone 0.55-0.65 LIVE BUILD (n={len(mid_live)}, WR={mid_live['won'].mean()*100:.1f}%) : ${mid_loss:+.2f}")
    print(f"  3. LIVE MAKER BUILD adverse selection (n={len(mk_live)}, WR={mk_live['won'].mean()*100:.1f}%)  : ${mk_loss:+.2f}")
    print(f"  4. Late-window >0.85 favorite chasing (pure_poly + almach LIVE)     : ${pure_pnl:+.2f} (on ${pure_live['total_cost'].sum():.2f} cost)")
    print(f"  5. CREV15M missed FAK alpha (11 missed windows @ 6sh, WR={crev15_miss['would_win'].mean()*100:.1f}%) : ~${crev15_miss_ev:+.2f} left on table in 15h (~${crev15_miss_ev/(15/24):.2f}/day)")


if __name__ == "__main__":
    main()
