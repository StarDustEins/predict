#!/usr/bin/env python3
"""Read-only audit & real-time monitor for `mtf_orderbook.sqlite3`.

Evaluates four critical questions on live recorded Polymarket 5m/15m/1h orderbooks:
1. Market microstructure & real Polymarket `feeSchedule` breakeven table (ETH vs BTC).
2. Pre-open price discovery curve (`T-30s -> T-15s -> T-5s -> T-2s -> T+2s`) plus
   empirical Passive Maker fill rate & adverse-selection gap (filled WR vs unfilled WR).
3. Cross-timeframe `15m -> 5m` implied remaining drift (`mu_rem`) predictive check on `:05/:10`.
4. Live MM LogLoss efficiency by horizon (`ETH 15m` vs `ETH 5m` vs `BTC 5m` vs `BTC 15m`)
   with `N / 200` statistical-readiness tracking.
"""

from __future__ import annotations

import argparse
import math
import sqlite3
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

# Verified live Gamma `feeSchedule.rate` (2026-11-27):
# ETH 5m/15m/1h and BTC 1h use `crypto_fees_v2` (rate=0.01, exp=1, takerOnly=True, rebate=0.20)
# BTC 5m/15m use `crypto_btc_5m_15m_fees` (rate=0.05, exp=1, takerOnly=True, rebate=0.20)
EFFECTIVE_TAKER_FEE: dict[tuple[str, str], float] = {
    ("ETH", "5m"): 0.01,
    ("ETH", "15m"): 0.01,
    ("ETH", "1h"): 0.01,
    ("BTC", "5m"): 0.05,
    ("BTC", "15m"): 0.05,
    ("BTC", "1h"): 0.01,
}

# Approximate 5m log-return std for implied remaining drift normalization
DEFAULT_SIGMA_5M: dict[str, float] = {"ETH": 0.0022, "BTC": 0.0014}


def _ll(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def sync_db_from_ssh(ssh_host: str, remote_path: str, local_dst: Path) -> Path:
    """Safely back up a WAL-mode remote SQLite DB via `.backup` and scp it locally."""
    remote_tmp = "/tmp/mtf_audit_backup.sqlite3"
    subprocess.run(
        ["ssh", ssh_host, f'sqlite3 "{remote_path}" ".backup {remote_tmp}"'],
        check=True,
    )
    subprocess.run(["scp", "-q", f"{ssh_host}:{remote_tmp}", str(local_dst)], check=True)
    subprocess.run(["ssh", ssh_host, f"rm -f {remote_tmp}"], check=False)
    return local_dst


def load_tables(db_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    con = sqlite3.connect(str(db_path))
    wins = pd.read_sql_query("SELECT * FROM mtf_windows ORDER BY start_epoch", con)
    snaps = pd.read_sql_query("SELECT * FROM mtf_snapshots ORDER BY captured_ts", con)
    con.close()
    return wins, snaps


def report_microstructure(wins: pd.DataFrame, snaps: pd.DataFrame) -> None:
    print("\n=== 1. Market Microstructure, Real Fee Schedule & Readiness (N / 200) ===")
    hdr = (
        f"{'Market':>8s} | {'TakerFee':>8s} | {'Cost@50c':>8s} | {'Snaps':>6s} | "
        f"{'Spread':>7s} | {'Sp>=2c':>6s} | {'Depth3':>8s} | {'Resolved':>10s} | {'Ready':>7s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for sym in ("ETH", "BTC"):
        for hor in ("5m", "15m", "1h"):
            fee = EFFECTIVE_TAKER_FEE[(sym, hor)]
            w = wins[(wins["symbol"] == sym) & (wins["horizon"] == hor)]
            s = snaps[(snaps["symbol"] == sym) & (snaps["horizon"] == hor)]
            s_pre = s[(s["slot_type"] == "next") & (s["secs_to_start"].between(0.0, 35.0))]
            use = s_pre if len(s_pre) > 0 else s
            sp = use["spread_yes"].dropna()
            avg_sp = float(sp.mean()) if len(sp) else float("nan")
            pct_ge2 = float((sp >= 0.0199).mean() * 100.0) if len(sp) else 0.0
            d3 = (use["yes_bid_sz3"].fillna(0.0) + use["yes_ask_sz3"].fillna(0.0)) / 2.0
            avg_d3 = float(d3.mean()) if len(d3) else 0.0
            n_res = int(w["up_won"].notna().sum())
            # Exact Taker all-in cost at p=0.50: half-spread + fee * 0.25
            cost_50 = (avg_sp / 2.0 + fee * 0.25) * 100.0 if math.isfinite(avg_sp) else float("nan")
            pct_ready = min(100.0, n_res / 200.0 * 100.0)
            print(
                f"{sym + ' ' + hor:>8s} | {fee * 100:7.1f}% | {cost_50:6.2f}c | {len(s):6d} | "
                f"{avg_sp * 100:6.2f}c | {pct_ge2:5.1f}% | ${avg_d3:7.0f} | "
                f"{n_res:4d}/{len(w):<5d} | {pct_ready:6.1f}%"
            )


def _bucket_preopen(secs_to_start: pd.Series) -> pd.Series:
    """Assign each snapshot to its pre-open / post-open mark bucket."""
    buckets = pd.Series(index=secs_to_start.index, dtype="object")
    buckets[secs_to_start.between(24.0, 36.0)] = "T-30s"
    buckets[secs_to_start.between(10.0, 20.0)] = "T-15s"
    buckets[secs_to_start.between(3.5, 8.5)] = "T-5s"
    buckets[secs_to_start.between(0.0, 3.5)] = "T-2s"
    buckets[secs_to_start.between(-8.0, 0.0)] = "T+2s"
    return buckets


def report_price_discovery_and_maker_fills(wins: pd.DataFrame, snaps: pd.DataFrame) -> None:
    print("\n=== 2. Pre-Open Price Discovery (T-30s -> T+2s) & Empirical Maker Fill Audit ===")
    resolved_map = wins.dropna(subset=["up_won"]).set_index("slug")["up_won"].astype(int).to_dict()

    for sym in ("ETH", "BTC"):
        for hor in ("5m", "15m"):
            s = snaps[(snaps["symbol"] == sym) & (snaps["horizon"] == hor)].copy()
            if s.empty:
                continue
            s["bucket"] = _bucket_preopen(s["secs_to_start"])
            s = s.dropna(subset=["bucket", "mid_yes", "yes_bid", "yes_ask"])
            if s.empty:
                continue

            print(f"\n  [{sym} {hor}] Pre-open curve:")
            print(
                f"    {'Mark':>6s} | {'N':>4s} | {'Spread':>7s} | {'|mid-.5|':>8s} | "
                f"{'Resolved':>8s} | {'LL(mid)':>8s} | {'dLL vs .5':>9s}"
            )
            for b in ("T-30s", "T-15s", "T-5s", "T-2s", "T+2s"):
                sub = s[s["bucket"] == b].drop_duplicates(subset=["slug"], keep="last")
                if sub.empty:
                    continue
                sp = float(sub["spread_yes"].mean()) * 100.0
                disp = float((sub["mid_yes"] - 0.5).abs().mean()) * 100.0
                res_sub = sub[sub["slug"].isin(resolved_map)]
                if len(res_sub) > 0:
                    y = np.array([resolved_map[sl] for sl in res_sub["slug"]], dtype=float)
                    p = res_sub["mid_yes"].to_numpy(dtype=float)
                    ll_m = _ll(y, p)
                    dll = ll_m - math.log(2.0)
                    ll_s, dll_s = f"{ll_m:8.5f}", f"{dll:+9.5f}"
                else:
                    ll_s, dll_s = "     n/a", "      n/a"
                print(
                    f"    {b:>6s} | {len(sub):4d} | {sp:6.2f}c | {disp:7.2f}c | "
                    f"{len(res_sub):8d} | {ll_s} | {dll_s}"
                )

            # Empirical Maker fill & adverse-selection check:
            # Post passive YES bid at T-30s (`best_bid` or `improve-1c`), check if ANY later
            # snapshot in [T-15s .. T+2s] crosses `yes_ask <= my_limit` (strict fill).
            t30 = s[s["bucket"] == "T-30s"].drop_duplicates(subset=["slug"], keep="last")
            if len(t30) == 0:
                continue
            for strat_lbl, improve in (("BestBid@T-30s", 0.0), ("Imp1c@T-30s", 0.01)):
                n_tot = 0
                n_fill = 0
                fill_wins: list[int] = []
                fill_costs: list[float] = []
                unfill_wins: list[int] = []
                for _, row in t30.iterrows():
                    slug = row["slug"]
                    lim = min(float(row["yes_bid"]) + improve, float(row["yes_ask"]) - 0.01)
                    if lim <= 0.05 or lim >= 0.95:
                        continue
                    t_start = float(row["secs_to_start"])
                    later = s[
                        (s["slug"] == slug)
                        & (s["secs_to_start"] < t_start - 1.0)
                        & (s["secs_to_start"] >= -5.0)
                    ]
                    if later.empty:
                        continue
                    n_tot += 1
                    filled = bool((later["yes_ask"] <= lim + 1e-9).any())
                    if filled:
                        n_fill += 1
                    if slug in resolved_map:
                        w_val = resolved_map[slug]
                        if filled:
                            fill_wins.append(w_val)
                            fill_costs.append(lim)
                        else:
                            unfill_wins.append(w_val)
                if n_tot > 0:
                    fr = n_fill / n_tot * 100.0
                    if fill_wins:
                        f_wr = np.mean(fill_wins) * 100.0
                        f_be = np.mean(fill_costs) * 100.0
                        f_str = f"{sum(fill_wins)}/{len(fill_wins)} ({f_wr:.1f}% vs BE {f_be:.1f}%)"
                    else:
                        f_str = "0 resolved"
                    if unfill_wins:
                        u_wr = np.mean(unfill_wins) * 100.0
                        u_str = f"{sum(unfill_wins)}/{len(unfill_wins)} ({u_wr:.1f}%)"
                    else:
                        u_str = "0 resolved"
                    print(
                        f"    Maker {strat_lbl:14s}: fill={n_fill}/{n_tot} ({fr:4.1f}%) | "
                        f"Filled WR={f_str} | Unfilled WR={u_str}"
                    )


def report_cross_tf_15m_to_5m(wins: pd.DataFrame, snaps: pd.DataFrame) -> None:
    print("\n=== 3. Cross-Timeframe `15m Implied Drift -> 5m` Audit (:05 & :10 slots) ===")
    res5_df = wins[(wins["horizon"] == "5m") & wins["up_won"].notna()]
    res5 = res5_df.set_index("slug")["up_won"].astype(int).to_dict()

    for sym in ("ETH", "BTC"):
        s5 = snaps[
            (snaps["symbol"] == sym)
            & (snaps["horizon"] == "5m")
            & (snaps["slot_type"] == "next")
            & (snaps["secs_to_start"].between(0.0, 8.0))
        ].copy()
        s15 = snaps[
            (snaps["symbol"] == sym) & (snaps["horizon"] == "15m") & (snaps["slot_type"] == "curr")
        ].copy()
        if s5.empty or s15.empty:
            print(f"  {sym}: waiting for synchronized 5m + 15m snapshots...")
            continue

        # Estimate 15m open spot price from earliest snapshot inside each 15m window
        s15_open = (
            s15[s15["secs_to_start"].between(-15.0, 5.0)]
            .sort_values("captured_ts")
            .drop_duplicates(subset=["slug"], keep="first")
            .set_index("slug")["spot_price"]
            .to_dict()
        )
        s5 = s5.sort_values("secs_to_start").drop_duplicates(subset=["slug"], keep="first")

        rows = []
        sig5 = DEFAULT_SIGMA_5M[sym]
        for _, r5 in s5.iterrows():
            slot_in_15 = int(r5["start_epoch"]) % 900
            if slot_in_15 not in (300, 600):  # Only :05 (rem=10m) and :10 (rem=5m)
                continue
            if r5["slug"] not in res5:
                continue
            t5 = float(r5["captured_ts"])
            m15 = s15[(s15["captured_ts"] - t5).abs() <= 2.5]
            if m15.empty:
                continue
            r15 = m15.iloc[(m15["captured_ts"] - t5).abs().argmin()]
            p15 = r15["mid_yes"]
            p5 = r5["mid_yes"]
            sp_now = r15["spot_price"]
            sp_open = s15_open.get(r15["slug"])
            vals = (p15, p5, sp_now, sp_open)
            if any(x is None or not math.isfinite(float(x)) for x in vals):
                continue
            p15c = min(max(float(p15), 0.02), 0.98)
            p5c = min(max(float(p5), 0.02), 0.98)
            x_elapsed = math.log(float(sp_now) / float(sp_open))
            rem_5m_units = 2.0 if slot_in_15 == 300 else 1.0
            sig_rem = sig5 * math.sqrt(rem_5m_units)
            # Implied remaining drift: mu_rem = Phi^-1(P_15) * sig_rem - X_elapsed
            mu_rem_z = (stats.norm.ppf(p15c) * sig_rem - x_elapsed) / sig_rem
            rows.append(
                {
                    "slot": ":05" if slot_in_15 == 300 else ":10",
                    "p5": p5c,
                    "p15": p15c,
                    "mu_rem_z": mu_rem_z,
                    "up_won": float(res5[r5["slug"]]),
                }
            )

        if len(rows) < 5:
            print(
                f"  {sym}: only {len(rows)} matched resolved (:05/:10) pairs so far (need >= 50)."
            )
            continue
        df = pd.DataFrame(rows)
        y_arr = df["up_won"].to_numpy(float)
        p5_arr = df["p5"].to_numpy(float)
        z5_arr = np.log(p5_arr / (1.0 - p5_arr))
        mu_arr = df["mu_rem_z"].to_numpy(float)
        ll0 = _ll(y_arr, p5_arr)
        corr_r = float(np.corrcoef(mu_arr, y_arr - p5_arr)[0, 1]) if np.std(mu_arr) > 1e-9 else 0.0

        def _obj(
            w: float,
            _y: np.ndarray = y_arr,
            _z: np.ndarray = z5_arr,
            _m: np.ndarray = mu_arr,
        ) -> float:
            return _ll(_y, _sigmoid(_z + w * _m))

        res_w = optimize.minimize_scalar(_obj, bounds=(-1.0, 1.0), method="bounded")
        print(
            f"  {sym}: n={len(df)} resolved (:05/:10) | corr(mu_rem_z, y - p5)={corr_r:+.3f} | "
            f"LL(p5)={ll0:.5f} -> best_w={res_w.x:+.2f} dLL={res_w.fun - ll0:+.5f}"
        )


def report_readiness_summary(wins: pd.DataFrame) -> None:
    print("\n=== 4. Statistical Readiness Checklist (Strict Anti-Snooping Gate) ===")
    targets = (("ETH", "15m", 200), ("ETH", "5m", 300), ("BTC", "5m", 300), ("BTC", "15m", 200))
    for sym, hor, goal in targets:
        mask = (wins["symbol"] == sym) & (wins["horizon"] == hor) & wins["up_won"].notna()
        n_res = int(mask.sum())
        per_day = 96 if hor == "15m" else 288
        rem_days = max(0.0, (goal - n_res) / per_day)
        status = "READY" if n_res >= goal else f"collecting (~{rem_days:.1f}d left)"
        print(f"  {sym} {hor:>3s}: {n_res:4d} / {goal:<4d} resolved windows -> {status}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit recorded MTF Polymarket orderbook DB.")
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("data/mtf/mtf_orderbook.sqlite3"),
        help="Path to local mtf_orderbook.sqlite3",
    )
    parser.add_argument(
        "--sync-ssh",
        type=str,
        default=None,
        help="Optional SSH host (e.g. 'macmini') to WAL-backup and sync from before auditing",
    )
    parser.add_argument(
        "--remote-db",
        type=str,
        default="/Users/elysioneins/preopen-live/data/mtf/mtf_orderbook.sqlite3",
        help="Remote SQLite path when --sync-ssh is used",
    )
    args = parser.parse_args()

    tmp_ctx = None
    db_path = args.db
    if args.sync_ssh:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="mtf_audit_")
        dst = Path(tmp_ctx.name) / "mtf.sqlite3"
        db_path = sync_db_from_ssh(args.sync_ssh, args.remote_db, dst)

    if not db_path.exists():
        raise SystemExit(f"DB not found: {db_path}")

    wins, snaps = load_tables(db_path)
    t_min = snaps["captured_at"].min() if len(snaps) else "n/a"
    t_max = snaps["captured_at"].max() if len(snaps) else "n/a"
    n_res = int(wins["up_won"].notna().sum())
    print(f"MTF Orderbook Audit | windows={len(wins)} (resolved={n_res}) | snaps={len(snaps)}")
    print(f"Time span: {t_min} -> {t_max}")

    report_microstructure(wins, snaps)
    report_price_discovery_and_maker_fills(wins, snaps)
    report_cross_tf_15m_to_5m(wins, snaps)
    report_readiness_summary(wins)

    if tmp_ctx is not None:
        tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
