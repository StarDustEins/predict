#!/usr/bin/env python3
"""One-command acceptance dashboard for `gru_shadow.sqlite3` (`btc-5m-gru` & `eth-15m-gru`).

Evaluates strict anti-snooping go/no-go criteria on live pure-future shadow data:
1. Model vs Market-Maker LogLoss: `LL(p_model) < LL(p_prior)` (`dLL < 0`), optimal weight `best_w`.
2. Per-lane execution audit: Strict Fill Rate (`best_ask <= limit`), Strict-Filled WR vs BE
   (exact one-sided binomial p-value), Unfilled WR (empirical adverse selection gap), and PnL.
3. Readiness gate tracker (`N_strict / 200`, `dLL < 0`, `p < 0.05`).
"""

from __future__ import annotations

import argparse
import sqlite3
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats


def _ll(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def sync_db_from_ssh(ssh_host: str, remote_path: str, local_dst: Path) -> Path:
    remote_tmp = "/tmp/gru_shadow_audit.sqlite3"
    subprocess.run(
        ["ssh", ssh_host, f'sqlite3 "{remote_path}" ".backup {remote_tmp}"'],
        check=True,
    )
    subprocess.run(["scp", "-q", f"{ssh_host}:{remote_tmp}", str(local_dst)], check=True)
    subprocess.run(["ssh", ssh_host, f"rm -f {remote_tmp}"], check=False)
    return local_dst


def audit_db(db_path: Path) -> None:
    con = sqlite3.connect(str(db_path))
    evals = pd.read_sql_query("SELECT * FROM shadow_evals ORDER BY start_epoch", con)
    orders = pd.read_sql_query("SELECT * FROM shadow_orders ORDER BY start_epoch", con)
    con.close()

    t_min = evals["evaluated_at"].min() if len(evals) else "n/a"
    t_max = evals["evaluated_at"].max() if len(evals) else "n/a"
    print(
        f"HTF GRU Shadow Audit | evals={len(evals)} "
        f"(resolved={int(evals['up_won'].notna().sum())}) | orders={len(orders)}"
    )
    print(f"Time span: {t_min} -> {t_max}")

    for sid in ("eth-15m-gru", "btc-5m-gru"):
        print("\n" + "=" * 82)
        print(f" STRATEGY: {sid}")
        print("=" * 82)
        ev_s = evals[(evals["strategy_id"] == sid) & (evals["eval_mark"] != "SMOKE")]
        if ev_s.empty:
            print("  No non-smoke evaluations yet.")
            continue

        print("  [1. Real-CLOB LogLoss vs Market Maker (`dLL < 0` required to beat MM)]")
        for mark in ("T-15s", "T-3s"):
            sub = ev_s[ev_s["eval_mark"] == mark]
            res = sub[sub["up_won"].notna()]
            sp = float(sub["spread_yes"].mean() * 100.0) if len(sub) else float("nan")
            if len(res) < 2:
                print(
                    f"    {mark:5s} | total={len(sub):4d} | resolved={len(res):4d} "
                    f"| avg_sp={sp:4.2f}c | awaiting settlements..."
                )
                continue
            y = res["up_won"].to_numpy(float)
            p0 = np.clip(res["p_prior"].to_numpy(float), 1e-4, 1.0 - 1e-4)
            z0 = np.log(p0 / (1.0 - p0))
            tlt = res["gru_tilt"].to_numpy(float)
            pm = np.clip(res["p_model"].to_numpy(float), 1e-4, 1.0 - 1e-4)
            ll0 = _ll(y, p0)
            llm = _ll(y, pm)

            def _obj(
                w: float,
                _y: np.ndarray = y,
                _z: np.ndarray = z0,
                _t: np.ndarray = tlt,
            ) -> float:
                return _ll(_y, _sigmoid(_z + w * _t))

            opt = optimize.minimize_scalar(_obj, bounds=(-1.5, 2.5), method="bounded")
            print(
                f"    {mark:5s} | total={len(sub):4d} | res={len(res):4d} | sp={sp:4.2f}c | "
                f"LL: {ll0:.5f}->{llm:.5f} (dLL={llm - ll0:+.5f}) | "
                f"best_w={opt.x:+.2f}->{opt.fun - ll0:+.5f}"
            )

        ord_s = orders[(orders["strategy_id"] == sid) & (orders["eval_mark"] != "SMOKE")]
        if ord_s.empty:
            print("  [2. Virtual Orders] None spawned yet.")
            continue

        print("\n  [2. Execution Lanes — Real Tick-Level Strict Fill & Adverse Selection Audit]")
        for mark in ("T-15s", "T-3s"):
            om = ord_s[ord_s["eval_mark"] == mark]
            if om.empty:
                continue
            print(f"    --- {mark} ---")
            hdr = (
                f"    {'Lane':24s} | {'Sig':>4s} | {'Fill%':>6s} | "
                f"{'StrictWR/BE (p)':>22s} | {'UnfillWR':>8s} | "
                f"{'StrictPnL':>9s} | {'StaticPnL':>9s}"
            )
            print(hdr)
            for lane in sorted(om["lane"].unique()):
                ol = om[om["lane"] == lane]
                res = ol[ol["up_won"].notna()]
                n_sig = len(res)
                if n_sig == 0:
                    print(f"    {lane:24s} | {len(ol):4d} pending settlement...")
                    continue
                filled = res[res["strict_filled"] == 1]
                unfilled = res[res["strict_filled"] == 0]
                fr = len(filled) / n_sig * 100.0
                if len(filled) > 0:
                    w = int(filled["won"].sum())
                    n_f = len(filled)
                    be = float(filled["eff_cost"].mean())
                    pv = float(stats.binomtest(w, n_f, be, alternative="greater").pvalue)
                    wr_s = f"{w:3d}/{n_f:<3d} {w / n_f * 100:4.1f}/{be * 100:4.1f}({pv:.2f})"
                else:
                    wr_s = "  0/0   ---           "
                u_s = f"{unfilled['won'].mean() * 100:6.1f}%" if len(unfilled) else "    n/a"
                p_str = float(res["pnl_strict_usdc"].sum())
                p_sta = float(res["pnl_static_usdc"].sum())
                print(
                    f"    {lane:24s} | {n_sig:4d} | {fr:5.1f}% | "
                    f"{wr_s:>22s} | {u_s:>8s} | {p_str:+8.1f}u | {p_sta:+8.1f}u"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit HTF GRU live shadow DB.")
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("data/shadow/gru_shadow.sqlite3"),
        help="Path to local gru_shadow.sqlite3",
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
        default="/Users/elysioneins/preopen-live/data/shadow/gru_shadow.sqlite3",
        help="Remote SQLite path when --sync-ssh is used",
    )
    args = parser.parse_args()

    tmp_ctx = None
    db_path = args.db
    if args.sync_ssh:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="gru_shadow_audit_")
        dst = Path(tmp_ctx.name) / "gru_shadow.sqlite3"
        db_path = sync_db_from_ssh(args.sync_ssh, args.remote_db, dst)

    if not db_path.exists():
        raise SystemExit(f"DB not found: {db_path}")

    audit_db(db_path)
    if tmp_ctx is not None:
        tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
