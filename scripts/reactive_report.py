#!/usr/bin/env python3
"""Quick audit report for `reactive_paper.sqlite3`."""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path


def _print_trade_section(
    con: sqlite3.Connection, title: str, tag_filter: str | None
) -> None:
    where = "WHERE run_tag = ?" if tag_filter is not None else ""
    params: tuple[str, ...] = (tag_filter,) if tag_filter is not None else ()
    takers = con.execute(
        f"""
        SELECT symbol, horizon_min, COUNT(*), SUM(settled),
               SUM(
                 CASE WHEN settled=1 AND COALESCE(exit_pnl_usd, hold_pnl_usd)>0 THEN 1 ELSE 0 END
               ),
               ROUND(AVG(slip_1200ms_c), 2),
               ROUND(SUM(CASE WHEN settled=1 THEN fill_cost_usd ELSE 0 END), 2),
               ROUND(SUM(CASE WHEN settled=1 THEN hold_pnl_usd ELSE 0 END), 2),
               SUM(CASE WHEN settled=1 AND exit_triggered=1 THEN 1 ELSE 0 END),
               ROUND(
                 SUM(CASE WHEN settled=1 THEN COALESCE(exit_pnl_usd, hold_pnl_usd) ELSE 0 END), 2
               )
        FROM taker_trades {where} GROUP BY symbol, horizon_min ORDER BY symbol, horizon_min
        """,
        params,
    ).fetchall()
    print(f"\n=== TAKER_15M [{title}] (1.2s Delayed Real-Depth Fills, Gamma Fee) ===")
    for sym, h, n, st, w, slip, vol, hpnl, ex_n, epnl in takers:
        st_i = int(st or 0)
        w_i = int(w or 0)
        vol_f = float(vol or 0.0)
        hpnl_f = float(hpnl or 0.0)
        epnl_f = float(epnl or 0.0)
        wr = (w_i / st_i * 100.0) if st_i else 0.0
        roi = (hpnl_f / vol_f * 100.0) if vol_f else 0.0
        eroi = (epnl_f / vol_f * 100.0) if vol_f else 0.0
        print(
            f"  {sym} {h:2d}m | n={n:3d} settled={st_i:3d} win={w_i:3d} ({wr:4.1f}%) | "
            f"slip={float(slip or 0.0):+.2f}c | Hold=${hpnl_f:+7.2f} ({roi:+5.2f}%) | "
            f"DynExit(n={int(ex_n or 0)})=${epnl_f:+7.2f} ({eroi:+5.2f}%)"
        )

    cols_m = {r[1] for r in con.execute("PRAGMA table_info(maker_orders)").fetchall()}
    has_m_exit = "exit_pnl_usd" in cols_m
    has_mo10 = "markout_10s_c" in cols_m
    eff_m_expr = "COALESCE(exit_pnl_usd, hold_pnl_usd)" if has_m_exit else "hold_pnl_usd"
    ex_m_expr = (
        "SUM(CASE WHEN settled=1 AND status='FILLED' AND exit_triggered=1 THEN 1 ELSE 0 END)"
        if has_m_exit
        else "0"
    )
    mo_expr = (
        "ROUND(AVG(CASE WHEN status='FILLED' THEN markout_10s_c END), 2)"
        if has_mo10
        else "NULL"
    )
    makers = con.execute(
        f"""
        SELECT symbol, horizon_min, COUNT(*),
               SUM(CASE WHEN status='FILLED' THEN 1 ELSE 0 END),
               SUM(CASE WHEN settled=1 AND status='FILLED' THEN 1 ELSE 0 END),
               SUM(CASE WHEN settled=1 AND status='FILLED' AND {eff_m_expr}>0 THEN 1 ELSE 0 END),
               ROUND(SUM(CASE WHEN settled=1 AND status='FILLED' THEN notional_usd ELSE 0 END), 2),
               ROUND(SUM(CASE WHEN settled=1 AND status='FILLED' THEN hold_pnl_usd ELSE 0 END), 2),
               {ex_m_expr},
               ROUND(SUM(CASE WHEN settled=1 AND status='FILLED' THEN {eff_m_expr} ELSE 0 END), 2),
               {mo_expr}
        FROM maker_orders {where} GROUP BY symbol, horizon_min ORDER BY symbol, horizon_min
        """,
        params,
    ).fetchall()
    m_where = "WHERE settled=1 AND status='FILLED'" + (
        " AND run_tag = ?" if tag_filter is not None else ""
    )
    win_maker = {
        (sym, h): (wn, ww)
        for sym, h, wn, ww in con.execute(
            f"""
            SELECT symbol, horizon_min, COUNT(*), SUM(CASE WHEN wpnl>0 THEN 1 ELSE 0 END)
            FROM (
                SELECT symbol, horizon_min, slug, SUM({eff_m_expr}) wpnl
                FROM maker_orders
                {m_where}
                GROUP BY symbol, horizon_min, slug
            )
            GROUP BY symbol, horizon_min
            """,
            params,
        ).fetchall()
    }
    print(f"\n=== MAKER_POST [{title}] (0% Fee Passive Bid + Guardrails + DynExit) ===")
    for sym, h, n, fl, st, w, vol, hpnl, ex_n, epnl, mo10 in makers:
        fl_i = int(fl or 0)
        st_i = int(st or 0)
        w_i = int(w or 0)
        vol_f = float(vol or 0.0)
        hpnl_f = float(hpnl or 0.0)
        epnl_f = float(epnl or 0.0)
        fr = (fl_i / n * 100.0) if n else 0.0
        wr = (w_i / st_i * 100.0) if st_i else 0.0
        hroi = (hpnl_f / vol_f * 100.0) if vol_f else 0.0
        eroi = (epnl_f / vol_f * 100.0) if vol_f else 0.0
        wn, ww = win_maker.get((sym, h), (0, 0))
        wwr = (ww / wn * 100.0) if wn else 0.0
        mo_s = f" | mo10s={float(mo10):+.2f}c" if mo10 is not None else ""
        print(
            f"  {sym} {h:2d}m | post={n:3d} fill={fl_i:3d} ({fr:4.1f}%) "
            f"trades={w_i:3d}/{st_i:3d} ({wr:4.1f}%) wins_uniq={ww:2d}/{wn:2d} ({wwr:4.1f}%) | "
            f"Hold=${hpnl_f:+7.2f} ({hroi:+5.2f}%) | "
            f"DynExit(n={int(ex_n or 0)})=${epnl_f:+7.2f} ({eroi:+5.2f}%){mo_s}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Reactive In-Play Paper Test SQLite DB.")
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("data/reactive_paper/reactive_paper.sqlite3"),
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Filter trades by run_tag (e.g. 'v3'). Default shows [v3] if present + [ALL].",
    )
    args = parser.parse_args()
    if not args.db.exists():
        print(f"DB not found: {args.db}")
        return
    con = sqlite3.connect(str(args.db))

    ticks = con.execute(
        "SELECT symbol, horizon_min, COUNT(*), ROUND(AVG(spread_c),2), "
        "ROUND(AVG(CASE WHEN lambda_mm BETWEEN -1 AND 2 THEN lambda_mm END),3) "
        "FROM market_ticks GROUP BY symbol, horizon_min ORDER BY symbol, horizon_min"
    ).fetchall()
    print("=== REAL POLYMARKET SNAPSHOTS ===")
    for sym, h, n, spr, lam in ticks:
        print(f"  {sym} {h:2d}m | ticks={n:5d} | avg_spr={spr}c | est_lam_mm={lam}")

    cols_t = {r[1] for r in con.execute("PRAGMA table_info(taker_trades)").fetchall()}
    has_tag = "run_tag" in cols_t
    if args.tag:
        if has_tag:
            _print_trade_section(con, args.tag, args.tag)
        else:
            print(f"\nNo run_tag column yet in DB; showing ALL instead of {args.tag}")
            _print_trade_section(con, "ALL", None)
    else:
        if has_tag:
            tags = [
                r[0]
                for r in con.execute(
                    """
                    SELECT DISTINCT run_tag FROM (
                        SELECT run_tag FROM taker_trades WHERE run_tag IS NOT NULL
                        UNION
                        SELECT run_tag FROM maker_orders WHERE run_tag IS NOT NULL
                    ) ORDER BY run_tag DESC
                    """
                ).fetchall()
            ]
            for tg in tags:
                _print_trade_section(con, tg, tg)
        _print_trade_section(con, "ALL", None)

    cal = con.execute(
        """
        SELECT m.symbol, m.horizon_min, COUNT(*),
               ROUND(-AVG(w.up_won*LOG(MAX(1e-4,MIN(0.9999,m.p_bs_rt)))
                 + (1-w.up_won)*LOG(MAX(1e-4,MIN(0.9999,1-m.p_bs_rt)))), 4),
               ROUND(-AVG(w.up_won*LOG(MAX(1e-4,MIN(0.9999,m.p_mm_rt)))
                 + (1-w.up_won)*LOG(MAX(1e-4,MIN(0.9999,1-m.p_mm_rt)))), 4),
               ROUND(-AVG(w.up_won*LOG(MAX(1e-4,MIN(0.9999,m.p_model)))
                 + (1-w.up_won)*LOG(MAX(1e-4,MIN(0.9999,1-m.p_model)))), 4),
               ROUND(-AVG(w.up_won*LOG(MAX(1e-4,MIN(0.9999,m.mid_yes)))
                 + (1-w.up_won)*LOG(MAX(1e-4,MIN(0.9999,1-m.mid_yes)))), 4)
        FROM market_ticks m
        JOIN windows w ON m.slug = w.slug
        WHERE w.up_won IS NOT NULL
        GROUP BY m.symbol, m.horizon_min
        ORDER BY m.symbol, m.horizon_min
        """
    ).fetchall()
    if cal:
        print("\n=== SETTLED CALIBRATION (LogLoss, lower is better) ===")
        for sym, h, n, lbs, lmm, lmod, lmkt in cal:
            print(
                f"  {sym} {h:2d}m | n={n:4d} | BS={lbs:.4f} MM={lmm:.4f} "
                f"Model={lmod:.4f} vs Mkt={lmkt:.4f}"
            )
    con.close()


if __name__ == "__main__":
    main()
