#!/usr/bin/env python3
"""Read-only PG ledger audit tool for BTC 5m v5 Live Canary performance, latency & sync."""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from datetime import datetime, timedelta, timezone

import psycopg
from psycopg.rows import dict_row

from poly_mm.db import connect as pg_connect

BJ_TZ = timezone(timedelta(hours=8))


def _quantile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = max(0, min(len(s) - 1, int(round(q * (len(s) - 1)))))
    return s[idx]


def _pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mx = statistics.mean(xs)
    my = statistics.mean(ys)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    return cov / math.sqrt(vx * vy) if vx > 0.0 and vy > 0.0 else 0.0


def _session_bucket(bj_hour: int) -> str:
    if 8 <= bj_hour <= 20:
        return "Day (08-20 BJ)"
    if bj_hour in (21, 22, 23, 0):
        return "Night (21-00 BJ)"
    return "Late (01-07 BJ)"


def _classify_reject(reason: str | None) -> str:
    r = (reason or "").lower()
    if "post" in r and "only" in r:
        return "post_only"
    if "min size" in r or "invalid amount" in r or "lower than minimum" in r:
        return "min_size"
    return "other"


def audit_db(dsn: str, *, mode: str = "LIVE") -> None:
    try:
        conn = pg_connect(dsn)
    except psycopg.Error as exc:
        msg = f"PostgreSQL ledger not reachable: {dsn} ({exc})"
        raise FileNotFoundError(msg) from exc
    conn.row_factory = dict_row
    try:
        tables = {
            str(r["tablename"])
            for r in conn.execute(
                "SELECT tablename FROM pg_catalog.pg_tables "
                "WHERE schemaname = current_schema()"
            ).fetchall()
        }

        print(f"=== BTC 5m v5 Live Canary Audit ({dsn}) ===")

        # ------------------------------------------------------------------
        # 1. Window Performance Summary & Session Breakdown
        # ------------------------------------------------------------------
        win_start_by_cid: dict[str, int] = {}
        if "market_tape" in tables:
            for r in conn.execute(
                "SELECT condition_id, MIN(window_start_sec) AS ws "
                "FROM market_tape GROUP BY condition_id"
            ).fetchall():
                if r["ws"] is not None:
                    win_start_by_cid[str(r["condition_id"])] = int(r["ws"])

        fills_by_cid: dict[str, list[dict_row]] = {}
        all_fills: list[dict_row] = []
        if "fills" in tables:
            all_fills = conn.execute(
                "SELECT * FROM fills WHERE mode = %s ORDER BY id", (mode.upper(),)
            ).fetchall()
            for fr in all_fills:
                fills_by_cid.setdefault(str(fr["condition_id"]), []).append(fr)

        win_rows = (
            conn.execute(
                "SELECT * FROM window_results WHERE mode = %s ORDER BY id",
                (mode.upper(),),
            ).fetchall()
            if "window_results" in tables
            else []
        )

        print("\n--- 1. Window Performance Summary ---")
        if not win_rows:
            print("No settled window_results recorded yet.")
        else:
            buckets: dict[str, list[dict_row]] = {
                "OVERALL": list(win_rows),
                "Day (08-20 BJ)": [],
                "Night (21-00 BJ)": [],
                "Late (01-07 BJ)": [],
            }
            for wr in win_rows:
                cid = str(wr["condition_id"])
                if cid in win_start_by_cid:
                    hr = datetime.fromtimestamp(win_start_by_cid[cid], BJ_TZ).hour
                else:
                    hr = int(str(wr["settled_at_bj"])[11:13])
                buckets[_session_bucket(hr)].append(wr)

            hdr = (
                f"{'Bucket':<18} | {'Tot':>4} {'Trd':>4} {'W/L':>7} {'WR%':>6} "
                f"{'PnL':>8} {'Cost':>8} {'ROI%':>7} | {'Mk/Tk':>7} {'AdvF':>6} {'MaxBld':>6}"
            )
            print(hdr)
            print("-" * len(hdr))
            for name in ("OVERALL", "Day (08-20 BJ)", "Night (21-00 BJ)", "Late (01-07 BJ)"):
                rows = buckets[name]
                traded = [r for r in rows if float(r["total_cost"]) > 0.0]
                wins = sum(1 for r in traded if float(r["net_pnl"]) > 1e-6)
                losses = sum(1 for r in traded if float(r["net_pnl"]) < -1e-6)
                wr_pct = (100.0 * wins / len(traded)) if traded else 0.0
                pnl = sum(float(r["net_pnl"]) for r in rows)
                cost = sum(float(r["total_cost"]) for r in rows)
                roi = (100.0 * pnl / cost) if cost > 0.0 else 0.0
                mk = sum(int(r["maker_fills"]) for r in rows)
                tk = sum(int(r["taker_fills"]) for r in rows)

                b_fills = [
                    fr
                    for r in rows
                    for fr in fills_by_cid.get(str(r["condition_id"]), [])
                ]
                adv_cnt = sum(1 for fr in b_fills if int(fr["adverse_inflight"]) == 1)
                adv_pct = (100.0 * adv_cnt / len(b_fills)) if b_fills else 0.0
                max_bld = 0
                for r in rows:
                    c_bld = sum(
                        1
                        for fr in fills_by_cid.get(str(r["condition_id"]), [])
                        if str(fr["intent"]) == "BUILD"
                    )
                    if c_bld > max_bld:
                        max_bld = c_bld
                adv_lbl = f"{adv_cnt}({adv_pct:.0f}%)" if adv_cnt else "0"
                print(
                    f"{name:<18} | {len(rows):4d} {len(traded):4d} {f'{wins}/{losses}':>7} "
                    f"{wr_pct:5.1f}% {pnl:+8.2f} {cost:8.2f} {roi:+6.2f}% | "
                    f"{f'{mk}/{tk}':>7} {adv_lbl:>6} {max_bld:6d}"
                )

            cids_gt1 = sum(
                1
                for r in win_rows
                if sum(
                    1
                    for fr in fills_by_cid.get(str(r["condition_id"]), [])
                    if str(fr["intent"]) == "BUILD"
                )
                > 1
            )
            print(f"1-Clip Integrity: windows with >1 BUILD fill = {cids_gt1}/{len(win_rows)}")

        # ------------------------------------------------------------------
        # 2. Measured Live Latencies (order_events)
        # ------------------------------------------------------------------
        print("\n--- 2. Measured Live Execution Latencies (order_events) ---")
        if "order_events" not in tables:
            print("order_events table not present in this DB.")
        else:
            oe_rows = conn.execute("SELECT * FROM order_events ORDER BY id").fetchall()
            if not oe_rows:
                print("No order_events rows recorded yet.")
            else:
                acc_lats = [
                    float(r["latency_ms"])
                    for r in oe_rows
                    if str(r["event_type"]) == "ACCEPTED" and r["latency_ms"] is not None
                ]
                can_lats = [
                    float(r["latency_ms"])
                    for r in oe_rows
                    if str(r["event_type"]) == "CANCELED" and r["latency_ms"] is not None
                ]
                can_queued = sum(1 for r in oe_rows if str(r["event_type"]) == "CANCEL_QUEUED")
                rej_counts: dict[str, int] = {}
                for r in oe_rows:
                    if str(r["event_type"]) == "REJECTED":
                        cls = _classify_reject(r["reason"])
                        rej_counts[cls] = rej_counts.get(cls, 0) + 1
                sub_cnt = sum(
                    1 for r in oe_rows if str(r["event_type"]) in ("SUBMIT_MAKER", "SUBMIT_TAKER")
                )
                fill_oe = [r for r in oe_rows if str(r["event_type"]) == "FILLED"]
                adv_oe = sum(1 for r in fill_oe if int(r["adverse_inflight"]) == 1)

                def _fmt_lat(arr: list[float]) -> str:
                    if not arr:
                        return "n=0"
                    return (
                        f"n={len(arr)} p50={_quantile(arr, 0.5):.1f}ms "
                        f"p90={_quantile(arr, 0.9):.1f}ms max={max(arr):.1f}ms"
                    )

                print(f"SUBMIT -> ACCEPTED: {_fmt_lat(acc_lats)}")
                print(
                    f"CANCEL -> CANCELED: {_fmt_lat(can_lats)} | "
                    f"CANCEL_QUEUED (pre-accept): {can_queued}"
                )
                print(
                    f"SUBMITS={sub_cnt} FILLED={len(fill_oe)} (adverse_inflight={adv_oe}) | "
                    f"REJECTED={sum(rej_counts.values())} {rej_counts}"
                )

        # ------------------------------------------------------------------
        # 3. Market Tape Quality & Clock-Sync Audit (market_tape)
        # ------------------------------------------------------------------
        print("\n--- 3. Market Tape Quality & Clock-Sync Audit (market_tape) ---")
        if "market_tape" not in tables:
            print("market_tape table not present in this DB.")
        else:
            tape = conn.execute(
                "SELECT ts_ms, condition_id, btc_mid, eth_mid, up_bid, up_ask, eth_ready "
                "FROM market_tape ORDER BY condition_id, ts_ms"
            ).fetchall()
            if not tape:
                print("No market_tape rows recorded yet.")
            else:
                n_rows = len(tape)
                n_wins = len({str(r["condition_id"]) for r in tape})
                eth_px_cov = 100.0 * sum(1 for r in tape if r["eth_mid"] is not None) / n_rows
                eth_rdy_cov = 100.0 * sum(1 for r in tape if int(r["eth_ready"]) == 1) / n_rows
                print(
                    f"Rows={n_rows} Windows={n_wins} | ETH mid coverage={eth_px_cov:.1f}% | "
                    f"ETH 60s ready coverage={eth_rdy_cov:.1f}%"
                )

                # Consecutive realized sigma_1m_bps by BJ hour & 1s clock-sync lag check
                rets_by_hr: dict[int, list[float]] = {}
                sec_btc: dict[tuple[str, int], float] = {}
                sec_mid: dict[tuple[str, int], float] = {}
                prev: dict_row | None = None
                for r in tape:
                    cid = str(r["condition_id"])
                    ts_ms = int(r["ts_ms"])
                    sec = ts_ms // 1000
                    btc_m = r["btc_mid"]
                    ub, ua = r["up_bid"], r["up_ask"]
                    if btc_m is not None and float(btc_m) > 0.0:
                        sec_btc[(cid, sec)] = float(btc_m)
                    if ub is not None and ua is not None:
                        mid_u = 0.5 * (float(ub) + float(ua))
                        if 0.15 < mid_u < 0.85:
                            sec_mid[(cid, sec)] = mid_u

                    if (
                        prev is not None
                        and str(prev["condition_id"]) == cid
                        and prev["btc_mid"] is not None
                        and btc_m is not None
                        and float(prev["btc_mid"]) > 0.0
                        and float(btc_m) > 0.0
                    ):
                        dt_s = (ts_ms - int(prev["ts_ms"])) / 1000.0
                        if 0.5 <= dt_s <= 5.0:
                            lr = math.log(float(btc_m) / float(prev["btc_mid"]))
                            hr_bj = datetime.fromtimestamp(ts_ms / 1000.0, BJ_TZ).hour
                            rets_by_hr.setdefault(hr_bj, []).append((lr * lr) / dt_s)
                    prev = r

                if rets_by_hr:
                    hr_parts = []
                    for hr_bj in sorted(rets_by_hr):
                        vars_1s = rets_by_hr[hr_bj]
                        sig_1m = math.sqrt(sum(vars_1s) / len(vars_1s)) * math.sqrt(60.0) * 10_000.0
                        hr_parts.append(f"{hr_bj:02d}h:{sig_1m:.1f}bp(n={len(vars_1s)})")
                    print(f"Realized sigma_1m_bps by BJ hour: {' | '.join(hr_parts)}")

                d_btc: dict[tuple[str, int], float] = {}
                d_poly: dict[tuple[str, int], float] = {}
                for (cid, sec), b1 in sec_btc.items():
                    b0 = sec_btc.get((cid, sec - 1))
                    if b0 is not None and b0 > 0.0:
                        d_btc[(cid, sec)] = (b1 - b0) / b0 * 10_000.0
                for (cid, sec), m1 in sec_mid.items():
                    m0 = sec_mid.get((cid, sec - 1))
                    if m0 is not None:
                        d_poly[(cid, sec)] = (m1 - m0) * 100.0

                lag_parts = []
                for lag in (-1, 0, 1, 2):
                    xs: list[float] = []
                    ys: list[float] = []
                    for (cid, sec), db in d_btc.items():
                        dp = d_poly.get((cid, sec + lag))
                        if dp is not None:
                            xs.append(db)
                            ys.append(dp)
                    lag_parts.append(f"lag={lag:+d}s:{_pearson(xs, ys):+.4f}(n={len(xs)})")
                print(f"Clock-Sync corr(d_btc[s], d_poly[s+lag]): {' | '.join(lag_parts)}")
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit BTC 5m v5 Live Canary PG ledger")
    parser.add_argument(
        "dsn",
        nargs="?",
        default=None,
        help="PostgreSQL DSN (default: POLY_MM_PG_DSN env or local TimescaleDB)",
    )
    parser.add_argument("--mode", default="LIVE", help="Mode filter for window_results/fills")
    args = parser.parse_args()
    try:
        from poly_mm.db import resolve_dsn

        audit_db(resolve_dsn(args.dsn), mode=args.mode)
    except Exception as exc:
        print(f"Audit failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
