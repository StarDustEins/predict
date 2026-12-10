#!/usr/bin/env python3
"""Read-only overnight patrol & execution telemetry CLI for the poly-mm PG ledger.

Reads the PostgreSQL/TimescaleDB ledger via ``poly_mm.db.connect`` (DSN via
``--live-db``/``--paper-db`` or the ``POLY_MM_PG_DSN`` env var). Concurrent
readers never block writers — MVCC gives each patrol run a consistent
snapshot with zero locks.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import dict_row

from poly_mm.db import connect as pg_connect
from poly_mm.db import resolve_dsn

DEFAULT_LIVE_DSN = resolve_dsn(None)
DEFAULT_SINCE_HOURS = 24.0
DEFAULT_MAX_SESSION_LOSS = 15.0
DEFAULT_STALE_TAPE_SEC = 300.0


@dataclass(frozen=True, slots=True)
class Thresholds:
    """Automated patrol health thresholds."""

    cancel_p95_warn_ms: float = 500.0
    cancel_p95_alert_ms: float = 1000.0
    accept_p95_warn_ms: float = 750.0
    accept_p95_alert_ms: float = 1500.0
    adverse_rate_warn_pct: float = 25.0
    adverse_rate_alert_pct: float = 40.0
    fak_reject_warn: int = 5
    fak_reject_alert: int = 20
    post_only_reject_warn: int = 10
    requote_ratio_warn: float = 0.50
    cancel_submit_ratio_warn: float = 0.85
    max_session_loss_usdc: float = DEFAULT_MAX_SESSION_LOSS
    session_loss_warn_frac: float = 0.50
    session_loss_alert_frac: float = 0.80
    stale_tape_sec: float = DEFAULT_STALE_TAPE_SEC


def _quantile(vals: list[float], q: float) -> float | None:
    """Compute linear-interpolated quantile in [0, 1], returning None if empty."""
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    pos = max(0.0, min(1.0, q)) * (len(s) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return s[lo]
    frac = pos - lo
    return s[lo] + (s[hi] - s[lo]) * frac


def _parse_utc(ts_raw: str | None) -> datetime | None:
    """Parse an ISO-8601 UTC timestamp string safely into an aware UTC datetime."""
    if not ts_raw:
        return None
    text = str(ts_raw).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _open_readonly(dsn: str) -> psycopg.Connection:
    """Open the PG ledger read connection; raise FileNotFoundError when unreachable."""
    try:
        conn = pg_connect(dsn)
    except psycopg.Error as exc:
        msg = f"PostgreSQL ledger not reachable: {dsn} ({exc})"
        raise FileNotFoundError(msg) from exc
    conn.row_factory = dict_row
    return conn


def _table_columns(conn: psycopg.Connection, table: str) -> set[str]:
    return {
        str(r["column_name"])
        for r in conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = current_schema() AND table_name = %s",
            (table,),
        ).fetchall()
    }


def _strategy_display(strategy_id: str, mode: str, symbol: str, interval_mins: int) -> str:
    sid = strategy_id.strip()
    if sid:
        return sid
    prefix = "PAPER" if mode.upper() == "PAPER" else "LEGACY"
    return f"{prefix}-{symbol.upper()}-{interval_mins}m"


def _classify_reject_reason(reason: str | None) -> str:
    r = (reason or "").strip().lower()
    if "fak" in r or "no orders found to match" in r or "fok" in r:
        return "fak_no_match"
    if "post" in r and ("only" in r or "cross" in r):
        return "post_only_cross"
    if "min size" in r or "invalid amount" in r or "lower than minimum" in r or "min notional" in r:
        return "min_size"
    if "balance" in r or "allowance" in r or "insufficient" in r:
        return "balance_allowance"
    return "other"


def _compute_window_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate window-level PnL, WR%, cost, ROI%, max drawdown, and recent streak."""
    total_windows = len(rows)
    traded = [r for r in rows if r["total_cost"] > 0.0]
    wins = sum(1 for r in traded if r["net_pnl"] > 1e-6)
    losses = sum(1 for r in traded if r["net_pnl"] < -1e-6)
    flats = len(traded) - wins - losses
    wr_pct = (100.0 * wins / len(traded)) if traded else 0.0
    net_pnl = sum(r["net_pnl"] for r in rows)
    total_cost = sum(r["total_cost"] for r in rows)
    avg_cost = (total_cost / len(traded)) if traded else 0.0
    roi_pct = (100.0 * net_pnl / total_cost) if total_cost > 0.0 else 0.0
    maker_fills = sum(r["maker_fills"] for r in rows)
    taker_fills = sum(r["taker_fills"] for r in rows)

    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    for r in rows:
        cum += r["net_pnl"]
        if cum > peak:
            peak = cum
        dd = peak - cum
        if dd > max_dd:
            max_dd = dd

    # Streak & last-5 outcomes on traded windows
    outcomes: list[str] = []
    for r in traded:
        if r["net_pnl"] > 1e-6:
            outcomes.append("W")
        elif r["net_pnl"] < -1e-6:
            outcomes.append("L")
        else:
            outcomes.append("F")

    streak = "-"
    if outcomes:
        last = outcomes[-1]
        run = 0
        for ch in reversed(outcomes):
            if ch == last:
                run += 1
            else:
                break
        streak = f"{last}{run}"

    recent_seq = "".join(outcomes[-5:]) if outcomes else "-"

    return {
        "total_windows": total_windows,
        "traded_windows": len(traded),
        "wins": wins,
        "losses": losses,
        "flats": flats,
        "wr_pct": round(wr_pct, 2),
        "net_pnl": round(net_pnl, 4),
        "total_cost": round(total_cost, 4),
        "avg_cost": round(avg_cost, 4),
        "roi_pct": round(roi_pct, 2),
        "max_drawdown": round(max_dd, 4),
        "maker_fills": maker_fills,
        "taker_fills": taker_fills,
        "streak": streak,
        "recent_outcomes": recent_seq,
    }


def _compute_latency_summary(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"count": 0, "p50_ms": None, "p95_ms": None, "max_ms": None}
    p50 = _quantile(vals, 0.50)
    p95 = _quantile(vals, 0.95)
    return {
        "count": len(vals),
        "p50_ms": round(p50, 1) if p50 is not None else None,
        "p95_ms": round(p95, 1) if p95 is not None else None,
        "max_ms": round(max(vals), 1),
    }


def _compute_clean_vs_adverse(
    win_rows: list[dict[str, Any]],
    fills_by_cid: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Compare traded windows with zero adverse_inflight fills vs >=1 adverse_inflight fill."""
    clean_rows: list[dict[str, Any]] = []
    adverse_rows: list[dict[str, Any]] = []
    for w in win_rows:
        if w["total_cost"] <= 0.0:
            continue
        w_fills = fills_by_cid.get(w["condition_id"], [])
        if any(f["adverse_inflight"] for f in w_fills):
            adverse_rows.append(w)
        else:
            clean_rows.append(w)

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        wins = sum(1 for r in rows if r["net_pnl"] > 1e-6)
        losses = sum(1 for r in rows if r["net_pnl"] < -1e-6)
        pnl = sum(r["net_pnl"] for r in rows)
        cost = sum(r["total_cost"] for r in rows)
        return {
            "windows": n,
            "wins": wins,
            "losses": losses,
            "wr_pct": round((100.0 * wins / n) if n else 0.0, 2),
            "net_pnl": round(pnl, 4),
            "total_cost": round(cost, 4),
            "roi_pct": round((100.0 * pnl / cost) if cost > 0.0 else 0.0, 2),
        }

    return {"clean": _agg(clean_rows), "adverse": _agg(adverse_rows)}


def _compute_tp_lock_impact(
    win_rows: list[dict[str, Any]],
    fills_by_cid: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Compute exact incremental PnL contribution of TP_LOCK fills on settled traded windows."""
    n_fills = 0
    saved = 0
    hurt = 0
    cost = 0.0
    net_impact = 0.0
    for w in win_rows:
        if w["total_cost"] <= 0.0:
            continue
        winner = w["winner"]
        for f in fills_by_cid.get(w["condition_id"], []):
            if f["intent"] != "TP_LOCK":
                continue
            n_fills += 1
            cost += f["notional"]
            won = f["outcome"] == winner
            contrib = (f["qty"] if won else 0.0) - f["notional"]
            net_impact += contrib
            if won:
                saved += 1
            else:
                hurt += 1
    return {
        "fills": n_fills,
        "saved": saved,
        "hurt": hurt,
        "cost": round(cost, 4),
        "net_impact": round(net_impact, 4),
    }


def _analyze_db(
    dsn: str,
    *,
    role: str,
    since_dt: datetime,
    now_utc: datetime,
) -> dict[str, Any]:
    """Extract strategy performance, execution quality, and tape telemetry from the PG ledger."""
    since_ms = int(since_dt.timestamp() * 1000)
    conn = _open_readonly(dsn)
    try:
        tables = {
            str(r["tablename"])
            for r in conn.execute(
                "SELECT tablename FROM pg_catalog.pg_tables "
                "WHERE schemaname = current_schema()"
            ).fetchall()
        }

        # ------------------------------------------------------------------
        # 1. Load window_results
        # ------------------------------------------------------------------
        win_groups: dict[tuple[str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
        if "window_results" in tables:
            w_cols = _table_columns(conn, "window_results")
            has_sid = "strategy_id" in w_cols
            sid_expr = "strategy_id" if has_sid else "'' AS strategy_id"
            sql = (
                f"SELECT id, settled_at_utc, mode, {sid_expr}, symbol, interval_mins, "
                "condition_id, winner, total_cost, net_pnl, maker_fills, taker_fills "
                "FROM window_results ORDER BY id"
            )
            for row in conn.execute(sql).fetchall():
                key = (
                    str(row["mode"]).upper(),
                    str(row["strategy_id"] or "").strip(),
                    str(row["symbol"]).upper(),
                    int(row["interval_mins"]),
                )
                win_groups[key].append(
                    {
                        "id": int(row["id"]),
                        "settled_at_utc": str(row["settled_at_utc"]),
                        "settled_dt": _parse_utc(row["settled_at_utc"]),
                        "condition_id": str(row["condition_id"]),
                        "winner": str(row["winner"]),
                        "total_cost": float(row["total_cost"]),
                        "net_pnl": float(row["net_pnl"]),
                        "maker_fills": int(row["maker_fills"]),
                        "taker_fills": int(row["taker_fills"]),
                    }
                )

        # ------------------------------------------------------------------
        # 2. Load fills
        # ------------------------------------------------------------------
        fills_by_group: dict[tuple[str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
        if "fills" in tables:
            f_cols = _table_columns(conn, "fills")
            sid_expr = "strategy_id" if "strategy_id" in f_cols else "'' AS strategy_id"
            adv_expr = (
                "adverse_inflight"
                if "adverse_inflight" in f_cols
                else "0 AS adverse_inflight"
            )
            sql = (
                f"SELECT id, ts_utc, mode, {sid_expr}, symbol, interval_mins, condition_id, "
                f"outcome, intent, liquidity, qty, price, notional, {adv_expr} "
                "FROM fills ORDER BY id"
            )
            for row in conn.execute(sql).fetchall():
                key = (
                    str(row["mode"]).upper(),
                    str(row["strategy_id"] or "").strip(),
                    str(row["symbol"]).upper(),
                    int(row["interval_mins"]),
                )
                fills_by_group[key].append(
                    {
                        "id": int(row["id"]),
                        "ts_utc": str(row["ts_utc"]),
                        "ts_dt": _parse_utc(row["ts_utc"]),
                        "condition_id": str(row["condition_id"]),
                        "outcome": str(row["outcome"]),
                        "intent": str(row["intent"]),
                        "liquidity": str(row["liquidity"]),
                        "qty": float(row["qty"]),
                        "price": float(row["price"]),
                        "notional": float(row["notional"]),
                        "adverse_inflight": int(row["adverse_inflight"]) == 1,
                    }
                )

        # Build per-strategy summary records
        all_keys = sorted(set(win_groups.keys()) | set(fills_by_group.keys()))
        strategies: list[dict[str, Any]] = []
        for key in all_keys:
            mode, sid, symbol, interval_mins = key
            display = _strategy_display(sid, mode, symbol, interval_mins)
            w_all = win_groups.get(key, [])
            w_recent = [
                r for r in w_all if r["settled_dt"] is not None and r["settled_dt"] >= since_dt
            ]
            f_all = fills_by_group.get(key, [])
            f_recent = [
                f for f in f_all if f["ts_dt"] is not None and f["ts_dt"] >= since_dt
            ]

            f_by_cid_all: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for f in f_all:
                f_by_cid_all[f["condition_id"]].append(f)
            f_by_cid_recent: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for f in f_recent:
                f_by_cid_recent[f["condition_id"]].append(f)

            adv_all_cnt = sum(1 for f in f_all if f["adverse_inflight"])
            adv_rec_cnt = sum(1 for f in f_recent if f["adverse_inflight"])

            strategies.append(
                {
                    "db_role": role,
                    "mode": mode,
                    "strategy_id": sid,
                    "display_name": display,
                    "is_legacy": sid == "",
                    "symbol": symbol,
                    "interval_mins": interval_mins,
                    "all_time": _compute_window_metrics(w_all),
                    "recent": _compute_window_metrics(w_recent),
                    "fills_all_time": {
                        "total": len(f_all),
                        "adverse_inflight": adv_all_cnt,
                        "adverse_rate_pct": round(
                            (100.0 * adv_all_cnt / len(f_all)) if f_all else 0.0, 2
                        ),
                    },
                    "fills_recent": {
                        "total": len(f_recent),
                        "adverse_inflight": adv_rec_cnt,
                        "adverse_rate_pct": round(
                            (100.0 * adv_rec_cnt / len(f_recent)) if f_recent else 0.0, 2
                        ),
                    },
                    "clean_vs_adverse_all_time": _compute_clean_vs_adverse(w_all, f_by_cid_all),
                    "clean_vs_adverse_recent": _compute_clean_vs_adverse(
                        w_recent, f_by_cid_recent
                    ),
                    "tp_lock_all_time": _compute_tp_lock_impact(w_all, f_by_cid_all),
                    "tp_lock_recent": _compute_tp_lock_impact(w_recent, f_by_cid_recent),
                }
            )

        # ------------------------------------------------------------------
        # 3. Execution quality & latency from order_events (filtered by since_ms)
        # ------------------------------------------------------------------
        exec_by_strategy: dict[str, dict[str, Any]] = {}
        order_events_present = "order_events" in tables
        if order_events_present:
            oe_cols = _table_columns(conn, "order_events")
            sid_expr = "strategy_id" if "strategy_id" in oe_cols else "'' AS strategy_id"
            adv_expr = (
                "adverse_inflight"
                if "adverse_inflight" in oe_cols
                else "0 AS adverse_inflight"
            )
            oe_rows = conn.execute(
                f"SELECT ts_ms, {sid_expr}, symbol, interval_mins, event_type, intent, "
                f"reason, latency_ms, {adv_expr} "
                "FROM order_events WHERE ts_ms >= %s ORDER BY id",
                (since_ms,),
            ).fetchall()

            oe_grouped: dict[str, list[dict_row]] = defaultdict(list)
            for r in oe_rows:
                disp = _strategy_display(
                    str(r["strategy_id"] or ""),
                    role,
                    str(r["symbol"]),
                    int(r["interval_mins"]),
                )
                oe_grouped[disp].append(r)

            for disp, rows in sorted(oe_grouped.items()):
                ev_counts: Counter[str] = Counter()
                latencies: dict[str, list[float]] = defaultdict(list)
                rej_buckets: Counter[str] = Counter()
                rej_raw: Counter[tuple[str, str]] = Counter()
                cancel_reasons: Counter[str] = Counter()
                filled_adv = 0

                for r in rows:
                    ev = str(r["event_type"]).upper()
                    ev_counts[ev] += 1
                    lat = r["latency_ms"]
                    if lat is not None and math.isfinite(float(lat)):
                        latencies[ev].append(float(lat))
                    if ev == "REJECTED":
                        cls = _classify_reject_reason(r["reason"])
                        rej_buckets[cls] += 1
                        rej_raw[(str(r["intent"] or ""), str(r["reason"] or "(none)"))] += 1
                    elif ev == "CANCELED":
                        cancel_reasons[str(r["reason"] or "(none)")] += 1
                    elif ev == "FILLED" and int(r["adverse_inflight"]) == 1:
                        filled_adv += 1

                total_cancels = ev_counts["CANCELED"]
                requote_cancels = cancel_reasons.get("requote", 0)
                maker_submits = ev_counts["SUBMIT_MAKER"]
                requote_ratio = (
                    (requote_cancels / total_cancels) if total_cancels > 0 else 0.0
                )
                cancel_submit_ratio = (
                    (total_cancels / maker_submits) if maker_submits > 0 else 0.0
                )
                filled_cnt = ev_counts["FILLED"]

                exec_by_strategy[disp] = {
                    "events_total": len(rows),
                    "counts": {
                        "SUBMIT_MAKER": maker_submits,
                        "SUBMIT_TAKER": ev_counts["SUBMIT_TAKER"],
                        "ACCEPTED": ev_counts["ACCEPTED"],
                        "CANCELED": total_cancels,
                        "CANCEL_SENT": ev_counts["CANCEL_SENT"],
                        "CANCEL_QUEUED": ev_counts["CANCEL_QUEUED"],
                        "FILLED": filled_cnt,
                        "REJECTED": ev_counts["REJECTED"],
                    },
                    "latency": {
                        ev: _compute_latency_summary(latencies.get(ev, []))
                        for ev in ("ACCEPTED", "CANCELED", "FILLED", "REJECTED")
                    },
                    "filled_adverse_inflight": filled_adv,
                    "filled_adverse_rate_pct": round(
                        (100.0 * filled_adv / filled_cnt) if filled_cnt > 0 else 0.0, 2
                    ),
                    "reject_buckets": dict(rej_buckets),
                    "top_reject_reasons": [
                        {"intent": intent, "reason": reason, "count": cnt}
                        for (intent, reason), cnt in rej_raw.most_common(5)
                    ],
                    "requote_cancels": requote_cancels,
                    "requote_cancel_ratio": round(requote_ratio, 4),
                    "cancel_to_maker_submit_ratio": round(cancel_submit_ratio, 4),
                    "top_cancel_reasons": [
                        {"reason": reason, "count": cnt}
                        for reason, cnt in cancel_reasons.most_common(5)
                    ],
                }

        # ------------------------------------------------------------------
        # 4. Market tape health (market_tape)
        # ------------------------------------------------------------------
        tape_present = "market_tape" in tables
        tape_summary: dict[str, Any] = {
            "table_present": tape_present,
            "total_rows": 0,
            "recent_rows": 0,
            "distinct_windows": 0,
            "latest_ts_utc": None,
            "age_sec": None,
            "by_strategy": [],
        }
        if tape_present:
            t_cols = _table_columns(conn, "market_tape")
            sid_expr = "strategy_id" if "strategy_id" in t_cols else "'' AS strategy_id"
            eth_expr = "eth_ready" if "eth_ready" in t_cols else "0 AS eth_ready"

            overall_row = conn.execute(
                "SELECT COUNT(*) AS tot, MAX(ts_ms) AS max_ms FROM market_tape"
            ).fetchone()
            tot_rows = int(overall_row["tot"]) if overall_row else 0
            max_ms = overall_row["max_ms"] if overall_row else None
            tape_summary["total_rows"] = tot_rows
            if max_ms is not None:
                latest_dt = datetime.fromtimestamp(int(max_ms) / 1000.0, UTC)
                tape_summary["latest_ts_utc"] = latest_dt.isoformat()
                tape_summary["age_sec"] = round(
                    max(0.0, (now_utc - latest_dt).total_seconds()), 1
                )

            rec_rows = conn.execute(
                f"SELECT {sid_expr}, symbol, interval_mins, "
                "COUNT(*) AS rows, "
                "COUNT(DISTINCT condition_id) AS wins, "
                "MAX(ts_ms) AS max_ms, "
                "AVG(CASE WHEN up_bid IS NOT NULL AND up_ask IS NOT NULL AND up_ask >= up_bid "
                "    THEN up_ask - up_bid END) AS avg_up_spd, "
                "AVG(CASE WHEN dn_bid IS NOT NULL AND dn_ask IS NOT NULL AND dn_ask >= dn_bid "
                "    THEN dn_ask - dn_bid END) AS avg_dn_spd, "
                "AVG(sigma_1m_bps) AS avg_sigma, "
                f"100.0 * AVG({eth_expr}) AS eth_ready_pct "
                "FROM market_tape WHERE ts_ms >= %s "
                "GROUP BY strategy_id, symbol, interval_mins "
                "ORDER BY strategy_id, symbol, interval_mins",
                (since_ms,),
            ).fetchall()

            recent_total = 0
            recent_win_sum = 0
            for r in rec_rows:
                disp = _strategy_display(
                    str(r["strategy_id"] or ""),
                    role,
                    str(r["symbol"]),
                    int(r["interval_mins"]),
                )
                r_max = r["max_ms"]
                r_dt = (
                    datetime.fromtimestamp(int(r_max) / 1000.0, UTC)
                    if r_max is not None
                    else None
                )
                r_age = (
                    round(max(0.0, (now_utc - r_dt).total_seconds()), 1)
                    if r_dt is not None
                    else None
                )
                cnt = int(r["rows"])
                wins_n = int(r["wins"])
                recent_total += cnt
                recent_win_sum += wins_n
                tape_summary["by_strategy"].append(
                    {
                        "display_name": disp,
                        "strategy_id": str(r["strategy_id"] or "").strip(),
                        "symbol": str(r["symbol"]).upper(),
                        "interval_mins": int(r["interval_mins"]),
                        "rows": cnt,
                        "distinct_windows": wins_n,
                        "avg_up_spread": (
                            round(float(r["avg_up_spd"]), 4)
                            if r["avg_up_spd"] is not None
                            else None
                        ),
                        "avg_dn_spread": (
                            round(float(r["avg_dn_spd"]), 4)
                            if r["avg_dn_spd"] is not None
                            else None
                        ),
                        "avg_sigma_1m_bps": (
                            round(float(r["avg_sigma"]), 2)
                            if r["avg_sigma"] is not None
                            else None
                        ),
                        "eth_ready_pct": (
                            round(float(r["eth_ready_pct"]), 1)
                            if r["eth_ready_pct"] is not None
                            else 0.0
                        ),
                        "latest_ts_utc": r_dt.isoformat() if r_dt is not None else None,
                        "age_sec": r_age,
                    }
                )
            tape_summary["recent_rows"] = recent_total
            tape_summary["distinct_windows"] = recent_win_sum

        # ------------------------------------------------------------------
        # 5. Capital recycling summary (capital_events)
        # ------------------------------------------------------------------
        capital_summary: dict[str, dict[str, Any]] = {}
        if "capital_events" in tables:
            for r in conn.execute(
                "SELECT event_type, COUNT(*) AS cnt, COALESCE(SUM(amount_usdc), 0.0) AS usdc "
                "FROM capital_events GROUP BY event_type ORDER BY event_type"
            ).fetchall():
                capital_summary[str(r["event_type"]).upper()] = {
                    "count": int(r["cnt"]),
                    "amount_usdc": round(float(r["usdc"]), 4),
                }

        return {
            "role": role,
            "dsn": dsn,
            "tables": sorted(tables),
            "strategies": strategies,
            "execution": exec_by_strategy,
            "market_tape": tape_summary,
            "capital_events": capital_summary,
        }
    finally:
        conn.close()


def _evaluate_health_flags(
    live_data: dict[str, Any],
    paper_data: dict[str, Any] | None,
    thresholds: Thresholds,
) -> list[dict[str, str]]:
    """Evaluate operational & execution quality health flags ([OK] / [WARN] / [ALERT])."""
    flags: list[dict[str, str]] = []

    def _add(severity: str, code: str, scope: str, message: str) -> None:
        flags.append(
            {
                "severity": severity,
                "code": code,
                "scope": scope,
                "message": message,
            }
        )

    # 1. Execution latency, rejections, and requote churn (LIVE DB)
    live_exec: dict[str, dict[str, Any]] = live_data.get("execution", {})
    for strat_name, ex in live_exec.items():
        c_p95 = ex["latency"]["CANCELED"]["p95_ms"]
        if c_p95 is not None:
            if c_p95 > thresholds.cancel_p95_alert_ms:
                _add(
                    "ALERT",
                    "CANCELED_LATENCY_HIGH",
                    strat_name,
                    f"CANCELED p95={c_p95:.1f}ms exceeds {thresholds.cancel_p95_alert_ms:.0f}ms",
                )
            elif c_p95 > thresholds.cancel_p95_warn_ms:
                _add(
                    "WARN",
                    "CANCELED_LATENCY_ELEVATED",
                    strat_name,
                    f"CANCELED p95={c_p95:.1f}ms exceeds {thresholds.cancel_p95_warn_ms:.0f}ms",
                )

        a_p95 = ex["latency"]["ACCEPTED"]["p95_ms"]
        if a_p95 is not None:
            if a_p95 > thresholds.accept_p95_alert_ms:
                _add(
                    "ALERT",
                    "ACCEPTED_LATENCY_HIGH",
                    strat_name,
                    f"ACCEPTED p95={a_p95:.1f}ms exceeds {thresholds.accept_p95_alert_ms:.0f}ms",
                )
            elif a_p95 > thresholds.accept_p95_warn_ms:
                _add(
                    "WARN",
                    "ACCEPTED_LATENCY_ELEVATED",
                    strat_name,
                    f"ACCEPTED p95={a_p95:.1f}ms exceeds {thresholds.accept_p95_warn_ms:.0f}ms",
                )

        fak_cnt = int(ex["reject_buckets"].get("fak_no_match", 0))
        if fak_cnt > thresholds.fak_reject_alert:
            _add(
                "ALERT",
                "FAK_REJECT_STORM",
                strat_name,
                f"FAK no-match rejects={fak_cnt} exceeds {thresholds.fak_reject_alert}",
            )
        elif fak_cnt > thresholds.fak_reject_warn:
            _add(
                "WARN",
                "FAK_REJECTS_ELEVATED",
                strat_name,
                f"FAK no-match rejects={fak_cnt} exceeds {thresholds.fak_reject_warn}",
            )

        po_cnt = int(ex["reject_buckets"].get("post_only_cross", 0))
        if po_cnt >= thresholds.post_only_reject_warn:
            _add(
                "WARN",
                "POST_ONLY_REJECTS_HIGH",
                strat_name,
                f"Post-only cross rejects={po_cnt} (>= {thresholds.post_only_reject_warn})",
            )

        cancels = int(ex["counts"]["CANCELED"])
        m_subs = int(ex["counts"]["SUBMIT_MAKER"])
        if cancels >= 10 and ex["requote_cancel_ratio"] > thresholds.requote_ratio_warn:
            _add(
                "WARN",
                "REQUOTE_RATIO_HIGH",
                strat_name,
                f"Requote cancel ratio={ex['requote_cancel_ratio']*100:.1f}% "
                f"({ex['requote_cancels']}/{cancels})",
            )
        if (
            m_subs >= 10
            and ex["cancel_to_maker_submit_ratio"] > thresholds.cancel_submit_ratio_warn
        ):
            _add(
                "WARN",
                "CANCEL_SUBMIT_RATIO_HIGH",
                strat_name,
                f"Cancel/MakerSubmit ratio={ex['cancel_to_maker_submit_ratio']*100:.1f}% "
                f"({cancels}/{m_subs})",
            )

    # 2. Per-strategy LIVE adverse_inflight, session loss proximity, and telemetry coverage
    tape_strats = {
        row["display_name"] for row in live_data.get("market_tape", {}).get("by_strategy", [])
    }
    has_labeled_live = any(not s["is_legacy"] for s in live_data.get("strategies", []))

    for s in live_data.get("strategies", []):
        name = s["display_name"]
        # Only raise operational alerts on active labeled strategies (or all if no labeled exist)
        is_active_scope = (not s["is_legacy"]) or (not has_labeled_live)
        if not is_active_scope:
            continue

        rec_fills = s["fills_recent"]
        if rec_fills["total"] >= 2:
            adv_pct = float(rec_fills["adverse_rate_pct"])
            if adv_pct > thresholds.adverse_rate_alert_pct:
                _add(
                    "ALERT",
                    "ADVERSE_INFLIGHT_HIGH",
                    name,
                    f"adverse_inflight={adv_pct:.1f}% "
                    f"({rec_fills['adverse_inflight']}/{rec_fills['total']}) "
                    f"> {thresholds.adverse_rate_alert_pct:.0f}%",
                )
            elif rec_fills["total"] >= 3 and adv_pct > thresholds.adverse_rate_warn_pct:
                _add(
                    "WARN",
                    "ADVERSE_INFLIGHT_ELEVATED",
                    name,
                    f"adverse_inflight={adv_pct:.1f}% "
                    f"({rec_fills['adverse_inflight']}/{rec_fills['total']}) "
                    f"> {thresholds.adverse_rate_warn_pct:.0f}%",
                )

        loss_limit = thresholds.max_session_loss_usdc
        rec_pnl = float(s["recent"]["net_pnl"])
        if loss_limit > 0.0 and rec_pnl < 0.0:
            loss_amt = -rec_pnl
            loss_frac = loss_amt / loss_limit
            if loss_frac >= thresholds.session_loss_alert_frac:
                _add(
                    "ALERT",
                    "SESSION_LOSS_NEAR_LIMIT",
                    name,
                    f"Recent PnL=${rec_pnl:+.2f} is {loss_frac*100:.0f}% of "
                    f"max_session_loss_usdc=${loss_limit:.2f}",
                )
            elif loss_frac >= thresholds.session_loss_warn_frac:
                _add(
                    "WARN",
                    "SESSION_LOSS_WARNING",
                    name,
                    f"Recent PnL=${rec_pnl:+.2f} is {loss_frac*100:.0f}% of "
                    f"max_session_loss_usdc=${loss_limit:.2f}",
                )

        if (
            not s["is_legacy"]
            and s["recent"]["traded_windows"] > 0
            and name not in live_exec
            and name not in tape_strats
        ):
            _add(
                "WARN",
                "STRATEGY_TELEMETRY_MISSING",
                name,
                "Active LIVE strategy has traded windows but 0 order_events/market_tape rows "
                "(enable record_market_tape=true)",
            )

        tp_imp = float(s["tp_lock_recent"]["net_impact"])
        if s["tp_lock_recent"]["fills"] >= 2 and tp_imp < -0.05:
            _add(
                "WARN",
                "TP_LOCK_NEGATIVE_DRAG",
                name,
                f"Recent TP_LOCK fills={s['tp_lock_recent']['fills']} "
                f"(saved={s['tp_lock_recent']['saved']}) net impact=${tp_imp:+.2f}",
            )

    # 3. LIVE market tape freshness
    tape = live_data.get("market_tape", {})
    if not tape.get("table_present") or int(tape.get("total_rows", 0)) == 0:
        _add("WARN", "TAPE_MISSING", "LIVE", "market_tape has 0 rows or table is absent")
    else:
        age_sec = tape.get("age_sec")
        if age_sec is not None and float(age_sec) > thresholds.stale_tape_sec:
            _add(
                "ALERT",
                "TAPE_STALE",
                "LIVE",
                f"Latest market_tape sample is {age_sec:.0f}s old "
                f"(threshold={thresholds.stale_tape_sec:.0f}s, latest={tape.get('latest_ts_utc')})",
            )

    # 4. Paper DB advisory notes (never escalate paper TP_LOCK to ALERT, keep WARN)
    if paper_data is not None:
        for s in paper_data.get("strategies", []):
            tp_imp = float(s["tp_lock_recent"]["net_impact"])
            if s["tp_lock_recent"]["fills"] >= 5 and tp_imp < -1.0:
                _add(
                    "WARN",
                    "PAPER_TP_LOCK_DRAG",
                    s["display_name"],
                    f"Paper TP_LOCK drag=${tp_imp:+.2f} across "
                    f"{s['tp_lock_recent']['fills']} fills "
                    f"(saved={s['tp_lock_recent']['saved']}, hurt={s['tp_lock_recent']['hurt']})",
                )

    if not flags:
        _add("OK", "ALL_CHECKS_PASSED", "SYSTEM", "All patrol latency, fill, loss & tape checks OK")

    # Sort ALERT -> WARN -> OK
    order = {"ALERT": 0, "WARN": 1, "OK": 2}
    flags.sort(key=lambda f: (order.get(f["severity"], 9), f["scope"], f["code"]))
    return flags


def build_patrol_report(
    live_dsn: str,
    *,
    paper_dsn: str | None = None,
    since_hours: float = DEFAULT_SINCE_HOURS,
    thresholds: Thresholds | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Build complete structured patrol telemetry report from the PG ledger."""
    if since_hours <= 0.0:
        msg = f"since_hours must be > 0, got {since_hours}"
        raise ValueError(msg)

    ref_now = now_utc.astimezone(UTC) if now_utc is not None else datetime.now(UTC)
    since_dt = ref_now - timedelta(hours=since_hours)
    th = thresholds if thresholds is not None else Thresholds()

    live_data = _analyze_db(live_dsn, role="LIVE", since_dt=since_dt, now_utc=ref_now)
    paper_data = (
        _analyze_db(paper_dsn, role="PAPER", since_dt=since_dt, now_utc=ref_now)
        if paper_dsn is not None
        else None
    )

    flags = _evaluate_health_flags(live_data, paper_data, th)
    severities = {f["severity"] for f in flags}
    if "ALERT" in severities:
        overall_status = "ALERT"
    elif "WARN" in severities:
        overall_status = "WARN"
    else:
        overall_status = "OK"

    return {
        "generated_at_utc": ref_now.isoformat(),
        "since_hours": since_hours,
        "since_utc": since_dt.isoformat(),
        "overall_status": overall_status,
        "thresholds": {
            "cancel_p95_alert_ms": th.cancel_p95_alert_ms,
            "accept_p95_alert_ms": th.accept_p95_alert_ms,
            "adverse_rate_alert_pct": th.adverse_rate_alert_pct,
            "fak_reject_alert": th.fak_reject_alert,
            "max_session_loss_usdc": th.max_session_loss_usdc,
            "stale_tape_sec": th.stale_tape_sec,
        },
        "health_flags": flags,
        "live": live_data,
        "paper": paper_data,
    }


def _fmt_ms(val: float | None) -> str:
    return f"{val:.1f}ms" if val is not None else "-"


def _fmt_opt(val: float | None, fmt: str = "{:.4f}") -> str:
    return fmt.format(val) if val is not None else "-"


def render_text(report: dict[str, Any]) -> str:
    """Render concise, actionable CLI dashboard text."""
    lines: list[str] = []
    status = report["overall_status"]
    since_h = report["since_hours"]
    lines.append(
        f"=== POLY-MM OVERNIGHT PATROL REPORT [{status}] "
        f"(since={since_h:g}h | generated={report['generated_at_utc'][:19]}Z) ==="
    )
    lines.append(f"Live DSN: {report['live']['dsn']}")
    if report["paper"] is not None:
        lines.append(f"Paper DSN: {report['paper']['dsn']}")

    # 1. Health flags upfront so operators see alerts immediately
    lines.append("\n--- 1. Automated Health Flags ---")
    for fl in report["health_flags"]:
        lines.append(f"  [{fl['severity']:<5}] ({fl['scope']}) {fl['code']}: {fl['message']}")

    # 2. Per-strategy performance
    all_strats = list(report["live"]["strategies"])
    if report["paper"] is not None:
        all_strats.extend(report["paper"]["strategies"])

    lines.append(f"\n--- 2. Per-Strategy Performance (Recent {since_h:g}h / All-Time) ---")
    if not all_strats:
        lines.append("  No window_results recorded.")
    else:
        hdr = (
            f"{'Strategy':<20} {'Scope':<6} | {'Tot':>4} {'Trd':>4} {'W/L':>7} {'WR%':>6} "
            f"{'PnL':>9} {'AvgCost':>8} {'ROI%':>8} {'MaxDD':>7} {'Streak':>6} {'Last5':<5} "
            f"| {'TP_Imp':>8}"
        )
        lines.append(hdr)
        lines.append("-" * len(hdr))
        for s in all_strats:
            for scope_lbl, blk, tp_blk in (
                (f"{since_h:g}h", s["recent"], s["tp_lock_recent"]),
                ("ALL", s["all_time"], s["tp_lock_all_time"]),
            ):
                wl = f"{blk['wins']}/{blk['losses']}"
                tp_s = (
                    f"{tp_blk['net_impact']:+8.2f}"
                    if tp_blk["fills"] > 0
                    else f"{'-':>8}"
                )
                lines.append(
                    f"{s['display_name']:<20} {scope_lbl:<6} | "
                    f"{blk['total_windows']:4d} {blk['traded_windows']:4d} {wl:>7} "
                    f"{blk['wr_pct']:5.1f}% {blk['net_pnl']:+9.2f} {blk['avg_cost']:8.2f} "
                    f"{blk['roi_pct']:+7.2f}% {blk['max_drawdown']:7.2f} "
                    f"{blk['streak']:>6} {blk['recent_outcomes']:<5} | {tp_s}"
                )

    # 3. Execution quality & latency audit
    lines.append(f"\n--- 3. Execution Quality & Latency Audit (Recent {since_h:g}h) ---")
    live_exec = report["live"]["execution"]
    if not live_exec:
        lines.append("  No order_events recorded in live DB within window.")
    else:
        for strat_name, ex in live_exec.items():
            cnts = ex["counts"]
            lines.append(
                f"  [{strat_name}] events={ex['events_total']} "
                f"SUB(mk/tk)={cnts['SUBMIT_MAKER']}/{cnts['SUBMIT_TAKER']} "
                f"ACC={cnts['ACCEPTED']} CAN={cnts['CANCELED']} "
                f"CAN_Q={cnts['CANCEL_QUEUED']} FILL={cnts['FILLED']} REJ={cnts['REJECTED']}"
            )
            for ev in ("ACCEPTED", "CANCELED", "FILLED", "REJECTED"):
                lat = ex["latency"][ev]
                lines.append(
                    f"    {ev:<9}: n={lat['count']:<4d} "
                    f"p50={_fmt_ms(lat['p50_ms']):<8} "
                    f"p95={_fmt_ms(lat['p95_ms']):<8} "
                    f"max={_fmt_ms(lat['max_ms'])}"
                )
            lines.append(
                f"    Requote/Cancels={ex['requote_cancels']}/{cnts['CANCELED']} "
                f"({ex['requote_cancel_ratio']*100:.1f}%) | "
                f"Cancels/MakerSub={ex['cancel_to_maker_submit_ratio']*100:.1f}% | "
                f"Rejects={ex['reject_buckets']}"
            )
            if ex["top_reject_reasons"]:
                top_r = "; ".join(
                    f"{r['intent'] or '*'}:{r['reason'][:42]}({r['count']})"
                    for r in ex["top_reject_reasons"][:3]
                )
                lines.append(f"    Top Rejects: {top_r}")

    # Clean vs Adverse fill/window breakdown
    lines.append("\n  Adverse In-Flight Fill Rate & Clean vs Adverse Windows:")
    any_adv = False
    for s in all_strats:
        fa = s["fills_all_time"]
        fr = s["fills_recent"]
        if fa["total"] == 0:
            continue
        any_adv = True
        cva = s["clean_vs_adverse_recent"]
        c, a = cva["clean"], cva["adverse"]
        lines.append(
            f"    {s['display_name']:<20} | "
            f"Fills({since_h:g}h)={fr['adverse_inflight']}/{fr['total']} "
            f"({fr['adverse_rate_pct']:.1f}%) | "
            f"Clean={c['wins']}W/{c['losses']}L ({c['wr_pct']:.1f}%, ${c['net_pnl']:+.2f}, "
            f"{c['roi_pct']:+.1f}%) vs "
            f"Adverse={a['wins']}W/{a['losses']}L ({a['wr_pct']:.1f}%, ${a['net_pnl']:+.2f}, "
            f"{a['roi_pct']:+.1f}%)"
        )
    if not any_adv:
        lines.append("    No fills recorded.")

    # 4. Market tape health
    lines.append(f"\n--- 4. Market Tape Health (Recent {since_h:g}h) ---")
    for label, db_blk in (("LIVE", report["live"]), ("PAPER", report["paper"])):
        if db_blk is None:
            continue
        tape = db_blk["market_tape"]
        if not tape["table_present"] or tape["total_rows"] == 0:
            lines.append(f"  [{label}] No market_tape rows recorded.")
            continue
        lines.append(
            f"  [{label}] total_rows={tape['total_rows']} recent_rows={tape['recent_rows']} "
            f"windows={tape['distinct_windows']} latest={tape['latest_ts_utc']} "
            f"age={tape['age_sec']}s"
        )
        for row in tape["by_strategy"]:
            lines.append(
                f"    {row['display_name']:<20}: rows={row['rows']} wins={row['distinct_windows']} "
                f"up_spd={_fmt_opt(row['avg_up_spread'])} dn_spd={_fmt_opt(row['avg_dn_spread'])} "
                f"avg_sigma={_fmt_opt(row['avg_sigma_1m_bps'], '{:.2f}')}bps "
                f"eth_rdy={row['eth_ready_pct']:.1f}%"
            )

    cap_live = report["live"].get("capital_events", {})
    if cap_live:
        parts = [
            f"{k}={v['count']}(${v['amount_usdc']:.2f})" for k, v in sorted(cap_live.items())
        ]
        lines.append(f"  [LIVE Capital Events] {', '.join(parts)}")

    return "\n".join(lines)


def render_markdown(report: dict[str, Any]) -> str:
    """Render GitHub-Flavored Markdown patrol report for --markdown-out."""
    lines: list[str] = []
    since_h = report["since_hours"]
    lines.append(f"# Poly-MM Overnight Patrol Report (`{report['overall_status']}`)")
    lines.append("")
    lines.append(
        f"- **Generated (UTC)**: `{report['generated_at_utc']}`\n"
        f"- **Lookback Window**: last `{since_h:g}h` (since `{report['since_utc']}`)\n"
        f"- **Live DSN**: `{report['live']['dsn']}`"
    )
    if report["paper"] is not None:
        lines.append(f"- **Paper DSN**: `{report['paper']['dsn']}`")
    lines.append("")

    lines.append("## 1. Automated Health Flags")
    lines.append("")
    for fl in report["health_flags"]:
        lines.append(f"- **[{fl['severity']}]** `{fl['scope']}` — `{fl['code']}`: {fl['message']}")
    lines.append("")

    all_strats = list(report["live"]["strategies"])
    if report["paper"] is not None:
        all_strats.extend(report["paper"]["strategies"])

    lines.append(f"## 2. Per-Strategy Performance (`{since_h:g}h` & All-Time)")
    lines.append("")
    if not all_strats:
        lines.append("_No window results recorded._")
    else:
        lines.append(
            "| Strategy | Scope | Tot | Trd | W/L | WR% | PnL ($) | Avg Cost ($) | ROI% | "
            "MaxDD ($) | Streak | Last 5 | TP_LOCK Net ($) |"
        )
        lines.append(
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
            "---: | :--- | :--- | ---: |"
        )
        for s in all_strats:
            for scope_lbl, blk, tp_blk in (
                (f"{since_h:g}h", s["recent"], s["tp_lock_recent"]),
                ("ALL", s["all_time"], s["tp_lock_all_time"]),
            ):
                tp_str = f"{tp_blk['net_impact']:+.2f}" if tp_blk["fills"] > 0 else "-"
                lines.append(
                    f"| `{s['display_name']}` | {scope_lbl} | {blk['total_windows']} | "
                    f"{blk['traded_windows']} | {blk['wins']}/{blk['losses']} | "
                    f"{blk['wr_pct']:.1f}% | {blk['net_pnl']:+.2f} | {blk['avg_cost']:.2f} | "
                    f"{blk['roi_pct']:+.2f}% | {blk['max_drawdown']:.2f} | "
                    f"{blk['streak']} | `{blk['recent_outcomes']}` | {tp_str} |"
                )
    lines.append("")

    lines.append(f"## 3. Execution Quality & Latency Audit (`{since_h:g}h`)")
    lines.append("")
    live_exec = report["live"]["execution"]
    if not live_exec:
        lines.append("_No `order_events` recorded in live DB within lookback window._")
    else:
        for strat_name, ex in live_exec.items():
            lines.append(f"### `{strat_name}`")
            lines.append("")
            lines.append("| Event | Count | p50 | p95 | Max |")
            lines.append("| :--- | ---: | ---: | ---: | ---: |")
            for ev in ("ACCEPTED", "CANCELED", "FILLED", "REJECTED"):
                lat = ex["latency"][ev]
                lines.append(
                    f"| `{ev}` | {lat['count']} | {_fmt_ms(lat['p50_ms'])} | "
                    f"{_fmt_ms(lat['p95_ms'])} | {_fmt_ms(lat['max_ms'])} |"
                )
            lines.append("")
            lines.append(
                f"- **Requote Cancel Ratio**: `{ex['requote_cancels']}/{ex['counts']['CANCELED']}` "
                f"(`{ex['requote_cancel_ratio']*100:.1f}%`), "
                f"**Cancel/MakerSubmit**: `{ex['cancel_to_maker_submit_ratio']*100:.1f}%`"
            )
            lines.append(f"- **Reject Buckets**: `{ex['reject_buckets']}`")
            lines.append("")

    lines.append("### Clean vs Adverse In-Flight Windows")
    lines.append("")
    lines.append(
        "| Strategy | Adv Fill Rate | Clean W/L (WR%) | Clean PnL (ROI%) | "
        "Adverse W/L (WR%) | Adverse PnL (ROI%) |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for s in all_strats:
        fr = s["fills_recent"]
        if fr["total"] == 0:
            continue
        cva = s["clean_vs_adverse_recent"]
        c, a = cva["clean"], cva["adverse"]
        lines.append(
            f"| `{s['display_name']}` | {fr['adverse_inflight']}/{fr['total']} "
            f"({fr['adverse_rate_pct']:.1f}%) | "
            f"{c['wins']}/{c['losses']} ({c['wr_pct']:.1f}%) | "
            f"{c['net_pnl']:+.2f} ({c['roi_pct']:+.1f}%) | "
            f"{a['wins']}/{a['losses']} ({a['wr_pct']:.1f}%) | "
            f"{a['net_pnl']:+.2f} ({a['roi_pct']:+.1f}%) |"
        )
    lines.append("")

    lines.append(f"## 4. Market Tape Health (`{since_h:g}h`)")
    lines.append("")
    tape = report["live"]["market_tape"]
    if not tape["table_present"] or tape["total_rows"] == 0:
        lines.append("_No `market_tape` rows recorded in live DB._")
    else:
        lines.append(
            f"- **Live Tape**: `{tape['total_rows']}` total rows (`{tape['recent_rows']}` recent), "
            f"`{tape['distinct_windows']}` distinct windows, latest `{tape['latest_ts_utc']}` "
            f"(age `{tape['age_sec']}s`)."
        )
        lines.append("")
        lines.append(
            "| Strategy | Rows | Windows | Avg Up Spread | Avg Dn Spread | "
            "Avg sigma_1m_bps | ETH Ready % |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in tape["by_strategy"]:
            lines.append(
                f"| `{row['display_name']}` | {row['rows']} | {row['distinct_windows']} | "
                f"{_fmt_opt(row['avg_up_spread'])} | {_fmt_opt(row['avg_dn_spread'])} | "
                f"{_fmt_opt(row['avg_sigma_1m_bps'], '{:.2f}')} | {row['eth_ready_pct']:.1f}% |"
            )
    lines.append("")
    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only overnight patrol & execution telemetry report for the poly-mm PG ledger."
        )
    )
    parser.add_argument(
        "--live-db",
        type=str,
        default=DEFAULT_LIVE_DSN,
        help="PostgreSQL DSN of the live ledger (default: POLY_MM_PG_DSN env or local TimescaleDB)",
    )
    parser.add_argument(
        "--paper-db",
        type=str,
        default=None,
        help="Optional PostgreSQL DSN of the paper ledger",
    )
    parser.add_argument(
        "--since-hours",
        type=float,
        default=DEFAULT_SINCE_HOURS,
        help=f"Lookback window in hours for recent metrics (default: {DEFAULT_SINCE_HOURS:g})",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write full JSON patrol report",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="Optional path to write Markdown patrol report",
    )
    parser.add_argument(
        "--max-session-loss",
        type=float,
        default=DEFAULT_MAX_SESSION_LOSS,
        help=(
            "Per-strategy max_session_loss_usdc threshold for loss proximity flags "
            f"(default: {DEFAULT_MAX_SESSION_LOSS:g})"
        ),
    )
    parser.add_argument(
        "--stale-tape-sec",
        type=float,
        default=DEFAULT_STALE_TAPE_SEC,
        help=(
            "Maximum acceptable live market_tape age in seconds before TAPE_STALE ALERT "
            f"(default: {DEFAULT_STALE_TAPE_SEC:g})"
        ),
    )
    parser.add_argument(
        "--now-utc",
        type=str,
        default=None,
        help="Optional ISO-8601 UTC reference timestamp (defaults to current UTC time)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    now_dt = _parse_utc(args.now_utc) if args.now_utc else None
    if args.now_utc and now_dt is None:
        print(f"Invalid --now-utc timestamp: {args.now_utc!r}", file=sys.stderr)
        return 2

    thresholds = Thresholds(
        max_session_loss_usdc=max(0.0, float(args.max_session_loss)),
        stale_tape_sec=max(1.0, float(args.stale_tape_sec)),
    )

    try:
        report = build_patrol_report(
            args.live_db,
            paper_dsn=args.paper_db,
            since_hours=float(args.since_hours),
            thresholds=thresholds,
            now_utc=now_dt,
        )
    except Exception as exc:
        print(f"Patrol report failed: {exc}", file=sys.stderr)
        return 1

    print(render_text(report))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
        )

    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(render_markdown(report), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
