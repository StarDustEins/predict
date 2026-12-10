"""Comprehensive unit tests for scripts/patrol_report.py and v2/v5 research configs."""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import psycopg
import pytest
from psycopg.rows import dict_row

from poly_mm.config import load_params
from poly_mm.db import connect as pg_connect
from poly_mm.db import ensure_schema
from poly_mm.sniper_state_machine import SniperWindowStateMachine
from poly_mm.state_machine import BookTop, OrderIntent

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "patrol_report.py"


def _load_patrol_module() -> Any:
    spec = importlib.util.spec_from_file_location("patrol_report", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["patrol_report"] = module
    spec.loader.exec_module(module)
    return module


patrol = _load_patrol_module()
REF_NOW = datetime(2026, 12, 6, 19, 30, 0, tzinfo=UTC)


def _create_schema_conn(dsn: str) -> psycopg.Connection:
    conn = pg_connect(dsn)
    conn.row_factory = dict_row
    ensure_schema(conn)
    return conn


def _insert_window(
    conn: psycopg.Connection,
    *,
    ts: datetime,
    mode: str = "LIVE",
    strategy_id: str = "POLY-MM-BTC5M",
    symbol: str = "BTC",
    interval_mins: int = 5,
    condition_id: str,
    winner: str = "Up",
    total_cost: float = 3.0,
    net_pnl: float = 2.0,
    maker_fills: int = 1,
    taker_fills: int = 0,
) -> None:
    ts_iso = ts.isoformat()
    conn.execute(
        """
        INSERT INTO window_results (
            settled_at_utc, settled_at_bj, mode, strategy_id, symbol, interval_mins,
            condition_id, winner, resolution_source, side_traded, spot_open, spot_close,
            up_shares, dn_shares, merged_shares, total_cost, total_fees, payout,
            net_pnl, cumulative_pnl, maker_fills, taker_fills, flips
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'close', 'Up', 95000.0, 95100.0,
                  5.0, 0.0, 0.0, %s, 0.0, %s, %s, %s, %s, %s, 0)
        """,
        (
            ts_iso,
            ts_iso,
            mode,
            strategy_id,
            symbol,
            interval_mins,
            condition_id,
            winner,
            total_cost,
            total_cost + net_pnl,
            net_pnl,
            net_pnl,
            maker_fills,
            taker_fills,
        ),
    )


def _insert_fill(
    conn: psycopg.Connection,
    *,
    ts: datetime,
    mode: str = "LIVE",
    strategy_id: str = "POLY-MM-BTC5M",
    symbol: str = "BTC",
    interval_mins: int = 5,
    condition_id: str,
    order_id: str = "O-1",
    outcome: str = "Up",
    intent: str = "BUILD",
    liquidity: str = "MAKER",
    qty: float = 5.0,
    price: float = 0.60,
    fee: float = 0.0,
    adverse_inflight: int = 0,
) -> None:
    ts_iso = ts.isoformat()
    notional = qty * price + fee
    conn.execute(
        """
        INSERT INTO fills (
            ts_utc, ts_bj, mode, strategy_id, symbol, interval_mins, condition_id,
            order_id, outcome, side, intent, liquidity, qty, price, notional,
            fee, adverse_inflight, spot_mid
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 'BUY', %s, %s, %s, %s, %s, %s, %s, 95000.0)
        """,
        (
            ts_iso,
            ts_iso,
            mode,
            strategy_id,
            symbol,
            interval_mins,
            condition_id,
            order_id,
            outcome,
            intent,
            liquidity,
            qty,
            price,
            notional,
            fee,
            adverse_inflight,
        ),
    )


def _insert_order_event(
    conn: psycopg.Connection,
    *,
    ts: datetime,
    strategy_id: str = "POLY-MM-BTC5M",
    symbol: str = "BTC",
    interval_mins: int = 5,
    condition_id: str = "0xW1",
    order_id: str = "O-1",
    event_type: str,
    intent: str = "BUILD",
    reason: str | None = None,
    latency_ms: float | None = None,
    adverse_inflight: int = 0,
) -> None:
    ts_ms = int(ts.timestamp() * 1000)
    conn.execute(
        """
        INSERT INTO order_events (
            ts_ms, ts_bj, strategy_id, symbol, interval_mins, condition_id,
            order_id, event_type, outcome, intent, price, qty, reason,
            latency_ms, adverse_inflight
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'Up', %s, 0.60, 5.0, %s, %s, %s)
        """,
        (
            ts_ms,
            ts.isoformat(),
            strategy_id,
            symbol,
            interval_mins,
            condition_id,
            order_id,
            event_type,
            intent,
            reason,
            latency_ms,
            adverse_inflight,
        ),
    )


def _insert_tape(
    conn: psycopg.Connection,
    *,
    ts: datetime,
    strategy_id: str = "POLY-MM-BTC5M",
    symbol: str = "BTC",
    interval_mins: int = 5,
    condition_id: str = "0xW1",
    up_bid: float = 0.58,
    up_ask: float = 0.60,
    dn_bid: float = 0.39,
    dn_ask: float = 0.41,
    sigma_1m_bps: float = 15.0,
    eth_ready: int = 1,
) -> None:
    ts_ms = int(ts.timestamp() * 1000)
    ws = int(ts.timestamp()) - 60
    conn.execute(
        """
        INSERT INTO market_tape (
            ts, ts_ms, ts_bj, strategy_id, symbol, interval_mins, condition_id,
            window_start_sec, window_end_sec, t_rel, btc_mid, eth_mid, spot_open,
            up_bid, up_ask, dn_bid, dn_ask, sigma_1m_bps, p_fair_up, session, eth_ready
        ) VALUES (to_timestamp(%s / 1000.0), %s, %s, %s, %s, %s, %s, %s, %s,
                  60.0, 95000.0, 2500.0, 94950.0,
                  %s, %s, %s, %s, %s, 0.60, 'DAY', %s)
        """,
        (
            ts_ms,
            ts_ms,
            ts.isoformat(),
            strategy_id,
            symbol,
            interval_mins,
            condition_id,
            ws,
            ws + 300,
            up_bid,
            up_ask,
            dn_bid,
            dn_ask,
            sigma_1m_bps,
            eth_ready,
        ),
    )


# ======================================================================
# 1. Healthy Normal DB End-to-End Test
# ======================================================================


def test_patrol_report_healthy_live_and_paper_dbs(pg_dsn_factory) -> None:
    live_dsn = pg_dsn_factory()
    paper_dsn = pg_dsn_factory()

    lconn = _create_schema_conn(live_dsn)
    try:
        # 3 live windows: 2W/1L, clean vs adverse, healthy latency, fresh tape
        _insert_window(
            lconn, ts=REF_NOW - timedelta(minutes=20), condition_id="0xL1",
            total_cost=3.0, net_pnl=2.0,
        )
        _insert_fill(
            lconn, ts=REF_NOW - timedelta(minutes=22), condition_id="0xL1",
            adverse_inflight=0,
        )
        _insert_window(
            lconn, ts=REF_NOW - timedelta(minutes=15), condition_id="0xL2",
            total_cost=3.2, net_pnl=-3.2, winner="Down",
        )
        _insert_fill(
            lconn, ts=REF_NOW - timedelta(minutes=17), condition_id="0xL2",
            adverse_inflight=1,
        )
        _insert_window(
            lconn, ts=REF_NOW - timedelta(minutes=5), condition_id="0xL3",
            total_cost=3.0, net_pnl=2.0,
        )
        _insert_fill(
            lconn, ts=REF_NOW - timedelta(minutes=7), condition_id="0xL3",
            adverse_inflight=0,
        )
        _insert_fill(
            lconn, ts=REF_NOW - timedelta(minutes=6), condition_id="0xL3",
            order_id="O-2", adverse_inflight=0,
        )
        _insert_fill(
            lconn, ts=REF_NOW - timedelta(minutes=5, seconds=30), condition_id="0xL3",
            order_id="O-3", adverse_inflight=0,
        )

        # Healthy order_events (low latency, low rejects)
        for i, lat in enumerate((120.0, 180.0, 240.0, 260.0), start=1):
            _insert_order_event(
                lconn, ts=REF_NOW - timedelta(minutes=10 - i), event_type="SUBMIT_MAKER",
            )
            _insert_order_event(
                lconn,
                ts=REF_NOW - timedelta(minutes=10 - i),
                event_type="ACCEPTED",
                latency_ms=lat,
            )
        for lat, rsn in ((140.0, "overpriced_vs_fair"), (210.0, "requote")):
            _insert_order_event(
                lconn,
                ts=REF_NOW - timedelta(minutes=4),
                event_type="CANCELED",
                reason=rsn,
                latency_ms=lat,
            )
        _insert_order_event(
            lconn,
            ts=REF_NOW - timedelta(minutes=3),
            event_type="FILLED",
            latency_ms=300.0,
            adverse_inflight=0,
        )

        # Fresh tape (<60s old)
        _insert_tape(
            lconn,
            ts=REF_NOW - timedelta(seconds=30),
            condition_id="0xL3",
            up_bid=0.58,
            up_ask=0.60,
            dn_bid=0.39,
            dn_ask=0.41,
            sigma_1m_bps=18.5,
        )
    finally:
        lconn.close()

    pconn = _create_schema_conn(paper_dsn)
    try:
        _insert_window(
            pconn,
            ts=REF_NOW - timedelta(minutes=10),
            mode="PAPER",
            strategy_id="",
            symbol="ETH",
            interval_mins=5,
            condition_id="0xP1",
            total_cost=5.0,
            net_pnl=3.5,
        )
        _insert_fill(
            pconn,
            ts=REF_NOW - timedelta(minutes=12),
            mode="PAPER",
            strategy_id="",
            symbol="ETH",
            interval_mins=5,
            condition_id="0xP1",
        )
    finally:
        pconn.close()

    rep = patrol.build_patrol_report(
        live_dsn, paper_dsn=paper_dsn, since_hours=24.0, now_utc=REF_NOW
    )
    assert rep["overall_status"] == "OK"
    assert len(rep["health_flags"]) == 1
    assert rep["health_flags"][0]["code"] == "ALL_CHECKS_PASSED"

    live_strats = {s["display_name"]: s for s in rep["live"]["strategies"]}
    btc = live_strats["POLY-MM-BTC5M"]
    assert btc["recent"]["wins"] == 2
    assert btc["recent"]["losses"] == 1
    assert btc["recent"]["net_pnl"] == pytest.approx(0.8, abs=1e-4)
    assert btc["recent"]["streak"] == "W1"
    assert btc["recent"]["recent_outcomes"] == "WLW"
    assert btc["fills_recent"]["adverse_rate_pct"] == pytest.approx(20.0)
    assert btc["clean_vs_adverse_recent"]["clean"]["wins"] == 2
    assert btc["clean_vs_adverse_recent"]["adverse"]["losses"] == 1

    ex = rep["live"]["execution"]["POLY-MM-BTC5M"]
    assert ex["counts"]["ACCEPTED"] == 4
    assert ex["counts"]["CANCELED"] == 2
    assert ex["latency"]["ACCEPTED"]["p50_ms"] == pytest.approx(210.0)
    assert ex["latency"]["CANCELED"]["max_ms"] == pytest.approx(210.0)
    assert ex["requote_cancel_ratio"] == pytest.approx(0.5)

    tape = rep["live"]["market_tape"]
    assert tape["recent_rows"] == 1
    assert tape["age_sec"] == pytest.approx(30.0)
    assert tape["by_strategy"][0]["avg_up_spread"] == pytest.approx(0.02)
    assert tape["by_strategy"][0]["avg_sigma_1m_bps"] == pytest.approx(18.5)

    paper_strats = {s["display_name"]: s for s in rep["paper"]["strategies"]}
    assert "PAPER-ETH-5m" in paper_strats
    assert paper_strats["PAPER-ETH-5m"]["recent"]["net_pnl"] == pytest.approx(3.5)


# ======================================================================
# 2. Missing / Empty Tables & Legacy Schema Handling
# ======================================================================


def test_patrol_report_handles_empty_db_and_missing_tables(pg_dsn_factory) -> None:
    empty_dsn = pg_dsn_factory()

    rep = patrol.build_patrol_report(empty_dsn, now_utc=REF_NOW)
    assert rep["overall_status"] == "WARN"
    assert rep["live"]["strategies"] == []
    assert rep["live"]["execution"] == {}
    assert any(f["code"] == "TAPE_MISSING" for f in rep["health_flags"])

    # Legacy-shaped schema: window_results without the strategy_id column
    legacy_dsn = pg_dsn_factory()
    conn = _create_schema_conn(legacy_dsn)
    try:
        conn.execute("ALTER TABLE window_results DROP COLUMN strategy_id")
        conn.execute(
            """
            INSERT INTO window_results (
                settled_at_utc, settled_at_bj, mode, symbol, interval_mins, condition_id,
                winner, resolution_source, side_traded, up_shares, dn_shares, merged_shares,
                total_cost, total_fees, payout, net_pnl, cumulative_pnl,
                maker_fills, taker_fills, flips
            ) VALUES (%s, %s, 'LIVE', 'BTC', 5, '0xOLD', 'Up', 'close', 'Up',
                      5.0, 0.0, 0.0, 4.0, 0.0, 5.0, 1.0, 1.0, 1, 0, 0)
            """,
            (
                (REF_NOW - timedelta(hours=1)).isoformat(),
                (REF_NOW - timedelta(hours=1)).isoformat(),
            ),
        )
    finally:
        conn.close()

    rep_leg = patrol.build_patrol_report(legacy_dsn, now_utc=REF_NOW)
    assert len(rep_leg["live"]["strategies"]) == 1
    assert rep_leg["live"]["strategies"][0]["display_name"] == "LEGACY-BTC-5m"
    assert rep_leg["live"]["strategies"][0]["recent"]["net_pnl"] == pytest.approx(1.0)


def test_patrol_report_missing_dsn_raises_and_cli_fails() -> None:
    missing = "postgresql://postgres:poly_mm@127.0.0.1:59999/poly_mm_unreachable"
    with pytest.raises(FileNotFoundError):
        patrol.build_patrol_report(missing, now_utc=REF_NOW)
    rc = patrol.main(["--live-db", missing])
    assert rc == 1


# ======================================================================
# 3. --since-hours Filtering Accuracy
# ======================================================================


def test_patrol_report_since_hours_filtering(pg_dsn_factory) -> None:
    dsn = pg_dsn_factory()
    conn = _create_schema_conn(dsn)
    try:
        # Old window (30h ago): big loss & slow cancel
        old_ts = REF_NOW - timedelta(hours=30)
        _insert_window(
            conn, ts=old_ts, condition_id="0xOLD", total_cost=10.0, net_pnl=-10.0, winner="Down"
        )
        _insert_fill(conn, ts=old_ts, condition_id="0xOLD", adverse_inflight=1)
        _insert_order_event(
            conn, ts=old_ts, event_type="CANCELED", latency_ms=5000.0, reason="requote"
        )
        _insert_tape(conn, ts=old_ts, condition_id="0xOLD", sigma_1m_bps=40.0)

        # Recent window (1h ago): clean win & fast cancel + fresh tape
        new_ts = REF_NOW - timedelta(hours=1)
        _insert_window(
            conn, ts=new_ts, condition_id="0xNEW", total_cost=3.0, net_pnl=2.0, winner="Up"
        )
        _insert_fill(conn, ts=new_ts, condition_id="0xNEW", adverse_inflight=0)
        _insert_order_event(
            conn, ts=new_ts, event_type="CANCELED", latency_ms=150.0, reason="overpriced_vs_fair"
        )
        _insert_tape(
            conn, ts=REF_NOW - timedelta(seconds=20), condition_id="0xNEW", sigma_1m_bps=12.0
        )
    finally:
        conn.close()

    rep = patrol.build_patrol_report(dsn, since_hours=6.0, now_utc=REF_NOW)
    strat = rep["live"]["strategies"][0]

    assert strat["all_time"]["total_windows"] == 2
    assert strat["all_time"]["net_pnl"] == pytest.approx(-8.0)
    assert strat["recent"]["total_windows"] == 1
    assert strat["recent"]["net_pnl"] == pytest.approx(2.0)
    assert strat["fills_all_time"]["adverse_inflight"] == 1
    assert strat["fills_recent"]["adverse_inflight"] == 0

    # Old 5000ms cancel must be excluded by --since-hours 6
    ex = rep["live"]["execution"]["POLY-MM-BTC5M"]
    assert ex["latency"]["CANCELED"]["count"] == 1
    assert ex["latency"]["CANCELED"]["max_ms"] == pytest.approx(150.0)

    # Tape recent rows = 1, total = 2
    assert rep["live"]["market_tape"]["total_rows"] == 2
    assert rep["live"]["market_tape"]["recent_rows"] == 1
    assert rep["overall_status"] == "OK"


# ======================================================================
# 4. Automated Health Flag Triggers
# ======================================================================


def test_patrol_report_all_health_alert_and_warn_triggers(pg_dsn_factory) -> None:
    live_dsn = pg_dsn_factory()
    paper_dsn = pg_dsn_factory()
    conn = _create_schema_conn(live_dsn)
    try:
        # 1. BTC5M near max_session_loss ($13 loss vs $15 limit = 86.7% -> ALERT)
        #    and adverse_inflight > 40% (3/4 = 75% -> ALERT)
        for idx, (pnl, adv) in enumerate(
            [(-4.0, 1), (-4.0, 1), (-5.0, 1), (0.0, 0)], start=1
        ):
            ts = REF_NOW - timedelta(minutes=30 - idx * 5)
            _insert_window(
                conn,
                ts=ts,
                strategy_id="POLY-MM-BTC5M",
                condition_id=f"0xB{idx}",
                total_cost=4.0 if pnl < 0 else 2.0,
                net_pnl=pnl,
                winner="Down" if pnl < 0 else "Up",
            )
            _insert_fill(
                conn,
                ts=ts,
                strategy_id="POLY-MM-BTC5M",
                condition_id=f"0xB{idx}",
                adverse_inflight=adv,
            )

        # High ACCEPTED p95 (>1500ms) & CANCELED p95 (>1000ms) & requote churn
        for i in range(12):
            ts = REF_NOW - timedelta(minutes=15) + timedelta(seconds=i * 5)
            _insert_order_event(conn, ts=ts, event_type="SUBMIT_MAKER")
            _insert_order_event(
                conn, ts=ts, event_type="ACCEPTED", latency_ms=1800.0 + i * 20
            )
            _insert_order_event(
                conn,
                ts=ts,
                event_type="CANCELED",
                reason="requote" if i < 9 else "overpriced_vs_fair",
                latency_ms=1300.0 + i * 20,
            )

        # FAK reject storm (> 20) + post-only rejects (>= 10)
        for i in range(25):
            _insert_order_event(
                conn,
                ts=REF_NOW - timedelta(minutes=10) + timedelta(seconds=i),
                event_type="REJECTED",
                intent="HARD_SL",
                reason="no orders found to match with FAK order",
                latency_ms=220.0,
            )
        for i in range(10):
            _insert_order_event(
                conn,
                ts=REF_NOW - timedelta(minutes=8) + timedelta(seconds=i),
                event_type="REJECTED",
                intent="BUILD",
                reason="invalid post-only order: order crosses book",
                latency_ms=250.0,
            )

        # Stale tape (20 min old > 300s threshold -> ALERT)
        _insert_tape(conn, ts=REF_NOW - timedelta(minutes=20), condition_id="0xB1")

        # 2. Sniper 15m traded with negative TP_LOCK drag & missing telemetry -> WARN
        for i in (1, 2):
            ts = REF_NOW - timedelta(minutes=15 * i)
            _insert_window(
                conn,
                ts=ts,
                strategy_id="POLY-SNIPER-BTC15M",
                interval_mins=15,
                condition_id=f"0xS{i}",
                winner="Down",
                total_cost=4.5,
                net_pnl=0.5,
            )
            _insert_fill(
                conn,
                ts=ts,
                strategy_id="POLY-SNIPER-BTC15M",
                interval_mins=15,
                condition_id=f"0xS{i}",
                outcome="Up",
                intent="TP_LOCK",
                qty=5.0,
                price=0.02,
            )
    finally:
        conn.close()

    # Paper DB with >=5 TP_LOCK fills and >$1 drag -> PAPER_TP_LOCK_DRAG WARN
    pconn = _create_schema_conn(paper_dsn)
    try:
        for i in range(6):
            ts = REF_NOW - timedelta(minutes=5 * (i + 1))
            _insert_window(
                pconn,
                ts=ts,
                mode="PAPER",
                strategy_id="",
                symbol="ETH",
                interval_mins=5,
                condition_id=f"0xEP{i}",
                winner="Up",
                total_cost=6.0,
                net_pnl=3.2,
            )
            _insert_fill(
                pconn,
                ts=ts,
                mode="PAPER",
                strategy_id="",
                symbol="ETH",
                interval_mins=5,
                condition_id=f"0xEP{i}",
                outcome="Down",
                intent="TP_LOCK",
                qty=10.0,
                price=0.05,
            )
    finally:
        pconn.close()

    rep = patrol.build_patrol_report(
        live_dsn,
        paper_dsn=paper_dsn,
        since_hours=24.0,
        thresholds=patrol.Thresholds(max_session_loss_usdc=15.0, stale_tape_sec=300.0),
        now_utc=REF_NOW,
    )
    assert rep["overall_status"] == "ALERT"
    codes_by_sev = {(f["severity"], f["code"]) for f in rep["health_flags"]}

    assert ("ALERT", "CANCELED_LATENCY_HIGH") in codes_by_sev
    assert ("ALERT", "ACCEPTED_LATENCY_HIGH") in codes_by_sev
    assert ("ALERT", "ADVERSE_INFLIGHT_HIGH") in codes_by_sev
    assert ("ALERT", "FAK_REJECT_STORM") in codes_by_sev
    assert ("ALERT", "SESSION_LOSS_NEAR_LIMIT") in codes_by_sev
    assert ("ALERT", "TAPE_STALE") in codes_by_sev
    assert ("WARN", "POST_ONLY_REJECTS_HIGH") in codes_by_sev
    assert ("WARN", "REQUOTE_RATIO_HIGH") in codes_by_sev
    assert ("WARN", "STRATEGY_TELEMETRY_MISSING") in codes_by_sev
    assert ("WARN", "TP_LOCK_NEGATIVE_DRAG") in codes_by_sev
    assert ("WARN", "PAPER_TP_LOCK_DRAG") in codes_by_sev


# ======================================================================
# 5. CLI Export (--json-out & --markdown-out) + Zero-Write Read-Only Check
# ======================================================================


def test_patrol_cli_writes_json_and_markdown_without_touching_db(
    pg_dsn_factory, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    live_dsn = pg_dsn_factory()
    conn = _create_schema_conn(live_dsn)
    try:
        _insert_window(
            conn,
            ts=REF_NOW - timedelta(minutes=5),
            condition_id="0xC1",
            total_cost=3.0,
            net_pnl=2.0,
        )
        _insert_fill(conn, ts=REF_NOW - timedelta(minutes=6), condition_id="0xC1")
        _insert_tape(conn, ts=REF_NOW - timedelta(seconds=15), condition_id="0xC1")
    finally:
        conn.close()

    probe = pg_connect(live_dsn)
    rows_before = probe.execute("SELECT COUNT(*) FROM window_results").fetchone()[0]
    probe.close()
    json_out = tmp_path / "out" / "patrol.json"
    md_out = tmp_path / "out" / "patrol.md"

    rc = patrol.main(
        [
            "--live-db",
            live_dsn,
            "--since-hours",
            "12",
            "--now-utc",
            REF_NOW.isoformat(),
            "--json-out",
            str(json_out),
            "--markdown-out",
            str(md_out),
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "POLY-MM OVERNIGHT PATROL REPORT [OK]" in stdout

    probe2 = pg_connect(live_dsn)
    rows_after = probe2.execute("SELECT COUNT(*) FROM window_results").fetchone()[0]
    probe2.close()
    assert rows_after == rows_before

    parsed = json.loads(json_out.read_text(encoding="utf-8"))
    assert parsed["overall_status"] == "OK"
    assert parsed["since_hours"] == 12.0

    md_text = md_out.read_text(encoding="utf-8")
    assert "# Poly-MM Overnight Patrol Report (`OK`)" in md_text
    assert "## 2. Per-Strategy Performance" in md_text
    assert "## 4. Market Tape Health" in md_text


# ======================================================================
# 6. Research Configs Validation (Sniper v2 & ETH v5 Paper-Only)
# ======================================================================


@pytest.mark.parametrize(
    ("rel_path", "expected_interval"),
    [
        ("config/research/btc_15m_mtf_sniper_live_v2.json", 15),
        ("config/research/btc_1h_mtf_sniper_live_v2.json", 60),
    ],
)
def test_sniper_v2_research_configs_disable_tp_lock_and_dip(
    rel_path: str, expected_interval: int
) -> None:
    params = load_params(REPO_ROOT / rel_path)
    assert params.symbol == "BTC"
    assert params.interval_mins == expected_interval
    assert params.strategy_type == "mtf_sniper"
    assert params.tp_max_opp_price == 0.0
    assert params.tp_dust_opp_price == 0.0
    assert params.tp_taker_max_ask == 0.0
    assert params.sniper_dip_enabled is False
    assert params.sniper_settle_enabled is True
    assert params.record_market_tape is True
    assert params.clip_shares == 5.0
    assert params.max_net_shares == 5.0

    # Verify state machine behavior directly: zero dip_chop, Track B fires, zero TP_LOCK
    ns = 1_000_000_000
    w_start = 1_750_000_000 * ns
    dur = expected_interval * 60
    sm = SniperWindowStateMachine("0xV2", w_start, w_start + dur * ns, params)
    sm.set_spot_open(100_000.0)
    sm.on_spot_tick(100_005.0, w_start + 240 * ns, BookTop(0.49, 0.51), BookTop(0.49, 0.51))
    assert sm.blocked_by_reason.get("dip_chop", 0) == 0

    t_settle = w_start + (dur - 45) * ns
    acts = sm.on_spot_tick(100_600.0, t_settle, BookTop(0.84, 0.86), BookTop(0.14, 0.16))
    assert any(getattr(a, "intent", None) == OrderIntent.BUILD for a in acts)

    sm.on_fill("Up", 5.0, 0.86, is_taker=True, ts_ns=t_settle + ns, intent=OrderIntent.BUILD)
    tp_acts = sm.on_book_update(t_settle + 10 * ns, BookTop(0.98, 0.99), BookTop(0.01, 0.02))
    assert not any(getattr(a, "intent", None) == OrderIntent.TP_LOCK for a in tp_acts)


def test_eth_5m_v5_paper_only_candidate_config_loads_cleanly() -> None:
    params = load_params(REPO_ROOT / "config/research/eth_5m_v5_candidate.json")
    assert params.symbol == "ETH"
    assert params.interval_mins == 5
    assert params.strategy_type == "favorite_mm"
    assert params.tp_max_opp_price == 0.0
    assert params.tp_dust_opp_price == 0.0
    assert params.tp_taker_max_ask == 0.0
    assert params.max_flips == 0
    assert params.clip_shares == 5.0
    assert params.max_net_shares == 5.0
    assert params.chop_regime_enabled is True
    assert params.cross_asset_enabled is True
    assert params.cross_asset_symbol == "BTC"
    assert params.record_market_tape is True
