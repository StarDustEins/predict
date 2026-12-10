"""Regression tests for the schema-DDL once-guard and lock hardening.

Background (2026-12-10 production incident): every read connection used to
re-run the full ``ensure_schema`` DDL batch (~35 statements including
ACCESS EXCLUSIVE ``ALTER TABLE``/``CREATE INDEX``), which (a) let one stray
idle transaction hang every read endpoint indefinitely and queue-block all
writers on the table, and (b) hid a silent-rollback bug in the writer path
(``create_hypertable`` failing on a restricted search_path aborted the
explicit writer transaction, so ``commit()`` rolled back the whole batch).
"""

from __future__ import annotations

import psycopg
import pytest
from fastapi.testclient import TestClient

from poly_mm import db
from poly_mm.api.server import create_app
from poly_mm.storage import TradeStore

pytestmark = pytest.mark.usefixtures("pg_dsn")

DEFAULT_MANIFEST = "config/research/live_service_btc_hybrid_1h_har.json"


def test_ensure_schema_once_runs_once_per_dsn(pg_dsn: str, monkeypatch) -> None:
    calls = 0

    def counting(conn: psycopg.Connection) -> bool:
        nonlocal calls
        calls += 1
        return True

    monkeypatch.setattr(db, "ensure_schema", counting)
    with db.connect(pg_dsn) as conn:
        assert db.ensure_schema_once(pg_dsn, conn) is True
        assert db.ensure_schema_once(pg_dsn, conn) is True
    assert calls == 1, "second ensure_schema_once must not re-run DDL"


def test_ensure_schema_once_retries_after_lock_timeout(pg_dsn: str, monkeypatch) -> None:
    calls = 0

    def flaky(conn: psycopg.Connection) -> bool:
        nonlocal calls
        calls += 1
        return calls >= 3  # fail (lock timeout) twice, then succeed

    monkeypatch.setattr(db, "ensure_schema", flaky)
    with db.connect(pg_dsn) as conn:
        assert db.ensure_schema_once(pg_dsn, conn) is False
        assert db.ensure_schema_once(pg_dsn, conn) is False
        assert db.ensure_schema_once(pg_dsn, conn) is True
    assert calls == 3


def test_ensure_schema_once_is_per_dsn(pg_dsn: str, monkeypatch) -> None:
    calls = 0

    def counting(conn: psycopg.Connection) -> bool:
        nonlocal calls
        calls += 1
        return True

    monkeypatch.setattr(db, "ensure_schema", counting)
    with db.connect(pg_dsn) as conn:
        assert db.ensure_schema_once(pg_dsn, conn) is True
        # A different DSN must ensure again (guard is keyed by resolved DSN).
        assert db.ensure_schema_once(pg_dsn + "#other", conn) is True
    assert calls == 2


def test_try_connect_does_not_rerun_ddl(pg_dsn: str, monkeypatch) -> None:
    calls = 0
    orig = db.ensure_schema

    def counting(conn: psycopg.Connection) -> bool:
        nonlocal calls
        calls += 1
        return orig(conn)

    monkeypatch.setattr(db, "ensure_schema", counting)
    # Multiple hot reads share one schema ensure for the whole process.
    assert TradeStore.query_summary(pg_dsn, mode="LIVE")["exists"] is True
    assert TradeStore.query_summary(pg_dsn, mode="PAPER")["exists"] is True
    assert TradeStore.query_all_strategy_stats(pg_dsn, mode="LIVE") is not None
    assert calls == 1, f"hot reads re-ran DDL {calls} times"


def test_writer_conn_opens_without_ddl_in_txn(pg_dsn: str) -> None:
    store = TradeStore(pg_dsn)
    try:
        conn = store._open_writer_conn()
        try:
            # Fresh explicit transaction, not aborted by a failed DDL batch.
            assert conn.autocommit is False
            conn.execute("SELECT 1")
        finally:
            conn.close()
    finally:
        store.close()


def test_strategy_detail_curve_mode_attribution(pg_dsn: str) -> None:
    """A hot-demoted strategy shares one strategy_id across LIVE and PAPER
    rows; the detail endpoint must attribute the equity curve strictly by the
    slot's mode — paper PnL never enters a live slot's curve."""
    store = TradeStore(pg_dsn)
    try:
        store.record_window_result(
            mode="LIVE",
            strategy_id="POLY-HAR-BTC60M",
            symbol="BTC",
            interval_mins=60,
            condition_id="0xdemoted_live",
            winner="UP",
            resolution_source="polymarket_clob",
            side_traded="UP",
            spot_open=1.0,
            spot_close=1.0,
            up_shares=1.0,
            dn_shares=0.0,
            merged_shares=1.0,
            total_cost=1.0,
            total_fees=0.0,
            payout=6.0,
            net_pnl=5.0,
            cumulative_pnl=5.0,
            maker_fills=1,
            taker_fills=0,
            flips=0,
        )
        store.record_window_result(
            mode="PAPER",
            strategy_id="POLY-HAR-BTC60M",
            symbol="BTC",
            interval_mins=60,
            condition_id="0xdemoted_paper",
            winner="UP",
            resolution_source="polymarket_clob",
            side_traded="UP",
            spot_open=1.0,
            spot_close=1.0,
            up_shares=1.0,
            dn_shares=0.0,
            merged_shares=1.0,
            total_cost=1.0,
            total_fees=0.0,
            payout=100.0,
            net_pnl=99.0,
            cumulative_pnl=99.0,
            maker_fills=1,
            taker_fills=0,
            flips=0,
        )
        store.flush()
    finally:
        store.close()

    client = TestClient(
        create_app(manifest_path=DEFAULT_MANIFEST, pg_dsn=pg_dsn, demo_fallback=False)
    )
    detail = client.get("/api/strategies/POLY-HAR-BTC60M").json()
    curve = detail["equity_curve"]
    assert len(curve) == 1, f"live slot curve must exclude PAPER rows, got {curve}"
    assert abs(curve[0]["cumulative_pnl"] - 5.0) < 1e-4
    assert curve[0]["window_pnl"] == 5.0
    assert len(detail["recent_windows"]) == 1
