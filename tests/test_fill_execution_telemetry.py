"""Tests for fill execution telemetry schema, storage, and diagnostics queries."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from poly_mm import db
from poly_mm.api.queries import ConsoleBackend, query_execution_diagnostics
from poly_mm.api.schemas import ExecutionDiagnosticsResponse, ExecutionDiagnosticsRow, FillRow
from poly_mm.storage import TradeStore

DEFAULT_MANIFEST = Path("config/research/live_service_btc_hybrid_1h_har.json")
UNREACHABLE_DSN = "postgresql://postgres:poly_mm@127.0.0.1:59999/poly_mm_unreachable"


def _sid() -> str:
    return f"diag-{uuid.uuid4().hex[:8]}"


def _read_one(dsn: str, sql: str, params: tuple[Any, ...] = ()) -> Any:
    conn = db.connect(dsn)
    try:
        return conn.execute(sql, params).fetchone()
    finally:
        conn.close()


def test_ensure_schema_idempotent_migration_from_legacy_fills_table(pg_dsn: str) -> None:
    """An older fills table without the 8 telemetry columns upgrades cleanly and idempotently."""
    conn = db.connect(pg_dsn)
    try:
        conn.execute(
            """
            CREATE TABLE fills (
                id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                ts_utc TEXT NOT NULL,
                ts_bj TEXT NOT NULL,
                mode TEXT NOT NULL,
                strategy_id TEXT NOT NULL DEFAULT '',
                symbol TEXT NOT NULL,
                interval_mins INTEGER NOT NULL,
                condition_id TEXT NOT NULL,
                order_id TEXT NOT NULL,
                outcome TEXT NOT NULL,
                side TEXT NOT NULL,
                intent TEXT NOT NULL,
                liquidity TEXT NOT NULL,
                qty DOUBLE PRECISION NOT NULL,
                price DOUBLE PRECISION NOT NULL,
                notional DOUBLE PRECISION NOT NULL,
                fee DOUBLE PRECISION NOT NULL,
                adverse_inflight INTEGER NOT NULL DEFAULT 0,
                spot_mid DOUBLE PRECISION,
                config_fingerprint TEXT NOT NULL DEFAULT '',
                sub_mode TEXT NOT NULL DEFAULT ''
            )
            """
        )
        conn.execute(
            """
            INSERT INTO fills (
                ts_utc, ts_bj, mode, strategy_id, symbol, interval_mins, condition_id,
                order_id, outcome, side, intent, liquidity, qty, price, notional, fee
            ) VALUES (
                '2026-12-10T00:00:00+00:00', '2026-12-10 08:00:00', 'LIVE', 'POLY-HAR-BTC60M',
                'BTC', 60, '0xlegacy', 'ord-legacy-1', 'UP', 'BUY', 'BUILD', 'MAKER',
                10.0, 0.55, 5.5, 0.0
            )
            """
        )

        assert db.ensure_schema(conn) is True
        # Running ensure_schema a second time must be a clean no-op.
        assert db.ensure_schema(conn) is True

        cols = {
            r[0]
            for r in conn.execute(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = current_schema() AND table_name = 'fills'
                """
            ).fetchall()
        }
        expected_new = {
            "signal_ask",
            "limit_price",
            "slippage_cents",
            "submit_to_fill_ms",
            "book_age_ms",
            "spot_lag_ms",
            "entry_regime",
            "exec_channel",
        }
        assert expected_new.issubset(cols)
    finally:
        conn.close()

    backend = ConsoleBackend(
        manifest_path=DEFAULT_MANIFEST,
        pg_dsn=pg_dsn,
        demo_fallback=False,
    )
    trades = backend.get_trades(tab="fills")
    assert trades.total == 1
    legacy_fill = trades.fills[0]
    assert isinstance(legacy_fill, FillRow)
    assert legacy_fill.order_id == "ord-legacy-1"
    assert legacy_fill.signal_ask is None
    assert legacy_fill.limit_price is None
    assert legacy_fill.slippage_cents is None
    assert legacy_fill.submit_to_fill_ms is None
    assert legacy_fill.book_age_ms is None
    assert legacy_fill.spot_lag_ms is None
    assert legacy_fill.entry_regime == ""
    assert legacy_fill.exec_channel == ""


def test_record_fill_telemetry_and_auto_slippage_and_backwards_compat(pg_dsn: str) -> None:
    sid = _sid()
    store = TradeStore(pg_dsn)
    try:
        # 1. All new telemetry fields populated, slippage auto-calculated from signal_ask.
        assert (
            store.record_fill(
                mode="LIVE",
                symbol="BTC",
                interval_mins=15,
                condition_id="c-auto-slip",
                order_id="ord-auto",
                outcome="Up",
                side="BUY",
                intent="BUILD",
                liquidity="TAKER",
                qty=20.0,
                price=0.615,
                fee=0.12,
                adverse_inflight=True,
                spot_mid=84200.0,
                strategy_id=sid,
                signal_ask=0.60,
                limit_price=0.62,
                submit_to_fill_ms=142.35,
                book_age_ms=38.5,
                spot_lag_ms=14.25,
                entry_regime="PREOPEN_TWAP",
                exec_channel="LIVE",
            )
            is True
        )

        # 2. Explicit slippage_cents overrides auto calculation.
        assert (
            store.record_fill(
                mode="PAPER",
                symbol="BTC",
                interval_mins=15,
                condition_id="c-explicit-slip",
                order_id="ord-explicit",
                outcome="Down",
                qty=10.0,
                price=0.52,
                strategy_id=sid,
                signal_ask=0.50,
                limit_price=0.52,
                slippage_cents=0.25,
                submit_to_fill_ms=9.5,
                book_age_ms=12.0,
                spot_lag_ms=11.0,
                entry_regime="TREND_SYMMETRIC",
                exec_channel="shadow_paper",
            )
            is True
        )

        # 3. Old call signature (no new kwargs) still succeeds cleanly.
        assert (
            store.record_fill(
                mode="LIVE",
                symbol="BTC",
                interval_mins=15,
                condition_id="c-old-sig",
                order_id="ord-old",
                outcome="Up",
                qty=5.0,
                price=0.55,
                strategy_id=sid,
            )
            is True
        )
        store.flush()
        assert store.writes_committed == 3
        assert store.write_errors == 0
    finally:
        store.close()

    r_auto = _read_one(
        pg_dsn,
        """
        SELECT signal_ask, limit_price, slippage_cents, submit_to_fill_ms,
               book_age_ms, spot_lag_ms, entry_regime, exec_channel
        FROM fills WHERE order_id = %s
        """,
        ("ord-auto",),
    )
    assert r_auto is not None
    assert r_auto[0] == pytest.approx(0.60, abs=1e-6)
    assert r_auto[1] == pytest.approx(0.62, abs=1e-6)
    assert r_auto[2] == pytest.approx(1.5, abs=1e-4)  # (0.615 - 0.60) * 100
    assert r_auto[3] == pytest.approx(142.35, abs=1e-3)
    assert r_auto[4] == pytest.approx(38.5, abs=1e-3)
    assert r_auto[5] == pytest.approx(14.25, abs=1e-3)
    assert r_auto[6] == "PREOPEN_TWAP"
    assert r_auto[7] == "LIVE"

    r_explicit = _read_one(
        pg_dsn,
        "SELECT slippage_cents, exec_channel FROM fills WHERE order_id = %s",
        ("ord-explicit",),
    )
    assert r_explicit is not None
    assert r_explicit[0] == pytest.approx(0.25, abs=1e-4)
    assert r_explicit[1] == "SHADOW_PAPER"

    r_old = _read_one(
        pg_dsn,
        """
        SELECT signal_ask, limit_price, slippage_cents, submit_to_fill_ms,
               book_age_ms, spot_lag_ms, entry_regime, exec_channel
        FROM fills WHERE order_id = %s
        """,
        ("ord-old",),
    )
    assert r_old is not None
    assert r_old[:6] == (None, None, None, None, None, None)
    assert r_old[6:] == ("", "")


def test_query_execution_diagnostics_separates_live_and_shadow_paper(pg_dsn: str) -> None:
    sid = "POLY-HAR-BTC60M"
    other_sid = "POLY-PURE-BTC15M"
    store = TradeStore(pg_dsn)
    try:
        # LIVE channel: slower fill latency, positive slippage, 1 adverse_inflight,
        # and 2 windows (1W/1L).
        store.record_fill(
            mode="LIVE",
            strategy_id=sid,
            symbol="BTC",
            interval_mins=60,
            condition_id="0xlive-w1",
            order_id="l1",
            outcome="Up",
            qty=20.0,
            price=0.61,
            signal_ask=0.60,
            limit_price=0.62,
            submit_to_fill_ms=100.0,
            book_age_ms=40.0,
            spot_lag_ms=20.0,
            adverse_inflight=False,
            entry_regime="PREOPEN_TWAP",
            exec_channel="LIVE",
        )
        store.record_fill(
            mode="LIVE",
            strategy_id=sid,
            symbol="BTC",
            interval_mins=60,
            condition_id="0xlive-w2",
            order_id="l2",
            outcome="Down",
            qty=20.0,
            price=0.63,
            signal_ask=0.60,
            limit_price=0.64,
            submit_to_fill_ms=200.0,
            book_age_ms=80.0,
            spot_lag_ms=40.0,
            adverse_inflight=True,
            entry_regime="TREND_SYMMETRIC",
            exec_channel="LIVE",
        )
        store.record_window_result(
            mode="LIVE",
            strategy_id=sid,
            symbol="BTC",
            interval_mins=60,
            condition_id="0xlive-w1",
            winner="Up",
            resolution_source="polymarket_clob",
            side_traded="UP",
            spot_open=84000.0,
            spot_close=84100.0,
            up_shares=20.0,
            dn_shares=0.0,
            merged_shares=0.0,
            total_cost=12.2,
            total_fees=0.0,
            payout=20.0,
            net_pnl=7.8,
            cumulative_pnl=7.8,
            maker_fills=0,
            taker_fills=1,
            flips=0,
        )
        store.record_window_result(
            mode="LIVE",
            strategy_id=sid,
            symbol="BTC",
            interval_mins=60,
            condition_id="0xlive-w2",
            winner="Up",
            resolution_source="polymarket_clob",
            side_traded="DOWN",
            spot_open=84100.0,
            spot_close=84200.0,
            up_shares=0.0,
            dn_shares=20.0,
            merged_shares=0.0,
            total_cost=12.6,
            total_fees=0.0,
            payout=0.0,
            net_pnl=-12.6,
            cumulative_pnl=-4.8,
            maker_fills=0,
            taker_fills=1,
            flips=0,
        )

        # PAPER / SHADOW_PAPER for the same strategy_id: fast fill, zero slippage, 2 winning windows
        for idx, cid in enumerate(("0xpaper-w1", "0xpaper-w2"), start=1):
            store.record_fill(
                mode="PAPER",
                strategy_id=sid,
                symbol="BTC",
                interval_mins=60,
                condition_id=cid,
                order_id=f"p{idx}",
                outcome="Up",
                qty=20.0,
                price=0.60,
                signal_ask=0.60,
                limit_price=0.60,
                submit_to_fill_ms=5.0 if idx == 1 else 15.0,
                book_age_ms=15.0,
                spot_lag_ms=10.0,
                adverse_inflight=False,
                entry_regime="PREOPEN_TWAP",
                exec_channel="SHADOW_PAPER",
            )
            store.record_window_result(
                mode="PAPER",
                strategy_id=sid,
                symbol="BTC",
                interval_mins=60,
                condition_id=cid,
                winner="Up",
                resolution_source="polymarket_clob",
                side_traded="UP",
                spot_open=84000.0,
                spot_close=84150.0,
                up_shares=20.0,
                dn_shares=0.0,
                merged_shares=0.0,
                total_cost=12.0,
                total_fees=0.0,
                payout=20.0,
                net_pnl=8.0,
                cumulative_pnl=8.0 * idx,
                maker_fills=1,
                taker_fills=0,
                flips=0,
            )

        # PAPER / DEMOTED_PAPER on a distinct condition_id under the same (PAPER, sid)
        store.record_fill(
            mode="PAPER",
            strategy_id=sid,
            symbol="BTC",
            interval_mins=60,
            condition_id="0xdemoted-w1",
            order_id="d1",
            outcome="Down",
            qty=10.0,
            price=0.51,
            signal_ask=0.50,
            submit_to_fill_ms=12.0,
            book_age_ms=22.0,
            spot_lag_ms=13.0,
            entry_regime="LOW_VOL_CHOP",
            exec_channel="DEMOTED_PAPER",
        )
        store.record_window_result(
            mode="PAPER",
            strategy_id=sid,
            symbol="BTC",
            interval_mins=60,
            condition_id="0xdemoted-w1",
            winner="Up",
            resolution_source="polymarket_clob",
            side_traded="DOWN",
            spot_open=84000.0,
            spot_close=84100.0,
            up_shares=0.0,
            dn_shares=10.0,
            merged_shares=0.0,
            total_cost=5.1,
            total_fees=0.0,
            payout=0.0,
            net_pnl=-5.1,
            cumulative_pnl=10.9,
            maker_fills=1,
            taker_fills=0,
            flips=0,
        )

        # Another strategy to test strategy_id filtering
        store.record_fill(
            mode="LIVE",
            strategy_id=other_sid,
            symbol="BTC",
            interval_mins=15,
            condition_id="0xother-w1",
            order_id="o1",
            outcome="Up",
            qty=10.0,
            price=0.50,
            exec_channel="LIVE",
        )
        store.flush()
    finally:
        store.close()

    rows = TradeStore.query_execution_diagnostics(pg_dsn, strategy_id=sid)
    assert len(rows) == 3

    by_channel = {(r["mode"], r["exec_channel"]): r for r in rows}
    live = by_channel[("LIVE", "LIVE")]
    assert live["strategy_id"] == sid
    assert live["fills_count"] == 2
    assert live["avg_submit_to_fill_ms"] == pytest.approx(150.0, abs=1e-3)
    assert live["p95_submit_to_fill_ms"] == pytest.approx(195.0, abs=1e-3)
    assert live["avg_slippage_cents"] == pytest.approx(2.0, abs=1e-4)  # avg(1.0, 3.0)
    assert live["p95_slippage_cents"] == pytest.approx(2.9, abs=1e-4)
    assert live["avg_book_age_ms"] == pytest.approx(60.0, abs=1e-3)
    assert live["avg_spot_lag_ms"] == pytest.approx(30.0, abs=1e-3)
    assert live["adverse_inflight_count"] == 1
    assert live["windows"] == 2
    assert live["wins"] == 1
    assert live["losses"] == 1
    assert live["win_rate"] == pytest.approx(0.5, abs=1e-4)
    assert live["total_cost"] == pytest.approx(24.8, abs=1e-6)
    assert live["net_pnl"] == pytest.approx(-4.8, abs=1e-6)
    assert live["roi_pct"] == pytest.approx((-4.8 / 24.8) * 100.0, abs=0.02)
    assert set(live["by_regime"].keys()) == {"PREOPEN_TWAP", "TREND_SYMMETRIC"}
    assert live["by_regime"]["PREOPEN_TWAP"]["fills_count"] == 1
    assert live["by_regime"]["PREOPEN_TWAP"]["avg_slippage_cents"] == pytest.approx(1.0, abs=1e-4)
    assert live["by_regime"]["TREND_SYMMETRIC"]["avg_slippage_cents"] == pytest.approx(
        3.0, abs=1e-4
    )

    shadow = by_channel[("PAPER", "SHADOW_PAPER")]
    assert shadow["fills_count"] == 2
    assert shadow["avg_submit_to_fill_ms"] == pytest.approx(10.0, abs=1e-3)
    assert shadow["avg_slippage_cents"] == pytest.approx(0.0, abs=1e-4)
    assert shadow["adverse_inflight_count"] == 0
    assert shadow["windows"] == 2
    assert shadow["wins"] == 2
    assert shadow["losses"] == 0
    assert shadow["win_rate"] == pytest.approx(1.0, abs=1e-4)
    assert shadow["total_cost"] == pytest.approx(24.0, abs=1e-6)
    assert shadow["net_pnl"] == pytest.approx(16.0, abs=1e-6)
    assert shadow["roi_pct"] == pytest.approx((16.0 / 24.0) * 100.0, abs=0.02)

    demoted = by_channel[("PAPER", "DEMOTED_PAPER")]
    assert demoted["fills_count"] == 1
    assert demoted["windows"] == 1
    assert demoted["wins"] == 0
    assert demoted["losses"] == 1
    assert demoted["net_pnl"] == pytest.approx(-5.1, abs=1e-6)
    assert "LOW_VOL_CHOP" in demoted["by_regime"]

    # Mode filter
    live_only = TradeStore.query_execution_diagnostics(pg_dsn, strategy_id=sid, mode="LIVE")
    assert len(live_only) == 1
    assert live_only[0]["exec_channel"] == "LIVE"

    # since_hours filter: age one fill/window beyond 24h and verify it's excluded
    old_utc = (datetime.now(UTC) - timedelta(hours=48)).isoformat()
    conn = db.connect(pg_dsn)
    try:
        conn.execute("UPDATE fills SET ts_utc = %s WHERE order_id = 'l1'", (old_utc,))
        conn.execute(
            "UPDATE window_results SET settled_at_utc = %s WHERE condition_id = '0xlive-w1'",
            (old_utc,),
        )
    finally:
        conn.close()

    recent_live = TradeStore.query_execution_diagnostics(
        pg_dsn, strategy_id=sid, mode="LIVE", since_hours=24.0
    )
    assert len(recent_live) == 1
    assert recent_live[0]["fills_count"] == 1
    assert recent_live[0]["avg_slippage_cents"] == pytest.approx(3.0, abs=1e-4)
    assert recent_live[0]["windows"] == 1
    assert recent_live[0]["losses"] == 1
    assert recent_live[0]["net_pnl"] == pytest.approx(-12.6, abs=1e-6)

    # API query helper + ConsoleBackend integration (PG mode + demo fallback)
    dto_rows = query_execution_diagnostics(pg_dsn, strategy_id=sid)
    assert len(dto_rows) == 3
    assert all(isinstance(r, ExecutionDiagnosticsRow) for r in dto_rows)

    backend = ConsoleBackend(
        manifest_path=DEFAULT_MANIFEST,
        pg_dsn=pg_dsn,
        demo_fallback=False,
    )
    resp = backend.get_execution_diagnostics(strategy_id=sid)
    assert isinstance(resp, ExecutionDiagnosticsResponse)
    assert resp.data_source == "pg"
    assert len(resp.rows) == 3

    detail = backend.get_strategy_detail(sid)
    assert len(detail.recent_fills) >= 1
    live_detail_fill = next(f for f in detail.recent_fills if f.order_id == "l2")
    assert live_detail_fill.signal_ask == pytest.approx(0.60, abs=1e-6)
    assert live_detail_fill.slippage_cents == pytest.approx(3.0, abs=1e-4)
    assert live_detail_fill.submit_to_fill_ms == pytest.approx(200.0, abs=1e-3)
    assert live_detail_fill.book_age_ms == pytest.approx(80.0, abs=1e-3)
    assert live_detail_fill.spot_lag_ms == pytest.approx(40.0, abs=1e-3)
    assert live_detail_fill.entry_regime == "TREND_SYMMETRIC"
    assert live_detail_fill.exec_channel == "LIVE"


def test_execution_diagnostics_unreachable_and_demo_mode() -> None:
    assert TradeStore.query_execution_diagnostics(UNREACHABLE_DSN) == []
    assert query_execution_diagnostics(UNREACHABLE_DSN) == []

    demo_backend = ConsoleBackend(
        manifest_path=DEFAULT_MANIFEST,
        pg_dsn=UNREACHABLE_DSN,
        demo_fallback=True,
    )
    demo_diag = demo_backend.get_execution_diagnostics()
    assert demo_diag.data_source == "demo"
    assert len(demo_diag.rows) > 0
    assert {r.exec_channel for r in demo_diag.rows}.issuperset({"LIVE", "SHADOW_PAPER"})
