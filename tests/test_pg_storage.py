"""PostgreSQL TradeStore tests: per-table write/read round-trips and failure modes.

Each test runs in its own isolated schema (see ``tests/conftest.py``), so
global row counts and cross-test visibility never leak between tests.
"""

from __future__ import annotations

import threading
import time
import uuid
from typing import Any

import pytest

from poly_mm import db
from poly_mm.risk_allocator import BetSizeMode, PersistedRiskState, RiskTier
from poly_mm.storage import TradeStore


def _sid() -> str:
    return f"test-{uuid.uuid4().hex[:10]}"


def _window_kwargs(sid: str, condition_id: str, *, net_pnl: float = 4.99) -> dict[str, Any]:
    return dict(
        mode="LIVE",
        symbol="BTC",
        interval_mins=5,
        condition_id=condition_id,
        winner="Up",
        resolution_source="test",
        side_traded="UP",
        spot_open=100.0,
        spot_close=101.0,
        up_shares=10,
        dn_shares=0,
        merged_shares=0,
        total_cost=5.0,
        total_fees=0.01,
        payout=10.0,
        net_pnl=net_pnl,
        cumulative_pnl=net_pnl,
        maker_fills=1,
        taker_fills=0,
        flips=0,
        strategy_id=sid,
    )


def _read_one(dsn: str, sql: str, params: tuple[Any, ...] = ()) -> Any:
    conn = db.connect(dsn)
    try:
        return conn.execute(sql, params).fetchone()
    finally:
        conn.close()


def _read_all(dsn: str, sql: str, params: tuple[Any, ...] = ()) -> list[Any]:
    conn = db.connect(dsn)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Basic record_* round-trips per table
# ---------------------------------------------------------------------------


def test_record_fill_roundtrip(pg_dsn: str) -> None:
    sid = _sid()
    store = TradeStore(pg_dsn)
    try:
        assert (
            store.record_fill(
                mode="live",
                symbol="btcusdt",
                interval_mins=5,
                condition_id="c-fill",
                order_id="ord-1",
                outcome="Up",
                side="buy",
                liquidity="taker",
                qty=12.3456789,
                price=0.5,
                fee=0.01234567,
                spot_mid=100.123456,
                strategy_id=sid,
                config_fingerprint="fp-1",
                sub_mode="sub-1",
            )
            is True
        )
        store.flush()
        assert store.writes_committed == 1
        assert store.write_errors == 0
    finally:
        store.close()

    # NOTE: record_fill stores symbol.upper() verbatim ("BTCUSDT"), matching the
    # original SQLite contract; query filters strip USDT only on the argument
    # side, so query without a symbol filter here.
    summary = TradeStore.query_summary(pg_dsn, mode="LIVE")
    assert summary["exists"] is True
    fills = summary["fills"]
    assert fills["total_fills"] == 1
    assert fills["taker_fills"] == 1
    assert fills["maker_fills"] == 0
    assert fills["fill_notional"] == pytest.approx(12.345679 * 0.5 + 0.012346, abs=1e-6)

    row = _read_one(
        pg_dsn,
        "SELECT side, liquidity, qty, price, spot_mid, config_fingerprint, sub_mode "
        "FROM fills WHERE strategy_id = %s",
        (sid,),
    )
    assert row is not None
    assert row[0] == "BUY"  # upper-cased
    assert row[1] == "TAKER"
    assert row[2] == pytest.approx(12.345679, abs=1e-9)  # rounded to 6dp
    assert row[4] == pytest.approx(100.1235, abs=1e-9)  # spot_mid rounded to 4dp
    assert row[5] == "fp-1"
    assert row[6] == "sub-1"


def test_record_window_result_and_stats(pg_dsn: str) -> None:
    sid = _sid()
    store = TradeStore(pg_dsn)
    try:
        assert store.record_window_result(**_window_kwargs(sid, "c-win-1")) is True
        assert (
            store.record_window_result(**_window_kwargs(sid, "c-win-2", net_pnl=-1.5))
            is True
        )
        store.flush()
    finally:
        store.close()

    wins, losses, pnl = TradeStore.query_target_stats(
        pg_dsn, mode="LIVE", symbol="BTC", interval_mins=5, strategy_id=sid
    )
    assert (wins, losses) == (1, 1)
    assert pnl == pytest.approx(3.49, abs=1e-9)

    # Isolation: another strategy sees nothing and does not inherit PnL.
    assert TradeStore.query_target_stats(
        pg_dsn, mode="LIVE", symbol="BTC", interval_mins=5, strategy_id=_sid()
    ) == (0, 0, 0.0)

    volume = TradeStore.query_target_volume(
        pg_dsn, mode="LIVE", symbol="BTC", interval_mins=5, strategy_id=sid
    )
    assert volume == pytest.approx(10.0, abs=1e-9)

    stats = TradeStore.query_all_strategy_stats(pg_dsn, mode="LIVE")
    mine = [s for s in stats if s["strategy_id"] == sid]
    assert len(mine) == 1
    assert mine[0]["windows"] == 2
    assert mine[0]["net_pnl"] == pytest.approx(3.49, abs=1e-9)

    summary = TradeStore.query_summary(pg_dsn, mode="LIVE")
    assert summary["windows"]["total_windows"] == 2
    assert len(summary["recent_windows"]) == 2
    assert summary["recent_windows"][0]["net_pnl"] == pytest.approx(-1.5, abs=1e-9)


def test_window_result_upsert_conflict_replaces(pg_dsn: str) -> None:
    sid = _sid()
    store = TradeStore(pg_dsn)
    try:
        assert store.record_window_result(**_window_kwargs(sid, "c-upsert")) is True
        # Re-record the same (mode, strategy_id, condition_id): must replace, not duplicate.
        kw = _window_kwargs(sid, "c-upsert", net_pnl=9.5)
        kw["winner"] = "Down"
        assert store.record_window_result(**kw) is True
        store.flush()
    finally:
        store.close()

    rows = _read_all(
        pg_dsn,
        "SELECT winner, net_pnl FROM window_results WHERE strategy_id = %s",
        (sid,),
    )
    assert len(rows) == 1
    assert rows[0][0] == "Down"
    assert rows[0][1] == pytest.approx(9.5, abs=1e-9)


def test_record_capital_event_roundtrip(pg_dsn: str) -> None:
    sid = _sid()
    store = TradeStore(pg_dsn)
    try:
        assert (
            store.record_capital_event(
                mode="live",
                symbol="BTC",
                interval_mins=5,
                condition_id="c-cap",
                event_type="merge",
                amount_usdc=7.1234567,
                strategy_id=sid,
            )
            is True
        )
        store.flush()
    finally:
        store.close()

    row = _read_one(
        pg_dsn,
        "SELECT event_type, amount_usdc, symbol FROM capital_events WHERE strategy_id = %s",
        (sid,),
    )
    assert row is not None
    assert row[0] == "MERGE"
    assert row[1] == pytest.approx(7.123457, abs=1e-9)
    assert row[2] == "BTC"


def test_record_market_tape_bulk(pg_dsn: str) -> None:
    sid = _sid()
    store = TradeStore(pg_dsn)
    n = 500
    base_ms = 1_733_000_000_000
    try:
        for i in range(n):
            assert (
                store.record_market_tape(
                    ts_ms=base_ms + i * 1000,
                    symbol="BTC",
                    interval_mins=5,
                    condition_id="c-tape",
                    window_start_sec=1_733_000_000,
                    window_end_sec=1_733_000_300,
                    t_rel=i / 1000.0,
                    btc_mid=100.0 + i * 0.001,
                    up_bid=0.49,
                    up_ask=0.51,
                    up_bid_sz=1.234,
                    sigma_1m_bps=12.3456,
                    p_fair_up=0.500001,
                    session="ASIA",
                    eth_ready=i % 2 == 0,
                    phase="BUILD",
                    up_shares=float(i % 7),
                    dn_shares=0.0,
                    strategy_id=sid,
                )
                is True
            )
        store.flush()
        assert store.writes_committed == n
        assert store.tape_dropped == 0
    finally:
        store.close()

    count = _read_one(pg_dsn, "SELECT COUNT(*) FROM market_tape WHERE strategy_id = %s", (sid,))
    assert count is not None and int(count[0]) == n

    # ts (hypertable partition column) must be derived from ts_ms.
    row = _read_one(
        pg_dsn,
        "SELECT ts, ts_ms, ts_bj, eth_ready, up_shares, up_bid_sz, sigma_1m_bps "
        "FROM market_tape WHERE strategy_id = %s ORDER BY ts_ms ASC LIMIT 1",
        (sid,),
    )
    assert row is not None
    ts, ts_ms, ts_bj, eth_ready, up_shares, up_bid_sz, sigma = row
    assert int(ts_ms) == base_ms
    assert ts.timestamp() * 1000 == pytest.approx(base_ms, abs=1)  # type: ignore[union-attr]
    assert ts_bj == time.strftime(  # type: ignore[str-bytes-safe]
        "%Y-%m-%d %H:%M:%S.000", time.gmtime(base_ms / 1000 + 8 * 3600)
    )
    assert eth_ready == 1
    assert up_shares == 0.0
    assert up_bid_sz == pytest.approx(1.23, abs=1e-9)  # rounded to 2dp
    assert sigma == pytest.approx(12.346, abs=1e-9)  # rounded to 3dp


def test_record_order_event_roundtrip(pg_dsn: str) -> None:
    sid = _sid()
    store = TradeStore(pg_dsn)
    ts_ms = 1_733_000_000_000
    try:
        assert (
            store.record_order_event(
                ts_ms=ts_ms,
                symbol="BTC",
                interval_mins=5,
                condition_id="c-oe",
                order_id="ord-9",
                event_type="placed",
                outcome="Up",
                intent="BUILD",
                price=0.4999999,
                qty=3.1234567,
                latency_ms=12.345,
                btc_mid=100.1,
                p_fair_up=0.5,
                strategy_id=sid,
            )
            is True
        )
        store.flush()
    finally:
        store.close()

    row = _read_one(
        pg_dsn,
        "SELECT event_type, price, qty, latency_ms FROM order_events WHERE strategy_id = %s",
        (sid,),
    )
    assert row is not None
    assert row[0] == "PLACED"
    assert row[1] == pytest.approx(0.5, abs=1e-9)  # 6dp round
    assert row[2] == pytest.approx(3.123457, abs=1e-9)
    assert row[3] == pytest.approx(12.35, abs=1e-9)  # 2dp round


def test_record_intel_snapshot_roundtrip(pg_dsn: str) -> None:
    sid_store = TradeStore(pg_dsn)
    try:
        assert (
            sid_store.record_intel_snapshot(
                ts_ms=1_733_000_000_000,
                symbol="btc",
                spot_close=100.12345,
                perp_close=100.2,
                spot_ofi_5m=0.123456,
                dvol_pct=55.5555,
                cb_prem_z_4h=1.23456,
            )
            is True
        )
        sid_store.flush()
    finally:
        sid_store.close()

    row = _read_one(
        pg_dsn,
        "SELECT symbol, spot_close, spot_ofi_5m, dvol_pct, cb_prem_z_4h "
        "FROM intel_snapshots",
    )
    assert row is not None
    assert row[0] == "BTC"
    assert row[1] == pytest.approx(100.1235, abs=1e-9)
    assert row[2] == pytest.approx(0.12346, abs=1e-9)
    assert row[3] == pytest.approx(55.556, abs=1e-9)
    assert row[4] == pytest.approx(1.2346, abs=1e-9)


# ---------------------------------------------------------------------------
# Risk state, checkpoints, maintenance
# ---------------------------------------------------------------------------


def _risk_state(sid: str, **overrides: Any) -> PersistedRiskState:
    kwargs: dict[str, Any] = dict(
        strategy_id=sid,
        tier=RiskTier.PROFIT,
        allocated_budget_pct=10.0,
        bet_size_mode=BetSizeMode.PERCENTAGE,
        risk_scale=1.0,
        reason="test",
        updated_at_utc="2026-12-09T00:00:00+00:00",
    )
    kwargs.update(overrides)
    return PersistedRiskState(**kwargs)


def test_risk_state_upsert_and_query(pg_dsn: str) -> None:
    sid = _sid()
    TradeStore.upsert_strategy_risk_state(pg_dsn, _risk_state(sid))
    states = TradeStore.query_strategy_risk_states(pg_dsn)
    assert sid in states
    st = states[sid]
    assert st.tier is RiskTier.PROFIT
    assert st.allocated_budget_pct == pytest.approx(10.0)
    assert st.paused is False

    # Upsert replaces scalar fields; paused (operator-controlled) survives.
    TradeStore.upsert_strategy_risk_state(
        pg_dsn, _risk_state(sid, tier=RiskTier.DEMOTED_PAPER, risk_scale=0.5)
    )
    states = TradeStore.query_strategy_risk_states(pg_dsn)
    assert states[sid].tier is RiskTier.DEMOTED_PAPER
    assert states[sid].risk_scale == pytest.approx(0.5)


def test_risk_tier_events_roundtrip(pg_dsn: str) -> None:
    sid = _sid()
    TradeStore.record_risk_tier_event(
        pg_dsn,
        strategy_id=sid,
        prev_tier=None,
        new_tier="LIVE",
        allocated_budget_pct=10.0,
        bet_size_mode="PERCENTAGE",
        reason="promoted",
        wallet_equity_usdc=1000.0,
        net_pnl=5.0,
        trades=3,
    )
    TradeStore.record_risk_tier_event(
        pg_dsn,
        strategy_id=sid,
        prev_tier="LIVE",
        new_tier="DEMOTED_PAPER",
        allocated_budget_pct=2.0,
        bet_size_mode="PERCENTAGE",
        reason="circuit_breaker",
    )
    events = TradeStore.query_recent_risk_events(pg_dsn, limit=10)
    mine = [e for e in events if e["strategy_id"] == sid]
    assert len(mine) == 2
    # Latest first.
    assert mine[0]["new_tier"] == "DEMOTED_PAPER"
    assert mine[1]["prev_tier"] is None
    assert mine[1]["wallet_equity_usdc"] == pytest.approx(1000.0)


def test_open_position_checkpoint_lifecycle(pg_dsn: str) -> None:
    sid = _sid()
    TradeStore.upsert_open_position_checkpoint(
        pg_dsn,
        strategy_id=sid,
        condition_id="c-ckpt",
        symbol="BTCUSDT",
        interval_mins=5,
        window_start_ns=1_733_000_000_000_000_000,
        window_end_ns=1_733_000_300_000_000_000,
        up_shares=10.0,
        dn_shares=0.0,
        merged_shares=0.0,
        total_cost=5.0,
        total_fees=0.01,
        side_traded="UP",
        spot_open=100.0,
        maker_fills=1,
        taker_fills=0,
        flips=0,
        dominant_vwap=100.05,
        tp_cycles=0,
        pending_redeem_usdc=0.0,
    )
    ckpts = TradeStore.query_open_position_checkpoints(pg_dsn)
    mine = [c for c in ckpts if c["strategy_id"] == sid]
    assert len(mine) == 1
    assert mine[0]["symbol"] == "BTC"  # USDT suffix stripped
    assert mine[0]["dominant_vwap"] == pytest.approx(100.05)

    # Upsert same key updates in place.
    TradeStore.upsert_open_position_checkpoint(
        pg_dsn,
        strategy_id=sid,
        condition_id="c-ckpt",
        symbol="BTC",
        interval_mins=5,
        window_start_ns=1_733_000_000_000_000_000,
        window_end_ns=1_733_000_300_000_000_000,
        up_shares=20.0,
        dn_shares=0.0,
        merged_shares=0.0,
        total_cost=10.0,
        total_fees=0.02,
        tp_cycles=1,
    )
    mine = [
        c
        for c in TradeStore.query_open_position_checkpoints(pg_dsn, strategy_id=sid)
        if c["condition_id"] == "c-ckpt"
    ]
    assert len(mine) == 1
    assert mine[0]["up_shares"] == pytest.approx(20.0)
    assert mine[0]["tp_cycles"] == 1

    TradeStore.delete_open_position_checkpoint(pg_dsn, strategy_id=sid, condition_id="c-ckpt")
    assert TradeStore.query_open_position_checkpoints(pg_dsn, strategy_id=sid) == []


def test_maintenance_run_roundtrip(pg_dsn: str) -> None:
    TradeStore.record_maintenance_run(
        pg_dsn,
        {
            "trigger": "scheduled",
            "ok": True,
            "duration_sec": 12.5,
            "wallet_equity_before_usdc": 1000.0,
            "wallet_equity_after_usdc": 1005.0,
            "redeem_sweep": {"redeemed_count": 2, "redeemed_usdc": 5.0},
            "prune_result": {"tape_deleted": 100},
            "backup_result": {"backup_path": "/backups/x.db"},
            "env_audit": {"grade": "A", "score": 95},
        },
    )
    runs = TradeStore.query_recent_maintenance_runs(pg_dsn, limit=5)
    assert len(runs) == 1
    run = runs[0]
    assert run["trigger"] == "scheduled"
    assert run["ok"] == 1
    assert run["redeemed_count"] == 2
    assert run["tape_pruned"] == 100
    assert run["env_grade"] == "A"
    assert run["backup_path"] == "/backups/x.db"


def test_prune_and_archive_cold_telemetry(pg_dsn: str) -> None:
    sid = _sid()
    store = TradeStore(pg_dsn)
    now_ms = int(time.time() * 1000)
    old_ms = now_ms - 30 * 86_400_000  # 30 days old
    recent_ms = now_ms - 60_000
    try:
        for i in range(50):
            assert (
                store.record_market_tape(
                    ts_ms=old_ms + i * 1000,
                    symbol="BTC",
                    interval_mins=5,
                    condition_id="c-old",
                    window_start_sec=0,
                    window_end_sec=300,
                    t_rel=0.5,
                    strategy_id=sid,
                )
                is True
            )
        for i in range(10):
            assert (
                store.record_market_tape(
                    ts_ms=recent_ms + i * 1000,
                    symbol="BTC",
                    interval_mins=5,
                    condition_id="c-recent",
                    window_start_sec=0,
                    window_end_sec=300,
                    t_rel=0.5,
                    strategy_id=sid,
                )
                is True
            )
        store.flush()
    finally:
        store.close()

    archived = TradeStore.archive_cold_telemetry(pg_dsn, market_tape_hot_days=7)
    assert archived["exists"] is True
    assert archived["tape_archived"] == 50
    assert "market_tape_cold" in archived["cold_files"]
    hot = _read_one(pg_dsn, "SELECT COUNT(*) FROM market_tape WHERE strategy_id = %s", (sid,))
    cold = _read_one(pg_dsn, "SELECT COUNT(*) FROM market_tape_cold WHERE strategy_id = %s", (sid,))
    assert hot is not None and int(hot[0]) == 10
    assert cold is not None and int(cold[0]) == 50

    pruned = TradeStore.prune_old_telemetry(pg_dsn, market_tape_days=1, order_events_days=1)
    assert pruned["exists"] is True
    assert pruned["tape_deleted"] == 0  # remaining rows are all fresh


def test_reconcile_live_window_settlement(pg_dsn: str) -> None:
    sid = _sid()
    store = TradeStore(pg_dsn)
    try:
        for i, cid in enumerate(("c-r1", "c-r2", "c-r3")):
            assert (
                store.record_window_result(
                    **_window_kwargs(sid, cid, net_pnl=1.0 + i)
                )
                is True
            )
        store.flush()
    finally:
        store.close()

    result = TradeStore.reconcile_live_window_settlement(
        pg_dsn, strategy_id=sid, condition_id="c-r2", winner="Down"
    )
    assert result is not None
    assert result["changed"] is True
    assert result["old_winner"] == "Up"
    assert result["new_winner"] == "Down"

    # cumulative_pnl recomputed across the strategy after the correction.
    history = TradeStore.query_strategy_window_history(pg_dsn, strategy_id=sid, mode="LIVE")
    assert len(history) == 3
    metrics = TradeStore.build_strategy_performance_metrics(
        pg_dsn, strategy_id=sid, label="t", base_weight_pct=10.0
    )
    assert metrics.trades == 3
    assert metrics.net_pnl == pytest.approx(1.0 + (-5.0) + 3.0, abs=1e-6)

    # Unknown condition / invalid winner return None.
    assert (
        TradeStore.reconcile_live_window_settlement(
            pg_dsn, strategy_id=sid, condition_id="nope", winner="Down"
        )
        is None
    )
    assert (
        TradeStore.reconcile_live_window_settlement(
            pg_dsn, strategy_id=sid, condition_id="c-r1", winner="Sideways"
        )
        is None
    )


def test_paper_recovery_metrics_ignore_twap_close(pg_dsn: str) -> None:
    """Decision metrics keep live TWAP rows and drop unconfirmed paper TWAP rows."""
    sid = _sid()
    store = TradeStore(pg_dsn)
    try:
        live_twap = _window_kwargs(sid, "live-twap", net_pnl=4.0)
        live_twap["resolution_source"] = "twap_close"
        paper_twap = _window_kwargs(sid, "paper-twap", net_pnl=10.0)
        paper_twap.update(
            mode="PAPER",
            resolution_source="twap_close",
            total_cost=5.0,
            payout=15.0,
        )
        paper_confirmed = _window_kwargs(sid, "paper-book", net_pnl=-3.0)
        paper_confirmed.update(
            mode="PAPER",
            resolution_source="book_bid_override",
            total_cost=4.0,
            payout=1.0,
        )
        for row in (live_twap, paper_twap, paper_confirmed):
            assert store.record_window_result(**row) is True
        store.flush()
    finally:
        store.close()

    metrics = TradeStore.build_strategy_performance_metrics(
        pg_dsn,
        strategy_id=sid,
        label="t",
        base_weight_pct=10.0,
        demoted_at_utc="2000-01-01T00:00:00+00:00",
    )
    assert metrics.trades == 1
    assert metrics.net_pnl == pytest.approx(4.0)
    assert metrics.paper_trades_since_demotion == 1
    assert metrics.paper_wins_since_demotion == 0
    assert metrics.paper_losses_since_demotion == 1
    assert metrics.paper_pnl_since_demotion == pytest.approx(-3.0)
    assert metrics.paper_cost_since_demotion == pytest.approx(4.0)


def test_query_unreachanable_dsn_returns_defaults() -> None:
    bad = "postgresql://postgres:poly_mm@localhost:59999/poly_mm"
    assert TradeStore.query_target_stats(bad, mode="LIVE", symbol="BTC", interval_mins=5) == (
        0, 0, 0.0
    )
    assert TradeStore.query_target_volume(bad, mode="LIVE", symbol="BTC", interval_mins=5) == 0.0
    assert TradeStore.query_all_strategy_stats(bad) == []
    assert TradeStore.query_summary(bad) == {"exists": False}
    assert TradeStore.query_strategy_risk_states(bad) == {}
    assert TradeStore.query_recent_risk_events(bad) == []
    assert TradeStore.query_open_position_checkpoints(bad) == []
    assert TradeStore.query_recent_maintenance_runs(bad) == []
    assert TradeStore.reconcile_live_window_settlement(
        bad, strategy_id="s", condition_id="c", winner="Up"
    ) is None


# ---------------------------------------------------------------------------
# Writer failure semantics
# ---------------------------------------------------------------------------


def test_writer_degrades_when_pg_unreachable() -> None:
    bad = "postgresql://postgres:poly_mm@localhost:59999/poly_mm"
    store = TradeStore(bad)
    try:
        # Business threads never see an exception; enqueues keep returning True.
        assert (
            store.record_fill(
                mode="LIVE", symbol="BTC", interval_mins=5, condition_id="c",
                order_id="o", outcome="Up", qty=1, price=0.5,
            )
            is True
        )
        assert (
            store.record_market_tape(
                ts_ms=1_733_000_000_000, symbol="BTC", interval_mins=5,
                condition_id="c", window_start_sec=0, window_end_sec=300, t_rel=0.5,
            )
            is True
        )
        store.flush(timeout_sec=15.0)
        assert store.write_errors >= 1
        assert store.writes_committed == 0
    finally:
        store.close()


def test_tape_droppable_when_queue_saturated(pg_dsn: str) -> None:
    store = TradeStore(pg_dsn, max_queue=16)
    release = threading.Event()
    original = store._write_batch

    def blocked_write_batch(conn: Any, groups: Any) -> int:
        release.wait(timeout=10)
        return original(conn, groups)

    store._write_batch = blocked_write_batch  # type: ignore[method-assign]
    try:
        accepted = 0
        dropped = 0
        for _ in range(32):
            if (
                store.record_market_tape(
                    ts_ms=1_733_000_000_000, symbol="BTC", interval_mins=5,
                    condition_id="c", window_start_sec=0, window_end_sec=300, t_rel=0.5,
                )
            ):
                accepted += 1
            else:
                dropped += 1
        # Queue holds the first item already dequeued by the blocked writer;
        # droppable rows are discarded once depth >= 75% of maxsize.
        assert dropped == store.tape_dropped
        assert accepted + dropped == 32
        assert dropped > 0
    finally:
        release.set()
        store.close()
    assert store.writes_committed == accepted


def test_flush_waits_for_queued_writes(pg_dsn: str) -> None:
    store = TradeStore(pg_dsn)
    try:
        for i in range(20):
            assert (
                store.record_fill(
                    mode="LIVE", symbol="BTC", interval_mins=5,
                    condition_id=f"c-{i}", order_id=f"o-{i}", outcome="Up",
                    qty=1, price=0.5, strategy_id="flush-test",
                )
                is True
            )
        store.flush(timeout_sec=10.0)
        count = _read_one(
            pg_dsn, "SELECT COUNT(*) FROM fills WHERE strategy_id = %s", ("flush-test",)
        )
        assert count is not None and int(count[0]) == 20
    finally:
        store.close()
