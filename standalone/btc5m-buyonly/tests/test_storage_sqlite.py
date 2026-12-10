"""Tests for hardened SQLite TradeStore, ON CONFLICT id stability, HWM recovery, and URI safety."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from nautilus_trader.model import InstrumentId

from btc5m_buyonly.config import BuyOnlyMMConfig, StrategyParams
from btc5m_buyonly.paper import PaperBuyOnlyMMStrategy
from btc5m_buyonly.storage import TradeStore
from btc5m_buyonly.strategy import BuyOnlyFavoriteMMStrategy, hwm_state_key


def test_sqlite_crud_and_on_conflict_preserves_id(tmp_path: Path) -> None:
    db_path = tmp_path / "trades.db"
    store = TradeStore(db_path)
    try:
        assert store.record_fill(
            mode="LIVE",
            symbol="BTC",
            interval_mins=5,
            condition_id="0xcond1",
            order_id="O-1",
            outcome="Up",
            qty=5.0,
            price=0.60,
            fee=0.0,
            spot_mid=98000.0,
        )
        assert store.record_capital_event(
            mode="LIVE",
            symbol="BTC",
            interval_mins=5,
            condition_id="0xcond1",
            event_type="MERGE",
            amount_usdc=5.0,
        )
        assert store.record_window_result(
            mode="LIVE",
            symbol="BTC",
            interval_mins=5,
            condition_id="0xcond1",
            winner="Up",
            resolution_source="twap_close",
            side_traded="Up",
            spot_open=98000.0,
            spot_close=98050.0,
            up_shares=5.0,
            dn_shares=0.0,
            merged_shares=0.0,
            total_cost=3.0,
            total_fees=0.0,
            payout=5.0,
            net_pnl=2.0,
            cumulative_pnl=2.0,
            maker_fills=1,
            taker_fills=0,
            flips=0,
        )
        assert store.record_window_result(
            mode="LIVE",
            symbol="BTC",
            interval_mins=5,
            condition_id="0xcond2",
            winner="Down",
            resolution_source="twap_close",
            side_traded="Down",
            spot_open=98050.0,
            spot_close=98010.0,
            up_shares=0.0,
            dn_shares=5.0,
            merged_shares=0.0,
            total_cost=3.2,
            total_fees=0.0,
            payout=5.0,
            net_pnl=1.8,
            cumulative_pnl=3.8,
            maker_fills=1,
            taker_fills=0,
            flips=0,
        )
        store.flush()

        with sqlite3.connect(db_path) as conn:
            id1_before = conn.execute(
                "SELECT id FROM window_results WHERE condition_id = '0xcond1'"
            ).fetchone()[0]
            id2_before = conn.execute(
                "SELECT id FROM window_results WHERE condition_id = '0xcond2'"
            ).fetchone()[0]
            assert id1_before < id2_before

        # Upsert existing condition_id '0xcond1' -> MUST update in place without changing id
        assert store.record_window_result(
            mode="LIVE",
            symbol="BTC",
            interval_mins=5,
            condition_id="0xcond1",
            winner="Up",
            resolution_source="instrument_close",
            side_traded="Up",
            spot_open=98000.0,
            spot_close=98060.0,
            up_shares=5.0,
            dn_shares=0.0,
            merged_shares=0.0,
            total_cost=3.0,
            total_fees=0.0,
            payout=5.0,
            net_pnl=2.0,
            cumulative_pnl=2.0,
            maker_fills=1,
            taker_fills=0,
            flips=0,
        )
        store.flush()

        with sqlite3.connect(db_path) as conn:
            row = conn.execute(
                "SELECT id, resolution_source FROM window_results WHERE condition_id = '0xcond1'"
            ).fetchone()
            assert row[0] == id1_before
            assert row[1] == "instrument_close"

        summary = TradeStore.query_summary(db_path, mode="LIVE", symbol="BTC")
        assert summary["exists"] is True
        assert summary["recent_windows"][0]["net_pnl"] == pytest.approx(1.8)
    finally:
        store.close(wait_sec=5.0)


def test_runtime_state_and_wal_checkpoint_on_close(tmp_path: Path) -> None:
    db_path = tmp_path / "wal_test.db"
    store = TradeStore(db_path)
    for i in range(100):
        assert store.record_fill(
            mode="PAPER",
            symbol="BTC",
            interval_mins=5,
            condition_id=f"0xc_{i % 5}",
            order_id=f"O-{i}",
            outcome="Up",
            qty=5.0,
            price=0.65,
        )
    assert store.save_runtime_state("peak_equity_usdc:LIVE:BTC:5", "123.450000")
    store.close(wait_sec=5.0)

    assert store.writes_committed == 101
    assert store.write_errors == 0

    wal_path = Path(f"{db_path}-wal")
    assert not wal_path.exists() or wal_path.stat().st_size == 0

    # Re-open in a new TradeStore and verify runtime_state persists
    store2 = TradeStore(db_path)
    try:
        assert store2.load_runtime_state("peak_equity_usdc:LIVE:BTC:5") == "123.450000"
        assert store2.load_runtime_state("missing_key", default="none") == "none"
    finally:
        store2.close(wait_sec=5.0)


def test_hwm_cross_restart_recovery_live_and_paper(tmp_path: Path) -> None:
    db_path = tmp_path / "hwm_restart.db"
    params = StrategyParams(
        dynamic_sizing_enabled=True,
        paper_initial_bankroll_usdc=100.0,
        dynamic_dd_brake_1_pct=0.08,
        dynamic_dd_brake_1_mult=0.70,
    )
    spot_id = InstrumentId.from_str("BTCUSDT.BINANCE")

    # 1. Live strategy updates HWM -> persists asynchronously to runtime_state
    store1 = TradeStore(db_path)
    cfg1 = BuyOnlyMMConfig(spot_instrument_id=spot_id, params=params, store=store1)
    strat1 = BuyOnlyFavoriteMMStrategy(cfg1)
    dec1, _ = strat1._evaluate_bankroll(
        equity_usdc=150.0,
        free_usdc=150.0,
        is_flat=True,
        cumulative_pnl=50.0,
        allow_withdrawal_rebase=False,
    )
    assert dec1.peak_equity_usdc == pytest.approx(150.0)
    store1.close(wait_sec=5.0)

    # 2. Restart live strategy from same SQLite DB -> recovers HWM=150.0 and triggers drawdown brake
    store2 = TradeStore(db_path)
    try:
        cfg2 = BuyOnlyMMConfig(spot_instrument_id=spot_id, params=params, store=store2)
        strat2 = BuyOnlyFavoriteMMStrategy(cfg2)
        assert strat2._bankroll_tracker.peak_equity_usdc == pytest.approx(150.0)
        dec2, _ = strat2._evaluate_bankroll(
            equity_usdc=135.0,  # 10% drawdown from 150.0 >= 8% tier 1 brake
            free_usdc=135.0,
            is_flat=True,
            cumulative_pnl=35.0,
            allow_withdrawal_rebase=False,
        )
        assert dec2.brake_active is True
        assert dec2.dd_mult == pytest.approx(0.70)
    finally:
        store2.close(wait_sec=5.0)

    # 3. Paper strategy HWM recovery under PAPER mode key
    paper_dir = tmp_path / "paper_data"
    p_store1 = TradeStore(db_path)
    p_cfg1 = BuyOnlyMMConfig(spot_instrument_id=spot_id, params=params, store=p_store1)
    p_strat1 = PaperBuyOnlyMMStrategy(p_cfg1, data_dir=paper_dir)
    p_strat1._evaluate_bankroll(
        equity_usdc=200.0,
        free_usdc=200.0,
        is_flat=True,
        cumulative_pnl=100.0,
        allow_withdrawal_rebase=False,
    )
    p_store1.close(wait_sec=5.0)

    assert TradeStore.query_runtime_state(db_path, hwm_state_key("PAPER", "BTC", 5)) == "200.000000"

    p_store2 = TradeStore(db_path)
    try:
        p_cfg2 = BuyOnlyMMConfig(spot_instrument_id=spot_id, params=params, store=p_store2)
        p_strat2 = PaperBuyOnlyMMStrategy(p_cfg2, data_dir=paper_dir)
        assert p_strat2._bankroll_tracker.peak_equity_usdc == pytest.approx(200.0)
    finally:
        p_store2.close(wait_sec=5.0)


def test_readonly_queries_with_special_chars_and_legacy_db(tmp_path: Path) -> None:
    special_dir = tmp_path / "dir #1?test"
    special_dir.mkdir(parents=True)
    db_path = special_dir / "trades#v1?.db"

    # Create legacy schema without runtime_state table
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE fills (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_utc TEXT NOT NULL, ts_bj TEXT NOT NULL, mode TEXT NOT NULL,
                symbol TEXT NOT NULL, interval_mins INTEGER NOT NULL, condition_id TEXT NOT NULL,
                order_id TEXT NOT NULL, outcome TEXT NOT NULL, side TEXT NOT NULL,
                intent TEXT NOT NULL, liquidity TEXT NOT NULL, qty REAL NOT NULL,
                price REAL NOT NULL, notional REAL NOT NULL, fee REAL NOT NULL,
                adverse_inflight INTEGER NOT NULL DEFAULT 0, spot_mid REAL
            );
            CREATE TABLE window_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                settled_at_utc TEXT NOT NULL, settled_at_bj TEXT NOT NULL, mode TEXT NOT NULL,
                symbol TEXT NOT NULL, interval_mins INTEGER NOT NULL, condition_id TEXT NOT NULL,
                winner TEXT NOT NULL, resolution_source TEXT NOT NULL, side_traded TEXT NOT NULL,
                spot_open REAL, spot_close REAL, up_shares REAL NOT NULL, dn_shares REAL NOT NULL,
                merged_shares REAL NOT NULL, total_cost REAL NOT NULL, total_fees REAL NOT NULL,
                payout REAL NOT NULL, net_pnl REAL NOT NULL, cumulative_pnl REAL NOT NULL,
                maker_fills INTEGER NOT NULL, taker_fills INTEGER NOT NULL, flips INTEGER NOT NULL,
                UNIQUE(mode, condition_id)
            );
            INSERT INTO window_results (
                settled_at_utc, settled_at_bj, mode, symbol, interval_mins, condition_id,
                winner, resolution_source, side_traded, spot_open, spot_close,
                up_shares, dn_shares, merged_shares, total_cost, total_fees,
                payout, net_pnl, cumulative_pnl, maker_fills, taker_fills, flips
            ) VALUES (
                '2026-12-06T04:00:00Z', '2026-12-06 12:00:00', 'LIVE', 'BTC', 5, '0xlegacy',
                'Up', 'twap_close', 'Up', 98000.0, 98020.0,
                5.0, 0.0, 0.0, 3.0, 0.0,
                5.0, 2.0, 2.0, 1, 0, 0
            );
            """
        )
        conn.commit()

    wins, losses, pnl = TradeStore.query_target_stats(
        db_path, mode="LIVE", symbol="BTC", interval_mins=5
    )
    assert (wins, losses, pnl) == (1, 0, pytest.approx(2.0))

    summary = TradeStore.query_summary(db_path)
    assert summary["exists"] is True
    assert summary["windows"]["total_pnl"] == pytest.approx(2.0)

    # Missing runtime_state table in legacy DB degrades gracefully
    assert TradeStore.query_runtime_state(db_path, "peak_equity_usdc:LIVE:BTC:5") is None
