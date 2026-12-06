"""Tests for per-strategy TradeStore isolation, legacy migration, and TP_LOCK EV gate."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from poly_mm.config import StrategyParams
from poly_mm.state_machine import (
    BookTop,
    CancelOrder,
    OrderIntent,
    PlaceMakerBid,
    PlaceTakerBuy,
    WindowPhase,
    WindowStateMachine,
)
from poly_mm.storage import TradeStore

NS_PER_SEC = 1_000_000_000
_ALL_TABLES = ("fills", "window_results", "capital_events", "market_tape", "order_events")


class _EvGateStrategyParams(StrategyParams):
    """Test subclass adding opt-in TP_LOCK EV gate fields without modifying config.py."""

    tp_require_ev_positive: bool = False
    tp_ev_min_edge_cents: float = 0.005


def _create_legacy_db(db_path: Path) -> None:
    """Create a pre-migration SQLite DB without ``strategy_id`` and with legacy UNIQUE."""
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE fills (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_utc TEXT NOT NULL,
                ts_bj TEXT NOT NULL,
                mode TEXT NOT NULL,
                symbol TEXT NOT NULL,
                interval_mins INTEGER NOT NULL,
                condition_id TEXT NOT NULL,
                order_id TEXT NOT NULL,
                outcome TEXT NOT NULL,
                side TEXT NOT NULL,
                intent TEXT NOT NULL,
                liquidity TEXT NOT NULL,
                qty REAL NOT NULL,
                price REAL NOT NULL,
                notional REAL NOT NULL,
                fee REAL NOT NULL,
                adverse_inflight INTEGER NOT NULL DEFAULT 0,
                spot_mid REAL
            );
            CREATE TABLE window_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                settled_at_utc TEXT NOT NULL,
                settled_at_bj TEXT NOT NULL,
                mode TEXT NOT NULL,
                symbol TEXT NOT NULL,
                interval_mins INTEGER NOT NULL,
                condition_id TEXT NOT NULL,
                winner TEXT NOT NULL,
                resolution_source TEXT NOT NULL,
                side_traded TEXT NOT NULL,
                spot_open REAL,
                spot_close REAL,
                up_shares REAL NOT NULL,
                dn_shares REAL NOT NULL,
                merged_shares REAL NOT NULL,
                total_cost REAL NOT NULL,
                total_fees REAL NOT NULL,
                payout REAL NOT NULL,
                net_pnl REAL NOT NULL,
                cumulative_pnl REAL NOT NULL,
                maker_fills INTEGER NOT NULL,
                taker_fills INTEGER NOT NULL,
                flips INTEGER NOT NULL,
                UNIQUE(mode, condition_id)
            );
            CREATE TABLE capital_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_utc TEXT NOT NULL,
                ts_bj TEXT NOT NULL,
                mode TEXT NOT NULL,
                symbol TEXT NOT NULL,
                interval_mins INTEGER NOT NULL,
                condition_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                amount_usdc REAL NOT NULL
            );
            CREATE TABLE market_tape (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_ms INTEGER NOT NULL,
                ts_bj TEXT NOT NULL,
                symbol TEXT NOT NULL,
                interval_mins INTEGER NOT NULL,
                condition_id TEXT NOT NULL,
                window_start_sec INTEGER NOT NULL,
                window_end_sec INTEGER NOT NULL,
                t_rel REAL NOT NULL,
                btc_mid REAL,
                eth_mid REAL,
                spot_open REAL,
                up_bid REAL,
                up_ask REAL,
                dn_bid REAL,
                dn_ask REAL,
                sigma_1m_bps REAL,
                p_fair_up REAL,
                session TEXT,
                eth_ready INTEGER NOT NULL DEFAULT 0,
                btc_ret_60s_bps REAL,
                eth_ret_60s_bps REAL,
                eth_rel_up_bps REAL,
                phase TEXT,
                up_shares REAL NOT NULL DEFAULT 0.0,
                dn_shares REAL NOT NULL DEFAULT 0.0
            );
            CREATE TABLE order_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_ms INTEGER NOT NULL,
                ts_bj TEXT NOT NULL,
                symbol TEXT NOT NULL,
                interval_mins INTEGER NOT NULL,
                condition_id TEXT NOT NULL,
                order_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                outcome TEXT,
                intent TEXT,
                price REAL,
                qty REAL,
                reason TEXT,
                latency_ms REAL,
                adverse_inflight INTEGER NOT NULL DEFAULT 0,
                btc_mid REAL,
                eth_mid REAL,
                up_bid REAL,
                up_ask REAL,
                dn_bid REAL,
                dn_ask REAL,
                p_fair_up REAL,
                sigma_1m_bps REAL,
                session TEXT,
                eth_rel_bps REAL
            );
            """
        )
        conn.execute(
            """
            INSERT INTO fills (
                ts_utc, ts_bj, mode, symbol, interval_mins, condition_id, order_id,
                outcome, side, intent, liquidity, qty, price, notional, fee,
                adverse_inflight, spot_mid
            ) VALUES (
                '2026-12-01T00:00:00+00:00', '2026-12-01 08:00:00', 'LIVE', 'BTC', 5,
                '0xLEG1', 'O-LEG-1', 'Up', 'BUY', 'BUILD', 'MAKER', 10.0, 0.60, 6.0, 0.0,
                0, 95000.0
            )
            """
        )
        conn.execute(
            """
            INSERT INTO window_results (
                settled_at_utc, settled_at_bj, mode, symbol, interval_mins, condition_id,
                winner, resolution_source, side_traded, spot_open, spot_close,
                up_shares, dn_shares, merged_shares, total_cost, total_fees,
                payout, net_pnl, cumulative_pnl, maker_fills, taker_fills, flips
            ) VALUES (
                '2026-12-01T00:05:00+00:00', '2026-12-01 08:05:00', 'LIVE', 'BTC', 5,
                '0xLEG1', 'Up', 'instrument_close', 'Up', 95000.0, 95120.0,
                10.0, 0.0, 0.0, 6.0, 0.0, 10.0, 4.0, 4.0, 1, 0, 0
            )
            """
        )
        conn.execute(
            """
            INSERT INTO capital_events (
                ts_utc, ts_bj, mode, symbol, interval_mins, condition_id, event_type, amount_usdc
            ) VALUES (
                '2026-12-01T00:05:01+00:00', '2026-12-01 08:05:01', 'LIVE', 'BTC', 5,
                '0xLEG1', 'REDEEM', 10.0
            )
            """
        )
        conn.execute(
            """
            INSERT INTO market_tape (
                ts_ms, ts_bj, symbol, interval_mins, condition_id, window_start_sec,
                window_end_sec, t_rel, btc_mid
            ) VALUES (
                1796083200000, '2026-12-01 08:00:00.000', 'BTC', 5, '0xLEG1',
                1796083200, 1796083500, 15.0, 95010.0
            )
            """
        )
        conn.execute(
            """
            INSERT INTO order_events (
                ts_ms, ts_bj, symbol, interval_mins, condition_id, order_id, event_type
            ) VALUES (
                1796083205000, '2026-12-01 08:00:05.000', 'BTC', 5, '0xLEG1',
                'O-LEG-1', 'SUBMITTED'
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def _record_win(
    store: TradeStore,
    *,
    condition_id: str,
    net_pnl: float,
    total_cost: float = 5.0,
    merged_shares: float = 0.0,
    strategy_id: str = "",
    mode: str = "LIVE",
    symbol: str = "BTC",
    interval_mins: int = 5,
) -> None:
    store.record_window_result(
        mode=mode,
        symbol=symbol,
        interval_mins=interval_mins,
        condition_id=condition_id,
        winner="Up",
        resolution_source="instrument_close",
        side_traded="Up",
        spot_open=95000.0,
        spot_close=95100.0,
        up_shares=10.0,
        dn_shares=0.0,
        merged_shares=merged_shares,
        total_cost=total_cost,
        total_fees=0.0,
        payout=total_cost + net_pnl,
        net_pnl=net_pnl,
        cumulative_pnl=net_pnl,
        maker_fills=1,
        taker_fills=0,
        flips=0,
        strategy_id=strategy_id,
    )


# ---------------------------------------------------------------------------
# 1. Fresh TradeStore schema & strategy_id persistence
# ---------------------------------------------------------------------------


def test_fresh_db_has_strategy_id_on_all_tables_and_indexes(tmp_path: Path) -> None:
    db_path = tmp_path / "fresh.db"
    store = TradeStore(db_path)
    try:
        store.record_fill(
            mode="LIVE",
            symbol="BTC",
            interval_mins=5,
            condition_id="0xC1",
            order_id="O1",
            outcome="Up",
            qty=10.0,
            price=0.60,
            strategy_id="btc5m_v5",
        )
        _record_win(store, condition_id="0xC1", net_pnl=2.5, strategy_id="btc5m_v5")
        store.record_capital_event(
            mode="LIVE",
            symbol="BTC",
            interval_mins=5,
            condition_id="0xC1",
            event_type="MERGE",
            amount_usdc=5.0,
            strategy_id="btc5m_v5",
        )
        store.record_market_tape(
            ts_ms=1796083200000,
            symbol="BTC",
            interval_mins=5,
            condition_id="0xC1",
            window_start_sec=1796083200,
            window_end_sec=1796083500,
            t_rel=10.0,
            strategy_id="btc5m_v5",
        )
        store.record_order_event(
            ts_ms=1796083201000,
            symbol="BTC",
            interval_mins=5,
            condition_id="0xC1",
            order_id="O1",
            event_type="SUBMITTED",
            strategy_id="btc5m_v5",
        )
        store.flush()
    finally:
        store.close()

    conn = sqlite3.connect(db_path)
    try:
        for table in _ALL_TABLES:
            cols = {r[1]: r for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
            assert "strategy_id" in cols, f"missing strategy_id on {table}"
            row = conn.execute(f"SELECT strategy_id FROM {table}").fetchone()
            assert row == ("btc5m_v5",)

        for table, idx_name in (
            ("fills", "idx_fills_mode_strategy_id"),
            ("window_results", "idx_windows_mode_strategy_id"),
        ):
            idx_cols = [
                r[2] for r in conn.execute(f'PRAGMA index_info("{idx_name}")').fetchall()
            ]
            assert idx_cols == ["mode", "strategy_id", "id"], f"bad index on {table}"
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 2. Legacy DB migration without data loss + idempotency
# ---------------------------------------------------------------------------


def test_legacy_db_migrates_cleanly_without_data_loss(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    _create_legacy_db(db_path)

    # Read-only queries against unmigrated legacy DB must not crash
    assert TradeStore.query_target_stats(
        db_path, mode="LIVE", symbol="BTC", interval_mins=5
    ) == (1, 0, pytest.approx(4.0))
    assert TradeStore.query_target_stats(
        db_path, mode="LIVE", symbol="BTC", interval_mins=5, strategy_id="btc5m_v5"
    ) == (0, 0, 0.0)
    assert TradeStore.query_target_stats(
        db_path,
        mode="LIVE",
        symbol="BTC",
        interval_mins=5,
        strategy_id="btc5m_v5",
        fallback_legacy_unlabeled=True,
    ) == (1, 0, pytest.approx(4.0))
    assert TradeStore.query_all_strategy_stats(db_path, mode="LIVE") == [
        {
            "strategy_id": "",
            "symbol": "BTC",
            "interval_mins": 5,
            "wins": 1,
            "losses": 0,
            "windows": 1,
            "net_pnl": pytest.approx(4.0),
            "total_cost": pytest.approx(6.0),
            "merged_shares": pytest.approx(0.0),
        }
    ]

    # First TradeStore init migrates all 5 tables + window_results UNIQUE constraint
    store = TradeStore(db_path)
    try:
        # Both strategies can now settle the exact same condition_id after migration
        _record_win(store, condition_id="0xLEG1", net_pnl=1.25, strategy_id="btc5m_v5")
        _record_win(store, condition_id="0xLEG1", net_pnl=-0.75, strategy_id="btc5m_c7")
        store.flush()
    finally:
        store.close()

    # Second TradeStore init must be completely idempotent
    store2 = TradeStore(db_path)
    store2.close()

    conn = sqlite3.connect(db_path)
    try:
        for table in _ALL_TABLES:
            cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
            assert "strategy_id" in cols

        # Legacy rows preserved across all 5 tables with strategy_id == ''
        assert conn.execute("SELECT COUNT(*), strategy_id FROM fills").fetchone() == (1, "")
        assert conn.execute(
            "SELECT COUNT(*), strategy_id FROM capital_events"
        ).fetchone() == (1, "")
        assert conn.execute("SELECT COUNT(*), strategy_id FROM market_tape").fetchone() == (
            1,
            "",
        )
        assert conn.execute(
            "SELECT COUNT(*), strategy_id FROM order_events"
        ).fetchone() == (1, "")

        wr_rows = conn.execute(
            "SELECT strategy_id, condition_id, net_pnl FROM window_results ORDER BY strategy_id"
        ).fetchall()
        assert wr_rows == [
            ("", "0xLEG1", pytest.approx(4.0)),
            ("btc5m_c7", "0xLEG1", pytest.approx(-0.75)),
            ("btc5m_v5", "0xLEG1", pytest.approx(1.25)),
        ]
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 3. Per-strategy query isolation on the same (symbol="BTC", interval_mins=5)
# ---------------------------------------------------------------------------


def test_two_strategies_same_symbol_interval_are_isolated(tmp_path: Path) -> None:
    db_path = tmp_path / "isolated.db"
    store = TradeStore(db_path)
    try:
        # Legacy unlabeled row on BTC 5m
        _record_win(
            store,
            condition_id="0xOLD",
            net_pnl=10.0,
            total_cost=20.0,
            merged_shares=4.0,
            strategy_id="",
        )
        # Strategy A on BTC 5m: 2 wins, 1 loss, net_pnl = +3.50
        _record_win(
            store,
            condition_id="0xSHARED",
            net_pnl=2.0,
            total_cost=5.0,
            merged_shares=10.0,
            strategy_id="btc5m_c7",
        )
        _record_win(
            store,
            condition_id="0xA2",
            net_pnl=3.0,
            total_cost=6.0,
            merged_shares=5.0,
            strategy_id="btc5m_c7",
        )
        _record_win(
            store,
            condition_id="0xA3",
            net_pnl=-1.5,
            total_cost=4.0,
            merged_shares=0.0,
            strategy_id="btc5m_c7",
        )
        # Strategy B on SAME (BTC, 5m) and SAME 0xSHARED condition_id:
        # 1 win, 1 loss, net_pnl = -0.25
        _record_win(
            store,
            condition_id="0xSHARED",
            net_pnl=-2.25,
            total_cost=8.0,
            merged_shares=0.0,
            strategy_id="btc5m_v5",
        )
        _record_win(
            store,
            condition_id="0xB2",
            net_pnl=2.0,
            total_cost=7.0,
            merged_shares=6.0,
            strategy_id="btc5m_v5",
        )
        # PAPER row must not bleed into LIVE queries
        _record_win(
            store,
            condition_id="0xPAPER1",
            net_pnl=99.0,
            total_cost=10.0,
            strategy_id="btc5m_c7",
            mode="PAPER",
        )
        # Different target (BTC 15m) for query_all_strategy_stats grouping
        _record_win(
            store,
            condition_id="0xM15",
            net_pnl=1.10,
            total_cost=3.0,
            merged_shares=2.0,
            strategy_id="btc15m_sniper",
            symbol="BTC",
            interval_mins=15,
        )
        store.flush()
    finally:
        store.close()

    # Isolated per-strategy queries on identical (BTC, 5m)
    assert TradeStore.query_target_stats(
        db_path, mode="LIVE", symbol="BTC", interval_mins=5, strategy_id="btc5m_c7"
    ) == (2, 1, pytest.approx(3.50))
    assert TradeStore.query_target_stats(
        db_path, mode="LIVE", symbol="BTC", interval_mins=5, strategy_id="btc5m_v5"
    ) == (1, 1, pytest.approx(-0.25))

    # Brand-new strategy starts cleanly at (0, 0, 0.0) by default
    assert TradeStore.query_target_stats(
        db_path, mode="LIVE", symbol="BTC", interval_mins=5, strategy_id="btc5m_brand_new"
    ) == (0, 0, 0.0)

    # Explicit fallback_legacy_unlabeled=True inherits ONLY strategy_id == '' rows
    assert TradeStore.query_target_stats(
        db_path,
        mode="LIVE",
        symbol="BTC",
        interval_mins=5,
        strategy_id="btc5m_brand_new",
        fallback_legacy_unlabeled=True,
    ) == (1, 0, pytest.approx(10.0))

    # Legacy strategy_id=None preserves total aggregation for (mode, symbol, interval_mins)
    assert TradeStore.query_target_stats(
        db_path, mode="LIVE", symbol="BTC", interval_mins=5
    ) == (4, 2, pytest.approx(13.25))

    # query_all_strategy_stats groups by (strategy_id, symbol, interval_mins)
    all_stats = TradeStore.query_all_strategy_stats(db_path, mode="LIVE")
    assert all_stats == [
        {
            "strategy_id": "",
            "symbol": "BTC",
            "interval_mins": 5,
            "wins": 1,
            "losses": 0,
            "windows": 1,
            "net_pnl": pytest.approx(10.0),
            "total_cost": pytest.approx(20.0),
            "merged_shares": pytest.approx(4.0),
        },
        {
            "strategy_id": "btc15m_sniper",
            "symbol": "BTC",
            "interval_mins": 15,
            "wins": 1,
            "losses": 0,
            "windows": 1,
            "net_pnl": pytest.approx(1.10),
            "total_cost": pytest.approx(3.0),
            "merged_shares": pytest.approx(2.0),
        },
        {
            "strategy_id": "btc5m_c7",
            "symbol": "BTC",
            "interval_mins": 5,
            "wins": 2,
            "losses": 1,
            "windows": 3,
            "net_pnl": pytest.approx(3.50),
            "total_cost": pytest.approx(15.0),
            "merged_shares": pytest.approx(15.0),
        },
        {
            "strategy_id": "btc5m_v5",
            "symbol": "BTC",
            "interval_mins": 5,
            "wins": 1,
            "losses": 1,
            "windows": 2,
            "net_pnl": pytest.approx(-0.25),
            "total_cost": pytest.approx(15.0),
            "merged_shares": pytest.approx(6.0),
        },
    ]


# ---------------------------------------------------------------------------
# 4. Fine-Grained EV-Gated TP_LOCK in WindowStateMachine
# ---------------------------------------------------------------------------


def _make_sm_with_up_position(
    *,
    tp_require_ev_positive: bool = False,
    tp_ev_min_edge_cents: float = 0.005,
    tp_taker_max_ask: float = 0.0,
    shares: float = 20.0,
    entry_price: float = 0.65,
) -> tuple[WindowStateMachine, int]:
    t0 = 1_700_000_000 * NS_PER_SEC
    params = _EvGateStrategyParams(
        tp_require_ev_positive=tp_require_ev_positive,
        tp_ev_min_edge_cents=tp_ev_min_edge_cents,
        tp_max_opp_price=0.06,
        tp_min_margin_cents=0.10,
        tp_dust_opp_price=0.04,
        tp_dust_min_margin_cents=0.04,
        tp_min_tau_sec=30.0,
        tp_taker_max_ask=tp_taker_max_ask,
        tp_taker_min_notional_usdc=1.02,
        twap_window_sec=0.0,
        default_sigma_1m_bps=15.0,
    )
    sm = WindowStateMachine(
        condition_id="0xTP_EV",
        window_start_ns=t0,
        window_end_ns=t0 + 300 * NS_PER_SEC,
        params=params,
    )
    sm.set_spot_open(100_000.0)
    sm.on_spot_tick(100_000.0, t0 + 10 * NS_PER_SEC)
    sm.on_fill(
        "Up",
        shares,
        entry_price,
        is_taker=False,
        ts_ns=t0 + 15 * NS_PER_SEC,
        intent=OrderIntent.BUILD,
    )
    return sm, t0


def test_evaluate_tp_lock_ev_gate_blocks_overpriced_dust_and_allows_positive_ev() -> None:
    sm, t0 = _make_sm_with_up_position(
        tp_require_ev_positive=True,
        tp_ev_min_edge_cents=0.005,
    )
    ts_ns = t0 + 180 * NS_PER_SEC
    opp_book = BookTop(bid=0.02, ask=0.03)

    # 1. p_fair_opp = 0.003 vs 2c dust lock -> 0.02 > (0.003 - 0.005) -> BLOCKED
    actions_blocked: list = []
    handled_blocked = sm._evaluate_tp_lock(
        ts_ns=ts_ns,
        tau_sec=120.0,
        opp="Down",
        net_qty=20.0,
        dom_vwap=0.65,
        opp_book=opp_book,
        opp_fair=0.003,
        opp_bid_peg=0.02,
        tick=0.01,
        actions=actions_blocked,
    )
    assert handled_blocked is False
    assert actions_blocked == []
    assert sm.blocked_by_reason.get("tp_ev_negative") == 1
    assert sm.phase != WindowPhase.TP_LOCKING

    # 2. p_fair_opp = 0.04 vs 2c dust lock -> 0.02 <= (0.04 - 0.005 = 0.035) -> ALLOWED
    actions_allowed: list = []
    handled_allowed = sm._evaluate_tp_lock(
        ts_ns=ts_ns + NS_PER_SEC,
        tau_sec=119.0,
        opp="Down",
        net_qty=20.0,
        dom_vwap=0.65,
        opp_book=opp_book,
        opp_fair=0.04,
        opp_bid_peg=0.02,
        tick=0.01,
        actions=actions_allowed,
    )
    assert handled_allowed is True
    assert sm.phase == WindowPhase.TP_LOCKING
    assert len(actions_allowed) == 1
    act = actions_allowed[0]
    assert isinstance(act, PlaceMakerBid)
    assert act.outcome == "Down"
    assert act.price == pytest.approx(0.02)
    assert act.intent == OrderIntent.TP_LOCK
    assert sm.blocked_by_reason.get("tp_ev_negative") == 1


def test_evaluate_tp_lock_ev_gate_taker_and_maker_fallback() -> None:
    sm, t0 = _make_sm_with_up_position(
        tp_require_ev_positive=True,
        tp_ev_min_edge_cents=0.005,
        tp_taker_max_ask=0.03,
        shares=60.0,  # 60 * 0.02 = $1.20 >= $1.02 notional
    )
    ts_ns = t0 + 180 * NS_PER_SEC
    opp_book = BookTop(bid=0.01, ask=0.02)

    # 1. p_fair_opp = 0.003: both 2c taker and 1c maker are EV-negative -> single block count
    actions_none: list = []
    assert (
        sm._evaluate_tp_lock(
            ts_ns=ts_ns,
            tau_sec=120.0,
            opp="Down",
            net_qty=60.0,
            dom_vwap=0.65,
            opp_book=opp_book,
            opp_fair=0.003,
            opp_bid_peg=0.01,
            tick=0.01,
            actions=actions_none,
        )
        is False
    )
    assert actions_none == []
    assert sm.blocked_by_reason.get("tp_ev_negative") == 1

    # 2. p_fair_opp = 0.020: 2c taker fails (0.02 > 0.015), 1c maker passes (0.01 <= 0.015)
    actions_mk: list = []
    assert (
        sm._evaluate_tp_lock(
            ts_ns=ts_ns + NS_PER_SEC,
            tau_sec=119.0,
            opp="Down",
            net_qty=60.0,
            dom_vwap=0.65,
            opp_book=opp_book,
            opp_fair=0.020,
            opp_bid_peg=0.01,
            tick=0.01,
            actions=actions_mk,
        )
        is True
    )
    assert len(actions_mk) == 1
    assert isinstance(actions_mk[0], PlaceMakerBid)
    assert actions_mk[0].price == pytest.approx(0.01)
    assert actions_mk[0].intent == OrderIntent.TP_LOCK

    # 3. p_fair_opp = 0.04: 2c taker passes (0.02 <= 0.035) -> emits PlaceTakerBuy(TP_LOCK)
    actions_tk: list = []
    assert (
        sm._evaluate_tp_lock(
            ts_ns=ts_ns + 2 * NS_PER_SEC,
            tau_sec=118.0,
            opp="Down",
            net_qty=60.0,
            dom_vwap=0.65,
            opp_book=opp_book,
            opp_fair=0.04,
            opp_bid_peg=0.01,
            tick=0.01,
            actions=actions_tk,
        )
        is True
    )
    assert any(
        isinstance(a, PlaceTakerBuy) and a.outcome == "Down" and a.intent == OrderIntent.TP_LOCK
        for a in actions_tk
    )


def test_tp_lock_ev_gate_disabled_preserves_legacy_behavior_and_e2e_cancel() -> None:
    # Default (tp_require_ev_positive=False): 2c dust lock fires even when p_fair_opp ~ 0.0001
    sm_legacy, t0 = _make_sm_with_up_position(tp_require_ev_positive=False)
    ts_ns = t0 + 240 * NS_PER_SEC  # tau = 60s
    # Far ITM (+$600 on 100k with sigma_1m=15bps -> ~4.0 sigma -> p_dn < 0.0002)
    sm_legacy.on_spot_tick(100_600.0, ts_ns)
    acts_legacy = sm_legacy.on_book_update(
        ts_ns,
        BookTop(bid=0.97, ask=0.98),
        BookTop(bid=0.02, ask=0.03),
    )
    assert any(
        isinstance(a, PlaceMakerBid) and a.intent == OrderIntent.TP_LOCK for a in acts_legacy
    )
    assert sm_legacy.blocked_by_reason.get("tp_ev_negative", 0) == 0

    # Opt-in (tp_require_ev_positive=True):
    # First moderately ITM (+$200 -> p_dn ~ 0.045 >= 0.02 + 0.005) -> TP_LOCK rests
    sm_ev, t0_ev = _make_sm_with_up_position(
        tp_require_ev_positive=True,
        tp_ev_min_edge_cents=0.005,
    )
    ts_mod = t0_ev + 240 * NS_PER_SEC
    sm_ev.on_spot_tick(100_200.0, ts_mod)
    _, p_dn_mod = sm_ev._fair_probs(ts_mod)
    assert p_dn_mod >= 0.03
    acts_open = sm_ev.on_book_update(
        ts_mod,
        BookTop(bid=0.95, ask=0.96),
        BookTop(bid=0.02, ask=0.03),
    )
    tp_bids = [
        a for a in acts_open if isinstance(a, PlaceMakerBid) and a.intent == OrderIntent.TP_LOCK
    ]
    assert len(tp_bids) == 1
    sm_ev.on_order_acked("TP-1", "Down", 0.02, 20.0, OrderIntent.TP_LOCK, ts_mod)

    # Spot rips further ITM (+$600 -> p_dn < 0.001) -> EV gate rejects 2c lock and cancels stale TP
    ts_far = ts_mod + NS_PER_SEC
    sm_ev.on_spot_tick(100_600.0, ts_far)
    _, p_dn_far = sm_ev._fair_probs(ts_far)
    assert p_dn_far < 0.005
    acts_cancel = sm_ev.on_book_update(
        ts_far,
        BookTop(bid=0.97, ask=0.98),
        BookTop(bid=0.02, ask=0.03),
    )
    assert sm_ev.blocked_by_reason.get("tp_ev_negative") == 1
    assert any(isinstance(a, CancelOrder) and a.client_order_id == "TP-1" for a in acts_cancel)
