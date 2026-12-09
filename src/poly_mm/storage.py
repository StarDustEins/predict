"""Non-blocking SQLite (WAL) persistence for poly-mm trade fills and window results.

NautilusTrader 2.0 provides in-memory/Redis cache and Feather/Parquet stream replay,
not a queryable relational ledger of binary-option window PnL and Relayer capital
recycling. ``TradeStore`` fills that gap with zero hot-path blocking: strategy
callbacks enqueue lightweight tuples onto a bounded queue drained by a single
background writer thread using SQLite WAL mode (concurrent reads without locks).
"""

from __future__ import annotations

import logging
import queue
import sqlite3
import threading
import time
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
_BJ_TZ = timezone(timedelta(hours=8))

_STRATEGY_TABLES: tuple[str, ...] = (
    "fills",
    "window_results",
    "capital_events",
    "market_tape",
    "order_events",
)

_WINDOW_RESULTS_TABLE_BODY_SQL = """
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    settled_at_utc TEXT NOT NULL,
    settled_at_bj TEXT NOT NULL,
    mode TEXT NOT NULL,
    strategy_id TEXT NOT NULL DEFAULT '',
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
    config_fingerprint TEXT NOT NULL DEFAULT '',
    sub_mode TEXT NOT NULL DEFAULT '',
    UNIQUE(mode, strategy_id, condition_id)
"""

_SCHEMA_SQL = f"""
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA busy_timeout = 5000;

CREATE TABLE IF NOT EXISTS fills (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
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
    qty REAL NOT NULL,
    price REAL NOT NULL,
    notional REAL NOT NULL,
    fee REAL NOT NULL,
    adverse_inflight INTEGER NOT NULL DEFAULT 0,
    spot_mid REAL,
    config_fingerprint TEXT NOT NULL DEFAULT '',
    sub_mode TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS window_results ({_WINDOW_RESULTS_TABLE_BODY_SQL});

CREATE TABLE IF NOT EXISTS capital_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc TEXT NOT NULL,
    ts_bj TEXT NOT NULL,
    mode TEXT NOT NULL,
    strategy_id TEXT NOT NULL DEFAULT '',
    symbol TEXT NOT NULL,
    interval_mins INTEGER NOT NULL,
    condition_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    amount_usdc REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS market_tape (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_ms INTEGER NOT NULL,
    ts_bj TEXT NOT NULL,
    strategy_id TEXT NOT NULL DEFAULT '',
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
    up_bid_sz REAL,
    up_ask_sz REAL,
    dn_bid_sz REAL,
    dn_ask_sz REAL,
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

CREATE TABLE IF NOT EXISTS order_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_ms INTEGER NOT NULL,
    ts_bj TEXT NOT NULL,
    strategy_id TEXT NOT NULL DEFAULT '',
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

CREATE TABLE IF NOT EXISTS strategy_risk_state (
    strategy_id TEXT PRIMARY KEY,
    tier TEXT NOT NULL,
    allocated_budget_pct REAL NOT NULL,
    bet_size_mode TEXT NOT NULL,
    risk_scale REAL NOT NULL DEFAULT 1.0,
    reason TEXT NOT NULL DEFAULT '',
    updated_at_utc TEXT NOT NULL,
    demoted_at_utc TEXT,
    evaluation_epoch_utc TEXT,
    manual_override TEXT,
    paused INTEGER NOT NULL DEFAULT 0,
    control_only INTEGER NOT NULL DEFAULT 0,
    operator_quota_pct REAL
);

CREATE TABLE IF NOT EXISTS risk_tier_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc TEXT NOT NULL,
    ts_bj TEXT NOT NULL,
    strategy_id TEXT NOT NULL,
    prev_tier TEXT,
    new_tier TEXT NOT NULL,
    allocated_budget_pct REAL NOT NULL,
    bet_size_mode TEXT NOT NULL,
    reason TEXT NOT NULL,
    wallet_equity_usdc REAL,
    net_pnl REAL,
    trades INTEGER
);

CREATE TABLE IF NOT EXISTS open_positions_checkpoint (
    strategy_id TEXT NOT NULL,
    condition_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    interval_mins INTEGER NOT NULL,
    window_start_ns INTEGER NOT NULL,
    window_end_ns INTEGER NOT NULL,
    up_shares REAL NOT NULL DEFAULT 0.0,
    dn_shares REAL NOT NULL DEFAULT 0.0,
    merged_shares REAL NOT NULL DEFAULT 0.0,
    total_cost REAL NOT NULL DEFAULT 0.0,
    total_fees REAL NOT NULL DEFAULT 0.0,
    side_traded TEXT NOT NULL DEFAULT '',
    spot_open REAL,
    maker_fills INTEGER NOT NULL DEFAULT 0,
    taker_fills INTEGER NOT NULL DEFAULT 0,
    flips INTEGER NOT NULL DEFAULT 0,
    dominant_vwap REAL,
    tp_cycles INTEGER NOT NULL DEFAULT 0,
    pending_redeem_usdc REAL NOT NULL DEFAULT 0.0,
    updated_at_utc TEXT NOT NULL,
    PRIMARY KEY (strategy_id, condition_id)
);

CREATE TABLE IF NOT EXISTS maintenance_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc TEXT NOT NULL,
    ts_bj TEXT NOT NULL,
    trigger TEXT NOT NULL,
    ok INTEGER NOT NULL,
    duration_sec REAL NOT NULL,
    wallet_before_usdc REAL,
    wallet_after_usdc REAL,
    redeemed_count INTEGER NOT NULL DEFAULT 0,
    redeemed_usdc REAL NOT NULL DEFAULT 0.0,
    tape_pruned INTEGER NOT NULL DEFAULT 0,
    backup_path TEXT,
    env_grade TEXT,
    env_score INTEGER,
    summary_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS intel_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_ms INTEGER NOT NULL,
    ts_bj TEXT NOT NULL,
    symbol TEXT NOT NULL,
    spot_close REAL,
    perp_close REAL,
    coinbase_close REAL,
    spot_rv_60m_bps REAL,
    btc_ret_5m_bps REAL,
    spot_ofi_5m REAL,
    spot_ofi_15m REAL,
    spot_ofi_1h REAL,
    perp_ofi_5m REAL,
    perp_ofi_15m REAL,
    perp_spot_basis_bps REAL,
    dbasis_5m_bps REAL,
    dvol_pct REAL,
    dvol_1m_bps REAL,
    iv_rv60_ratio REAL,
    coinbase_prem_bps REAL,
    cb_prem_z_4h REAL
);

CREATE TABLE IF NOT EXISTS strategy_config_deployments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    deployed_at_utc TEXT NOT NULL,
    strategy_id TEXT NOT NULL,
    mode TEXT NOT NULL,
    config_fingerprint TEXT NOT NULL,
    params_json TEXT NOT NULL,
    change_kind TEXT NOT NULL,
    paper_trades INTEGER NOT NULL DEFAULT 0,
    paper_roi REAL NOT NULL DEFAULT 0.0,
    forced INTEGER NOT NULL DEFAULT 0,
    notes TEXT NOT NULL DEFAULT ''
);
"""

_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_fills_mode_ts ON fills(mode, ts_utc);
CREATE INDEX IF NOT EXISTS idx_fills_cond ON fills(condition_id);
CREATE INDEX IF NOT EXISTS idx_fills_target ON fills(mode, symbol, interval_mins);
CREATE INDEX IF NOT EXISTS idx_fills_mode_strategy_id ON fills(mode, strategy_id, id);

CREATE INDEX IF NOT EXISTS idx_windows_mode_ts ON window_results(mode, settled_at_utc);
CREATE INDEX IF NOT EXISTS idx_windows_target ON window_results(mode, symbol, interval_mins);
CREATE INDEX IF NOT EXISTS idx_windows_mode_strategy_id ON window_results(mode, strategy_id, id);
CREATE INDEX IF NOT EXISTS idx_windows_mode_fp ON window_results(mode, config_fingerprint, id);
CREATE INDEX IF NOT EXISTS idx_deploy_sid_id ON strategy_config_deployments(strategy_id, id);

CREATE INDEX IF NOT EXISTS idx_capital_mode_ts ON capital_events(mode, ts_utc);

CREATE INDEX IF NOT EXISTS idx_tape_cond_ts ON market_tape(condition_id, ts_ms);
CREATE INDEX IF NOT EXISTS idx_tape_ts ON market_tape(ts_ms);

CREATE INDEX IF NOT EXISTS idx_oe_cond_ts ON order_events(condition_id, ts_ms);
CREATE INDEX IF NOT EXISTS idx_oe_order ON order_events(order_id);
CREATE INDEX IF NOT EXISTS idx_risk_events_sid_ts ON risk_tier_events(strategy_id, id);
CREATE INDEX IF NOT EXISTS idx_checkpoint_sid ON open_positions_checkpoint(strategy_id);
CREATE INDEX IF NOT EXISTS idx_intel_sym_ts ON intel_snapshots(symbol, ts_ms);
"""

_INSERT_FILL_SQL = """
INSERT INTO fills (
    ts_utc, ts_bj, mode, strategy_id, symbol, interval_mins, condition_id, order_id,
    outcome, side, intent, liquidity, qty, price, notional, fee,
    adverse_inflight, spot_mid, config_fingerprint, sub_mode
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

_INSERT_WINDOW_SQL = """
INSERT OR REPLACE INTO window_results (
    settled_at_utc, settled_at_bj, mode, strategy_id, symbol, interval_mins, condition_id,
    winner, resolution_source, side_traded, spot_open, spot_close,
    up_shares, dn_shares, merged_shares, total_cost, total_fees,
    payout, net_pnl, cumulative_pnl, maker_fills, taker_fills, flips,
    config_fingerprint, sub_mode
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

_INSERT_CAPITAL_SQL = """
INSERT INTO capital_events (
    ts_utc, ts_bj, mode, strategy_id, symbol, interval_mins, condition_id, event_type, amount_usdc
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

_INSERT_TAPE_SQL = """
INSERT INTO market_tape (
    ts_ms, ts_bj, strategy_id, symbol, interval_mins, condition_id, window_start_sec,
    window_end_sec, t_rel, btc_mid, eth_mid, spot_open, up_bid, up_ask, dn_bid, dn_ask,
    up_bid_sz, up_ask_sz, dn_bid_sz, dn_ask_sz,
    sigma_1m_bps, p_fair_up, session, eth_ready, btc_ret_60s_bps, eth_ret_60s_bps,
    eth_rel_up_bps, phase, up_shares, dn_shares
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

_INSERT_ORDER_EVENT_SQL = """
INSERT INTO order_events (
    ts_ms, ts_bj, strategy_id, symbol, interval_mins, condition_id, order_id, event_type,
    outcome, intent, price, qty, reason, latency_ms, adverse_inflight,
    btc_mid, eth_mid, up_bid, up_ask, dn_bid, dn_ask, p_fair_up,
    sigma_1m_bps, session, eth_rel_bps
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

_INSERT_INTEL_SNAPSHOT_SQL = """
INSERT INTO intel_snapshots (
    ts_ms, ts_bj, symbol, spot_close, perp_close, coinbase_close,
    spot_rv_60m_bps, btc_ret_5m_bps, spot_ofi_5m, spot_ofi_15m, spot_ofi_1h,
    perp_ofi_5m, perp_ofi_15m, perp_spot_basis_bps, dbasis_5m_bps,
    dvol_pct, dvol_1m_bps, iv_rv60_ratio, coinbase_prem_bps, cb_prem_z_4h
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


def _now_timestamps() -> tuple[str, str]:
    now_utc = datetime.now(UTC)
    now_bj = now_utc.astimezone(_BJ_TZ)
    return (now_utc.isoformat(), now_bj.strftime("%Y-%m-%d %H:%M:%S"))


def _bj_ts_from_ms(ts_ms: int) -> str:
    safe_ms = max(0, int(ts_ms))
    return datetime.fromtimestamp(safe_ms / 1000.0, _BJ_TZ).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def _opt_round(val: float | None, digits: int) -> float | None:
    return round(float(val), digits) if val is not None else None


class TradeStore:
    """Thread-safe, non-blocking SQLite store for trade fills and window PnL results."""

    def __init__(self, db_path: str | Path, *, max_queue: int = 4096) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._queue: queue.Queue[tuple[str, tuple[Any, ...]] | None] = queue.Queue(
            maxsize=max(16, max_queue)
        )
        self._stop_event = threading.Event()
        self._closed = False
        self._writes_committed = 0
        self._write_errors = 0
        self._tape_dropped = 0

        # Initialize schema synchronously so readers can query immediately
        self._init_db()

        self._thread = threading.Thread(
            target=self._writer_loop,
            name=f"poly-mm-sqlite-{self._db_path.stem}",
            daemon=True,
        )
        self._thread.start()

    def _init_db(self) -> None:
        """Create schema, run idempotent migrations, and ensure indexes."""
        conn = sqlite3.connect(self._db_path, timeout=5.0)
        try:
            conn.executescript(_SCHEMA_SQL)
            self._ensure_strategy_id_columns(conn)
            self._ensure_guardrail_columns(conn)
            self._ensure_risk_control_columns(conn)
            conn.executescript(_INDEX_SQL)
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _window_results_needs_unique_migration(conn: sqlite3.Connection) -> bool:
        """Return True if ``window_results`` still has legacy ``UNIQUE(mode, condition_id)``."""
        has_legacy_unique = False
        has_strategy_unique = False
        for row in conn.execute("PRAGMA index_list('window_results')").fetchall():
            idx_name = str(row[1])
            is_unique = int(row[2]) == 1
            if not is_unique:
                continue
            cols = [
                str(col[2])
                for col in conn.execute(f'PRAGMA index_info("{idx_name}")').fetchall()
            ]
            if cols == ["mode", "strategy_id", "condition_id"]:
                has_strategy_unique = True
            elif cols == ["mode", "condition_id"]:
                has_legacy_unique = True
        return has_legacy_unique and not has_strategy_unique

    @staticmethod
    def _ensure_strategy_id_columns(conn: sqlite3.Connection) -> None:
        """Idempotently add ``strategy_id`` to legacy tables without losing any rows."""
        missing_tables: list[str] = []
        for table in _STRATEGY_TABLES:
            cols = {
                str(row[1])
                for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
            if cols and "strategy_id" not in cols:
                missing_tables.append(table)

        needs_unique_upgrade = TradeStore._window_results_needs_unique_migration(conn)
        if not missing_tables and not needs_unique_upgrade:
            return

        if conn.in_transaction:
            conn.commit()
        prev_isolation = conn.isolation_level
        conn.isolation_level = None
        try:
            conn.execute("BEGIN IMMEDIATE")
            for table in missing_tables:
                conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN strategy_id TEXT NOT NULL DEFAULT ''"
                )

            if needs_unique_upgrade:
                conn.execute("DROP TABLE IF EXISTS window_results__migration")
                conn.execute(
                    f"CREATE TABLE window_results__migration ({_WINDOW_RESULTS_TABLE_BODY_SQL})"
                )
                existing_cols = [
                    str(r[1])
                    for r in conn.execute("PRAGMA table_info(window_results)").fetchall()
                ]
                new_cols = {
                    str(r[1])
                    for r in conn.execute(
                        "PRAGMA table_info(window_results__migration)"
                    ).fetchall()
                }
                copy_cols = [c for c in existing_cols if c in new_cols]
                cols_csv = ", ".join(copy_cols)
                conn.execute(
                    f"INSERT INTO window_results__migration ({cols_csv}) "
                    f"SELECT {cols_csv} FROM window_results"
                )
                conn.execute("DROP TABLE window_results")
                conn.execute(
                    "ALTER TABLE window_results__migration RENAME TO window_results"
                )
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.isolation_level = prev_isolation

    @staticmethod
    def _ensure_guardrail_columns(conn: sqlite3.Connection) -> None:
        """Idempotently add ``config_fingerprint`` and ``sub_mode`` columns to legacy DBs."""
        alters: list[str] = []
        for table in ("fills", "window_results"):
            cols = {
                str(row[1])
                for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
            if not cols:
                continue
            if "config_fingerprint" not in cols:
                alters.append(
                    f"ALTER TABLE {table} ADD COLUMN config_fingerprint TEXT NOT NULL DEFAULT ''"
                )
            if "sub_mode" not in cols:
                alters.append(f"ALTER TABLE {table} ADD COLUMN sub_mode TEXT NOT NULL DEFAULT ''")
        tape_cols = {
            str(row[1]) for row in conn.execute("PRAGMA table_info(market_tape)").fetchall()
        }
        if tape_cols:
            for sz_col in ("up_bid_sz", "up_ask_sz", "dn_bid_sz", "dn_ask_sz"):
                if sz_col not in tape_cols:
                    alters.append(f"ALTER TABLE market_tape ADD COLUMN {sz_col} REAL")
        if not alters:
            return
        if conn.in_transaction:
            conn.commit()
        prev_isolation = conn.isolation_level
        conn.isolation_level = None
        try:
            conn.execute("BEGIN IMMEDIATE")
            for stmt in alters:
                conn.execute(stmt)
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.isolation_level = prev_isolation

    @property
    def db_path(self) -> Path:
        return self._db_path

    @property
    def writes_committed(self) -> int:
        return self._writes_committed

    @property
    def write_errors(self) -> int:
        return self._write_errors

    @property
    def tape_dropped(self) -> int:
        return self._tape_dropped

    def _enqueue(self, sql: str, params: tuple[Any, ...], *, droppable: bool = False) -> bool:
        if self._closed:
            return False
        if droppable and self._queue.qsize() >= int(self._queue.maxsize * 0.75):
            self._tape_dropped += 1
            return False
        try:
            self._queue.put_nowait((sql, params))
            return True
        except queue.Full:
            if droppable:
                self._tape_dropped += 1
                return False
            self._write_errors += 1
            logger.warning("TradeStore queue full; dropping write to %s", self._db_path)
            return False

    def record_fill(
        self,
        *,
        mode: str,
        symbol: str,
        interval_mins: int,
        condition_id: str,
        order_id: str,
        outcome: str,
        side: str = "BUY",
        intent: str = "BUILD",
        liquidity: str = "MAKER",
        qty: float,
        price: float,
        fee: float = 0.0,
        adverse_inflight: bool = False,
        spot_mid: float | None = None,
        strategy_id: str = "",
        config_fingerprint: str = "",
        sub_mode: str = "",
    ) -> bool:
        """Non-blockingly enqueue a single order fill record."""
        ts_utc, ts_bj = _now_timestamps()
        notional = round(qty * price + fee, 6)
        return self._enqueue(
            _INSERT_FILL_SQL,
            (
                ts_utc,
                ts_bj,
                mode.upper(),
                str(strategy_id or "").strip(),
                symbol.upper(),
                int(interval_mins),
                condition_id,
                order_id,
                outcome,
                side.upper(),
                intent,
                liquidity.upper(),
                round(qty, 6),
                round(price, 6),
                notional,
                round(fee, 6),
                1 if adverse_inflight else 0,
                round(spot_mid, 4) if spot_mid is not None else None,
                str(config_fingerprint or "").strip(),
                str(sub_mode or "").strip(),
            ),
        )

    def record_window_result(
        self,
        *,
        mode: str,
        symbol: str,
        interval_mins: int,
        condition_id: str,
        winner: str,
        resolution_source: str,
        side_traded: str,
        spot_open: float | None,
        spot_close: float | None,
        up_shares: float,
        dn_shares: float,
        merged_shares: float,
        total_cost: float,
        total_fees: float,
        payout: float,
        net_pnl: float,
        cumulative_pnl: float,
        maker_fills: int,
        taker_fills: int,
        flips: int,
        strategy_id: str = "",
        config_fingerprint: str = "",
        sub_mode: str = "",
    ) -> bool:
        """Non-blockingly enqueue a settled window PnL record."""
        ts_utc, ts_bj = _now_timestamps()
        return self._enqueue(
            _INSERT_WINDOW_SQL,
            (
                ts_utc,
                ts_bj,
                mode.upper(),
                str(strategy_id or "").strip(),
                symbol.upper(),
                int(interval_mins),
                condition_id,
                winner,
                resolution_source,
                side_traded,
                round(spot_open, 4) if spot_open is not None else None,
                round(spot_close, 4) if spot_close is not None else None,
                round(up_shares, 4),
                round(dn_shares, 4),
                round(merged_shares, 4),
                round(total_cost, 6),
                round(total_fees, 6),
                round(payout, 6),
                round(net_pnl, 6),
                round(cumulative_pnl, 6),
                int(maker_fills),
                int(taker_fills),
                int(flips),
                str(config_fingerprint or "").strip(),
                str(sub_mode or "").strip(),
            ),
        )

    @staticmethod
    def reconcile_live_window_settlement(
        db_path: str | Path,
        *,
        strategy_id: str,
        condition_id: str,
        winner: str,
        resolution_source: str = "onchain_position_closed",
        mode: str = "LIVE",
    ) -> dict[str, Any] | None:
        """Reconcile a persisted window result against official on-chain resolution.

        Recomputes ``payout``, ``net_pnl``, and all subsequent ``cumulative_pnl``
        values for the strategy when preliminary spot/TWAP resolution disagreed
        with Polymarket's official contract-expiration settlement.
        """
        path = Path(db_path)
        if not path.exists():
            return None
        sid = str(strategy_id or "").strip()
        cid = str(condition_id or "").strip()
        mode_u = str(mode or "LIVE").upper()
        if winner not in ("Up", "Down"):
            return None
        conn = sqlite3.connect(path, timeout=5.0)
        try:
            row = conn.execute(
                """
                SELECT id, winner, resolution_source, up_shares, dn_shares,
                       merged_shares, total_cost, payout, net_pnl
                FROM window_results
                WHERE mode = ? AND strategy_id = ? AND condition_id = ?
                """,
                (mode_u, sid, cid),
            ).fetchone()
            if row is None:
                return None
            (
                row_id,
                old_winner,
                old_source,
                up_shares,
                dn_shares,
                merged_shares,
                total_cost,
                old_payout,
                old_net_pnl,
            ) = row
            unmerged_payout = float(up_shares) if winner == "Up" else float(dn_shares)
            new_payout = round(float(merged_shares) + unmerged_payout, 6)
            new_net_pnl = round(new_payout - float(total_cost), 6)
            changed = (
                str(old_winner) != winner
                or abs(new_net_pnl - float(old_net_pnl)) > 1e-5
                or abs(new_payout - float(old_payout)) > 1e-5
            )
            if changed or str(old_source) != resolution_source:
                conn.execute(
                    """
                    UPDATE window_results
                    SET winner = ?, resolution_source = ?, payout = ?, net_pnl = ?
                    WHERE id = ?
                    """,
                    (winner, resolution_source, new_payout, new_net_pnl, int(row_id)),
                )
            if changed:
                all_rows = conn.execute(
                    """
                    SELECT id, net_pnl
                    FROM window_results
                    WHERE mode = ? AND strategy_id = ?
                    ORDER BY id ASC
                    """,
                    (mode_u, sid),
                ).fetchall()
                running = 0.0
                updates: list[tuple[float, int]] = []
                for rid, npnl in all_rows:
                    running += float(npnl)
                    updates.append((round(running, 6), int(rid)))
                conn.executemany(
                    "UPDATE window_results SET cumulative_pnl = ? WHERE id = ?",
                    updates,
                )
            conn.commit()
            return {
                "changed": changed,
                "row_id": int(row_id),
                "old_winner": str(old_winner),
                "new_winner": winner,
                "old_payout": float(old_payout),
                "new_payout": new_payout,
                "old_net_pnl": float(old_net_pnl),
                "new_net_pnl": new_net_pnl,
                "delta_pnl": new_net_pnl - float(old_net_pnl),
            }
        finally:
            conn.close()

    def record_capital_event(
        self,
        *,
        mode: str,
        symbol: str,
        interval_mins: int,
        condition_id: str,
        event_type: str,
        amount_usdc: float,
        strategy_id: str = "",
    ) -> bool:
        """Non-blockingly enqueue a Merge or Redeem collateral recycling record."""
        ts_utc, ts_bj = _now_timestamps()
        return self._enqueue(
            _INSERT_CAPITAL_SQL,
            (
                ts_utc,
                ts_bj,
                mode.upper(),
                str(strategy_id or "").strip(),
                symbol.upper(),
                int(interval_mins),
                condition_id,
                event_type.upper(),
                round(amount_usdc, 6),
            ),
        )

    def record_market_tape(
        self,
        *,
        ts_ms: int,
        symbol: str,
        interval_mins: int,
        condition_id: str,
        window_start_sec: int,
        window_end_sec: int,
        t_rel: float,
        btc_mid: float | None = None,
        eth_mid: float | None = None,
        spot_open: float | None = None,
        up_bid: float | None = None,
        up_ask: float | None = None,
        dn_bid: float | None = None,
        dn_ask: float | None = None,
        up_bid_sz: float | None = None,
        up_ask_sz: float | None = None,
        dn_bid_sz: float | None = None,
        dn_ask_sz: float | None = None,
        sigma_1m_bps: float | None = None,
        p_fair_up: float | None = None,
        session: str | None = None,
        eth_ready: bool = False,
        btc_ret_60s_bps: float | None = None,
        eth_ret_60s_bps: float | None = None,
        eth_rel_up_bps: float | None = None,
        phase: str | None = None,
        up_shares: float = 0.0,
        dn_shares: float = 0.0,
        strategy_id: str = "",
    ) -> bool:
        """Non-blockingly enqueue a synchronized 1Hz spot+CLOB telemetry snapshot."""
        ts_i = int(ts_ms)
        return self._enqueue(
            _INSERT_TAPE_SQL,
            (
                ts_i,
                _bj_ts_from_ms(ts_i),
                str(strategy_id or "").strip(),
                symbol.upper(),
                int(interval_mins),
                condition_id,
                int(window_start_sec),
                int(window_end_sec),
                round(float(t_rel), 3),
                _opt_round(btc_mid, 4),
                _opt_round(eth_mid, 4),
                _opt_round(spot_open, 4),
                _opt_round(up_bid, 4),
                _opt_round(up_ask, 4),
                _opt_round(dn_bid, 4),
                _opt_round(dn_ask, 4),
                _opt_round(up_bid_sz, 2),
                _opt_round(up_ask_sz, 2),
                _opt_round(dn_bid_sz, 2),
                _opt_round(dn_ask_sz, 2),
                _opt_round(sigma_1m_bps, 3),
                _opt_round(p_fair_up, 5),
                session,
                1 if eth_ready else 0,
                _opt_round(btc_ret_60s_bps, 3),
                _opt_round(eth_ret_60s_bps, 3),
                _opt_round(eth_rel_up_bps, 3),
                phase,
                round(float(up_shares), 4),
                round(float(dn_shares), 4),
            ),
            droppable=True,
        )

    def record_order_event(
        self,
        *,
        ts_ms: int,
        symbol: str,
        interval_mins: int,
        condition_id: str,
        order_id: str,
        event_type: str,
        outcome: str | None = None,
        intent: str | None = None,
        price: float | None = None,
        qty: float | None = None,
        reason: str | None = None,
        latency_ms: float | None = None,
        adverse_inflight: bool = False,
        btc_mid: float | None = None,
        eth_mid: float | None = None,
        up_bid: float | None = None,
        up_ask: float | None = None,
        dn_bid: float | None = None,
        dn_ask: float | None = None,
        p_fair_up: float | None = None,
        sigma_1m_bps: float | None = None,
        session: str | None = None,
        eth_rel_bps: float | None = None,
        strategy_id: str = "",
    ) -> bool:
        """Non-blockingly enqueue a lifecycle order telemetry record."""
        ts_i = int(ts_ms)
        return self._enqueue(
            _INSERT_ORDER_EVENT_SQL,
            (
                ts_i,
                _bj_ts_from_ms(ts_i),
                str(strategy_id or "").strip(),
                symbol.upper(),
                int(interval_mins),
                condition_id,
                order_id,
                event_type.upper(),
                outcome,
                intent,
                _opt_round(price, 6),
                _opt_round(qty, 6),
                reason,
                _opt_round(latency_ms, 2),
                1 if adverse_inflight else 0,
                _opt_round(btc_mid, 4),
                _opt_round(eth_mid, 4),
                _opt_round(up_bid, 4),
                _opt_round(up_ask, 4),
                _opt_round(dn_bid, 4),
                _opt_round(dn_ask, 4),
                _opt_round(p_fair_up, 5),
                _opt_round(sigma_1m_bps, 3),
                session,
                _opt_round(eth_rel_bps, 3),
            ),
            droppable=False,
        )

    def record_intel_snapshot(
        self,
        *,
        ts_ms: int,
        symbol: str,
        spot_close: float | None = None,
        perp_close: float | None = None,
        coinbase_close: float | None = None,
        spot_rv_60m_bps: float | None = None,
        btc_ret_5m_bps: float | None = None,
        spot_ofi_5m: float | None = None,
        spot_ofi_15m: float | None = None,
        spot_ofi_1h: float | None = None,
        perp_ofi_5m: float | None = None,
        perp_ofi_15m: float | None = None,
        perp_spot_basis_bps: float | None = None,
        dbasis_5m_bps: float | None = None,
        dvol_pct: float | None = None,
        dvol_1m_bps: float | None = None,
        iv_rv60_ratio: float | None = None,
        coinbase_prem_bps: float | None = None,
        cb_prem_z_4h: float | None = None,
    ) -> bool:
        """Non-blockingly persist one multi-exchange intelligence snapshot."""
        ts_i = int(ts_ms)
        return self._enqueue(
            _INSERT_INTEL_SNAPSHOT_SQL,
            (
                ts_i,
                _bj_ts_from_ms(ts_i),
                symbol.upper(),
                _opt_round(spot_close, 4),
                _opt_round(perp_close, 4),
                _opt_round(coinbase_close, 4),
                _opt_round(spot_rv_60m_bps, 3),
                _opt_round(btc_ret_5m_bps, 3),
                _opt_round(spot_ofi_5m, 5),
                _opt_round(spot_ofi_15m, 5),
                _opt_round(spot_ofi_1h, 5),
                _opt_round(perp_ofi_5m, 5),
                _opt_round(perp_ofi_15m, 5),
                _opt_round(perp_spot_basis_bps, 3),
                _opt_round(dbasis_5m_bps, 3),
                _opt_round(dvol_pct, 3),
                _opt_round(dvol_1m_bps, 3),
                _opt_round(iv_rv60_ratio, 4),
                _opt_round(coinbase_prem_bps, 3),
                _opt_round(cb_prem_z_4h, 4),
            ),
            droppable=True,
        )

    def flush(self, *, timeout_sec: float = 3.0) -> None:
        """Wait until all currently enqueued writes are committed to SQLite."""
        if self._closed:
            return
        done = threading.Event()
        try:
            self._queue.put(("__FLUSH__", (done,)), timeout=max(0.2, timeout_sec))
        except queue.Full:
            return
        done.wait(timeout=max(0.2, timeout_sec))

    def close(self, *, wait_sec: float = 3.0) -> None:
        """Drain queued writes and stop the background SQLite writer cleanly."""
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        try:
            self._queue.put(None, timeout=0.5)
        except queue.Full:
            pass
        self._thread.join(timeout=max(0.2, wait_sec))

    def _writer_loop(self) -> None:
        conn = sqlite3.connect(self._db_path, timeout=5.0)
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            conn.execute("PRAGMA busy_timeout = 5000;")
            while True:
                try:
                    item = self._queue.get(timeout=0.5)
                except queue.Empty:
                    if self._stop_event.is_set():
                        break
                    continue
                if item is None:
                    break
                batch: list[tuple[str, tuple[Any, ...]]] = [item]
                stop_after_batch = False
                if item[0] != "__FLUSH__":
                    while len(batch) < 64:
                        try:
                            nxt = self._queue.get_nowait()
                        except queue.Empty:
                            break
                        if nxt is None:
                            stop_after_batch = True
                            break
                        batch.append(nxt)
                        if nxt[0] == "__FLUSH__":
                            break

                flush_events: list[threading.Event] = []
                batch_committed = 0
                for sql, params in batch:
                    if sql == "__FLUSH__":
                        flush_events.append(params[0])
                        continue
                    for attempt in range(2):
                        try:
                            conn.execute(sql, params)
                            batch_committed += 1
                            break
                        except sqlite3.OperationalError as exc:
                            err_msg = str(exc).lower()
                            if attempt == 0 and ("locked" in err_msg or "busy" in err_msg):
                                time.sleep(0.1)
                                continue
                            self._write_errors += 1
                            logger.warning("SQLite write error (%s): %s", self._db_path, exc)
                            break
                        except sqlite3.Error as exc:
                            self._write_errors += 1
                            logger.warning("SQLite write error (%s): %s", self._db_path, exc)
                            break

                if batch_committed > 0 or flush_events:
                    for attempt in range(2):
                        try:
                            conn.commit()
                            self._writes_committed += batch_committed
                            break
                        except sqlite3.OperationalError as exc:
                            err_msg = str(exc).lower()
                            if attempt == 0 and ("locked" in err_msg or "busy" in err_msg):
                                time.sleep(0.1)
                                continue
                            self._write_errors += 1
                            logger.warning("SQLite commit error (%s): %s", self._db_path, exc)
                            break
                        except sqlite3.Error as exc:
                            self._write_errors += 1
                            logger.warning("SQLite commit error (%s): %s", self._db_path, exc)
                            break
                for evt in flush_events:
                    evt.set()
                if stop_after_batch:
                    break
        finally:
            conn.commit()
            conn.close()

    @staticmethod
    def query_target_stats(
        db_path: str | Path,
        *,
        mode: str = "LIVE",
        symbol: str,
        interval_mins: int,
        strategy_id: str | None = None,
        fallback_legacy_unlabeled: bool = False,
        since_utc: str | None = None,
    ) -> tuple[int, int, float]:
        """Return ``(wins, losses, cumulative_pnl)`` for one target or strategy.

        When ``strategy_id`` is provided and non-empty, only rows with that exact
        ``strategy_id`` are aggregated. If zero rows match and
        ``fallback_legacy_unlabeled`` is True, unlabeled legacy rows
        (``strategy_id = ''``) for ``(mode, symbol, interval_mins)`` are returned;
        otherwise ``(0, 0, 0.0)`` is returned so a new strategy never inherits
        another strategy's PnL.

        When ``strategy_id`` is ``None`` (or empty), legacy behavior aggregates
        all rows matching ``(mode, symbol, interval_mins)``.
        """
        path = Path(db_path)
        if not path.exists():
            return (0, 0, 0.0)
        mode_u = mode.upper()
        sym_u = symbol.strip().upper().removesuffix("USDT")
        int_m = int(interval_mins)
        sid = strategy_id.strip() if strategy_id is not None else ""

        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
        try:
            if sid:
                cols = {
                    str(r[1])
                    for r in conn.execute("PRAGMA table_info(window_results)").fetchall()
                }
                if "strategy_id" not in cols:
                    if not fallback_legacy_unlabeled:
                        return (0, 0, 0.0)
                    row = conn.execute(
                        """
                        SELECT
                            COALESCE(SUM(CASE WHEN total_cost > 0 AND net_pnl > 1e-6
                                              THEN 1 ELSE 0 END), 0),
                            COALESCE(SUM(CASE WHEN total_cost > 0 AND net_pnl < -1e-6
                                              THEN 1 ELSE 0 END), 0),
                            COALESCE(SUM(net_pnl), 0.0)
                        FROM window_results
                        WHERE mode = ? AND symbol = ? AND interval_mins = ?
                        """,
                        (mode_u, sym_u, int_m),
                    ).fetchone()
                    if not row:
                        return (0, 0, 0.0)
                    return (int(row[0]), int(row[1]), float(row[2]))

                since_clause = " AND settled_at_utc >= ?" if since_utc else ""
                params_q: tuple[Any, ...] = (
                    (mode_u, sym_u, int_m, sid, since_utc)
                    if since_utc
                    else (mode_u, sym_u, int_m, sid)
                )
                row = conn.execute(
                    f"""
                    SELECT
                        COUNT(*),
                        COALESCE(SUM(CASE WHEN total_cost > 0 AND net_pnl > 1e-6
                                          THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(CASE WHEN total_cost > 0 AND net_pnl < -1e-6
                                          THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(net_pnl), 0.0)
                    FROM window_results
                    WHERE mode = ? AND symbol = ? AND interval_mins = ? AND strategy_id = ?
                    {since_clause}
                    """,
                    params_q,
                ).fetchone()
                if row and int(row[0]) > 0:
                    return (int(row[1]), int(row[2]), float(row[3]))
                if not fallback_legacy_unlabeled:
                    return (0, 0, 0.0)
                legacy_row = conn.execute(
                    """
                    SELECT
                        COALESCE(SUM(CASE WHEN total_cost > 0 AND net_pnl > 1e-6
                                          THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(CASE WHEN total_cost > 0 AND net_pnl < -1e-6
                                          THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(net_pnl), 0.0)
                    FROM window_results
                    WHERE mode = ? AND symbol = ? AND interval_mins = ? AND strategy_id = ''
                    """,
                    (mode_u, sym_u, int_m),
                ).fetchone()
                if not legacy_row:
                    return (0, 0, 0.0)
                return (int(legacy_row[0]), int(legacy_row[1]), float(legacy_row[2]))

            row = conn.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN total_cost > 0 AND net_pnl > 1e-6
                                      THEN 1 ELSE 0 END), 0),
                    COALESCE(SUM(CASE WHEN total_cost > 0 AND net_pnl < -1e-6
                                      THEN 1 ELSE 0 END), 0),
                    COALESCE(SUM(net_pnl), 0.0)
                FROM window_results
                WHERE mode = ? AND symbol = ? AND interval_mins = ?
                """,
                (mode_u, sym_u, int_m),
            ).fetchone()
            if not row:
                return (0, 0, 0.0)
            return (int(row[0]), int(row[1]), float(row[2]))
        finally:
            conn.close()

    @staticmethod
    def query_target_volume(
        db_path: str | Path,
        *,
        mode: str = "PAPER",
        symbol: str,
        interval_mins: int,
        strategy_id: str | None = None,
        since_utc: str | None = None,
    ) -> float:
        """Return cumulative ``SUM(total_cost)`` matching :meth:`query_target_stats` scope."""
        path = Path(db_path)
        if not path.exists():
            return 0.0
        mode_u = mode.upper()
        sym_u = symbol.strip().upper().removesuffix("USDT")
        int_m = int(interval_mins)
        sid = strategy_id.strip() if strategy_id is not None else ""
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
        try:
            cols = {
                str(r[1])
                for r in conn.execute("PRAGMA table_info(window_results)").fetchall()
            }
            if sid and "strategy_id" in cols:
                since_clause = " AND settled_at_utc >= ?" if since_utc else ""
                params_q: tuple[Any, ...] = (
                    (mode_u, sym_u, int_m, sid, since_utc)
                    if since_utc
                    else (mode_u, sym_u, int_m, sid)
                )
                row = conn.execute(
                    f"""
                    SELECT COALESCE(SUM(total_cost), 0.0)
                    FROM window_results
                    WHERE mode = ? AND symbol = ? AND interval_mins = ? AND strategy_id = ?
                    {since_clause}
                    """,
                    params_q,
                ).fetchone()
                return float(row[0]) if row and row[0] is not None else 0.0
            row = conn.execute(
                """
                SELECT COALESCE(SUM(total_cost), 0.0)
                FROM window_results
                WHERE mode = ? AND symbol = ? AND interval_mins = ?
                """,
                (mode_u, sym_u, int_m),
            ).fetchone()
            return float(row[0]) if row and row[0] is not None else 0.0
        finally:
            conn.close()

    @staticmethod
    def query_all_strategy_stats(
        db_path: str | Path,
        *,
        mode: str = "LIVE",
    ) -> list[dict[str, Any]]:
        """Aggregate ``window_results`` grouped by ``(strategy_id, symbol, interval_mins)``."""
        path = Path(db_path)
        if not path.exists():
            return []

        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            cols = {
                str(r[1])
                for r in conn.execute("PRAGMA table_info(window_results)").fetchall()
            }
            if not cols:
                return []
            has_strategy_col = "strategy_id" in cols
            mode_u = mode.upper() if mode else ""
            where = "WHERE mode = ?" if mode_u else ""
            args: tuple[Any, ...] = (mode_u,) if mode_u else ()

            if has_strategy_col:
                sql = f"""
                SELECT
                    strategy_id,
                    symbol,
                    interval_mins,
                    COALESCE(SUM(CASE WHEN total_cost > 0 AND net_pnl > 1e-6
                                      THEN 1 ELSE 0 END), 0) AS wins,
                    COALESCE(SUM(CASE WHEN total_cost > 0 AND net_pnl < -1e-6
                                      THEN 1 ELSE 0 END), 0) AS losses,
                    COUNT(*) AS windows,
                    COALESCE(SUM(net_pnl), 0.0) AS net_pnl,
                    COALESCE(SUM(total_cost), 0.0) AS total_cost,
                    COALESCE(SUM(merged_shares), 0.0) AS merged_shares
                FROM window_results {where}
                GROUP BY strategy_id, symbol, interval_mins
                ORDER BY strategy_id, symbol, interval_mins
                """
            else:
                sql = f"""
                SELECT
                    '' AS strategy_id,
                    symbol,
                    interval_mins,
                    COALESCE(SUM(CASE WHEN total_cost > 0 AND net_pnl > 1e-6
                                      THEN 1 ELSE 0 END), 0) AS wins,
                    COALESCE(SUM(CASE WHEN total_cost > 0 AND net_pnl < -1e-6
                                      THEN 1 ELSE 0 END), 0) AS losses,
                    COUNT(*) AS windows,
                    COALESCE(SUM(net_pnl), 0.0) AS net_pnl,
                    COALESCE(SUM(total_cost), 0.0) AS total_cost,
                    COALESCE(SUM(merged_shares), 0.0) AS merged_shares
                FROM window_results {where}
                GROUP BY symbol, interval_mins
                ORDER BY symbol, interval_mins
                """
            return [
                {
                    "strategy_id": str(r["strategy_id"]),
                    "symbol": str(r["symbol"]),
                    "interval_mins": int(r["interval_mins"]),
                    "wins": int(r["wins"]),
                    "losses": int(r["losses"]),
                    "windows": int(r["windows"]),
                    "net_pnl": float(r["net_pnl"]),
                    "total_cost": float(r["total_cost"]),
                    "merged_shares": float(r["merged_shares"]),
                }
                for r in conn.execute(sql, args).fetchall()
            ]
        finally:
            conn.close()

    @staticmethod
    def query_summary(
        db_path: str | Path,
        *,
        mode: str | None = None,
        symbol: str | None = None,
    ) -> dict[str, Any]:
        """Read-only summary query safe to call while a live/paper writer is active."""
        path = Path(db_path)
        if not path.exists():
            return {"exists": False}

        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            clauses: list[str] = []
            args_list: list[Any] = []
            if mode:
                clauses.append("mode = ?")
                args_list.append(mode.upper())
            if symbol:
                clauses.append("symbol = ?")
                args_list.append(symbol.strip().upper().removesuffix("USDT"))
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            args: tuple[Any, ...] = tuple(args_list)

            w_row = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS total_windows,
                    SUM(CASE WHEN total_cost > 0 THEN 1 ELSE 0 END) AS traded_windows,
                    SUM(CASE WHEN total_cost > 0 AND net_pnl > 1e-6 THEN 1 ELSE 0 END) AS wins,
                    SUM(CASE WHEN total_cost > 0 AND net_pnl < -1e-6 THEN 1 ELSE 0 END) AS losses,
                    COALESCE(SUM(total_cost), 0.0) AS total_volume,
                    COALESCE(SUM(total_fees), 0.0) AS total_fees,
                    COALESCE(SUM(merged_shares), 0.0) AS merged_shares,
                    COALESCE(SUM(net_pnl), 0.0) AS total_pnl
                FROM window_results {where}
                """,
                args,
            ).fetchone()

            f_row = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS total_fills,
                    SUM(CASE WHEN liquidity = 'MAKER' THEN 1 ELSE 0 END) AS maker_fills,
                    SUM(CASE WHEN liquidity = 'TAKER' THEN 1 ELSE 0 END) AS taker_fills,
                    COALESCE(SUM(notional), 0.0) AS fill_notional
                FROM fills {where}
                """,
                args,
            ).fetchone()

            grouped: dict[tuple[str, str, int], dict[str, Any]] = {}
            for wr in conn.execute(
                f"""
                SELECT
                    mode,
                    symbol,
                    interval_mins,
                    COUNT(*) AS total_windows,
                    SUM(CASE WHEN total_cost > 0 THEN 1 ELSE 0 END) AS traded_windows,
                    SUM(CASE WHEN total_cost > 0 AND net_pnl > 1e-6 THEN 1 ELSE 0 END) AS wins,
                    SUM(CASE WHEN total_cost > 0 AND net_pnl < -1e-6 THEN 1 ELSE 0 END) AS losses,
                    COALESCE(SUM(total_cost), 0.0) AS total_volume,
                    COALESCE(SUM(total_fees), 0.0) AS total_fees,
                    COALESCE(SUM(merged_shares), 0.0) AS merged_shares,
                    COALESCE(SUM(net_pnl), 0.0) AS total_pnl
                FROM window_results {where}
                GROUP BY mode, symbol, interval_mins
                ORDER BY mode, symbol, interval_mins
                """,
                args,
            ).fetchall():
                key = (str(wr["mode"]), str(wr["symbol"]), int(wr["interval_mins"]))
                grouped[key] = {
                    **dict(wr),
                    "total_fills": 0,
                    "maker_fills": 0,
                    "taker_fills": 0,
                    "fill_notional": 0.0,
                }

            for fr in conn.execute(
                f"""
                SELECT
                    mode,
                    symbol,
                    interval_mins,
                    COUNT(*) AS total_fills,
                    SUM(CASE WHEN liquidity = 'MAKER' THEN 1 ELSE 0 END) AS maker_fills,
                    SUM(CASE WHEN liquidity = 'TAKER' THEN 1 ELSE 0 END) AS taker_fills,
                    COALESCE(SUM(notional), 0.0) AS fill_notional
                FROM fills {where}
                GROUP BY mode, symbol, interval_mins
                ORDER BY mode, symbol, interval_mins
                """,
                args,
            ).fetchall():
                key = (str(fr["mode"]), str(fr["symbol"]), int(fr["interval_mins"]))
                entry = grouped.setdefault(
                    key,
                    {
                        "mode": key[0],
                        "symbol": key[1],
                        "interval_mins": key[2],
                        "total_windows": 0,
                        "traded_windows": 0,
                        "wins": 0,
                        "losses": 0,
                        "total_volume": 0.0,
                        "total_fees": 0.0,
                        "merged_shares": 0.0,
                        "total_pnl": 0.0,
                    },
                )
                entry["total_fills"] = int(fr["total_fills"] or 0)
                entry["maker_fills"] = int(fr["maker_fills"] or 0)
                entry["taker_fills"] = int(fr["taker_fills"] or 0)
                entry["fill_notional"] = float(fr["fill_notional"] or 0.0)

            by_symbol = [grouped[k] for k in sorted(grouped)]

            recent = [
                dict(r)
                for r in conn.execute(
                    f"""
                    SELECT settled_at_bj, mode, symbol, interval_mins, side_traded,
                           winner, total_cost, net_pnl, cumulative_pnl, maker_fills, taker_fills
                    FROM window_results {where}
                    ORDER BY id DESC
                    LIMIT 10
                    """,
                    args,
                ).fetchall()
            ]
            return {
                "exists": True,
                "windows": dict(w_row) if w_row else {},
                "fills": dict(f_row) if f_row else {},
                "by_symbol": by_symbol,
                "recent_windows": recent,
            }
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Portfolio Risk-Tier Persistence & Rolling Strategy Metrics
    # ------------------------------------------------------------------

    @staticmethod
    def ensure_risk_tables(db_path: str | Path) -> None:
        """Idempotently ensure risk state and event tables exist on ``db_path``."""
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, timeout=5.0)
        try:
            conn.executescript(_SCHEMA_SQL)
            conn.executescript(_INDEX_SQL)
            TradeStore._ensure_risk_control_columns(conn)
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _ensure_risk_control_columns(conn: sqlite3.Connection) -> None:
        """Add pause/resume columns onto legacy ``strategy_risk_state`` rows."""
        cols = {
            str(row[1])
            for row in conn.execute("PRAGMA table_info(strategy_risk_state)").fetchall()
        }
        if not cols:
            return
        if "paused" not in cols:
            conn.execute(
                "ALTER TABLE strategy_risk_state "
                "ADD COLUMN paused INTEGER NOT NULL DEFAULT 0"
            )
        if "control_only" not in cols:
            conn.execute(
                "ALTER TABLE strategy_risk_state "
                "ADD COLUMN control_only INTEGER NOT NULL DEFAULT 0"
            )
        if "operator_quota_pct" not in cols:
            conn.execute(
                "ALTER TABLE strategy_risk_state ADD COLUMN operator_quota_pct REAL"
            )

    @staticmethod
    def query_strategy_risk_states(db_path: str | Path) -> dict[str, Any]:
        """Load persisted ``PersistedRiskState`` rows keyed by ``strategy_id``."""
        from poly_mm.risk_allocator import BetSizeMode, PersistedRiskState, RiskTier

        path = Path(db_path)
        if not path.exists():
            return {}
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            tbl = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='strategy_risk_state'"
            ).fetchone()
            if tbl is None:
                return {}
            out: dict[str, PersistedRiskState] = {}
            for r in conn.execute("SELECT * FROM strategy_risk_state").fetchall():
                try:
                    tier = RiskTier(str(r["tier"]))
                except ValueError:
                    tier = RiskTier.WARMUP
                try:
                    bet_mode = BetSizeMode(str(r["bet_size_mode"]))
                except ValueError:
                    bet_mode = BetSizeMode.PERCENTAGE
                sid = str(r["strategy_id"])
                out[sid] = PersistedRiskState(
                    strategy_id=sid,
                    tier=tier,
                    allocated_budget_pct=float(r["allocated_budget_pct"]),
                    bet_size_mode=bet_mode,
                    risk_scale=float(r["risk_scale"]),
                    reason=str(r["reason"] or ""),
                    updated_at_utc=str(r["updated_at_utc"] or ""),
                    demoted_at_utc=(
                        str(r["demoted_at_utc"]) if r["demoted_at_utc"] is not None else None
                    ),
                    evaluation_epoch_utc=(
                        str(r["evaluation_epoch_utc"])
                        if r["evaluation_epoch_utc"] is not None
                        else None
                    ),
                    manual_override=(
                        str(r["manual_override"]) if r["manual_override"] is not None else None
                    ),
                    paused=bool(r["paused"]) if "paused" in r.keys() and r["paused"] else False,
                    control_only=(
                        bool(r["control_only"])
                        if "control_only" in r.keys() and r["control_only"]
                        else False
                    ),
                    operator_quota_pct=(
                        float(r["operator_quota_pct"])
                        if "operator_quota_pct" in r.keys()
                        and r["operator_quota_pct"] is not None
                        else None
                    ),
                )
            return out
        finally:
            conn.close()

    @staticmethod
    def upsert_strategy_risk_state(db_path: str | Path, state: Any) -> None:
        """Atomically persist one ``PersistedRiskState`` row into SQLite."""
        TradeStore.ensure_risk_tables(db_path)
        conn = sqlite3.connect(Path(db_path), timeout=5.0)
        try:
            conn.execute(
                """
                INSERT INTO strategy_risk_state (
                    strategy_id, tier, allocated_budget_pct, bet_size_mode, risk_scale,
                    reason, updated_at_utc, demoted_at_utc, evaluation_epoch_utc,
                    manual_override, paused, control_only, operator_quota_pct
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(strategy_id) DO UPDATE SET
                    tier = excluded.tier,
                    allocated_budget_pct = excluded.allocated_budget_pct,
                    bet_size_mode = excluded.bet_size_mode,
                    risk_scale = excluded.risk_scale,
                    reason = excluded.reason,
                    updated_at_utc = excluded.updated_at_utc,
                    demoted_at_utc = excluded.demoted_at_utc,
                    evaluation_epoch_utc = excluded.evaluation_epoch_utc,
                    manual_override = excluded.manual_override,
                    control_only = 0,
                    paused = strategy_risk_state.paused,
                    operator_quota_pct = CASE
                        WHEN excluded.tier IN ('DEMOTED_PAPER', 'ELIMINATED')
                          OR excluded.manual_override = 'FORCE_PAPER'
                        THEN NULL
                        ELSE COALESCE(
                            excluded.operator_quota_pct,
                            strategy_risk_state.operator_quota_pct
                        )
                    END
                """,
                (
                    str(state.strategy_id),
                    str(state.tier.value if hasattr(state.tier, "value") else state.tier),
                    float(state.allocated_budget_pct),
                    str(
                        state.bet_size_mode.value
                        if hasattr(state.bet_size_mode, "value")
                        else state.bet_size_mode
                    ),
                    float(state.risk_scale),
                    str(state.reason),
                    str(state.updated_at_utc),
                    state.demoted_at_utc,
                    state.evaluation_epoch_utc,
                    state.manual_override,
                    1 if getattr(state, "paused", False) else 0,
                    1 if getattr(state, "control_only", False) else 0,
                    getattr(state, "operator_quota_pct", None),
                ),
            )
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def record_risk_tier_event(
        db_path: str | Path,
        *,
        strategy_id: str,
        prev_tier: str | None,
        new_tier: str,
        allocated_budget_pct: float,
        bet_size_mode: str,
        reason: str,
        wallet_equity_usdc: float | None = None,
        net_pnl: float | None = None,
        trades: int | None = None,
    ) -> None:
        """Append an immutable audit record to ``risk_tier_events``."""
        TradeStore.ensure_risk_tables(db_path)
        now = datetime.now(UTC)
        ts_utc = now.isoformat()
        ts_bj = now.astimezone(_BJ_TZ).strftime("%Y-%m-%d %H:%M:%S")
        conn = sqlite3.connect(Path(db_path), timeout=5.0)
        try:
            conn.execute(
                """
                INSERT INTO risk_tier_events (
                    ts_utc, ts_bj, strategy_id, prev_tier, new_tier,
                    allocated_budget_pct, bet_size_mode, reason,
                    wallet_equity_usdc, net_pnl, trades
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts_utc,
                    ts_bj,
                    strategy_id,
                    prev_tier,
                    new_tier,
                    float(allocated_budget_pct),
                    bet_size_mode,
                    reason,
                    float(wallet_equity_usdc) if wallet_equity_usdc is not None else None,
                    float(net_pnl) if net_pnl is not None else None,
                    int(trades) if trades is not None else None,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def query_recent_risk_events(
        db_path: str | Path,
        *,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Read the latest ``limit`` risk-tier transition audit events."""
        path = Path(db_path)
        if not path.exists():
            return []
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            tbl = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='risk_tier_events'"
            ).fetchone()
            if tbl is None:
                return []
            rows = conn.execute(
                """
                SELECT ts_utc, ts_bj, strategy_id, prev_tier, new_tier,
                       allocated_budget_pct, bet_size_mode, reason,
                       wallet_equity_usdc, net_pnl, trades
                FROM risk_tier_events
                ORDER BY id DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    @staticmethod
    def query_strategy_window_history(
        db_path: str | Path,
        *,
        strategy_id: str,
        mode: str = "LIVE",
        since_utc: str | None = None,
    ) -> list[tuple[str, float, float]]:
        """Return chronological ``(settled_at_utc, total_cost, net_pnl)`` for traded windows."""
        path = Path(db_path)
        if not path.exists():
            return []
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
        try:
            cols = {
                str(r[1])
                for r in conn.execute("PRAGMA table_info(window_results)").fetchall()
            }
            if not cols or "strategy_id" not in cols:
                return []
            clauses = [
                "mode = ?",
                "strategy_id = ?",
                "(total_cost > 1e-9 OR ABS(net_pnl) > 1e-9)",
            ]
            args: list[Any] = [mode.upper(), strategy_id.strip()]
            if since_utc:
                clauses.append("settled_at_utc >= ?")
                args.append(since_utc)
            sql = (
                "SELECT settled_at_utc, total_cost, net_pnl FROM window_results "
                f"WHERE {' AND '.join(clauses)} ORDER BY id ASC"
            )
            return [
                (str(r[0]), float(r[1]), float(r[2]))
                for r in conn.execute(sql, tuple(args)).fetchall()
            ]
        finally:
            conn.close()

    @staticmethod
    def build_strategy_performance_metrics(
        db_path: str | Path,
        *,
        strategy_id: str,
        label: str,
        base_weight_pct: float,
        rolling_window: int = 10,
        since_utc: str | None = None,
        demoted_at_utc: str | None = None,
    ) -> Any:
        """Compute full lifetime, drawdown, streak, rolling & paper-recovery metrics."""
        from poly_mm.risk_allocator import StrategyPerformanceMetrics

        live_rows = TradeStore.query_strategy_window_history(
            db_path,
            strategy_id=strategy_id,
            mode="LIVE",
            since_utc=since_utc,
        )
        trades = len(live_rows)
        wins = 0
        losses = 0
        net_pnl = 0.0
        total_cost = 0.0
        peak_pnl = 0.0
        max_dd = 0.0
        cur_dd = 0.0
        streak = 0

        for _, cost, pnl in live_rows:
            total_cost += cost
            net_pnl += pnl
            if pnl > 1e-6:
                wins += 1
                streak = 0
            elif pnl < -1e-6:
                losses += 1
                streak += 1
            if net_pnl > peak_pnl:
                peak_pnl = net_pnl
            cur_dd = max(0.0, peak_pnl - net_pnl)
            if cur_dd > max_dd:
                max_dd = cur_dd

        roll = live_rows[-max(1, int(rolling_window)) :] if live_rows else []
        roll_trades = len(roll)
        roll_wins = sum(1 for _, _, p in roll if p > 1e-6)
        roll_losses = sum(1 for _, _, p in roll if p < -1e-6)
        roll_pnl = sum(p for _, _, p in roll)
        roll_cost = sum(c for _, c, _ in roll)

        p_trades = p_wins = p_losses = 0
        p_pnl = p_cost = 0.0
        if demoted_at_utc:
            paper_rows = TradeStore.query_strategy_window_history(
                db_path,
                strategy_id=strategy_id,
                mode="PAPER",
                since_utc=demoted_at_utc,
            )
            p_trades = len(paper_rows)
            p_wins = sum(1 for _, _, p in paper_rows if p > 1e-6)
            p_losses = sum(1 for _, _, p in paper_rows if p < -1e-6)
            p_pnl = sum(p for _, _, p in paper_rows)
            p_cost = sum(c for _, c, _ in paper_rows)

        return StrategyPerformanceMetrics(
            strategy_id=strategy_id,
            label=label,
            base_weight_pct=base_weight_pct,
            trades=trades,
            wins=wins,
            losses=losses,
            net_pnl=net_pnl,
            total_cost=total_cost,
            peak_pnl=peak_pnl,
            drawdown_usdc=cur_dd,
            rolling_trades=roll_trades,
            rolling_wins=roll_wins,
            rolling_losses=roll_losses,
            rolling_pnl=roll_pnl,
            rolling_cost=roll_cost,
            consecutive_losses=streak,
            paper_trades_since_demotion=p_trades,
            paper_wins_since_demotion=p_wins,
            paper_losses_since_demotion=p_losses,
            paper_pnl_since_demotion=p_pnl,
            paper_cost_since_demotion=p_cost,
        )

    # ------------------------------------------------------------------
    # Crash-Safe / Zero-Loss Upgrade Open Position Checkpoints
    # ------------------------------------------------------------------

    @staticmethod
    def upsert_open_position_checkpoint(
        db_path: str | Path,
        *,
        strategy_id: str,
        condition_id: str,
        symbol: str,
        interval_mins: int,
        window_start_ns: int,
        window_end_ns: int,
        up_shares: float,
        dn_shares: float,
        merged_shares: float,
        total_cost: float,
        total_fees: float,
        side_traded: str = "",
        spot_open: float | None = None,
        maker_fills: int = 0,
        taker_fills: int = 0,
        flips: int = 0,
        dominant_vwap: float | None = None,
        tp_cycles: int = 0,
        pending_redeem_usdc: float = 0.0,
    ) -> None:
        """Atomically persist an active live window position for zero-loss restarts."""
        TradeStore.ensure_risk_tables(db_path)
        now_utc = datetime.now(UTC).isoformat()
        conn = sqlite3.connect(Path(db_path), timeout=5.0)
        try:
            conn.execute(
                """
                INSERT INTO open_positions_checkpoint (
                    strategy_id, condition_id, symbol, interval_mins,
                    window_start_ns, window_end_ns,
                    up_shares, dn_shares, merged_shares,
                    total_cost, total_fees, side_traded, spot_open,
                    maker_fills, taker_fills, flips, dominant_vwap,
                    tp_cycles, pending_redeem_usdc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(strategy_id, condition_id) DO UPDATE SET
                    symbol = excluded.symbol,
                    interval_mins = excluded.interval_mins,
                    window_start_ns = excluded.window_start_ns,
                    window_end_ns = excluded.window_end_ns,
                    up_shares = excluded.up_shares,
                    dn_shares = excluded.dn_shares,
                    merged_shares = excluded.merged_shares,
                    total_cost = excluded.total_cost,
                    total_fees = excluded.total_fees,
                    side_traded = excluded.side_traded,
                    spot_open = excluded.spot_open,
                    maker_fills = excluded.maker_fills,
                    taker_fills = excluded.taker_fills,
                    flips = excluded.flips,
                    dominant_vwap = excluded.dominant_vwap,
                    tp_cycles = excluded.tp_cycles,
                    pending_redeem_usdc = excluded.pending_redeem_usdc,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    strategy_id.strip(),
                    condition_id.strip(),
                    symbol.strip().upper().removesuffix("USDT"),
                    int(interval_mins),
                    int(window_start_ns),
                    int(window_end_ns),
                    float(up_shares),
                    float(dn_shares),
                    float(merged_shares),
                    float(total_cost),
                    float(total_fees),
                    str(side_traded or ""),
                    float(spot_open) if spot_open is not None else None,
                    int(maker_fills),
                    int(taker_fills),
                    int(flips),
                    float(dominant_vwap) if dominant_vwap is not None else None,
                    int(tp_cycles),
                    float(pending_redeem_usdc),
                    now_utc,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def delete_open_position_checkpoint(
        db_path: str | Path,
        *,
        strategy_id: str,
        condition_id: str,
    ) -> None:
        """Remove a settled/redeemed checkpoint row once safely finalized."""
        path = Path(db_path)
        if not path.exists():
            return
        conn = sqlite3.connect(path, timeout=5.0)
        try:
            tbl = conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name='open_positions_checkpoint'"
            ).fetchone()
            if tbl is None:
                return
            conn.execute(
                "DELETE FROM open_positions_checkpoint WHERE strategy_id = ? AND condition_id = ?",
                (strategy_id.strip(), condition_id.strip()),
            )
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def query_open_position_checkpoints(
        db_path: str | Path,
        *,
        strategy_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Read all persisted open-position checkpoints (optionally scoped to one strategy)."""
        path = Path(db_path)
        if not path.exists():
            return []
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            tbl = conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name='open_positions_checkpoint'"
            ).fetchone()
            if tbl is None:
                return []
            if strategy_id is not None and strategy_id.strip():
                rows = conn.execute(
                    "SELECT * FROM open_positions_checkpoint "
                    "WHERE strategy_id = ? ORDER BY window_end_ns ASC",
                    (strategy_id.strip(),),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM open_positions_checkpoint "
                    "ORDER BY strategy_id ASC, window_end_ns ASC"
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    @staticmethod
    def prune_old_telemetry(
        db_path: str | Path,
        *,
        market_tape_days: int = 7,
        order_events_days: int = 14,
        wal_truncate: bool = True,
        vacuum: bool = False,
    ) -> dict[str, Any]:
        """Prune old high-volume telemetry rows without touching fills/windows/risk ledgers."""
        path = Path(db_path)
        if not path.exists():
            return {
                "exists": False,
                "tape_deleted": 0,
                "order_events_deleted": 0,
                "size_before_mb": 0.0,
                "size_after_mb": 0.0,
            }
        before_bytes = path.stat().st_size
        wal_p = Path(f"{path}-wal")
        if wal_p.exists():
            before_bytes += wal_p.stat().st_size

        now_ms = int(time.time() * 1000)
        tape_cutoff_ms = now_ms - max(1, int(market_tape_days)) * 86_400_000
        oe_cutoff_ms = now_ms - max(1, int(order_events_days)) * 86_400_000

        tape_del = 0
        oe_del = 0
        conn = sqlite3.connect(path, timeout=10.0)
        try:
            tables = {
                str(r[0])
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "market_tape" in tables:
                cur = conn.execute(
                    "DELETE FROM market_tape WHERE ts_ms < ?",
                    (tape_cutoff_ms,),
                )
                tape_del = max(0, int(cur.rowcount or 0))
            if "order_events" in tables:
                cur = conn.execute(
                    "DELETE FROM order_events WHERE ts_ms < ?",
                    (oe_cutoff_ms,),
                )
                oe_del = max(0, int(cur.rowcount or 0))
            conn.commit()
            if wal_truncate:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            if vacuum:
                conn.execute("VACUUM")
        finally:
            conn.close()

        after_bytes = path.stat().st_size
        if wal_p.exists():
            after_bytes += wal_p.stat().st_size
        return {
            "exists": True,
            "tape_deleted": tape_del,
            "order_events_deleted": oe_del,
            "size_before_mb": round(before_bytes / (1024.0 * 1024.0), 2),
            "size_after_mb": round(after_bytes / (1024.0 * 1024.0), 2),
        }

    @staticmethod
    def archive_cold_telemetry(
        db_path: str | Path,
        *,
        cold_dir: str | Path | None = None,
        market_tape_hot_days: int = 7,
        order_events_hot_days: int = 14,
        wal_truncate: bool = True,
    ) -> dict[str, Any]:
        """Zero-loss hot/cold separation: move aged telemetry rows into monthly cold SQLite DBs.

        Guarantees zero data loss:
        - Copies aged ``market_tape`` and ``order_events`` rows into
          ``<cold_dir>/telemetry-YYYY-MM.db`` first, commits the cold DB, verifies
          exact row counts, and ONLY THEN removes those archived rows from the hot DB.
        - Never touches ``fills``, ``window_results``, ``capital_events``,
          ``strategy_risk_state``, ``risk_tier_events``, or ``open_positions_checkpoint``.
        """
        path = Path(db_path)
        if not path.exists():
            return {
                "exists": False,
                "tape_archived": 0,
                "order_events_archived": 0,
                "cold_files": [],
                "size_before_mb": 0.0,
                "size_after_mb": 0.0,
            }

        before_bytes = path.stat().st_size
        wal_p = Path(f"{path}-wal")
        if wal_p.exists():
            before_bytes += wal_p.stat().st_size

        dst_dir = Path(cold_dir) if cold_dir is not None else (path.parent / "archive")
        dst_dir.mkdir(parents=True, exist_ok=True)

        now_ms = int(time.time() * 1000)
        tape_cutoff_ms = now_ms - max(1, int(market_tape_hot_days)) * 86_400_000
        oe_cutoff_ms = now_ms - max(1, int(order_events_hot_days)) * 86_400_000

        tape_archived = 0
        oe_archived = 0
        cold_files_touched: set[str] = set()

        def _ensure_cold_schema(cold_conn: sqlite3.Connection) -> None:
            cold_conn.executescript(
                """
                PRAGMA journal_mode = WAL;
                PRAGMA synchronous = NORMAL;
                CREATE TABLE IF NOT EXISTS market_tape (
                    source_id INTEGER PRIMARY KEY,
                    ts_ms INTEGER NOT NULL,
                    ts_bj TEXT NOT NULL,
                    strategy_id TEXT NOT NULL DEFAULT '',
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
                    up_bid_sz REAL,
                    up_ask_sz REAL,
                    dn_bid_sz REAL,
                    dn_ask_sz REAL,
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
                CREATE INDEX IF NOT EXISTS idx_cold_tape_ts ON market_tape(ts_ms);
                CREATE INDEX IF NOT EXISTS idx_cold_tape_cond ON market_tape(condition_id, ts_ms);

                CREATE TABLE IF NOT EXISTS order_events (
                    source_id INTEGER PRIMARY KEY,
                    ts_ms INTEGER NOT NULL,
                    ts_bj TEXT NOT NULL,
                    strategy_id TEXT NOT NULL DEFAULT '',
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
                CREATE INDEX IF NOT EXISTS idx_cold_oe_ts ON order_events(ts_ms);
                CREATE INDEX IF NOT EXISTS idx_cold_oe_order ON order_events(order_id);
                """
            )

        hot_conn = sqlite3.connect(path, timeout=15.0)
        try:
            tables = {
                str(r[0])
                for r in hot_conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }

            for tbl_name, cutoff_ms in (
                ("market_tape", tape_cutoff_ms),
                ("order_events", oe_cutoff_ms),
            ):
                if tbl_name not in tables:
                    continue
                cols = [
                    str(r[1])
                    for r in hot_conn.execute(f"PRAGMA table_info({tbl_name})").fetchall()
                ]
                col_csv = ", ".join(cols)
                rows = hot_conn.execute(
                    f"SELECT {col_csv} FROM {tbl_name} WHERE ts_ms < ? ORDER BY id ASC",
                    (cutoff_ms,),
                ).fetchall()
                if not rows:
                    continue

                # Partition aged rows by YYYY-MM (UTC) into monthly cold SQLite files
                by_month: dict[str, list[tuple[Any, ...]]] = {}
                ts_idx = cols.index("ts_ms")
                id_idx = cols.index("id")
                for row in rows:
                    month_key = datetime.fromtimestamp(
                        float(row[ts_idx]) / 1000.0, tz=UTC
                    ).strftime("%Y-%m")
                    by_month.setdefault(month_key, []).append(row)

                cold_cols = ["source_id" if c == "id" else c for c in cols]
                cold_csv = ", ".join(cold_cols)
                placeholders = ", ".join("?" for _ in cold_cols)
                archived_ids: list[int] = []

                for month_key, m_rows in sorted(by_month.items()):
                    cold_path = dst_dir / f"telemetry-{month_key}.db"
                    cold_conn = sqlite3.connect(cold_path, timeout=15.0)
                    try:
                        _ensure_cold_schema(cold_conn)
                        cold_conn.executemany(
                            f"INSERT OR IGNORE INTO {tbl_name} ({cold_csv}) "
                            f"VALUES ({placeholders})",
                            m_rows,
                        )
                        cold_conn.commit()
                        # Strict count verification before removing from hot DB
                        m_ids = [int(r[id_idx]) for r in m_rows]
                        verified = 0
                        for i in range(0, len(m_ids), 500):
                            chunk = m_ids[i : i + 500]
                            qmarks = ", ".join("?" for _ in chunk)
                            cnt = cold_conn.execute(
                                f"SELECT COUNT(*) FROM {tbl_name} "
                                f"WHERE source_id IN ({qmarks})",
                                tuple(chunk),
                            ).fetchone()
                            verified += int(cnt[0]) if cnt else 0
                        if verified != len(m_ids):
                            msg = (
                                f"Cold archive verification mismatch for {tbl_name} "
                                f"({verified}/{len(m_ids)}); aborting hot removal"
                            )
                            raise RuntimeError(msg)
                        archived_ids.extend(m_ids)
                        cold_files_touched.add(str(cold_path))
                    finally:
                        cold_conn.close()

                # Delete verified rows from hot DB in safe chunks
                for i in range(0, len(archived_ids), 500):
                    chunk = archived_ids[i : i + 500]
                    qmarks = ", ".join("?" for _ in chunk)
                    hot_conn.execute(
                        f"DELETE FROM {tbl_name} WHERE id IN ({qmarks})",
                        tuple(chunk),
                    )
                hot_conn.commit()

                if tbl_name == "market_tape":
                    tape_archived = len(archived_ids)
                else:
                    oe_archived = len(archived_ids)

            if wal_truncate:
                hot_conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            hot_conn.close()

        after_bytes = path.stat().st_size
        if wal_p.exists():
            after_bytes += wal_p.stat().st_size
        return {
            "exists": True,
            "tape_archived": tape_archived,
            "order_events_archived": oe_archived,
            "cold_files": sorted(cold_files_touched),
            "size_before_mb": round(before_bytes / (1024.0 * 1024.0), 2),
            "size_after_mb": round(after_bytes / (1024.0 * 1024.0), 2),
        }

    @staticmethod
    def record_maintenance_run(
        db_path: str | Path,
        report_dict: dict[str, Any],
    ) -> None:
        """Persist a daily maintenance run record into ``maintenance_runs``."""
        import json

        TradeStore.ensure_risk_tables(db_path)
        now = datetime.now(UTC)
        ts_utc = now.isoformat()
        ts_bj = now.astimezone(_BJ_TZ).strftime("%Y-%m-%d %H:%M:%S")
        sweep = report_dict.get("redeem_sweep") or {}
        prune = report_dict.get("prune_result") or {}
        backup = report_dict.get("backup_result") or {}
        audit = report_dict.get("env_audit") or {}

        conn = sqlite3.connect(Path(db_path), timeout=5.0)
        try:
            conn.execute(
                """
                INSERT INTO maintenance_runs (
                    ts_utc, ts_bj, trigger, ok, duration_sec,
                    wallet_before_usdc, wallet_after_usdc,
                    redeemed_count, redeemed_usdc, tape_pruned,
                    backup_path, env_grade, env_score, summary_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts_utc,
                    ts_bj,
                    str(report_dict.get("trigger") or "unknown"),
                    1 if report_dict.get("ok") else 0,
                    float(report_dict.get("duration_sec") or 0.0),
                    report_dict.get("wallet_equity_before_usdc"),
                    report_dict.get("wallet_equity_after_usdc"),
                    int(sweep.get("redeemed_count") or 0),
                    float(sweep.get("redeemed_usdc") or 0.0),
                    int(prune.get("tape_deleted") or 0),
                    backup.get("backup_path"),
                    audit.get("grade"),
                    audit.get("score"),
                    json.dumps(report_dict, ensure_ascii=False),
                ),
            )
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def query_recent_maintenance_runs(
        db_path: str | Path,
        *,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Query the latest ``limit`` daily maintenance runs from SQLite."""
        path = Path(db_path)
        if not path.exists():
            return []
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            tbl = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='maintenance_runs'"
            ).fetchone()
            if tbl is None:
                return []
            rows = conn.execute(
                """
                SELECT ts_utc, ts_bj, trigger, ok, duration_sec,
                       wallet_before_usdc, wallet_after_usdc,
                       redeemed_count, redeemed_usdc, tape_pruned,
                       backup_path, env_grade, env_score
                FROM maintenance_runs
                ORDER BY id DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()


__all__ = ["TradeStore"]
