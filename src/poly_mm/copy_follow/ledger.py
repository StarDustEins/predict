"""SQLite ledger for paper copy-follow. Tests pass a tmp_path."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from poly_mm.copy_follow.events import ActivityEvent
from poly_mm.copy_follow.execution import Intent
from poly_mm.copy_follow.signals import Signal

_SCHEMA = """
CREATE TABLE IF NOT EXISTS processed_events (
    transaction_hash TEXT NOT NULL,
    token_id TEXT NOT NULL,
    timestamp INTEGER NOT NULL,
    side TEXT NOT NULL,
    size_key TEXT NOT NULL,
    size REAL NOT NULL,
    alias TEXT NOT NULL,
    event_type TEXT NOT NULL,
    condition_id TEXT NOT NULL,
    outcome TEXT NOT NULL,
    price REAL NOT NULL,
    usdc_size REAL NOT NULL,
    title TEXT NOT NULL,
    slug TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    UNIQUE (alias, transaction_hash, token_id, timestamp, side, size_key)
);

CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY,
    alias TEXT NOT NULL,
    condition_id TEXT NOT NULL,
    outcome TEXT NOT NULL,
    side TEXT NOT NULL,
    token_id TEXT NOT NULL,
    timestamp INTEGER NOT NULL,
    vwap REAL,
    window_usdc REAL,
    window_size REAL,
    status TEXT NOT NULL,
    skip_reason TEXT,
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS order_intents (
    id INTEGER PRIMARY KEY,
    alias TEXT NOT NULL,
    condition_id TEXT NOT NULL,
    token_id TEXT NOT NULL,
    side TEXT NOT NULL,
    kind TEXT NOT NULL,
    status TEXT NOT NULL,
    limit_price REAL NOT NULL,
    shares REAL NOT NULL,
    usdc REAL NOT NULL,
    ttl_sec INTEGER NOT NULL,
    target_price REAL NOT NULL,
    slippage REAL,
    best_bid REAL,
    best_ask REAL,
    tick_size REAL,
    tick_source TEXT,
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS paper_positions (
    alias TEXT NOT NULL,
    token_id TEXT NOT NULL,
    condition_id TEXT NOT NULL,
    outcome TEXT NOT NULL DEFAULT '',
    shares REAL NOT NULL,
    cost_usdc REAL NOT NULL,
    PRIMARY KEY (alias, token_id)
);

CREATE TABLE IF NOT EXISTS redeem_reminders (
    id INTEGER PRIMARY KEY,
    alias TEXT NOT NULL,
    condition_id TEXT NOT NULL,
    token_id TEXT NOT NULL,
    timestamp INTEGER NOT NULL,
    transaction_hash TEXT NOT NULL,
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS wallet_status (
    alias TEXT PRIMARY KEY,
    paused INTEGER NOT NULL DEFAULT 0,
    pause_reason TEXT,
    week_pnl REAL,
    month_pnl REAL,
    all_pnl REAL,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS runtime_flags (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS live_orders (
    intent_id INTEGER PRIMARY KEY,
    order_id TEXT,
    status TEXT NOT NULL,
    token_id TEXT NOT NULL,
    alias TEXT NOT NULL,
    condition_id TEXT NOT NULL,
    side TEXT NOT NULL,
    limit_price REAL NOT NULL,
    shares REAL NOT NULL,
    usdc REAL NOT NULL,
    expire_at INTEGER NOT NULL,
    filled_shares REAL NOT NULL DEFAULT 0
);
"""


def _size_key(size: float) -> str:
    return f"{size:.8f}"


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, ddl: str) -> None:
    found = {str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})")}
    if column not in found:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")


class Ledger:
    """Stdlib sqlite store. The parent directory is created with the file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        _ensure_column(self._conn, "paper_positions", "realized_pnl", "REAL NOT NULL DEFAULT 0")
        _ensure_column(self._conn, "paper_positions", "bought_usdc", "REAL NOT NULL DEFAULT 0")
        _ensure_column(self._conn, "live_orders", "outcome", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(self._conn, "live_orders", "title", "TEXT NOT NULL DEFAULT ''")
        self._conn.commit()

    def close(self) -> None:
        self._conn.commit()
        self._conn.close()

    def record_event(self, event: ActivityEvent, *, created_at: int) -> bool:
        """Persist the idempotency key. Return False when this alias already stored it."""
        try:
            self._conn.execute(
                """
                INSERT INTO processed_events (
                    transaction_hash, token_id, timestamp, side, size_key, size,
                    alias, event_type, condition_id, outcome, price, usdc_size,
                    title, slug, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.transaction_hash,
                    event.token_id,
                    event.timestamp,
                    event.side,
                    _size_key(event.size),
                    event.size,
                    event.alias,
                    event.event_type,
                    event.condition_id,
                    event.outcome,
                    event.price,
                    event.usdc_size,
                    event.title,
                    event.slug,
                    created_at,
                ),
            )
            self._conn.commit()
        except sqlite3.IntegrityError:
            self._conn.rollback()
            return False
        return True

    def count_events(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS n FROM processed_events").fetchone()
        return int(row["n"])

    def add_signal(self, signal: Signal, *, created_at: int) -> None:
        self._write_signal_row(
            alias=signal.alias,
            condition_id=signal.condition_id,
            outcome=signal.outcome,
            side=signal.side,
            token_id=signal.token_id,
            timestamp=signal.timestamp,
            vwap=signal.vwap,
            window_usdc=signal.window_usdc,
            window_size=signal.window_size,
            status="emitted",
            skip_reason=None,
            created_at=created_at,
        )

    def add_skip(
        self,
        *,
        alias: str,
        condition_id: str,
        outcome: str,
        side: str,
        token_id: str,
        timestamp: int,
        reason: str,
        created_at: int,
    ) -> None:
        self._write_signal_row(
            alias=alias,
            condition_id=condition_id,
            outcome=outcome,
            side=side,
            token_id=token_id,
            timestamp=timestamp,
            vwap=None,
            window_usdc=None,
            window_size=None,
            status="skipped",
            skip_reason=reason,
            created_at=created_at,
        )

    def _write_signal_row(
        self,
        *,
        alias: str,
        condition_id: str,
        outcome: str,
        side: str,
        token_id: str,
        timestamp: int,
        vwap: float | None,
        window_usdc: float | None,
        window_size: float | None,
        status: str,
        skip_reason: str | None,
        created_at: int,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO signals (
                alias, condition_id, outcome, side, token_id, timestamp,
                vwap, window_usdc, window_size, status, skip_reason, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                alias,
                condition_id,
                outcome,
                side,
                token_id,
                timestamp,
                vwap,
                window_usdc,
                window_size,
                status,
                skip_reason,
                created_at,
            ),
        )
        self._conn.commit()

    def add_intent(self, intent: Intent, *, created_at: int) -> int:
        cursor = self._conn.execute(
            """
            INSERT INTO order_intents (
                alias, condition_id, token_id, side, kind, status, limit_price,
                shares, usdc, ttl_sec, target_price, slippage, best_bid, best_ask,
                tick_size, tick_source, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                intent.alias,
                intent.condition_id,
                intent.token_id,
                intent.side,
                intent.kind,
                intent.status,
                intent.limit_price,
                intent.shares,
                intent.usdc,
                intent.ttl_sec,
                intent.target_price,
                intent.slippage,
                intent.best_bid,
                intent.best_ask,
                intent.tick_size,
                intent.tick_source,
                created_at,
            ),
        )
        self._conn.commit()
        return int(cursor.lastrowid)

    def insert_live_order(
        self,
        *,
        intent_id: int,
        order_id: str | None,
        status: str,
        token_id: str,
        alias: str,
        condition_id: str,
        side: str,
        limit_price: float,
        shares: float,
        usdc: float,
        expire_at: int,
        outcome: str = "",
        title: str = "",
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO live_orders (
                intent_id, order_id, status, token_id, alias, condition_id, side,
                limit_price, shares, usdc, expire_at, filled_shares, outcome, title
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
            """,
            (
                intent_id,
                order_id,
                status,
                token_id,
                alias,
                condition_id,
                side,
                limit_price,
                shares,
                usdc,
                expire_at,
                outcome,
                title,
            ),
        )
        self._conn.commit()

    def has_open_live(self, alias: str, token_id: str, side: str) -> bool:
        row = self._conn.execute(
            """
            SELECT 1 FROM live_orders
            WHERE alias = ? AND token_id = ? AND side = ? AND status = 'submitted'
            LIMIT 1
            """,
            (alias, token_id, side),
        ).fetchone()
        return row is not None

    def open_live_orders(self) -> list[sqlite3.Row]:
        return list(
            self._conn.execute(
                """
                SELECT * FROM live_orders
                WHERE status = 'submitted'
                ORDER BY intent_id
                """
            )
        )

    def due_live_orders(self, now: int) -> list[sqlite3.Row]:
        return list(
            self._conn.execute(
                """
                SELECT * FROM live_orders
                WHERE status = 'submitted' AND expire_at <= ?
                ORDER BY intent_id
                """,
                (now,),
            )
        )

    def set_live_status(
        self,
        intent_id: int,
        status: str,
        *,
        filled_shares: float | None = None,
    ) -> None:
        if filled_shares is None:
            self._conn.execute(
                "UPDATE live_orders SET status = ? WHERE intent_id = ?",
                (status, intent_id),
            )
        else:
            self._conn.execute(
                "UPDATE live_orders SET status = ?, filled_shares = ? WHERE intent_id = ?",
                (status, filled_shares, intent_id),
            )
        self._conn.commit()

    def alias_exposure(self, alias: str) -> float:
        row = self._conn.execute(
            "SELECT COALESCE(SUM(cost_usdc), 0) FROM paper_positions "
            "WHERE alias = ? AND shares > 0", (alias,),
        ).fetchone()
        return float(row[0])

    def realized_total(self) -> float:
        row = self._conn.execute(
            "SELECT COALESCE(SUM(realized_pnl), 0) FROM paper_positions"
        ).fetchone()
        return float(row[0])

    def paper_orders(self) -> list[sqlite3.Row]:
        return list(self._conn.execute(
            "SELECT *, 0 AS filled_shares FROM order_intents WHERE status='paper_pending'"
        ))

    def finish_paper(self, intent_id: int, status: str) -> None:
        self._conn.execute(
            "UPDATE order_intents SET status=? WHERE id=? AND status='paper_pending'",
            (status, intent_id),
        )
        self._conn.commit()

    def list_intents(self) -> list[sqlite3.Row]:
        return list(self._conn.execute("SELECT * FROM order_intents ORDER BY id"))

    def set_position(
        self,
        alias: str,
        token_id: str,
        condition_id: str,
        outcome: str,
        shares: float,
        cost_usdc: float,
        realized_pnl: float = 0.0,
        bought_usdc: float = 0.0,
        *, paper_id: int | None = None,
        live_fill: tuple[int, float] | None = None,
    ) -> None:
        if live_fill is not None:
            intent_id, matched = live_fill
            self._conn.execute(
                "UPDATE live_orders SET filled_shares=? WHERE intent_id=?", (matched, intent_id),
            )
        if paper_id is not None:
            updated = self._conn.execute(
                "UPDATE order_intents SET status='paper_filled' "
                "WHERE id=? AND status='paper_pending'", (paper_id,),
            )
            if updated.rowcount != 1:
                self._conn.rollback()
                return
        self._conn.execute(
            """
            INSERT INTO paper_positions (
                alias, token_id, condition_id, outcome, shares, cost_usdc,
                realized_pnl, bought_usdc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(alias, token_id) DO UPDATE SET
                condition_id = excluded.condition_id,
                outcome = excluded.outcome,
                shares = excluded.shares,
                cost_usdc = excluded.cost_usdc,
                realized_pnl = excluded.realized_pnl,
                bought_usdc = excluded.bought_usdc
            """,
            (
                alias,
                token_id,
                condition_id,
                outcome,
                shares,
                cost_usdc,
                realized_pnl,
                bought_usdc,
            ),
        )
        self._conn.commit()

    def position_state(self, alias: str, token_id: str) -> tuple[float, float, float, float]:
        """Return ``(shares, cost_usdc, realized_pnl, bought_usdc)``."""
        row = self._conn.execute(
            """
            SELECT shares, cost_usdc, realized_pnl, bought_usdc
            FROM paper_positions WHERE alias = ? AND token_id = ?
            """,
            (alias, token_id),
        ).fetchone()
        if row is None:
            return 0.0, 0.0, 0.0, 0.0
        return (
            float(row["shares"] or 0),
            float(row["cost_usdc"] or 0),
            float(row["realized_pnl"] or 0),
            float(row["bought_usdc"] or 0),
        )

    def token_shares(self, alias: str, token_id: str) -> float:
        row = self._conn.execute(
            "SELECT shares FROM paper_positions WHERE alias = ? AND token_id = ?",
            (alias, token_id),
        ).fetchone()
        if row is None:
            return 0.0
        return float(row["shares"])

    def holds_condition(self, alias: str, condition_id: str) -> bool:
        row = self._conn.execute(
            """
            SELECT 1 FROM paper_positions
            WHERE alias = ? AND condition_id = ? AND shares > 0
            LIMIT 1
            """,
            (alias, condition_id),
        ).fetchone()
        return row is not None

    def capital_in_positions(self) -> float:
        row = self._conn.execute(
            "SELECT COALESCE(SUM(cost_usdc), 0) AS total FROM paper_positions WHERE shares > 0"
        ).fetchone()
        return float(row["total"])

    def market_exposure(self, alias: str, condition_id: str) -> float:
        row = self._conn.execute(
            """
            SELECT COALESCE(SUM(cost_usdc), 0) AS total FROM paper_positions
            WHERE alias = ? AND condition_id = ? AND shares > 0
            """,
            (alias, condition_id),
        ).fetchone()
        return float(row["total"])

    def add_redeem(
        self,
        *,
        alias: str,
        condition_id: str,
        token_id: str,
        timestamp: int,
        transaction_hash: str,
        created_at: int,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO redeem_reminders (
                alias, condition_id, token_id, timestamp, transaction_hash, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (alias, condition_id, token_id, timestamp, transaction_hash, created_at),
        )
        self._conn.commit()

    def count_redeems(self, *, alias: str | None = None, condition_id: str | None = None) -> int:
        clauses: list[str] = []
        params: list[Any] = []
        if alias is not None:
            clauses.append("alias = ?")
            params.append(alias)
        if condition_id is not None:
            clauses.append("condition_id = ?")
            params.append(condition_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        row = self._conn.execute(
            f"SELECT COUNT(*) AS n FROM redeem_reminders {where}",
            params,
        ).fetchone()
        return int(row["n"])

    def save_wallet_health(
        self,
        alias: str,
        *,
        paused: bool,
        reason: str | None,
        week_pnl: float,
        month_pnl: float,
        all_pnl: float,
        updated_at: int,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO wallet_status (
                alias, paused, pause_reason, week_pnl, month_pnl, all_pnl, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(alias) DO UPDATE SET
                paused = excluded.paused,
                pause_reason = excluded.pause_reason,
                week_pnl = excluded.week_pnl,
                month_pnl = excluded.month_pnl,
                all_pnl = excluded.all_pnl,
                updated_at = excluded.updated_at
            """,
            (alias, 1 if paused else 0, reason, week_pnl, month_pnl, all_pnl, updated_at),
        )
        self._conn.commit()

    def set_paused(self, alias: str, paused: bool, reason: str | None, updated_at: int) -> None:
        self.save_wallet_health(
            alias,
            paused=paused,
            reason=reason,
            week_pnl=0.0,
            month_pnl=0.0,
            all_pnl=0.0,
            updated_at=updated_at,
        )

    def is_paused(self, alias: str) -> bool:
        row = self._conn.execute(
            "SELECT paused FROM wallet_status WHERE alias = ?",
            (alias,),
        ).fetchone()
        return row is not None and int(row["paused"]) == 1

    def set_flag(self, key: str, value: str) -> None:
        self._conn.execute(
            """
            INSERT INTO runtime_flags (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, value),
        )
        self._conn.commit()

    def get_flag(self, key: str) -> str | None:
        row = self._conn.execute(
            "SELECT value FROM runtime_flags WHERE key = ?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        return str(row["value"])
