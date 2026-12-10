"""Non-blocking SQLite (WAL) persistence for btc5m-buyonly trade fills and window results.

Zero hot-path blocking: strategy callbacks enqueue lightweight tuples onto a bounded
queue drained in micro-batches by a single background writer thread using SQLite WAL
mode (concurrent reads without locks), with graceful drain + ``wal_checkpoint(TRUNCATE)``
on shutdown and ``runtime_state`` persistence for cross-restart HWM memory.
"""

from __future__ import annotations

import logging
import queue
import sqlite3
import threading
import time
import urllib.parse
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
_BJ_TZ = timezone(timedelta(hours=8))

_SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA busy_timeout = 5000;

CREATE TABLE IF NOT EXISTS fills (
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

CREATE INDEX IF NOT EXISTS idx_fills_mode_ts ON fills(mode, ts_utc);
CREATE INDEX IF NOT EXISTS idx_fills_cond ON fills(condition_id);
CREATE INDEX IF NOT EXISTS idx_fills_target ON fills(mode, symbol, interval_mins);

CREATE TABLE IF NOT EXISTS window_results (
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

CREATE INDEX IF NOT EXISTS idx_windows_mode_ts ON window_results(mode, settled_at_utc);
CREATE INDEX IF NOT EXISTS idx_windows_target ON window_results(mode, symbol, interval_mins);

CREATE TABLE IF NOT EXISTS capital_events (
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

CREATE INDEX IF NOT EXISTS idx_capital_mode_ts ON capital_events(mode, ts_utc);

CREATE TABLE IF NOT EXISTS runtime_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);
"""

_INSERT_FILL_SQL = """
INSERT INTO fills (
    ts_utc, ts_bj, mode, symbol, interval_mins, condition_id, order_id,
    outcome, side, intent, liquidity, qty, price, notional, fee,
    adverse_inflight, spot_mid
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

_INSERT_WINDOW_SQL = """
INSERT INTO window_results (
    settled_at_utc, settled_at_bj, mode, symbol, interval_mins, condition_id,
    winner, resolution_source, side_traded, spot_open, spot_close,
    up_shares, dn_shares, merged_shares, total_cost, total_fees,
    payout, net_pnl, cumulative_pnl, maker_fills, taker_fills, flips
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(mode, condition_id) DO UPDATE SET
    settled_at_utc = excluded.settled_at_utc,
    settled_at_bj = excluded.settled_at_bj,
    symbol = excluded.symbol,
    interval_mins = excluded.interval_mins,
    winner = excluded.winner,
    resolution_source = excluded.resolution_source,
    side_traded = excluded.side_traded,
    spot_open = excluded.spot_open,
    spot_close = excluded.spot_close,
    up_shares = excluded.up_shares,
    dn_shares = excluded.dn_shares,
    merged_shares = excluded.merged_shares,
    total_cost = excluded.total_cost,
    total_fees = excluded.total_fees,
    payout = excluded.payout,
    net_pnl = excluded.net_pnl,
    cumulative_pnl = excluded.cumulative_pnl,
    maker_fills = excluded.maker_fills,
    taker_fills = excluded.taker_fills,
    flips = excluded.flips
"""

_INSERT_CAPITAL_SQL = """
INSERT INTO capital_events (
    ts_utc, ts_bj, mode, symbol, interval_mins, condition_id, event_type, amount_usdc
) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
"""

_UPSERT_RUNTIME_STATE_SQL = """
INSERT INTO runtime_state (key, value, updated_at_utc)
VALUES (?, ?, ?)
ON CONFLICT(key) DO UPDATE SET
    value = excluded.value,
    updated_at_utc = excluded.updated_at_utc
"""


def _now_timestamps() -> tuple[str, str]:
    now_utc = datetime.now(UTC)
    now_bj = now_utc.astimezone(_BJ_TZ)
    return (now_utc.isoformat(), now_bj.strftime("%Y-%m-%d %H:%M:%S"))


def _sqlite_ro_uri(path: Path) -> str:
    """Build a URI-safe read-only SQLite connection string (handles ``#``, ``?``, spaces)."""
    quoted = urllib.parse.quote(str(path.resolve()), safe="/:")
    if not quoted.startswith("/"):
        quoted = f"/{quoted}"
    return f"file:{quoted}?mode=ro"


class TradeStore:
    """Thread-safe, non-blocking SQLite store for trade fills, window PnL, and runtime state."""

    def __init__(self, db_path: str | Path, *, max_queue: int = 1024) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._queue: queue.Queue[tuple[str, tuple[Any, ...]] | None] = queue.Queue(
            maxsize=max(16, max_queue)
        )
        self._stop_event = threading.Event()
        self._closed = False
        self._writes_committed = 0
        self._write_errors = 0

        # Initialize schema synchronously so readers can query immediately
        conn = sqlite3.connect(self._db_path, timeout=5.0)
        try:
            conn.executescript(_SCHEMA_SQL)
            conn.commit()
        finally:
            conn.close()

        self._thread = threading.Thread(
            target=self._writer_loop,
            name=f"btc5m-buyonly-sqlite-{self._db_path.stem}",
            daemon=True,
        )
        self._thread.start()

    @property
    def db_path(self) -> Path:
        return self._db_path

    @property
    def writes_committed(self) -> int:
        return self._writes_committed

    @property
    def write_errors(self) -> int:
        return self._write_errors

    def _enqueue(self, sql: str, params: tuple[Any, ...]) -> bool:
        if self._closed:
            return False
        try:
            self._queue.put_nowait((sql, params))
            return True
        except queue.Full:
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
    ) -> bool:
        """Non-blockingly enqueue a settled window PnL record (preserves row id on upsert)."""
        ts_utc, ts_bj = _now_timestamps()
        return self._enqueue(
            _INSERT_WINDOW_SQL,
            (
                ts_utc,
                ts_bj,
                mode.upper(),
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
            ),
        )

    def record_capital_event(
        self,
        *,
        mode: str,
        symbol: str,
        interval_mins: int,
        condition_id: str,
        event_type: str,
        amount_usdc: float,
    ) -> bool:
        """Non-blockingly enqueue a Merge or Redeem collateral recycling record."""
        ts_utc, ts_bj = _now_timestamps()
        return self._enqueue(
            _INSERT_CAPITAL_SQL,
            (
                ts_utc,
                ts_bj,
                mode.upper(),
                symbol.upper(),
                int(interval_mins),
                condition_id,
                event_type.upper(),
                round(amount_usdc, 6),
            ),
        )

    def save_runtime_state(self, key: str, value: Any) -> bool:
        """Non-blockingly enqueue a key/value update in ``runtime_state``."""
        ts_utc, _ = _now_timestamps()
        return self._enqueue(_UPSERT_RUNTIME_STATE_SQL, (str(key), str(value), ts_utc))

    def load_runtime_state(self, key: str, *, default: str | None = None) -> str | None:
        """Flush any pending writes and read ``key`` from ``runtime_state``."""
        if not self._closed:
            self.flush(timeout_sec=3.0)
        return self.query_runtime_state(self._db_path, key, default=default)

    @staticmethod
    def query_runtime_state(
        db_path: str | Path,
        key: str,
        *,
        default: str | None = None,
    ) -> str | None:
        """Read-only lookup of a single key in ``runtime_state``."""
        path = Path(db_path)
        if not path.exists():
            return default
        conn = sqlite3.connect(_sqlite_ro_uri(path), uri=True, timeout=5.0)
        try:
            row = conn.execute(
                "SELECT value FROM runtime_state WHERE key = ?",
                (str(key),),
            ).fetchone()
            return str(row[0]) if row is not None else default
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc).lower():
                return default
            raise
        finally:
            conn.close()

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

    def close(self, *, wait_sec: float = 5.0) -> None:
        """Drain queued writes, run ``PRAGMA wal_checkpoint(TRUNCATE)``, and stop writer."""
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        try:
            self._queue.put(None, timeout=min(1.0, max(0.2, wait_sec)))
        except queue.Full:
            pass
        self._thread.join(timeout=max(0.2, wait_sec))

    def _exec_with_retry(
        self,
        conn: sqlite3.Connection,
        sql: str,
        params: tuple[Any, ...],
    ) -> bool:
        for attempt in range(2):
            try:
                conn.execute(sql, params)
                return True
            except sqlite3.OperationalError as exc:
                err_msg = str(exc).lower()
                if attempt == 0 and ("locked" in err_msg or "busy" in err_msg):
                    time.sleep(0.05)
                    continue
                self._write_errors += 1
                logger.warning("SQLite write error (%s): %s", self._db_path, exc)
                return False
            except sqlite3.Error as exc:
                self._write_errors += 1
                logger.warning("SQLite write error (%s): %s", self._db_path, exc)
                return False
        return False

    def _commit_with_retry(self, conn: sqlite3.Connection, pending_count: int) -> bool:
        for attempt in range(2):
            try:
                conn.commit()
                self._writes_committed += pending_count
                return True
            except sqlite3.OperationalError as exc:
                err_msg = str(exc).lower()
                if attempt == 0 and ("locked" in err_msg or "busy" in err_msg):
                    time.sleep(0.05)
                    continue
                self._write_errors += pending_count
                logger.warning("SQLite commit error (%s): %s", self._db_path, exc)
                return False
            except sqlite3.Error as exc:
                self._write_errors += pending_count
                logger.warning("SQLite commit error (%s): %s", self._db_path, exc)
                return False
        return False

    def _writer_loop(self) -> None:
        conn = sqlite3.connect(self._db_path, timeout=5.0)
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            conn.execute("PRAGMA busy_timeout = 5000;")
            while True:
                try:
                    first = self._queue.get(timeout=0.5)
                except queue.Empty:
                    if self._stop_event.is_set():
                        break
                    continue

                batch: list[tuple[str, tuple[Any, ...]] | None] = [first]
                while len(batch) < 64:
                    try:
                        batch.append(self._queue.get_nowait())
                    except queue.Empty:
                        break

                flush_events: list[threading.Event] = []
                executed_count = 0
                saw_sentinel = False

                for item in batch:
                    if item is None:
                        saw_sentinel = True
                        continue
                    sql, params = item
                    if sql == "__FLUSH__":
                        flush_events.append(params[0])
                        continue
                    if self._exec_with_retry(conn, sql, params):
                        executed_count += 1

                if executed_count > 0 or flush_events:
                    self._commit_with_retry(conn, executed_count)

                for ev in flush_events:
                    ev.set()

                if saw_sentinel:
                    break
        finally:
            rem_executed = 0
            rem_flushes: list[threading.Event] = []
            while True:
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break
                if item is None:
                    continue
                sql, params = item
                if sql == "__FLUSH__":
                    rem_flushes.append(params[0])
                    continue
                if self._exec_with_retry(conn, sql, params):
                    rem_executed += 1

            self._commit_with_retry(conn, rem_executed)
            for ev in rem_flushes:
                ev.set()

            try:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            except sqlite3.Error as exc:
                logger.warning(
                    "SQLite wal_checkpoint(TRUNCATE) warning (%s): %s",
                    self._db_path,
                    exc,
                )
            conn.close()

    @staticmethod
    def query_target_stats(
        db_path: str | Path,
        *,
        mode: str,
        symbol: str,
        interval_mins: int,
    ) -> tuple[int, int, float]:
        """Return ``(wins, losses, cumulative_pnl)`` for one ``(mode, symbol, interval_mins)``.

        Counts at most 1 win or 1 loss per ``condition_id`` (``UNIQUE(mode, condition_id)``).
        """
        path = Path(db_path)
        if not path.exists():
            return (0, 0, 0.0)
        conn = sqlite3.connect(_sqlite_ro_uri(path), uri=True, timeout=5.0)
        try:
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
                (mode.upper(), symbol.strip().upper().removesuffix("USDT"), int(interval_mins)),
            ).fetchone()
            if not row:
                return (0, 0, 0.0)
            return (int(row[0]), int(row[1]), float(row[2]))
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

        conn = sqlite3.connect(_sqlite_ro_uri(path), uri=True, timeout=5.0)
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


__all__ = ["TradeStore"]
