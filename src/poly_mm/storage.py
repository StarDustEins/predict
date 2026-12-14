"""Non-blocking PostgreSQL/TimescaleDB persistence for poly-mm trade ledgers.

NautilusTrader 2.0 provides in-memory/Redis cache and Feather/Parquet stream
replay, not a queryable relational ledger of binary-option window PnL and
Relayer capital recycling. ``TradeStore`` fills that gap with zero hot-path
blocking: strategy callbacks enqueue lightweight tuples onto a bounded queue
drained by a single background writer thread that batches consecutive
same-statement rows into ``executemany`` calls, one transaction per batch.

The schema lives in :mod:`poly_mm.db` (single source of truth, idempotent
``ensure_schema``). ``market_tape`` is a TimescaleDB hypertable partitioned
on a ``ts TIMESTAMPTZ`` column derived from ``ts_ms``; every other table is
plain PostgreSQL. All failure modes degrade to counted drops — writer-thread
errors are recorded in ``write_errors``/``tape_dropped`` and never propagate
into calling (trading) threads.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import dict_row

from poly_mm import db

logger = logging.getLogger(__name__)
_BJ_TZ = timezone(timedelta(hours=8))

# Binance TWAP grades the same signal the strategy just traded. It is not the
# Polymarket contract. Decision metrics (Telegram headline, paper recovery)
# must not treat it as a confirmed result.
PROVISIONAL_RESOLUTION_SOURCE = "twap_close"


def _resolution_source_clause(
    *,
    exclude_provisional: bool = False,
    only_provisional: bool = False,
) -> str:
    if exclude_provisional and only_provisional:
        raise ValueError("exclude_provisional and only_provisional are mutually exclusive")
    if exclude_provisional:
        return f" AND resolution_source <> '{PROVISIONAL_RESOLUTION_SOURCE}'"
    if only_provisional:
        return f" AND resolution_source = '{PROVISIONAL_RESOLUTION_SOURCE}'"
    return ""

_INSERT_FILL_SQL = """
INSERT INTO fills (
    ts_utc, ts_bj, mode, strategy_id, symbol, interval_mins, condition_id, order_id,
    outcome, side, intent, liquidity, qty, price, notional, fee,
    adverse_inflight, spot_mid, config_fingerprint, sub_mode,
    signal_ask, limit_price, slippage_cents, submit_to_fill_ms,
    book_age_ms, spot_lag_ms, entry_regime, exec_channel
) VALUES (
    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
)
"""

_INSERT_WINDOW_SQL = """
INSERT INTO window_results (
    settled_at_utc, settled_at_bj, mode, strategy_id, symbol, interval_mins, condition_id,
    winner, resolution_source, side_traded, spot_open, spot_close,
    up_shares, dn_shares, merged_shares, total_cost, total_fees,
    payout, net_pnl, cumulative_pnl, maker_fills, taker_fills, flips,
    config_fingerprint, sub_mode
) VALUES (
    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
)
ON CONFLICT (mode, strategy_id, condition_id) DO UPDATE SET
    settled_at_utc = EXCLUDED.settled_at_utc,
    settled_at_bj = EXCLUDED.settled_at_bj,
    symbol = EXCLUDED.symbol,
    interval_mins = EXCLUDED.interval_mins,
    winner = EXCLUDED.winner,
    resolution_source = EXCLUDED.resolution_source,
    side_traded = EXCLUDED.side_traded,
    spot_open = EXCLUDED.spot_open,
    spot_close = EXCLUDED.spot_close,
    up_shares = EXCLUDED.up_shares,
    dn_shares = EXCLUDED.dn_shares,
    merged_shares = EXCLUDED.merged_shares,
    total_cost = EXCLUDED.total_cost,
    total_fees = EXCLUDED.total_fees,
    payout = EXCLUDED.payout,
    net_pnl = EXCLUDED.net_pnl,
    cumulative_pnl = EXCLUDED.cumulative_pnl,
    maker_fills = EXCLUDED.maker_fills,
    taker_fills = EXCLUDED.taker_fills,
    flips = EXCLUDED.flips,
    config_fingerprint = EXCLUDED.config_fingerprint,
    sub_mode = EXCLUDED.sub_mode
"""

_INSERT_CAPITAL_SQL = """
INSERT INTO capital_events (
    ts_utc, ts_bj, mode, strategy_id, symbol, interval_mins, condition_id, event_type, amount_usdc
) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
"""

# ``ts`` (TIMESTAMPTZ hypertable partition column) is derived from ts_ms and
# passed as the first parameter.
_INSERT_TAPE_SQL = """
INSERT INTO market_tape (
    ts, ts_ms, ts_bj, strategy_id, symbol, interval_mins, condition_id, window_start_sec,
    window_end_sec, t_rel, btc_mid, eth_mid, spot_open, up_bid, up_ask, dn_bid, dn_ask,
    up_bid_sz, up_ask_sz, dn_bid_sz, dn_ask_sz,
    sigma_1m_bps, p_fair_up, session, eth_ready, btc_ret_60s_bps, eth_ret_60s_bps,
    eth_rel_up_bps, phase, up_shares, dn_shares
) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
          %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""

_INSERT_ORDER_EVENT_SQL = """
INSERT INTO order_events (
    ts_ms, ts_bj, strategy_id, symbol, interval_mins, condition_id, order_id, event_type,
    outcome, intent, price, qty, reason, latency_ms, adverse_inflight,
    btc_mid, eth_mid, up_bid, up_ask, dn_bid, dn_ask, p_fair_up,
    sigma_1m_bps, session, eth_rel_bps
) VALUES (
    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
)
"""

_INSERT_INTEL_SNAPSHOT_SQL = """
INSERT INTO intel_snapshots (
    ts_ms, ts_bj, symbol, spot_close, perp_close, coinbase_close,
    spot_rv_60m_bps, btc_ret_5m_bps, spot_ofi_5m, spot_ofi_15m, spot_ofi_1h,
    perp_ofi_5m, perp_ofi_15m, perp_spot_basis_bps, dbasis_5m_bps,
    dvol_pct, dvol_1m_bps, iv_rv60_ratio, coinbase_prem_bps, cb_prem_z_4h
) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""

_COLD_TAPE_TABLE_BODY_SQL = """
    source_id BIGINT PRIMARY KEY,
    ts TIMESTAMPTZ NOT NULL,
    ts_ms BIGINT NOT NULL,
    ts_bj TEXT NOT NULL,
    strategy_id TEXT NOT NULL DEFAULT '',
    symbol TEXT NOT NULL,
    interval_mins INTEGER NOT NULL,
    condition_id TEXT NOT NULL,
    window_start_sec BIGINT NOT NULL,
    window_end_sec BIGINT NOT NULL,
    t_rel DOUBLE PRECISION NOT NULL,
    btc_mid DOUBLE PRECISION,
    eth_mid DOUBLE PRECISION,
    spot_open DOUBLE PRECISION,
    up_bid DOUBLE PRECISION,
    up_ask DOUBLE PRECISION,
    dn_bid DOUBLE PRECISION,
    dn_ask DOUBLE PRECISION,
    up_bid_sz DOUBLE PRECISION,
    up_ask_sz DOUBLE PRECISION,
    dn_bid_sz DOUBLE PRECISION,
    dn_ask_sz DOUBLE PRECISION,
    sigma_1m_bps DOUBLE PRECISION,
    p_fair_up DOUBLE PRECISION,
    session TEXT,
    eth_ready INTEGER NOT NULL DEFAULT 0,
    btc_ret_60s_bps DOUBLE PRECISION,
    eth_ret_60s_bps DOUBLE PRECISION,
    eth_rel_up_bps DOUBLE PRECISION,
    phase TEXT,
    up_shares DOUBLE PRECISION NOT NULL DEFAULT 0,
    dn_shares DOUBLE PRECISION NOT NULL DEFAULT 0
"""

_COLD_ORDER_EVENTS_TABLE_BODY_SQL = """
    source_id BIGINT PRIMARY KEY,
    ts_ms BIGINT NOT NULL,
    ts_bj TEXT NOT NULL,
    strategy_id TEXT NOT NULL DEFAULT '',
    symbol TEXT NOT NULL,
    interval_mins INTEGER NOT NULL,
    condition_id TEXT NOT NULL,
    order_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    outcome TEXT,
    intent TEXT,
    price DOUBLE PRECISION,
    qty DOUBLE PRECISION,
    reason TEXT,
    latency_ms DOUBLE PRECISION,
    adverse_inflight INTEGER NOT NULL DEFAULT 0,
    btc_mid DOUBLE PRECISION,
    eth_mid DOUBLE PRECISION,
    up_bid DOUBLE PRECISION,
    up_ask DOUBLE PRECISION,
    dn_bid DOUBLE PRECISION,
    dn_ask DOUBLE PRECISION,
    p_fair_up DOUBLE PRECISION,
    sigma_1m_bps DOUBLE PRECISION,
    session TEXT,
    eth_rel_bps DOUBLE PRECISION
"""

_COLD_SCHEMA_SQL = f"""
CREATE TABLE IF NOT EXISTS market_tape_cold ({_COLD_TAPE_TABLE_BODY_SQL});
CREATE TABLE IF NOT EXISTS order_events_cold ({_COLD_ORDER_EVENTS_TABLE_BODY_SQL});
"""

_TAPE_COLUMNS: tuple[str, ...] = (
    "ts_ms",
    "ts_bj",
    "strategy_id",
    "symbol",
    "interval_mins",
    "condition_id",
    "window_start_sec",
    "window_end_sec",
    "t_rel",
    "btc_mid",
    "eth_mid",
    "spot_open",
    "up_bid",
    "up_ask",
    "dn_bid",
    "dn_ask",
    "up_bid_sz",
    "up_ask_sz",
    "dn_bid_sz",
    "dn_ask_sz",
    "sigma_1m_bps",
    "p_fair_up",
    "session",
    "eth_ready",
    "btc_ret_60s_bps",
    "eth_ret_60s_bps",
    "eth_rel_up_bps",
    "phase",
    "up_shares",
    "dn_shares",
)

_ORDER_EVENT_COLUMNS: tuple[str, ...] = (
    "ts_ms",
    "ts_bj",
    "strategy_id",
    "symbol",
    "interval_mins",
    "condition_id",
    "order_id",
    "event_type",
    "outcome",
    "intent",
    "price",
    "qty",
    "reason",
    "latency_ms",
    "adverse_inflight",
    "btc_mid",
    "eth_mid",
    "up_bid",
    "up_ask",
    "dn_bid",
    "dn_ask",
    "p_fair_up",
    "sigma_1m_bps",
    "session",
    "eth_rel_bps",
)

_MAX_DRAIN_BATCH = 64
_CONNECT_BACKOFF_SEC = 1.0


def _now_timestamps() -> tuple[str, str]:
    now_utc = datetime.now(UTC)
    now_bj = now_utc.astimezone(_BJ_TZ)
    return (now_utc.isoformat(), now_bj.strftime("%Y-%m-%d %H:%M:%S"))


def _bj_ts_from_ms(ts_ms: int) -> str:
    safe_ms = max(0, int(ts_ms))
    return datetime.fromtimestamp(safe_ms / 1000.0, _BJ_TZ).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def _dt_from_ms(ts_ms: int) -> datetime:
    return datetime.fromtimestamp(max(0, int(ts_ms)) / 1000.0, UTC)


def _opt_round(val: float | None, digits: int) -> float | None:
    return round(float(val), digits) if val is not None else None


def _redacted_dsn(dsn: str | None) -> str:
    if not dsn:
        return "<default>"
    if "://" not in dsn:
        return dsn
    scheme, rest = dsn.split("://", 1)
    if "@" not in rest:
        return f"{scheme}://{rest}"
    creds, host = rest.split("@", 1)
    user = creds.split(":", 1)[0]
    return f"{scheme}://{user}:***@{host}"


def _try_connect(dsn: str | None) -> psycopg.Connection | None:
    """Open a read connection, returning None (logged) when PG is unreachable.

    Phase-1 defect fix: the schema is ensured on the read connection so a
    fresh/empty database behaves like a missing SQLite file did (reads
    return empty results instead of raising ``UndefinedTable``). The ensure
    runs at most once per process per DSN (see :func:`db.ensure_schema_once`)
    because the DDL batch takes ACCESS EXCLUSIVE locks and must never run on
    every hot read.
    """
    resolved = db.resolve_dsn(dsn)
    try:
        conn = db.connect(resolved)
    except psycopg.Error as exc:
        logger.warning("PG connect failed (%s): %s", _redacted_dsn(resolved), exc)
        return None
    try:
        db.ensure_schema_once(resolved, conn)
    except psycopg.Error as exc:
        logger.warning("PG ensure_schema failed (%s): %s", _redacted_dsn(resolved), exc)
        conn.close()
        return None
    return conn


class TradeStore:
    """Thread-safe, non-blocking PostgreSQL store for trade fills and window PnL results."""

    def __init__(self, dsn: str | None = None, *, max_queue: int = 4096) -> None:
        self._dsn = db.resolve_dsn(dsn)
        self._queue: queue.Queue[tuple[str, tuple[Any, ...]] | None] = queue.Queue(
            maxsize=max(16, max_queue)
        )
        self._stop_event = threading.Event()
        self._closed = False
        self._writes_committed = 0
        self._write_errors = 0
        self._tape_dropped = 0

        # Ensure schema synchronously (best effort) so readers can query immediately.
        try:
            with db.connect(self._dsn) as conn:
                db.ensure_schema(conn)
        except psycopg.Error as exc:
            logger.warning(
                "TradeStore schema init deferred (%s): %s",
                _redacted_dsn(self._dsn),
                exc,
            )

        self._thread = threading.Thread(
            target=self._writer_loop,
            name="poly-mm-pg-writer",
            daemon=True,
        )
        self._thread.start()

    @property
    def dsn(self) -> str:
        return self._dsn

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
            logger.warning("TradeStore queue full; dropping write to %s", self._dsn)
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
        signal_ask: float | None = None,
        limit_price: float | None = None,
        slippage_cents: float | None = None,
        submit_to_fill_ms: float | None = None,
        book_age_ms: float | None = None,
        spot_lag_ms: float | None = None,
        entry_regime: str = "",
        exec_channel: str = "",
    ) -> bool:
        """Non-blockingly enqueue a single order fill record."""
        ts_utc, ts_bj = _now_timestamps()
        notional = round(qty * price + fee, 6)
        eff_slippage = slippage_cents
        if eff_slippage is None and signal_ask is not None:
            eff_slippage = round((float(price) - float(signal_ask)) * 100.0, 4)
        elif eff_slippage is not None:
            eff_slippage = round(float(eff_slippage), 4)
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
                _opt_round(signal_ask, 6),
                _opt_round(limit_price, 6),
                eff_slippage,
                _opt_round(submit_to_fill_ms, 3),
                _opt_round(book_age_ms, 3),
                _opt_round(spot_lag_ms, 3),
                str(entry_regime or "").strip(),
                str(exec_channel or "").strip().upper(),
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
        dsn: str | None = None,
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
        conn = _try_connect(dsn)
        if conn is None:
            return None
        sid = str(strategy_id or "").strip()
        cid = str(condition_id or "").strip()
        mode_u = str(mode or "LIVE").upper()
        if winner not in ("Up", "Down"):
            conn.close()
            return None
        try:
            with conn.transaction():
                row = conn.execute(
                    """
                    SELECT id, winner, resolution_source, up_shares, dn_shares,
                           merged_shares, total_cost, payout, net_pnl
                    FROM window_results
                    WHERE mode = %s AND strategy_id = %s AND condition_id = %s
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
                        SET winner = %s, resolution_source = %s, payout = %s, net_pnl = %s
                        WHERE id = %s
                        """,
                        (winner, resolution_source, new_payout, new_net_pnl, int(row_id)),
                    )
                if changed:
                    all_rows = conn.execute(
                        """
                        SELECT id, net_pnl
                        FROM window_results
                        WHERE mode = %s AND strategy_id = %s
                        ORDER BY id ASC
                        """,
                        (mode_u, sid),
                    ).fetchall()
                    running = 0.0
                    updates: list[tuple[float, int]] = []
                    for rid, npnl in all_rows:
                        running += float(npnl)
                        updates.append((round(running, 6), int(rid)))
                    with conn.cursor() as cur:
                        cur.executemany(
                            "UPDATE window_results SET cumulative_pnl = %s WHERE id = %s",
                            updates,
                        )
            return {
                "changed": changed,
                "row_id": int(row_id),
                "old_winner": str(old_winner),
                "new_winner": winner,
                "old_source": str(old_source),
                "new_source": resolution_source,
                "total_cost": float(total_cost),
                "old_payout": float(old_payout),
                "new_payout": new_payout,
                "old_net_pnl": float(old_net_pnl),
                "new_net_pnl": new_net_pnl,
                "delta_pnl": new_net_pnl - float(old_net_pnl),
            }
        finally:
            conn.close()

    @staticmethod
    def query_provisional_condition_ids(
        dsn: str | Path,
        *,
        min_age_sec: float = 90.0,
        limit: int = 20,
    ) -> list[str]:
        """Return distinct condition_ids still graded as provisional ``twap_close``.

        Prioritizes traded windows (``total_cost > 0``) and newest settled windows first,
        ignoring windows settled more recently than ``min_age_sec`` so Polymarket has time
        to finalize on-chain resolution.
        """
        conn = _try_connect(dsn)
        if conn is None:
            return []
        cutoff_iso = (
            datetime.now(UTC) - timedelta(seconds=max(0.0, float(min_age_sec)))
        ).isoformat()
        try:
            rows = conn.execute(
                """
                SELECT condition_id
                FROM window_results
                WHERE resolution_source = %s
                  AND settled_at_utc <= %s
                GROUP BY condition_id
                ORDER BY
                  MAX(CASE WHEN total_cost > 0 THEN 1 ELSE 0 END) DESC,
                  MAX(settled_at_utc) DESC
                LIMIT %s
                """,
                (PROVISIONAL_RESOLUTION_SOURCE, cutoff_iso, max(1, int(limit))),
            ).fetchall()
            return [str(r[0]) for r in rows if r and r[0]]
        finally:
            conn.close()

    @staticmethod
    def query_provisional_rows_for_condition(
        dsn: str | Path,
        condition_id: str,
    ) -> list[tuple[str, str]]:
        """Return distinct ``(mode, strategy_id)`` still graded ``twap_close`` for one market."""
        conn = _try_connect(dsn)
        if conn is None:
            return []
        try:
            rows = conn.execute(
                """
                SELECT DISTINCT mode, strategy_id
                FROM window_results
                WHERE resolution_source = %s AND condition_id = %s
                """,
                (PROVISIONAL_RESOLUTION_SOURCE, str(condition_id)),
            ).fetchall()
            return [(str(r[0]), str(r[1])) for r in rows]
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
                _dt_from_ms(ts_i),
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
        """Wait until all currently enqueued writes are committed to PostgreSQL."""
        if self._closed:
            return
        done = threading.Event()
        try:
            self._queue.put(("__FLUSH__", (done,)), timeout=max(0.2, timeout_sec))
        except queue.Full:
            return
        done.wait(timeout=max(0.2, timeout_sec))

    def close(self, *, wait_sec: float = 3.0) -> None:
        """Drain queued writes and stop the background PostgreSQL writer cleanly."""
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        try:
            self._queue.put(None, timeout=0.5)
        except queue.Full:
            pass
        self._thread.join(timeout=max(0.2, wait_sec))

    # -- background writer ----------------------------------------------------

    def _open_writer_conn(self) -> psycopg.Connection:
        # Ensure the schema on a dedicated autocommit connection: DDL must not
        # run inside the writer's explicit transaction — one tolerated error
        # (e.g. hypertable creation on a restricted search_path) would abort
        # the transaction and silently roll back the entire batch on commit.
        try:
            with db.connect(self._dsn) as ensure_conn:
                db.ensure_schema_once(self._dsn, ensure_conn)
        except psycopg.Error as exc:
            logger.warning(
                "PG writer schema ensure failed (%s): %s",
                _redacted_dsn(self._dsn),
                exc,
            )
        conn = psycopg.connect(
            self._dsn,
            autocommit=False,
            keepalives=1,
            connect_timeout=5,
        )
        return conn

    @staticmethod
    def _write_batch(
        conn: psycopg.Connection, groups: list[tuple[str, list[tuple[Any, ...]]]]
    ) -> int:
        """Write one drain-batch: one transaction, grouped executemany per statement."""
        committed = 0
        with conn.cursor() as cur:
            for sql, rows in groups:
                cur.executemany(sql, rows)
                committed += len(rows)
        conn.commit()
        return committed

    def _writer_loop(self) -> None:
        conn: psycopg.Connection | None = None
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
                while len(batch) < _MAX_DRAIN_BATCH:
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
            groups: list[tuple[str, list[tuple[Any, ...]]]] = []
            for sql, params in batch:
                if sql == "__FLUSH__":
                    flush_events.append(params[0])
                    continue
                if groups and groups[-1][0] == sql:
                    groups[-1][1].append(params)
                else:
                    groups.append((sql, [params]))

            if groups:
                if conn is None or conn.closed:
                    conn = None
                    try:
                        conn = self._open_writer_conn()
                    except psycopg.Error as exc:
                        logger.warning(
                            "PG writer connect failed (%s): %s",
                            _redacted_dsn(self._dsn),
                            exc,
                        )
                        self._write_errors += sum(len(rows) for _, rows in groups)
                        time.sleep(_CONNECT_BACKOFF_SEC)
                if conn is not None:
                    committed = 0
                    try:
                        committed = self._write_batch(conn, groups)
                    except psycopg.Error as exc:
                        logger.warning("PG batch write error: %s", exc)
                        try:
                            conn.close()
                        except psycopg.Error:  # noqa: BLE001, S110 - best effort
                            pass
                        conn = None
                        try:
                            conn = self._open_writer_conn()
                            committed = self._write_batch(conn, groups)
                        except psycopg.Error as retry_exc:
                            logger.warning(
                                "PG batch retry failed; dropping %d rows: %s",
                                sum(len(rows) for _, rows in groups),
                                retry_exc,
                            )
                            self._write_errors += sum(len(rows) for _, rows in groups)
                            try:
                                if conn is not None:
                                    conn.close()
                            except psycopg.Error:  # noqa: BLE001, S110
                                pass
                            conn = None
                    self._writes_committed += committed
            for evt in flush_events:
                evt.set()
            if stop_after_batch:
                break

        if conn is not None:
            try:
                conn.close()
            except psycopg.Error:  # noqa: BLE001, S110 - best effort cleanup
                pass

    # ------------------------------------------------------------------
    # Read-only static queries
    # ------------------------------------------------------------------

    @staticmethod
    def query_target_stats(
        dsn: str | None = None,
        *,
        mode: str = "LIVE",
        symbol: str,
        interval_mins: int,
        strategy_id: str | None = None,
        fallback_legacy_unlabeled: bool = False,
        since_utc: str | None = None,
        exclude_provisional: bool = False,
        only_provisional: bool = False,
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
        mode_u = mode.upper()
        sym_u = symbol.strip().upper().removesuffix("USDT")
        int_m = int(interval_mins)
        sid = strategy_id.strip() if strategy_id is not None else ""
        source_clause = _resolution_source_clause(
            exclude_provisional=exclude_provisional,
            only_provisional=only_provisional,
        )

        conn = _try_connect(dsn)
        if conn is None:
            return (0, 0, 0.0)
        try:
            if sid:
                since_clause = " AND settled_at_utc >= %s" if since_utc else ""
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
                    WHERE mode = %s AND symbol = %s AND interval_mins = %s AND strategy_id = %s
                    {since_clause}{source_clause}
                    """,
                    params_q,
                ).fetchone()
                if row and int(row[0]) > 0:
                    return (int(row[1]), int(row[2]), float(row[3]))
                if not fallback_legacy_unlabeled:
                    return (0, 0, 0.0)
                legacy_row = conn.execute(
                    f"""
                    SELECT
                        COALESCE(SUM(CASE WHEN total_cost > 0 AND net_pnl > 1e-6
                                          THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(CASE WHEN total_cost > 0 AND net_pnl < -1e-6
                                          THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(net_pnl), 0.0)
                    FROM window_results
                    WHERE mode = %s AND symbol = %s AND interval_mins = %s AND strategy_id = ''
                    {source_clause}
                    """,
                    (mode_u, sym_u, int_m),
                ).fetchone()
                if not legacy_row:
                    return (0, 0, 0.0)
                return (int(legacy_row[0]), int(legacy_row[1]), float(legacy_row[2]))

            row = conn.execute(
                f"""
                SELECT
                    COALESCE(SUM(CASE WHEN total_cost > 0 AND net_pnl > 1e-6
                                      THEN 1 ELSE 0 END), 0),
                    COALESCE(SUM(CASE WHEN total_cost > 0 AND net_pnl < -1e-6
                                      THEN 1 ELSE 0 END), 0),
                    COALESCE(SUM(net_pnl), 0.0)
                FROM window_results
                WHERE mode = %s AND symbol = %s AND interval_mins = %s
                {source_clause}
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
        dsn: str | None = None,
        *,
        mode: str = "PAPER",
        symbol: str,
        interval_mins: int,
        strategy_id: str | None = None,
        since_utc: str | None = None,
        exclude_provisional: bool = False,
        only_provisional: bool = False,
    ) -> float:
        """Return cumulative ``SUM(total_cost)`` matching :meth:`query_target_stats` scope."""
        mode_u = mode.upper()
        sym_u = symbol.strip().upper().removesuffix("USDT")
        int_m = int(interval_mins)
        sid = strategy_id.strip() if strategy_id is not None else ""
        source_clause = _resolution_source_clause(
            exclude_provisional=exclude_provisional,
            only_provisional=only_provisional,
        )
        conn = _try_connect(dsn)
        if conn is None:
            return 0.0
        try:
            if sid:
                since_clause = " AND settled_at_utc >= %s" if since_utc else ""
                params_q: tuple[Any, ...] = (
                    (mode_u, sym_u, int_m, sid, since_utc)
                    if since_utc
                    else (mode_u, sym_u, int_m, sid)
                )
                row = conn.execute(
                    f"""
                    SELECT COALESCE(SUM(total_cost), 0.0)
                    FROM window_results
                    WHERE mode = %s AND symbol = %s AND interval_mins = %s AND strategy_id = %s
                    {since_clause}{source_clause}
                    """,
                    params_q,
                ).fetchone()
                return float(row[0]) if row and row[0] is not None else 0.0
            row = conn.execute(
                f"""
                SELECT COALESCE(SUM(total_cost), 0.0)
                FROM window_results
                WHERE mode = %s AND symbol = %s AND interval_mins = %s
                {source_clause}
                """,
                (mode_u, sym_u, int_m),
            ).fetchone()
            return float(row[0]) if row and row[0] is not None else 0.0
        finally:
            conn.close()

    @staticmethod
    def query_all_strategy_stats(
        dsn: str | None = None,
        *,
        mode: str = "LIVE",
    ) -> list[dict[str, Any]]:
        """Aggregate ``window_results`` grouped by ``(strategy_id, symbol, interval_mins)``."""
        conn = _try_connect(dsn)
        if conn is None:
            return []
        try:
            mode_u = mode.upper() if mode else ""
            where = "WHERE mode = %s" if mode_u else ""
            args: tuple[Any, ...] = (mode_u,) if mode_u else ()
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
            return [
                {
                    "strategy_id": str(r[0]),
                    "symbol": str(r[1]),
                    "interval_mins": int(r[2]),
                    "wins": int(r[3]),
                    "losses": int(r[4]),
                    "windows": int(r[5]),
                    "net_pnl": float(r[6]),
                    "total_cost": float(r[7]),
                    "merged_shares": float(r[8]),
                }
                for r in conn.execute(sql, args).fetchall()
            ]
        finally:
            conn.close()

    @staticmethod
    def query_summary(
        dsn: str | None = None,
        *,
        mode: str | None = None,
        symbol: str | None = None,
    ) -> dict[str, Any]:
        """Read-only summary query safe to call while a live/paper writer is active."""
        conn = _try_connect(dsn)
        if conn is None:
            return {"exists": False}
        try:
            conn.row_factory = dict_row
            clauses: list[str] = []
            args_list: list[Any] = []
            if mode:
                clauses.append("mode = %s")
                args_list.append(mode.upper())
            if symbol:
                clauses.append("symbol = %s")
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
                    **wr,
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

    @staticmethod
    def query_execution_diagnostics(
        dsn: str | None = None,
        *,
        strategy_id: str | None = None,
        mode: str | None = None,
        since_hours: float | None = None,
    ) -> list[dict[str, Any]]:
        """Aggregate fills & window outcomes by ``(mode, strategy_id, exec_channel)``.

        Separates execution-mechanism telemetry (submit-to-fill latency, slippage,
        book freshness, Binance spot lag, adverse-inflight count) from strategy
        alpha outcomes (windows, win rate, cost, net PnL, ROI, per-regime split).
        """
        conn = _try_connect(dsn)
        if conn is None:
            return []
        try:
            conn.row_factory = dict_row
            sid = strategy_id.strip() if strategy_id is not None else ""
            mode_u = mode.strip().upper() if mode is not None else ""
            if mode_u == "ALL":
                mode_u = ""
            cutoff_utc: str | None = None
            if since_hours is not None:
                cutoff_utc = (
                    datetime.now(UTC) - timedelta(hours=max(0.0, float(since_hours)))
                ).isoformat()

            fill_clauses: list[str] = []
            fill_args: list[Any] = []
            win_clauses: list[str] = []
            win_args: list[Any] = []

            if mode_u:
                fill_clauses.append("mode = %s")
                fill_args.append(mode_u)
                win_clauses.append("mode = %s")
                win_args.append(mode_u)
            if sid:
                fill_clauses.append("strategy_id = %s")
                fill_args.append(sid)
                win_clauses.append("strategy_id = %s")
                win_args.append(sid)
            if cutoff_utc is not None:
                fill_clauses.append("ts_utc >= %s")
                fill_args.append(cutoff_utc)
                win_clauses.append("settled_at_utc >= %s")
                win_args.append(cutoff_utc)

            fill_where = f"WHERE {' AND '.join(fill_clauses)}" if fill_clauses else ""
            win_where = f"WHERE {' AND '.join(win_clauses)}" if win_clauses else ""

            mech_rows = conn.execute(
                f"""
                SELECT
                    mode,
                    strategy_id,
                    exec_channel,
                    COUNT(*) AS fills_count,
                    AVG(submit_to_fill_ms) AS avg_submit_to_fill_ms,
                    PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY submit_to_fill_ms)
                        AS p95_submit_to_fill_ms,
                    AVG(slippage_cents) AS avg_slippage_cents,
                    PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY slippage_cents)
                        AS p95_slippage_cents,
                    AVG(book_age_ms) AS avg_book_age_ms,
                    AVG(spot_lag_ms) AS avg_spot_lag_ms,
                    COALESCE(SUM(CASE WHEN adverse_inflight <> 0 THEN 1 ELSE 0 END), 0)
                        AS adverse_inflight_count,
                    ARRAY_AGG(DISTINCT condition_id) AS condition_ids
                FROM fills
                {fill_where}
                GROUP BY mode, strategy_id, exec_channel
                ORDER BY mode ASC, strategy_id ASC, exec_channel ASC
                """,
                tuple(fill_args),
            ).fetchall()

            if not mech_rows:
                return []

            regime_rows = conn.execute(
                f"""
                SELECT
                    mode,
                    strategy_id,
                    exec_channel,
                    entry_regime,
                    COUNT(*) AS fills_count,
                    AVG(slippage_cents) AS avg_slippage_cents,
                    AVG(submit_to_fill_ms) AS avg_submit_to_fill_ms,
                    COALESCE(SUM(CASE WHEN adverse_inflight <> 0 THEN 1 ELSE 0 END), 0)
                        AS adverse_inflight_count
                FROM fills
                {fill_where}
                GROUP BY mode, strategy_id, exec_channel, entry_regime
                ORDER BY mode ASC, strategy_id ASC, exec_channel ASC, entry_regime ASC
                """,
                tuple(fill_args),
            ).fetchall()

            by_regime_index: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = {}
            for rr in regime_rows:
                g_key = (
                    str(rr["mode"]),
                    str(rr["strategy_id"] or ""),
                    str(rr["exec_channel"] or ""),
                )
                regime_key = str(rr["entry_regime"] or "")
                by_regime_index.setdefault(g_key, {})[regime_key] = {
                    "fills_count": int(rr["fills_count"] or 0),
                    "avg_slippage_cents": _opt_round(rr["avg_slippage_cents"], 4),
                    "avg_submit_to_fill_ms": _opt_round(rr["avg_submit_to_fill_ms"], 3),
                    "adverse_inflight_count": int(rr["adverse_inflight_count"] or 0),
                }

            win_rows = conn.execute(
                f"""
                SELECT mode, strategy_id, condition_id, total_cost, net_pnl
                FROM window_results
                {win_where}
                """,
                tuple(win_args),
            ).fetchall()

            windows_by_ms: dict[tuple[str, str], list[dict[str, Any]]] = {}
            for wr in win_rows:
                ms_key = (str(wr["mode"]), str(wr["strategy_id"] or ""))
                windows_by_ms.setdefault(ms_key, []).append(wr)

            channels_per_ms: dict[tuple[str, str], int] = {}
            for mr in mech_rows:
                ms_key = (str(mr["mode"]), str(mr["strategy_id"] or ""))
                channels_per_ms[ms_key] = channels_per_ms.get(ms_key, 0) + 1

            out: list[dict[str, Any]] = []
            for mr in mech_rows:
                m_val = str(mr["mode"])
                s_val = str(mr["strategy_id"] or "")
                ch_val = str(mr["exec_channel"] or "")
                g_key = (m_val, s_val, ch_val)
                ms_key = (m_val, s_val)
                cids = {str(c) for c in (mr["condition_ids"] or []) if c is not None}

                cand_wins = windows_by_ms.get(ms_key, [])
                if channels_per_ms.get(ms_key, 1) > 1:
                    matched_wins = [w for w in cand_wins if str(w["condition_id"]) in cids]
                else:
                    matched_wins = cand_wins

                win_count = len(matched_wins)
                wins_count = 0
                losses_count = 0
                total_cost = 0.0
                net_pnl = 0.0
                for w in matched_wins:
                    cost = float(w["total_cost"] or 0.0)
                    pnl = float(w["net_pnl"] or 0.0)
                    total_cost += cost
                    net_pnl += pnl
                    if cost > 0 and pnl > 1e-6:
                        wins_count += 1
                    elif cost > 0 and pnl < -1e-6:
                        losses_count += 1

                decided = wins_count + losses_count
                win_rate = round(wins_count / decided, 4) if decided > 0 else 0.0
                roi_pct = round((net_pnl / total_cost) * 100.0, 2) if total_cost > 1e-9 else 0.0

                out.append(
                    {
                        "mode": m_val,
                        "strategy_id": s_val,
                        "exec_channel": ch_val,
                        "fills_count": int(mr["fills_count"] or 0),
                        "avg_submit_to_fill_ms": _opt_round(mr["avg_submit_to_fill_ms"], 3),
                        "p95_submit_to_fill_ms": _opt_round(mr["p95_submit_to_fill_ms"], 3),
                        "avg_slippage_cents": _opt_round(mr["avg_slippage_cents"], 4),
                        "p95_slippage_cents": _opt_round(mr["p95_slippage_cents"], 4),
                        "avg_book_age_ms": _opt_round(mr["avg_book_age_ms"], 3),
                        "avg_spot_lag_ms": _opt_round(mr["avg_spot_lag_ms"], 3),
                        "adverse_inflight_count": int(mr["adverse_inflight_count"] or 0),
                        "windows": win_count,
                        "wins": wins_count,
                        "losses": losses_count,
                        "win_rate": win_rate,
                        "total_cost": round(total_cost, 6),
                        "net_pnl": round(net_pnl, 6),
                        "roi_pct": roi_pct,
                        "by_regime": by_regime_index.get(g_key, {}),
                    }
                )
            return out
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Portfolio Risk-Tier Persistence & Rolling Strategy Metrics
    # ------------------------------------------------------------------

    @staticmethod
    def ensure_risk_tables(dsn: str | None = None) -> None:
        """Idempotently ensure risk state and event tables exist for ``dsn``."""
        conn = db.connect(dsn)
        try:
            db.ensure_schema_once(dsn, conn)
        finally:
            conn.close()

    @staticmethod
    def query_strategy_risk_states(dsn: str | None = None) -> dict[str, Any]:
        """Load persisted ``PersistedRiskState`` rows keyed by ``strategy_id``."""
        from poly_mm.risk_allocator import BetSizeMode, PersistedRiskState, RiskTier

        conn = _try_connect(dsn)
        if conn is None:
            return {}
        try:
            conn.row_factory = dict_row
            out: dict[str, PersistedRiskState] = {}
            rows = conn.execute("SELECT * FROM strategy_risk_state").fetchall()
        except psycopg.Error:
            # Phase-1 defect fix: fresh schemas (no tables yet) must behave like
            # a missing SQLite file did — return empty rather than raising.
            return {}
        try:
            for r in rows:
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
                    paused=bool(r["paused"]) if r["paused"] else False,
                    control_only=bool(r["control_only"]) if r["control_only"] else False,
                    operator_quota_pct=(
                        float(r["operator_quota_pct"])
                        if r["operator_quota_pct"] is not None
                        else None
                    ),
                )
            return out
        finally:
            conn.close()

    @staticmethod
    def upsert_strategy_risk_state(
        dsn: str | None = None, state: Any = None
    ) -> None:
        """Atomically persist one ``PersistedRiskState`` row into PostgreSQL."""
        if state is None:
            raise TypeError("upsert_strategy_risk_state() missing required argument: 'state'")
        conn = db.connect(dsn)
        try:
            db.ensure_schema_once(dsn, conn)
            conn.execute(
                """
                INSERT INTO strategy_risk_state (
                    strategy_id, tier, allocated_budget_pct, bet_size_mode, risk_scale,
                    reason, updated_at_utc, demoted_at_utc, evaluation_epoch_utc,
                    manual_override, paused, control_only, operator_quota_pct
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (strategy_id) DO UPDATE SET
                    tier = EXCLUDED.tier,
                    allocated_budget_pct = EXCLUDED.allocated_budget_pct,
                    bet_size_mode = EXCLUDED.bet_size_mode,
                    risk_scale = EXCLUDED.risk_scale,
                    reason = EXCLUDED.reason,
                    updated_at_utc = EXCLUDED.updated_at_utc,
                    demoted_at_utc = EXCLUDED.demoted_at_utc,
                    evaluation_epoch_utc = EXCLUDED.evaluation_epoch_utc,
                    manual_override = EXCLUDED.manual_override,
                    control_only = 0,
                    paused = strategy_risk_state.paused,
                    operator_quota_pct = CASE
                        WHEN EXCLUDED.tier IN ('DEMOTED_PAPER', 'ELIMINATED')
                          OR EXCLUDED.manual_override = 'FORCE_PAPER'
                        THEN NULL
                        ELSE COALESCE(
                            EXCLUDED.operator_quota_pct,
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
        finally:
            conn.close()

    @staticmethod
    def record_risk_tier_event(
        dsn: str | None = None,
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
        conn = db.connect(dsn)
        try:
            db.ensure_schema_once(dsn, conn)
            now = datetime.now(UTC)
            ts_utc = now.isoformat()
            ts_bj = now.astimezone(_BJ_TZ).strftime("%Y-%m-%d %H:%M:%S")
            conn.execute(
                """
                INSERT INTO risk_tier_events (
                    ts_utc, ts_bj, strategy_id, prev_tier, new_tier,
                    allocated_budget_pct, bet_size_mode, reason,
                    wallet_equity_usdc, net_pnl, trades
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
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
        finally:
            conn.close()

    @staticmethod
    def query_recent_risk_events(
        dsn: str | None = None,
        *,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Read the latest ``limit`` risk-tier transition audit events."""
        conn = _try_connect(dsn)
        if conn is None:
            return []
        try:
            conn.row_factory = dict_row
            rows = conn.execute(
                """
                SELECT ts_utc, ts_bj, strategy_id, prev_tier, new_tier,
                       allocated_budget_pct, bet_size_mode, reason,
                       wallet_equity_usdc, net_pnl, trades
                FROM risk_tier_events
                ORDER BY id DESC
                LIMIT %s
                """,
                (max(1, int(limit)),),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    @staticmethod
    def query_strategy_window_history(
        dsn: str | None = None,
        *,
        strategy_id: str,
        mode: str = "LIVE",
        since_utc: str | None = None,
        exclude_provisional: bool = False,
    ) -> list[tuple[str, float, float]]:
        """Return chronological ``(settled_at_utc, total_cost, net_pnl)`` for traded windows."""
        conn = _try_connect(dsn)
        if conn is None:
            return []
        try:
            clauses = [
                "mode = %s",
                "strategy_id = %s",
                "(total_cost > 1e-9 OR ABS(net_pnl) > 1e-9)",
            ]
            args: list[Any] = [mode.upper(), strategy_id.strip()]
            if since_utc:
                clauses.append("settled_at_utc >= %s")
                args.append(since_utc)
            if exclude_provisional:
                clauses.append("resolution_source <> %s")
                args.append(PROVISIONAL_RESOLUTION_SOURCE)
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
        dsn: str | None = None,
        *,
        strategy_id: str,
        label: str,
        base_weight_pct: float,
        rolling_window: int = 10,
        since_utc: str | None = None,
        demoted_at_utc: str | None = None,
        dust_streak_min_cost_usdc: float = 0.50,
    ) -> Any:
        """Compute full lifetime, drawdown, streak, rolling & paper-recovery metrics."""
        from poly_mm.risk_allocator import StrategyPerformanceMetrics

        live_rows = TradeStore.query_strategy_window_history(
            dsn,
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
        min_streak_cost = max(0.0, float(dust_streak_min_cost_usdc))

        for _, cost, pnl in live_rows:
            total_cost += cost
            net_pnl += pnl
            counts_for_streak = cost >= min_streak_cost - 1e-9
            if pnl > 1e-6:
                wins += 1
                if counts_for_streak:
                    streak = 0
            elif pnl < -1e-6:
                losses += 1
                if counts_for_streak:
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
                dsn,
                strategy_id=strategy_id,
                mode="PAPER",
                since_utc=demoted_at_utc,
                exclude_provisional=True,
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
        dsn: str | None = None,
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
        conn = db.connect(dsn)
        try:
            db.ensure_schema_once(dsn, conn)
            now_utc = datetime.now(UTC).isoformat()
            conn.execute(
                """
                INSERT INTO open_positions_checkpoint (
                    strategy_id, condition_id, symbol, interval_mins,
                    window_start_ns, window_end_ns,
                    up_shares, dn_shares, merged_shares,
                    total_cost, total_fees, side_traded, spot_open,
                    maker_fills, taker_fills, flips, dominant_vwap,
                    tp_cycles, pending_redeem_usdc, updated_at_utc
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s, %s, %s, %s
                )
                ON CONFLICT (strategy_id, condition_id) DO UPDATE SET
                    symbol = EXCLUDED.symbol,
                    interval_mins = EXCLUDED.interval_mins,
                    window_start_ns = EXCLUDED.window_start_ns,
                    window_end_ns = EXCLUDED.window_end_ns,
                    up_shares = EXCLUDED.up_shares,
                    dn_shares = EXCLUDED.dn_shares,
                    merged_shares = EXCLUDED.merged_shares,
                    total_cost = EXCLUDED.total_cost,
                    total_fees = EXCLUDED.total_fees,
                    side_traded = EXCLUDED.side_traded,
                    spot_open = EXCLUDED.spot_open,
                    maker_fills = EXCLUDED.maker_fills,
                    taker_fills = EXCLUDED.taker_fills,
                    flips = EXCLUDED.flips,
                    dominant_vwap = EXCLUDED.dominant_vwap,
                    tp_cycles = EXCLUDED.tp_cycles,
                    pending_redeem_usdc = EXCLUDED.pending_redeem_usdc,
                    updated_at_utc = EXCLUDED.updated_at_utc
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
        finally:
            conn.close()

    @staticmethod
    def delete_open_position_checkpoint(
        dsn: str | None = None,
        *,
        strategy_id: str,
        condition_id: str,
    ) -> None:
        """Remove a settled/redeemed checkpoint row once safely finalized."""
        conn = db.connect(dsn)
        try:
            conn.execute(
                "DELETE FROM open_positions_checkpoint"
                " WHERE strategy_id = %s AND condition_id = %s",
                (strategy_id.strip(), condition_id.strip()),
            )
        finally:
            conn.close()

    @staticmethod
    def query_open_position_checkpoints(
        dsn: str | None = None,
        *,
        strategy_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Read all persisted open-position checkpoints (optionally scoped to one strategy)."""
        conn = _try_connect(dsn)
        if conn is None:
            return []
        try:
            conn.row_factory = dict_row
            if strategy_id is not None and strategy_id.strip():
                rows = conn.execute(
                    "SELECT * FROM open_positions_checkpoint "
                    "WHERE strategy_id = %s ORDER BY window_end_ns ASC",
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
        dsn: str | None = None,
        *,
        market_tape_days: int = 7,
        order_events_days: int = 14,
        wal_truncate: bool = True,
        vacuum: bool = False,
    ) -> dict[str, Any]:
        """Prune old high-volume telemetry rows without touching fills/windows/risk ledgers.

        PostgreSQL has no SQLite-style WAL-truncate/VACUUM-by-file; the
        ``wal_truncate``/``vacuum`` parameters are accepted for signature
        compatibility and are no-ops here (autovacuum handles space reuse).
        """
        conn = db.connect(dsn)
        try:
            db.ensure_schema_once(dsn, conn)
            now_ms = int(time.time() * 1000)
            tape_cutoff_ms = now_ms - max(1, int(market_tape_days)) * 86_400_000
            oe_cutoff_ms = now_ms - max(1, int(order_events_days)) * 86_400_000

            with conn.cursor() as cur:
                cur.execute("DELETE FROM market_tape WHERE ts_ms < %s", (tape_cutoff_ms,))
                tape_del = max(0, int(cur.rowcount or 0))
                cur.execute("DELETE FROM order_events WHERE ts_ms < %s", (oe_cutoff_ms,))
                oe_del = max(0, int(cur.rowcount or 0))
            return {
                "exists": True,
                "tape_deleted": tape_del,
                "order_events_deleted": oe_del,
                "size_before_mb": 0.0,
                "size_after_mb": 0.0,
            }
        finally:
            conn.close()

    @staticmethod
    def archive_cold_telemetry(
        dsn: str | None = None,
        *,
        cold_dir: str | Path | None = None,
        market_tape_hot_days: int = 7,
        order_events_hot_days: int = 14,
        wal_truncate: bool = True,
    ) -> dict[str, Any]:
        """Zero-loss hot/cold separation: move aged telemetry rows into cold PG tables.

        PostgreSQL replaces the SQLite monthly cold files with ``*_cold``
        tables inside the same database (``source_id`` keeps the original hot
        ``id``). Guarantees zero data loss: aged ``market_tape`` and
        ``order_events`` rows are copied into the cold table first, the insert
        is committed, exact row counts are verified, and ONLY THEN are those
        rows removed from the hot table. Never touches ``fills``,
        ``window_results``, ``capital_events``, ``strategy_risk_state``,
        ``risk_tier_events``, or ``open_positions_checkpoint``.

        ``cold_dir``/``wal_truncate`` are accepted for signature compatibility
        and ignored (no filesystem cold store under PostgreSQL); the returned
        ``cold_files`` list carries the cold *table* names instead.
        """
        conn = db.connect(dsn)
        try:
            db.ensure_schema_once(dsn, conn)
            conn.execute(_COLD_SCHEMA_SQL)

            now_ms = int(time.time() * 1000)
            tape_cutoff_ms = now_ms - max(1, int(market_tape_hot_days)) * 86_400_000
            oe_cutoff_ms = now_ms - max(1, int(order_events_hot_days)) * 86_400_000

            tape_archived = 0
            oe_archived = 0
            cold_tables_touched: set[str] = set()

            specs = (
                (
                    "market_tape",
                    "market_tape_cold",
                    tape_cutoff_ms,
                    ("ts", *_TAPE_COLUMNS),
                    lambda r: r[0],
                ),
                (
                    "order_events",
                    "order_events_cold",
                    oe_cutoff_ms,
                    _ORDER_EVENT_COLUMNS,
                    lambda r: r[0],
                ),
            )
            for hot_tbl, cold_tbl, cutoff_ms, cols, _id_of in specs:
                col_csv = ", ".join(cols)
                rows = conn.execute(
                    f"SELECT id, {col_csv} FROM {hot_tbl} WHERE ts_ms < %s ORDER BY id ASC",
                    (cutoff_ms,),
                ).fetchall()
                if not rows:
                    continue
                cold_cols = ["source_id", *cols]
                cold_csv = ", ".join(cold_cols)
                placeholders = ", ".join("%s" for _ in cold_cols)
                cold_rows = [tuple(r) for r in rows]
                with conn.cursor() as cur:
                    cur.executemany(
                        f"INSERT INTO {cold_tbl} ({cold_csv}) VALUES ({placeholders}) "
                        "ON CONFLICT (source_id) DO NOTHING",
                        cold_rows,
                    )
                # Strict count verification before removing from the hot table.
                ids = [int(r[0]) for r in rows]
                verified = 0
                for i in range(0, len(ids), 500):
                    chunk = ids[i : i + 500]
                    cnt = conn.execute(
                        f"SELECT COUNT(*) FROM {cold_tbl} WHERE source_id = ANY(%s)",
                        (chunk,),
                    ).fetchone()
                    verified += int(cnt[0]) if cnt else 0
                if verified != len(ids):
                    conn.rollback()
                    msg = (
                        f"Cold archive verification mismatch for {hot_tbl} "
                        f"({verified}/{len(ids)}); aborting hot removal"
                    )
                    raise RuntimeError(msg)
                # Delete verified rows from the hot table in safe chunks.
                for i in range(0, len(ids), 500):
                    chunk = ids[i : i + 500]
                    with conn.cursor() as cur:
                        cur.execute(
                            f"DELETE FROM {hot_tbl} WHERE id = ANY(%s)",
                            (chunk,),
                        )
                if hot_tbl == "market_tape":
                    tape_archived = len(ids)
                else:
                    oe_archived = len(ids)
                cold_tables_touched.add(cold_tbl)

            return {
                "exists": True,
                "tape_archived": tape_archived,
                "order_events_archived": oe_archived,
                "cold_files": sorted(cold_tables_touched),
                "size_before_mb": 0.0,
                "size_after_mb": 0.0,
            }
        finally:
            conn.close()

    @staticmethod
    def record_maintenance_run(
        dsn: str | None = None,
        report_dict: dict[str, Any] | None = None,
    ) -> None:
        """Persist a daily maintenance run record into ``maintenance_runs``."""
        import json

        conn = db.connect(dsn)
        try:
            db.ensure_schema_once(dsn, conn)
            report = report_dict if report_dict is not None else {}
            now = datetime.now(UTC)
            ts_utc = now.isoformat()
            ts_bj = now.astimezone(_BJ_TZ).strftime("%Y-%m-%d %H:%M:%S")
            sweep = report.get("redeem_sweep") or {}
            prune = report.get("prune_result") or {}
            backup = report.get("backup_result") or {}
            audit = report.get("env_audit") or {}

            conn.execute(
                """
                INSERT INTO maintenance_runs (
                    ts_utc, ts_bj, trigger, ok, duration_sec,
                    wallet_before_usdc, wallet_after_usdc,
                    redeemed_count, redeemed_usdc, tape_pruned,
                    backup_path, env_grade, env_score, summary_json
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    ts_utc,
                    ts_bj,
                    str(report.get("trigger") or "unknown"),
                    1 if report.get("ok") else 0,
                    float(report.get("duration_sec") or 0.0),
                    report.get("wallet_equity_before_usdc"),
                    report.get("wallet_equity_after_usdc"),
                    int(sweep.get("redeemed_count") or 0),
                    float(sweep.get("redeemed_usdc") or 0.0),
                    int(prune.get("tape_deleted") or 0),
                    backup.get("backup_path"),
                    audit.get("grade"),
                    audit.get("score"),
                    json.dumps(report, ensure_ascii=False),
                ),
            )
        finally:
            conn.close()

    @staticmethod
    def query_recent_maintenance_runs(
        dsn: str | None = None,
        *,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Query the latest ``limit`` daily maintenance runs from PostgreSQL."""
        conn = _try_connect(dsn)
        if conn is None:
            return []
        try:
            conn.row_factory = dict_row
            rows = conn.execute(
                """
                SELECT ts_utc, ts_bj, trigger, ok, duration_sec,
                       wallet_before_usdc, wallet_after_usdc,
                       redeemed_count, redeemed_usdc, tape_pruned,
                       backup_path, env_grade, env_score
                FROM maintenance_runs
                ORDER BY id DESC
                LIMIT %s
                """,
                (max(1, int(limit)),),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()


__all__ = ["TradeStore"]
