"""PostgreSQL/TimescaleDB access layer and schema source of truth for poly-mm.

This module is the single place that knows how to reach the ledger database
and what its schema looks like. It replaces the former SQLite ``trades.db``
design: callers obtain a DSN via :func:`resolve_dsn`, open read connections
with :func:`connect`, and bring a database to the current schema with
:func:`ensure_schema` (idempotent, safe to run concurrently and repeatedly).

DSN resolution priority:

1. explicit ``dsn`` argument (highest priority)
2. ``POLY_MM_PG_DSN`` environment variable
3. ``postgresql://postgres:poly_mm@localhost:5433/poly_mm`` (local default)

Local development uses the TimescaleDB pg17 service from the repo-root
``docker-compose.yml``::

    docker compose up -d        # starts TimescaleDB on localhost:5433
    uv run python -c "from poly_mm import db; db.ensure_schema(db.connect())"

``market_tape`` is a TimescaleDB hypertable partitioned on a ``ts TIMESTAMPTZ``
column derived from ``ts_ms``. On a plain PostgreSQL server (no timescaledb
extension) the table is still created and written; it just carries no
hypertable partitioning, and a single informational log line says so.
"""

from __future__ import annotations

import logging
import os
import threading
from datetime import UTC, datetime

import psycopg

logger = logging.getLogger(__name__)

ENV_DSN = "POLY_MM_PG_DSN"
DEFAULT_DSN = "postgresql://postgres:poly_mm@localhost:5433/poly_mm"


def resolve_dsn(explicit: str | None = None) -> str:
    """Resolve the ledger DSN: explicit arg > ``POLY_MM_PG_DSN`` > local default."""
    dsn = (explicit if explicit is not None else os.environ.get(ENV_DSN, ""))
    dsn = (dsn or "").strip()
    return dsn or DEFAULT_DSN


def connect(dsn: str | None = None) -> psycopg.Connection:
    """Open a read-oriented connection (autocommit, keepalives, 5s connect timeout)."""
    return psycopg.connect(
        resolve_dsn(dsn),
        autocommit=True,
        keepalives=1,
        connect_timeout=5,
    )


# ---------------------------------------------------------------------------
# Schema DDL (PostgreSQL dialect; idempotent)
# ---------------------------------------------------------------------------

_WINDOW_RESULTS_TABLE_BODY_SQL = """
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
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
    spot_open DOUBLE PRECISION,
    spot_close DOUBLE PRECISION,
    up_shares DOUBLE PRECISION NOT NULL,
    dn_shares DOUBLE PRECISION NOT NULL,
    merged_shares DOUBLE PRECISION NOT NULL,
    total_cost DOUBLE PRECISION NOT NULL,
    total_fees DOUBLE PRECISION NOT NULL,
    payout DOUBLE PRECISION NOT NULL,
    net_pnl DOUBLE PRECISION NOT NULL,
    cumulative_pnl DOUBLE PRECISION NOT NULL,
    maker_fills INTEGER NOT NULL,
    taker_fills INTEGER NOT NULL,
    flips INTEGER NOT NULL,
    config_fingerprint TEXT NOT NULL DEFAULT '',
    sub_mode TEXT NOT NULL DEFAULT '',
    CONSTRAINT window_results_mode_sid_cid_key
        UNIQUE (mode, strategy_id, condition_id)
"""

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
CREATE TABLE IF NOT EXISTS fills (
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
    sub_mode TEXT NOT NULL DEFAULT '',
    signal_ask DOUBLE PRECISION,
    limit_price DOUBLE PRECISION,
    slippage_cents DOUBLE PRECISION,
    submit_to_fill_ms DOUBLE PRECISION,
    book_age_ms DOUBLE PRECISION,
    spot_lag_ms DOUBLE PRECISION,
    entry_regime TEXT NOT NULL DEFAULT '',
    exec_channel TEXT NOT NULL DEFAULT ''
)
""",
    f"""
CREATE TABLE IF NOT EXISTS window_results ({_WINDOW_RESULTS_TABLE_BODY_SQL})
""",
    """
CREATE TABLE IF NOT EXISTS capital_events (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    ts_utc TEXT NOT NULL,
    ts_bj TEXT NOT NULL,
    mode TEXT NOT NULL,
    strategy_id TEXT NOT NULL DEFAULT '',
    symbol TEXT NOT NULL,
    interval_mins INTEGER NOT NULL,
    condition_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    amount_usdc DOUBLE PRECISION NOT NULL
)
""",
    # NOTE: no PRIMARY KEY on market_tape — a TimescaleDB hypertable requires
    # every unique index to include the partition column (``ts``), and tape
    # rows are append-only telemetry with no relational references.
    """
CREATE TABLE IF NOT EXISTS market_tape (
    id BIGINT GENERATED ALWAYS AS IDENTITY,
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
)
""",
    """
CREATE TABLE IF NOT EXISTS order_events (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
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
)
""",
    """
CREATE TABLE IF NOT EXISTS strategy_risk_state (
    strategy_id TEXT PRIMARY KEY,
    tier TEXT NOT NULL,
    allocated_budget_pct DOUBLE PRECISION NOT NULL,
    bet_size_mode TEXT NOT NULL,
    risk_scale DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    reason TEXT NOT NULL DEFAULT '',
    updated_at_utc TEXT NOT NULL,
    demoted_at_utc TEXT,
    evaluation_epoch_utc TEXT,
    manual_override TEXT,
    paused INTEGER NOT NULL DEFAULT 0,
    control_only INTEGER NOT NULL DEFAULT 0,
    operator_quota_pct DOUBLE PRECISION
)
""",
    """
CREATE TABLE IF NOT EXISTS risk_tier_events (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    ts_utc TEXT NOT NULL,
    ts_bj TEXT NOT NULL,
    strategy_id TEXT NOT NULL,
    prev_tier TEXT,
    new_tier TEXT NOT NULL,
    allocated_budget_pct DOUBLE PRECISION NOT NULL,
    bet_size_mode TEXT NOT NULL,
    reason TEXT NOT NULL,
    wallet_equity_usdc DOUBLE PRECISION,
    net_pnl DOUBLE PRECISION,
    trades INTEGER
)
""",
    """
CREATE TABLE IF NOT EXISTS open_positions_checkpoint (
    strategy_id TEXT NOT NULL,
    condition_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    interval_mins INTEGER NOT NULL,
    window_start_ns BIGINT NOT NULL,
    window_end_ns BIGINT NOT NULL,
    up_shares DOUBLE PRECISION NOT NULL DEFAULT 0,
    dn_shares DOUBLE PRECISION NOT NULL DEFAULT 0,
    merged_shares DOUBLE PRECISION NOT NULL DEFAULT 0,
    total_cost DOUBLE PRECISION NOT NULL DEFAULT 0,
    total_fees DOUBLE PRECISION NOT NULL DEFAULT 0,
    side_traded TEXT NOT NULL DEFAULT '',
    spot_open DOUBLE PRECISION,
    maker_fills INTEGER NOT NULL DEFAULT 0,
    taker_fills INTEGER NOT NULL DEFAULT 0,
    flips INTEGER NOT NULL DEFAULT 0,
    dominant_vwap DOUBLE PRECISION,
    tp_cycles INTEGER NOT NULL DEFAULT 0,
    pending_redeem_usdc DOUBLE PRECISION NOT NULL DEFAULT 0,
    updated_at_utc TEXT NOT NULL,
    PRIMARY KEY (strategy_id, condition_id)
)
""",
    """
CREATE TABLE IF NOT EXISTS maintenance_runs (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    ts_utc TEXT NOT NULL,
    ts_bj TEXT NOT NULL,
    trigger TEXT NOT NULL,
    ok INTEGER NOT NULL,
    duration_sec DOUBLE PRECISION NOT NULL,
    wallet_before_usdc DOUBLE PRECISION,
    wallet_after_usdc DOUBLE PRECISION,
    redeemed_count INTEGER NOT NULL DEFAULT 0,
    redeemed_usdc DOUBLE PRECISION NOT NULL DEFAULT 0,
    tape_pruned INTEGER NOT NULL DEFAULT 0,
    backup_path TEXT,
    env_grade TEXT,
    env_score INTEGER,
    summary_json TEXT NOT NULL
)
""",
    """
CREATE TABLE IF NOT EXISTS intel_snapshots (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    ts_ms BIGINT NOT NULL,
    ts_bj TEXT NOT NULL,
    symbol TEXT NOT NULL,
    spot_close DOUBLE PRECISION,
    perp_close DOUBLE PRECISION,
    coinbase_close DOUBLE PRECISION,
    spot_rv_60m_bps DOUBLE PRECISION,
    btc_ret_5m_bps DOUBLE PRECISION,
    spot_ofi_5m DOUBLE PRECISION,
    spot_ofi_15m DOUBLE PRECISION,
    spot_ofi_1h DOUBLE PRECISION,
    perp_ofi_5m DOUBLE PRECISION,
    perp_ofi_15m DOUBLE PRECISION,
    perp_spot_basis_bps DOUBLE PRECISION,
    dbasis_5m_bps DOUBLE PRECISION,
    dvol_pct DOUBLE PRECISION,
    dvol_1m_bps DOUBLE PRECISION,
    iv_rv60_ratio DOUBLE PRECISION,
    coinbase_prem_bps DOUBLE PRECISION,
    cb_prem_z_4h DOUBLE PRECISION
)
""",
    """
CREATE TABLE IF NOT EXISTS strategy_config_deployments (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    deployed_at_utc TEXT NOT NULL,
    strategy_id TEXT NOT NULL,
    mode TEXT NOT NULL,
    config_fingerprint TEXT NOT NULL,
    params_json TEXT NOT NULL,
    change_kind TEXT NOT NULL,
    paper_trades INTEGER NOT NULL DEFAULT 0,
    paper_roi DOUBLE PRECISION NOT NULL DEFAULT 0,
    forced INTEGER NOT NULL DEFAULT 0,
    notes TEXT NOT NULL DEFAULT ''
)
""",
    # Idempotent additive migrations (historical SQLite migrations, PG edition).
    # The base DDL above already includes every column; these stay so a database
    # created by an older intermediate version of this module converges too.
    "ALTER TABLE fills ADD COLUMN IF NOT EXISTS strategy_id TEXT NOT NULL DEFAULT ''",
    "ALTER TABLE window_results ADD COLUMN IF NOT EXISTS strategy_id TEXT NOT NULL DEFAULT ''",
    "ALTER TABLE capital_events ADD COLUMN IF NOT EXISTS strategy_id TEXT NOT NULL DEFAULT ''",
    "ALTER TABLE market_tape ADD COLUMN IF NOT EXISTS strategy_id TEXT NOT NULL DEFAULT ''",
    "ALTER TABLE order_events ADD COLUMN IF NOT EXISTS strategy_id TEXT NOT NULL DEFAULT ''",
    "ALTER TABLE fills ADD COLUMN IF NOT EXISTS config_fingerprint TEXT NOT NULL DEFAULT ''",
    "ALTER TABLE window_results ADD COLUMN IF NOT EXISTS"
    " config_fingerprint TEXT NOT NULL DEFAULT ''",
    "ALTER TABLE fills ADD COLUMN IF NOT EXISTS sub_mode TEXT NOT NULL DEFAULT ''",
    "ALTER TABLE window_results ADD COLUMN IF NOT EXISTS sub_mode TEXT NOT NULL DEFAULT ''",
    "ALTER TABLE market_tape ADD COLUMN IF NOT EXISTS up_bid_sz DOUBLE PRECISION",
    "ALTER TABLE market_tape ADD COLUMN IF NOT EXISTS up_ask_sz DOUBLE PRECISION",
    "ALTER TABLE market_tape ADD COLUMN IF NOT EXISTS dn_bid_sz DOUBLE PRECISION",
    "ALTER TABLE market_tape ADD COLUMN IF NOT EXISTS dn_ask_sz DOUBLE PRECISION",
    "ALTER TABLE strategy_risk_state ADD COLUMN IF NOT EXISTS"
    " paused INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE strategy_risk_state ADD COLUMN IF NOT EXISTS"
    " control_only INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE strategy_risk_state ADD COLUMN IF NOT EXISTS operator_quota_pct DOUBLE PRECISION",
    "ALTER TABLE market_tape ADD COLUMN IF NOT EXISTS ts TIMESTAMPTZ",
    "ALTER TABLE fills ADD COLUMN IF NOT EXISTS signal_ask DOUBLE PRECISION",
    "ALTER TABLE fills ADD COLUMN IF NOT EXISTS limit_price DOUBLE PRECISION",
    "ALTER TABLE fills ADD COLUMN IF NOT EXISTS slippage_cents DOUBLE PRECISION",
    "ALTER TABLE fills ADD COLUMN IF NOT EXISTS submit_to_fill_ms DOUBLE PRECISION",
    "ALTER TABLE fills ADD COLUMN IF NOT EXISTS book_age_ms DOUBLE PRECISION",
    "ALTER TABLE fills ADD COLUMN IF NOT EXISTS spot_lag_ms DOUBLE PRECISION",
    "ALTER TABLE fills ADD COLUMN IF NOT EXISTS entry_regime TEXT NOT NULL DEFAULT ''",
    "ALTER TABLE fills ADD COLUMN IF NOT EXISTS exec_channel TEXT NOT NULL DEFAULT ''",
    """
CREATE TABLE IF NOT EXISTS service_kv (
    k TEXT PRIMARY KEY,
    v TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
)
""",
)

# Window-results uniqueness (SQLite used UNIQUE(mode, strategy_id, condition_id)
# from the start; PG expresses it as a named unique index for idempotency).
_UNIQUE_INDEX_STATEMENTS: tuple[str, ...] = (
    """
CREATE UNIQUE INDEX IF NOT EXISTS window_results_mode_sid_cid_uidx
    ON window_results (mode, strategy_id, condition_id)
""",
)

_INDEX_STATEMENTS: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_fills_mode_ts ON fills(mode, ts_utc)",
    "CREATE INDEX IF NOT EXISTS idx_fills_cond ON fills(condition_id)",
    "CREATE INDEX IF NOT EXISTS idx_fills_target ON fills(mode, symbol, interval_mins)",
    "CREATE INDEX IF NOT EXISTS idx_fills_mode_strategy_id ON fills(mode, strategy_id, id)",
    "CREATE INDEX IF NOT EXISTS idx_windows_mode_ts ON window_results(mode, settled_at_utc)",
    "CREATE INDEX IF NOT EXISTS idx_windows_target ON window_results(mode, symbol, interval_mins)",
    "CREATE INDEX IF NOT EXISTS idx_windows_mode_strategy_id"
    " ON window_results(mode, strategy_id, id)",
    "CREATE INDEX IF NOT EXISTS idx_windows_mode_fp"
    " ON window_results(mode, config_fingerprint, id)",
    "CREATE INDEX IF NOT EXISTS idx_deploy_sid_id ON strategy_config_deployments(strategy_id, id)",
    "CREATE INDEX IF NOT EXISTS idx_capital_mode_ts ON capital_events(mode, ts_utc)",
    "CREATE INDEX IF NOT EXISTS idx_tape_cond_ts ON market_tape(condition_id, ts_ms)",
    "CREATE INDEX IF NOT EXISTS idx_tape_ts ON market_tape(ts_ms)",
    "CREATE INDEX IF NOT EXISTS idx_oe_cond_ts ON order_events(condition_id, ts_ms)",
    "CREATE INDEX IF NOT EXISTS idx_oe_order ON order_events(order_id)",
    "CREATE INDEX IF NOT EXISTS idx_risk_events_sid_ts ON risk_tier_events(strategy_id, id)",
    "CREATE INDEX IF NOT EXISTS idx_checkpoint_sid ON open_positions_checkpoint(strategy_id)",
    "CREATE INDEX IF NOT EXISTS idx_intel_sym_ts ON intel_snapshots(symbol, ts_ms)",
    # Hypertable-friendly time indexes used by tape analytics.
    "CREATE INDEX IF NOT EXISTS idx_tape_cond_ts_tz ON market_tape(condition_id, ts DESC)",
    "CREATE INDEX IF NOT EXISTS idx_tape_strategy_ts_tz ON market_tape(strategy_id, ts DESC)",
)

_TIMESCALE_EXTENSION_SQL = "CREATE EXTENSION IF NOT EXISTS timescaledb"


def _timescale_schema(conn: psycopg.Connection) -> str | None:
    """Namespace the timescaledb extension is installed in (None if absent)."""
    try:
        row = conn.execute(
            "SELECT n.nspname AS nspname FROM pg_extension e "
            "JOIN pg_namespace n ON n.oid = e.extnamespace "
            "WHERE e.extname = 'timescaledb'"
        ).fetchone()
        if row is None:
            return None
        return str(row["nspname"] if isinstance(row, dict) else row[0])
    except psycopg.Error:  # pragma: no cover - defensive
        return None


def ensure_schema(conn: psycopg.Connection) -> bool:
    """Idempotently create all ledger tables, indexes, and the tape hypertable.

    Safe to run on every process start and concurrently from several
    processes: every statement is ``IF NOT EXISTS`` (or extension-guarded).
    ``conn`` should be an autocommit connection (see :func:`connect`); each
    statement runs in its own implicit transaction.

    DDL runs under a 3s ``lock_timeout``: ``ALTER TABLE``/``CREATE INDEX``
    take ACCESS EXCLUSIVE / SHARE locks even when the object already exists,
    and an unrestricted wait behind a stray idle transaction would not only
    stall this process but also queue-block every writer on the table.
    Lock timeouts are tolerated per statement (logged, retried by a later
    call); hard errors still propagate.

    Returns ``True`` when every statement completed, ``False`` when at least
    one statement hit a lock timeout and a later call should re-run.
    """
    complete = True
    conn.execute("SET lock_timeout TO '3s'")
    try:
        try:
            conn.execute(_TIMESCALE_EXTENSION_SQL)
        except psycopg.Error as exc:
            logger.info("timescaledb extension unavailable (%s); plain PG tables", exc)

        for statement in (*_SCHEMA_STATEMENTS, *_UNIQUE_INDEX_STATEMENTS, *_INDEX_STATEMENTS):
            try:
                conn.execute(statement)
            except psycopg.errors.LockNotAvailable:
                complete = False
                logger.warning(
                    "schema DDL lock-timeout, will retry on a later connection: %s",
                    " ".join(statement.split()[:4]),
                )

        ts_schema = _timescale_schema(conn)
        if ts_schema is not None:
            try:
                # Qualify the function with the extension's own namespace: a
                # connection with a restricted search_path (per-test schemas)
                # otherwise errors with UndefinedFunction and, in a
                # non-autocommit transaction, aborts the whole DDL batch.
                conn.execute(
                    f"SELECT {ts_schema}.create_hypertable("
                    "'market_tape', 'ts', if_not_exists => TRUE)"
                )
            except psycopg.errors.LockNotAvailable:
                complete = False
                logger.warning("create_hypertable lock-timeout; retrying later")
            except psycopg.Error as exc:
                logger.info("create_hypertable skipped (%s); market_tape stays plain", exc)
        else:  # pragma: no cover - depends on server image
            logger.info(
                "timescaledb extension not present; market_tape created as a plain table"
            )
        return complete
    finally:
        try:
            conn.execute("RESET lock_timeout")
        except psycopg.Error:  # noqa: BLE001 - aborted txn would mask the real error
            pass


_SCHEMA_GUARD_LOCK = threading.Lock()
_ENSURED_DSNS: set[str] = set()


def ensure_schema_once(dsn: str | None, conn: psycopg.Connection) -> bool:
    """Run :func:`ensure_schema` at most once per process per resolved DSN.

    Read paths call this instead of :func:`ensure_schema` directly so a hot
    read connection never re-runs the DDL batch (dozens of ACCESS EXCLUSIVE
    ``ALTER``/``CREATE INDEX`` statements) on every query. The DSN is only
    marked ensured when the DDL batch completed without lock timeouts; a
    later connection then retries. Thread-safe.
    """
    resolved = resolve_dsn(dsn)
    with _SCHEMA_GUARD_LOCK:
        if resolved in _ENSURED_DSNS:
            return True
        if ensure_schema(conn):
            _ENSURED_DSNS.add(resolved)
            return True
        return False


# ---------------------------------------------------------------------------
# Tiny key-value store for cross-process runtime markers (e.g. service boot
# timestamps) so read-only surfaces (web console) can scope "current session"
# stats exactly like the Telegram card does (in-memory counters since boot).
# ---------------------------------------------------------------------------

SERVICE_BOOT_KEY_PREFIX = "service_boot:"


def record_service_kv(dsn: str | None, key: str, value: str) -> None:
    """Upsert a key-value marker. Never raises on failure (best-effort)."""
    try:
        with connect(dsn) as conn:
            conn.execute(
                """
INSERT INTO service_kv (k, v, updated_at_utc)
VALUES (%s, %s, %s)
ON CONFLICT (k) DO UPDATE SET v = EXCLUDED.v, updated_at_utc = EXCLUDED.updated_at_utc
""",
                (key, value, datetime.now(UTC).isoformat()),
            )
    except Exception:  # noqa: BLE001 - marker must never break the caller
        logger.exception("record_service_kv failed for key=%s", key)


def read_service_kv(dsn: str | None, key: str) -> str | None:
    """Read a marker value, or ``None`` when absent/unreachable."""
    try:
        with connect(dsn) as conn:
            row = conn.execute(
                "SELECT v FROM service_kv WHERE k = %s",
                (key,),
            ).fetchone()
        return str(row[0]) if row is not None else None
    except Exception:  # noqa: BLE001 - unreadable marker is not fatal
        logger.debug("read_service_kv failed for key=%s", key, exc_info=True)
        return None


def service_boot_key(service_name: str) -> str:
    return f"{SERVICE_BOOT_KEY_PREFIX}{service_name}"


def record_service_boot(dsn: str | None, service_name: str) -> None:
    """Persist this service's boot time so web/TG surfaces share one scope."""
    record_service_kv(dsn, service_boot_key(service_name), datetime.now(UTC).isoformat())


def read_service_boot(dsn: str | None, service_name: str) -> str | None:
    """Latest persisted boot time for ``service_name`` (ISO UTC), or ``None``."""
    return read_service_kv(dsn, service_boot_key(service_name))


__all__ = [
    "DEFAULT_DSN",
    "ENV_DSN",
    "SERVICE_BOOT_KEY_PREFIX",
    "connect",
    "ensure_schema",
    "ensure_schema_once",
    "read_service_boot",
    "read_service_kv",
    "record_service_boot",
    "record_service_kv",
    "resolve_dsn",
    "service_boot_key",
]
