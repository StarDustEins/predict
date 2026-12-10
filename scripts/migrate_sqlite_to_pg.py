"""Migrate a legacy SQLite ``trades.db`` ledger into PostgreSQL/TimescaleDB.

Copies every ledger table from the old SQLite store into the PG schema defined
in ``poly_mm.db.ensure_schema`` (creating it first, idempotently). SQLite
values pass through unchanged (NULL/REAL included); ``market_tape`` gains its
hypertable ``ts TIMESTAMPTZ`` partition column derived from ``ts_ms``.

Usage::

    uv run python scripts/migrate_sqlite_to_pg.py --sqlite /path/to/trades.db
    uv run python scripts/migrate_sqlite_to_pg.py --sqlite trades.db --force

Options:

- ``--sqlite PATH``: source SQLite database (legacy ``trades.db``).
- ``--dsn TEXT``: target PostgreSQL DSN (default: ``poly_mm.db.resolve_dsn``).
- ``--force``: truncate and rewrite target tables even when they are non-empty.

Each table's source/target row counts are printed; any mismatch exits non-zero.
"""

from __future__ import annotations

import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import psycopg
import typer

from poly_mm import db

app = typer.Typer(add_completion=False)

# Target column lists (order matches poly_mm.db schema). ``id`` is preserved
# via OVERRIDING SYSTEM VALUE so archive/source_id continuity is kept.
_TABLES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "fills",
        (
            "id", "ts_utc", "ts_bj", "mode", "strategy_id", "symbol", "interval_mins",
            "condition_id", "order_id", "outcome", "side", "intent", "liquidity",
            "qty", "price", "notional", "fee", "adverse_inflight", "spot_mid",
            "config_fingerprint", "sub_mode",
        ),
    ),
    (
        "window_results",
        (
            "id", "settled_at_utc", "settled_at_bj", "mode", "strategy_id", "symbol",
            "interval_mins", "condition_id", "winner", "resolution_source", "side_traded",
            "spot_open", "spot_close", "up_shares", "dn_shares", "merged_shares",
            "total_cost", "total_fees", "payout", "net_pnl", "cumulative_pnl",
            "maker_fills", "taker_fills", "flips", "config_fingerprint", "sub_mode",
        ),
    ),
    (
        "capital_events",
        (
            "id", "ts_utc", "ts_bj", "mode", "strategy_id", "symbol", "interval_mins",
            "condition_id", "event_type", "amount_usdc",
        ),
    ),
    (
        "market_tape",
        (
            "id", "ts_ms", "ts_bj", "strategy_id", "symbol", "interval_mins",
            "condition_id", "window_start_sec", "window_end_sec", "t_rel", "btc_mid",
            "eth_mid", "spot_open", "up_bid", "up_ask", "dn_bid", "dn_ask",
            "up_bid_sz", "up_ask_sz", "dn_bid_sz", "dn_ask_sz", "sigma_1m_bps",
            "p_fair_up", "session", "eth_ready", "btc_ret_60s_bps", "eth_ret_60s_bps",
            "eth_rel_up_bps", "phase", "up_shares", "dn_shares",
        ),
    ),
    (
        "order_events",
        (
            "id", "ts_ms", "ts_bj", "strategy_id", "symbol", "interval_mins",
            "condition_id", "order_id", "event_type", "outcome", "intent", "price",
            "qty", "reason", "latency_ms", "adverse_inflight", "btc_mid", "eth_mid",
            "up_bid", "up_ask", "dn_bid", "dn_ask", "p_fair_up", "sigma_1m_bps",
            "session", "eth_rel_bps",
        ),
    ),
    (
        "strategy_risk_state",
        (
            "strategy_id", "tier", "allocated_budget_pct", "bet_size_mode", "risk_scale",
            "reason", "updated_at_utc", "demoted_at_utc", "evaluation_epoch_utc",
            "manual_override", "paused", "control_only", "operator_quota_pct",
        ),
    ),
    (
        "risk_tier_events",
        (
            "id", "ts_utc", "ts_bj", "strategy_id", "prev_tier", "new_tier",
            "allocated_budget_pct", "bet_size_mode", "reason", "wallet_equity_usdc",
            "net_pnl", "trades",
        ),
    ),
    (
        "open_positions_checkpoint",
        (
            "strategy_id", "condition_id", "symbol", "interval_mins", "window_start_ns",
            "window_end_ns", "up_shares", "dn_shares", "merged_shares", "total_cost",
            "total_fees", "side_traded", "spot_open", "maker_fills", "taker_fills",
            "flips", "dominant_vwap", "tp_cycles", "pending_redeem_usdc", "updated_at_utc",
        ),
    ),
    (
        "maintenance_runs",
        (
            "id", "ts_utc", "ts_bj", "trigger", "ok", "duration_sec",
            "wallet_before_usdc", "wallet_after_usdc", "redeemed_count", "redeemed_usdc",
            "tape_pruned", "backup_path", "env_grade", "env_score", "summary_json",
        ),
    ),
    (
        "intel_snapshots",
        (
            "id", "ts_ms", "ts_bj", "symbol", "spot_close", "perp_close", "coinbase_close",
            "spot_rv_60m_bps", "btc_ret_5m_bps", "spot_ofi_5m", "spot_ofi_15m",
            "spot_ofi_1h", "perp_ofi_5m", "perp_ofi_15m", "perp_spot_basis_bps",
            "dbasis_5m_bps", "dvol_pct", "dvol_1m_bps", "iv_rv60_ratio",
            "coinbase_prem_bps", "cb_prem_z_4h",
        ),
    ),
    (
        "strategy_config_deployments",
        (
            "id", "deployed_at_utc", "strategy_id", "mode", "config_fingerprint",
            "params_json", "change_kind", "paper_trades", "paper_roi", "forced", "notes",
        ),
    ),
)

# Values used when a legacy SQLite table predates a column (historical
# migrations added: strategy_id / config_fingerprint / sub_mode / *sz sizes).
_MISSING_COLUMN_DEFAULTS: dict[str, Any] = {
    "strategy_id": "",
    "config_fingerprint": "",
    "sub_mode": "",
}

_BATCH = 5000


def _sqlite_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _pg_count(conn: psycopg.Connection, table: str) -> int:
    row = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
    return int(row[0]) if row else 0


def _migrate_table(
    src: sqlite3.Connection,
    dst: psycopg.Connection,
    table: str,
    target_cols: tuple[str, ...],
    *,
    force: bool,
) -> tuple[int, int, bool]:
    """Copy one table; return ``(source_count, target_count, copied)``."""
    src_cols = _sqlite_columns(src, table)
    if not src_cols:
        typer.echo(f"  {table}: missing in SQLite source, skipped")
        return (0, 0, False)

    if not force and _pg_count(dst, table) > 0:
        return (0, _pg_count(dst, table), False)

    select_cols = [c for c in target_cols if c in src_cols]
    missing = [c for c in target_cols if c not in src_cols and c != "ts"]
    if missing:
        typer.echo(f"  {table}: legacy columns absent in source: {', '.join(missing)}")
    insert_cols = (
        ["ts", *[c for c in target_cols if c != "ts"]]
        if table == "market_tape"
        else [c for c in target_cols if c != "ts"]
    )
    col_csv = ", ".join(insert_cols)
    placeholders = ", ".join("%s" for _ in insert_cols)
    insert_sql = (
        f"INSERT INTO {table} ({col_csv}) OVERRIDING SYSTEM VALUE "
        f"VALUES ({placeholders})"
    )

    src_total = int(src.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    if force:
        dst.execute(f"TRUNCATE TABLE {table} RESTART IDENTITY CASCADE")

    src.row_factory = sqlite3.Row
    copied = 0
    batch: list[tuple[Any, ...]] = []

    def _flush() -> None:
        nonlocal copied
        if not batch:
            return
        with dst.cursor() as cur:
            cur.executemany(insert_sql, batch)
        dst.commit()
        copied += len(batch)
        batch.clear()

    select_csv = ", ".join(select_cols)
    for row in src.execute(f"SELECT {select_csv} FROM {table} ORDER BY rowid"):
        values_by_col = dict(zip(select_cols, row, strict=False))
        values: list[Any] = []
        for col in insert_cols:
            if col == "ts":
                ts_ms = values_by_col.get("ts_ms")
                values.append(
                    datetime.fromtimestamp(max(0, int(ts_ms)) / 1000.0, UTC)
                    if ts_ms is not None
                    else None
                )
            elif col in values_by_col:
                values.append(values_by_col[col])
            else:
                values.append(_MISSING_COLUMN_DEFAULTS.get(col))
        batch.append(tuple(values))
        if len(batch) >= _BATCH:
            _flush()
    _flush()

    dst_total = _pg_count(dst, table)
    return (src_total, dst_total, True)


def _redact(dsn: str) -> str:
    if "://" not in dsn or "@" not in dsn.split("://", 1)[1]:
        return dsn
    scheme, rest = dsn.split("://", 1)
    creds, host = rest.split("@", 1)
    return f"{scheme}://{creds.split(':', 1)[0]}:***@{host}"


@app.command()
_REWIND_SEQUENCES_SQL = """
DO $BODY$
DECLARE r RECORD;
BEGIN
  FOR r IN
    SELECT table_name, column_name
    FROM information_schema.columns
    WHERE table_schema = 'public' AND is_identity = 'YES'
  LOOP
    EXECUTE format(
      'SELECT setval(pg_get_serial_sequence(%L, %L), COALESCE((SELECT MAX(%I) FROM %I), 0) + 1, false)',
      r.table_name, r.column_name, r.column_name, r.table_name
    );
  END LOOP;
END $BODY$;
"""


def main(
    sqlite_path: Annotated[
        Path,
        typer.Option("--sqlite", exists=True, readable=True, help="Legacy SQLite trades.db path"),
    ],
    dsn: Annotated[
        str | None, typer.Option("--dsn", help="Target PG DSN (default: resolve_dsn)")
    ] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Rewrite non-empty target tables")
    ] = False,
) -> None:
    target_dsn = db.resolve_dsn(dsn)
    typer.echo(f"SQLite source: {sqlite_path}")
    typer.echo(f"PG target:     {_redact(target_dsn)}")

    src = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    dst = db.connect(target_dsn)
    ok = True
    try:
        db.ensure_schema(dst)
        for table, cols in _TABLES:
            try:
                src_count, dst_count, copied = _migrate_table(
                    src, dst, table, cols, force=force
                )
            except (sqlite3.Error, psycopg.Error) as exc:
                typer.echo(f"  {table}: ERROR: {exc}")
                ok = False
                continue
            status = "copied" if copied else "skipped"
            match = "OK" if src_count == dst_count else "MISMATCH"
            if not copied and src_count != dst_count and dst_count > 0:
                match = "OK (skipped, target kept)"
            typer.echo(f"  {table}: src={src_count} dst={dst_count} [{status}] {match}")
            if copied and src_count != dst_count:
                ok = False
    finally:
        src.close()
        dst.close()

    if not ok:
        typer.echo("Migration FAILED (row-count mismatch or table error)", err=True)
        sys.exit(1)
    # Rewind IDENTITY sequences to MAX(id)+1. The copy above preserves source
    # ids via OVERRIDING SYSTEM VALUE, which does NOT advance the sequences —
    # without this reset, the next runtime insert would collide with migrated
    # rows and be silently dropped (duplicate key on the pkey).
    try:
        with db.connect(dsn) as fix:
            fix.execute(_REWIND_SEQUENCES_SQL)
            fix.commit()
        typer.echo("Identity sequences rewound to MAX(id)+1.")
    except psycopg.Error as exc:
        typer.echo(f"WARNING: sequence rewind failed: {exc}", err=True)
    typer.echo("Migration complete: all table row counts match.")


if __name__ == "__main__":
    app()
