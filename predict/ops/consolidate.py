"""One-time, backup-first ledger migration for the unified live/shadow service."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_TABLES = ("inplay_shadow_trades", "inplay_maker_shadow")


def _backup_database(source: Path, destination: Path) -> None:
    src = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
    dst = sqlite3.connect(destination)
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()


def merge_inplay_ledgers(
    target_path: Path,
    source_path: Path,
    *,
    backup_dir: Path,
) -> dict[str, Any]:
    """Merge idempotent InPlay rows into target after consistent backups of both DBs."""
    target = Path(target_path)
    source = Path(source_path)
    if not target.is_file() or not source.is_file():
        raise FileNotFoundError("合并前必须存在统一账本与旧影子账本")
    if target.resolve() == source.resolve():
        raise ValueError("统一账本与旧影子账本不能是同一文件")

    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    target_backup = backup_dir / f"live-before-shadow-merge-{stamp}.sqlite3"
    source_backup = backup_dir / f"shadow-before-merge-{stamp}.sqlite3"
    _backup_database(target, target_backup)
    _backup_database(source, source_backup)

    conn = sqlite3.connect(target, timeout=15.0)
    result: dict[str, Any] = {
        "target_backup": str(target_backup),
        "source_backup": str(source_backup),
        "tables": {},
    }
    try:
        conn.execute("ATTACH DATABASE ? AS old_shadow", (str(source),))
        for table in _TABLES:
            target_cols = [
                str(row[1]) for row in conn.execute(f"PRAGMA main.table_info({table})")
            ]
            source_cols = [
                str(row[1]) for row in conn.execute(f"PRAGMA old_shadow.table_info({table})")
            ]
            shared = [col for col in target_cols if col in source_cols]
            if not target_cols or not source_cols or "slug" not in shared:
                raise RuntimeError(f"账本表结构不兼容: {table}")
            col_sql = ", ".join(f'"{col}"' for col in shared)
            before = conn.total_changes
            conn.execute(
                f"INSERT OR IGNORE INTO main.{table} ({col_sql}) "
                f"SELECT {col_sql} FROM old_shadow.{table}"
            )
            inserted = conn.total_changes - before
            target_count = conn.execute(f"SELECT count(*) FROM main.{table}").fetchone()[0]
            source_count = conn.execute(
                f"SELECT count(*) FROM old_shadow.{table}"
            ).fetchone()[0]
            if target_count < source_count:
                raise RuntimeError(
                    f"合并后 {table} 行数异常: target={target_count}, source={source_count}"
                )
            result["tables"][table] = {
                "inserted": inserted,
                "target_rows": target_count,
                "source_rows": source_count,
            }
        conn.commit()
        conn.execute("DETACH DATABASE old_shadow")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()
    return result
