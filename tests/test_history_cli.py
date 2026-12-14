"""Tests for the `poly-mm history` CLI subcommands (ingest/status/backtest wrappers)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from poly_mm.cli import app

runner = CliRunner()
needs_duckdb = pytest.mark.skipif(shutil.which("duckdb") is None, reason="duckdb CLI not available")


def test_history_help_lists_subcommands() -> None:
    res = runner.invoke(app, ["history", "--help"])
    assert res.exit_code == 0, res.output
    for name in ("ingest", "backtest", "status"):
        assert name in res.output


def test_history_ingest_help() -> None:
    res = runner.invoke(app, ["history", "ingest", "--help"])
    assert res.exit_code == 0, res.output
    assert "--download-first" in res.output
    assert "--force-tape" in res.output
    assert "--start-date" in res.output


def test_history_backtest_help() -> None:
    res = runner.invoke(app, ["history", "backtest", "--help"])
    assert res.exit_code == 0, res.output
    assert "--etl-dir" in res.output
    assert "--skip-1h" in res.output


def test_history_ingest_rejects_bad_date() -> None:
    res = runner.invoke(app, ["history", "ingest", "--start-date", "not-a-date"])
    assert res.exit_code != 0


def test_history_status_missing_dir(tmp_path: Path) -> None:
    res = runner.invoke(app, ["history", "status", "--etl-dir", str(tmp_path / "nope")])
    assert res.exit_code == 2
    assert "not found" in res.output


@needs_duckdb
def test_history_status_reports_coverage(tmp_path: Path) -> None:
    tape_dir = tmp_path / "tape"
    tape_dir.mkdir(parents=True)
    # Minimal schema-aligned tape fixtures for 2026-12-10 (15m) and 2026-12-11 (1h)
    duckdb = shutil.which("duckdb")
    assert duckdb is not None
    ddl = (
        "CREATE TABLE t AS "
        "SELECT '0xaaa' AS condition_id, 15 AS interval_mins, 1000 AS ts_ms UNION ALL "
        "SELECT '0xaaa', 15, 2000 UNION ALL "
        "SELECT '0xbbb', 60, 3000;"
    )
    out = tape_dir / "dt=2026-12-10.parquet"
    proc = subprocess.run(
        [duckdb, "-c", f"{ddl} COPY t TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD);"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    res = runner.invoke(app, ["history", "status", "--etl-dir", str(tmp_path)])
    assert res.exit_code == 0, res.output
    assert "2026-12-10" in res.output
    assert "days present: 1" in res.output
