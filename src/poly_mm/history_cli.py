"""Historical Polymarket tape CLI: download-first ingestion, coverage, backtest.

Wraps the research pipelines in ``scripts/ingest_historical_poly_tape.py``
(90-day PendulumFlow V3.1 L2 -> 1Hz L1 ETL) and
``scripts/audit_historical_tape_90d.py`` (coverage/hygiene audit + full-sample
production state-machine stress test) behind stable ``poly-mm history``
subcommands so dataset completion and backtests are one-command operations
from a repo checkout:

    poly-mm history ingest --start-date 2026-09-13 --end-date 2026-12-11
    poly-mm history status --etl-dir data/research/historical_tape_90d
    poly-mm history backtest --etl-dir data/research/historical_tape_90d

The heavy lifting stays in the scripts (they are the validated, reproducible
pipelines); this module only resolves paths, validates arguments, streams
their output, and propagates exit codes.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

history_app = typer.Typer(
    help=(
        "Historical Polymarket L2 tape: ingest/complete local 90d store, "
        "inspect coverage, run backtest audit."
    )
)
console = Console()

_REPO_ROOT = Path(__file__).resolve().parents[2]
_INGEST_SCRIPT = _REPO_ROOT / "scripts" / "ingest_historical_poly_tape.py"
_AUDIT_SCRIPT = _REPO_ROOT / "scripts" / "audit_historical_tape_90d.py"
_DEFAULT_ETL_DIR = "data/research/historical_tape_90d"
_DEFAULT_REPORT = "docs/research/new_15m_20261210/07_historical_etl_90d_audit.md"


def _check_date(value: str) -> str:
    try:
        date.fromisoformat(value)
    except ValueError:
        raise typer.BadParameter(f"Invalid date {value!r}, expected YYYY-MM-DD") from None
    return value


def _require_script(script: Path) -> Path:
    if not script.exists():
        console.print(
            Panel(
                f"Pipeline script not found: {script}\n"
                "The `history` commands wrap the repo research pipelines and "
                "must be run from a full repo checkout (scripts/ required).",
                title="poly-mm history",
                style="red",
            )
        )
        raise typer.Exit(code=2)
    return script


def _run_script(script: Path, args: list[str]) -> None:
    cmd = [sys.executable, "-u", str(script), *args]
    console.print(f"[dim]$ {' '.join(cmd)}[/dim]")
    proc = subprocess.run(cmd, cwd=str(_REPO_ROOT), check=False)
    if proc.returncode != 0:
        raise typer.Exit(code=proc.returncode)


@history_app.command("ingest")
def ingest_cmd(
    start_date: Annotated[
        str, typer.Option("--start-date", help="Start UTC date (YYYY-MM-DD)")
    ] = "2026-09-13",
    end_date: Annotated[
        str, typer.Option("--end-date", help="End UTC date (YYYY-MM-DD)")
    ] = "2026-12-11",
    out_dir: Annotated[
        str, typer.Option("--out-dir", help="Local Parquet store directory")
    ] = _DEFAULT_ETL_DIR,
    workers: Annotated[
        int,
        typer.Option("--workers", help="Parallel hourly download/processing workers"),
    ] = 12,
    download_first: Annotated[
        bool,
        typer.Option(
            "--download-first/--remote",
            help=(
                "Download-first: parallel curl whole hourly files to _raw/ "
                "then local DuckDB processing (default). --remote uses "
                "legacy remote-DuckDB scans."
            ),
        ),
    ] = True,
    force: Annotated[
        bool,
        typer.Option("--force", help="Rebuild catalog/spot/intel Parquet files"),
    ] = False,
    force_tape: Annotated[
        bool,
        typer.Option(
            "--force-tape",
            help=(
                "Rebuild tape dt=*.parquet even if present (repair partial "
                "days now that later archive hours published)"
            ),
        ),
    ] = False,
) -> None:
    """Ingest/complete historical tape (resumable; days skipped unless --force-tape)."""
    _check_date(start_date)
    _check_date(end_date)
    if end_date < start_date:
        raise typer.BadParameter("--end-date must be >= --start-date")
    script = _require_script(_INGEST_SCRIPT)
    args = [
        "--start-date",
        start_date,
        "--end-date",
        end_date,
        "--out-dir",
        out_dir,
        "--workers",
        str(workers),
    ]
    if download_first:
        args.append("--download-first")
    if force:
        args.append("--force")
    if force_tape:
        args.append("--force-tape")
    _run_script(script, args)


@history_app.command("backtest")
def backtest_cmd(
    etl_dir: Annotated[
        str, typer.Option("--etl-dir", help="Historical tape store directory")
    ] = _DEFAULT_ETL_DIR,
    report: Annotated[
        str, typer.Option("--report", help="Markdown audit report output path")
    ] = _DEFAULT_REPORT,
    workers: Annotated[int, typer.Option("--workers", help="Parallel replay workers")] = 6,
    skip_1h: Annotated[
        bool,
        typer.Option("--skip-1h", help="Skip 1h strategy bonus replays"),
    ] = False,
    skip_refs: Annotated[
        bool,
        typer.Option("--skip-refs", help="Skip reference-baseline strategy replays"),
    ] = False,
    ingest_wall_s: Annotated[
        float,
        typer.Option(
            "--ingest-wall-s",
            help="Ingestion wall seconds recorded in report header",
        ),
    ] = 0.0,
    engine: Annotated[
        str,
        typer.Option(
            "--engine",
            help="state-machine (production replay audit) or duckdb (Tier-1 raw-file screening)",
        ),
    ] = "state-machine",
    start_date: Annotated[
        str, typer.Option("--start-date", help="DuckDB engine: start UTC date")
    ] = "2026-09-13",
    end_date: Annotated[
        str, typer.Option("--end-date", help="DuckDB engine: end UTC date")
    ] = "2026-12-11",
    presets: Annotated[
        str,
        typer.Option(
            "--presets",
            help="DuckDB engine: comma list v1_c1,v2_c1,v1_d2,v2_d2",
        ),
    ] = "v2_c1",
    latencies: Annotated[
        str,
        typer.Option("--latencies", help="DuckDB engine: comma list ms e.g. 500,1500,3000"),
    ] = "500,1500,3000",
    stake: Annotated[
        float, typer.Option("--stake", help="DuckDB engine: fixed stake $/trade")
    ] = 10.0,
    kelly: Annotated[
        bool, typer.Option("--kelly", help="DuckDB engine: Calibrated Kelly sizing")
    ] = False,
    keep_raw: Annotated[
        bool, typer.Option("--keep-raw", help="DuckDB engine: keep downloaded raw hour files")
    ] = False,
    out_csv: Annotated[
        str,
        typer.Option("--out-csv", help="DuckDB engine: write all fills CSV here"),
    ] = "",
) -> None:
    """Run coverage audit + full-sample stress test (state-machine) or Tier-1 duckdb screening."""
    if engine == "duckdb":
        _check_date(start_date)
        _check_date(end_date)
        from pathlib import Path as _P

        from poly_mm.duckdb_backtest import PRESETS, EngineConfig, run_duckdb_backtest

        preset_names = tuple(p.strip() for p in presets.split(",") if p.strip())
        bad = [p for p in preset_names if p not in PRESETS]
        if bad:
            raise typer.BadParameter(f"Unknown presets {bad}; available: {sorted(PRESETS)}")
        cfg = EngineConfig(
            start_date=start_date,
            end_date=end_date,
            etl_dir=_P(etl_dir),
            presets=preset_names,
            latencies_ms=tuple(int(x) for x in latencies.split(",") if x.strip()),
            stake=stake,
            kelly=kelly,
            workers=max(workers, 12) if workers else 12,
            keep_raw=keep_raw,
        )
        result = run_duckdb_backtest(cfg)
        title = (
            f"DuckDB Tier-1 backtest ({start_date}..{end_date}, "
            f"{result['n_windows']} windows)"
        )
        table = Table(title=title)
        for col in (
            "preset|latency",
            "trades",
            "WR%",
            "PnL $",
            "ROI%",
            "$/day",
            "MaxDD $",
            "Sharpe",
        ):
            table.add_column(col, justify="right")
        for key in sorted(result["summary"]):
            s = result["summary"][key]
            table.add_row(
                key,
                str(s["trd"]),
                f"{100 * s['wr']:.1f}",
                f"{s['pnl']:+.1f}",
                f"{100 * s['roi']:+.1f}",
                f"{s['usd_day']:+.1f}",
                f"{s['max_dd']:.1f}",
                f"{s['sharpe']:.1f}",
            )
        console.print(table)
        if out_csv:
            import csv as _csv

            rows_all = [t for v in result["trades"].values() for t in v]
            fields = [
                "condition_id",
                "preset",
                "latency_ms",
                "window_start_sec",
                "interval_mins",
                "side",
                "won",
                "ask",
                "shares",
                "cost",
                "pnl",
                "tranche",
            ]
            with open(out_csv, "w", newline="") as f:
                w = _csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                w.writeheader()
                w.writerows(rows_all)
            console.print(f"Fills -> {out_csv} ({len(rows_all)} rows)")
        return
    if engine != "state-machine":
        raise typer.BadParameter(f"Unknown --engine {engine!r}; use state-machine or duckdb")
    script = _require_script(_AUDIT_SCRIPT)
    args = [
        "--etl-dir",
        etl_dir,
        "--report",
        report,
        "--workers",
        str(workers),
        "--ingest-wall-s",
        str(ingest_wall_s),
    ]
    if skip_1h:
        args.append("--skip-1h")
    if skip_refs:
        args.append("--skip-refs")
    _run_script(script, args)


def _duckdb_csv(query: str) -> list[list[str]]:
    proc = subprocess.run(
        ["duckdb", "-csv", "-noheader", "-c", query],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        console.print(
            Panel(
                f"duckdb query failed: {proc.stderr.strip()[:400]}",
                title="poly-mm history",
                style="red",
            )
        )
        raise typer.Exit(code=2)
    return [line.split(",") for line in proc.stdout.strip().splitlines() if line.strip()]


@history_app.command("status")
def status_cmd(
    etl_dir: Annotated[
        str, typer.Option("--etl-dir", help="Historical tape store directory")
    ] = _DEFAULT_ETL_DIR,
) -> None:
    """Show local store coverage: tape days, markets/ticks per day, catalog totals."""
    store = Path(etl_dir)
    if not store.exists():
        console.print(
            Panel(
                f"Store not found: {store}",
                title="poly-mm history status",
                style="red",
            )
        )
        raise typer.Exit(code=2)
    if shutil.which("duckdb") is None:
        console.print(
            Panel(
                "duckdb CLI not found on PATH (required for status).",
                title="poly-mm history status",
                style="red",
            )
        )
        raise typer.Exit(code=2)

    tape_dir = store / "tape"
    day_files = sorted(tape_dir.glob("dt=*.parquet")) if tape_dir.exists() else []
    table = Table(title=f"Historical tape store: {store}")
    table.add_column("UTC date")
    table.add_column("15m markets", justify="right")
    table.add_column("1h markets", justify="right")
    table.add_column("ticks", justify="right")
    total_ticks = 0
    present_dates: list[str] = []
    for f in day_files:
        day = f.stem.removeprefix("dt=")
        present_dates.append(day)
        rows = _duckdb_csv(
            "SELECT "
            "count(DISTINCT CASE WHEN interval_mins=15 THEN condition_id END), "
            "count(DISTINCT CASE WHEN interval_mins=60 THEN condition_id END), "
            f"count(*) FROM read_parquet('{f.resolve()}');"
        )
        m15, m60, ticks = (rows[0] + ["0", "0", "0"])[:3] if rows else ["0", "0", "0"]
        total_ticks += int(float(ticks or 0))
        table.add_row(day, m15, m60, f"{int(float(ticks or 0)):,}")
    console.print(table)

    missing: list[str] = []
    if present_dates:
        d0 = date.fromisoformat(present_dates[0])
        d1 = date.fromisoformat(present_dates[-1])
        cur = d0
        have = set(present_dates)
        while cur <= d1:
            if cur.isoformat() not in have:
                missing.append(cur.isoformat())
            cur += timedelta(days=1)
    summary = (
        f"days present: {len(day_files)}"
        + (f" ({present_dates[0]} .. {present_dates[-1]})" if present_dates else "")
        + f" | total ticks: {total_ticks:,}"
        + (f" | MISSING days: {', '.join(missing)}" if missing else " | no missing days in range")
    )
    cat = store / "catalog.parquet"
    if cat.exists():
        rows = _duckdb_csv(
            "SELECT count(*), "
            "count(DISTINCT CASE WHEN interval_mins=15 THEN condition_id END), "
            "count(DISTINCT CASE WHEN interval_mins=60 THEN condition_id END) "
            f"FROM read_parquet('{cat.resolve()}');"
        )
        if rows:
            summary += f" | catalog markets: {rows[0][0]} (15m={rows[0][1]}, 1h={rows[0][2]})"
    console.print(summary)


__all__ = ["history_app"]
