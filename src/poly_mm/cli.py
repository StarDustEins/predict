"""Rich Typer CLI for poly-mm (NautilusTrader 2.0 Polymarket Buy-Only MM)."""

from __future__ import annotations

import asyncio
import importlib.metadata
import json
import sys
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from poly_mm import __version__
from poly_mm.backtest import BacktestSummary, run_ablation_suite, run_backtest
from poly_mm.config import StrategyParams, load_params
from poly_mm.history_cli import history_app
from poly_mm.merge_worker import (
    BatchMergeRedeemWorker,
    RelayerBackend,
)
from poly_mm.node import (
    REGION_LATENCY_HINT,
    LiveCredentials,
    check_live_readiness,
)
from poly_mm.service import (
    ServiceManifest,
    StrategySlotSpec,
    build_multi_strategy_runtime,
    load_service_manifest,
    select_relayer_backend,
)
from poly_mm.storage import TradeStore
from poly_mm.telegram import TelegramNotifier

app = typer.Typer(
    name="poly-mm",
    help="Polymarket Buy-Only Favorite-Side Market Making system built on NautilusTrader 2.0.",
    no_args_is_help=True,
)
console = Console()


def _output_console(min_width: int = 128) -> Console:
    """Return a console wide enough to render full tables without column ellipsis."""
    if console.width < min_width:
        return Console(force_terminal=False, width=min_width)
    return console


class RelayerBackendChoice(StrEnum):
    """Selectable execution backend for gasless Merge/Redeem operations."""

    AUTO = "auto"
    NAUTILUS = "nautilus"
    POLYMARKET = "polymarket"
    DRY_RUN = "dry-run"


def _pkg_version(dist_name: str, module_name: str | None = None) -> str:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        pass
    if module_name:
        try:
            mod = __import__(module_name)
            return str(getattr(mod, "__version__", "installed"))
        except Exception:
            return "unavailable"
    return "unavailable"


def _resolve_config_dir() -> Path:
    cwd_cfg = Path.cwd() / "config"
    if cwd_cfg.is_dir():
        return cwd_cfg
    repo_cfg = Path(__file__).resolve().parent.parent.parent / "config"
    return repo_cfg


def _select_relayer_backend(
    choice: RelayerBackendChoice,
    creds: LiveCredentials,
    *,
    dry_run: bool,
) -> tuple[RelayerBackend, str]:
    return select_relayer_backend(choice.value, creds, dry_run=dry_run)


def _render_backtest_summary(summary: BacktestSummary) -> None:
    table = Table(
        title=f"Backtest Summary: {summary.name} "
        f"(windows={summary.n_windows}, cancel={summary.cancel_latency_ms}ms, "
        f"base={summary.base_latency_ms}ms)",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")

    pnl_style = "green" if summary.total_pnl >= 0 else "red"
    table.add_row("Total PnL (USDC)", f"[{pnl_style}]{summary.total_pnl:+.2f}[/{pnl_style}]")
    table.add_row("Avg Window PnL (USDC)", f"{summary.avg_window_pnl:+.2f}")
    table.add_row("Max Drawdown (USDC)", f"{summary.max_drawdown:.2f}")
    if (
        summary.initial_bankroll_usdc is not None
        and summary.final_equity_usdc is not None
        and summary.peak_equity_usdc is not None
        and summary.max_drawdown_pct is not None
    ):
        table.add_row(
            "Compounded Equity (USDC)",
            f"${summary.initial_bankroll_usdc:.2f} -> ${summary.final_equity_usdc:.2f} "
            f"(peak ${summary.peak_equity_usdc:.2f}, maxDD {summary.max_drawdown_pct:.1%})",
        )
    table.add_row(
        "Window Win Rate",
        f"{summary.win_rate:.1%} "
        f"({summary.winning_windows}W / {summary.losing_windows}L / {summary.flat_windows}F)",
    )
    table.add_row(
        "Orders Submitted / SELLs",
        f"{summary.orders_submitted} / {summary.sell_orders_submitted}",
    )
    table.add_row(
        "Maker / Taker Fills",
        f"{summary.maker_fills} / {summary.taker_fills} ({summary.maker_ratio:.1%} maker)",
    )
    table.add_row(
        "Merged Shares / Cash Recycled",
        f"{summary.merged_shares:.1f} / ${summary.cash_recycled:.2f}",
    )
    table.add_row("Total Taker Fees (USDC)", f"${summary.total_fees:.2f}")
    table.add_row("Total SL Flips", str(summary.total_flips))

    cancel_str = (
        ", ".join(f"{k}={v}" for k, v in sorted(summary.cancels_by_reason.items()))
        if summary.cancels_by_reason
        else "none"
    )
    table.add_row("Cancels by Reason", cancel_str)
    console.print(table)

    if summary.regime_breakdown:
        rt = Table(title="Per-Regime Breakdown", show_header=True, header_style="bold magenta")
        rt.add_column("Regime", style="bold")
        rt.add_column("Windows", justify="right")
        rt.add_column("W/L/F", justify="right")
        rt.add_column("Net PnL", justify="right")
        rt.add_column("Avg PnL", justify="right")
        rt.add_column("Maker", justify="right")
        rt.add_column("Taker", justify="right")
        rt.add_column("Merged", justify="right")
        for reg, rs in summary.regime_breakdown.items():
            st = "green" if rs.net_pnl >= 0 else "red"
            rt.add_row(
                reg,
                str(rs.windows),
                f"{rs.wins}/{rs.losses}/{rs.flat}",
                f"[{st}]{rs.net_pnl:+.2f}[/{st}]",
                f"{rs.avg_pnl:+.2f}",
                str(rs.maker_fills),
                str(rs.taker_fills),
                f"{rs.merged_shares:.1f}",
            )
        console.print(rt)


def _render_ablation_tables(summaries: list[BacktestSummary]) -> None:
    if not summaries:
        return
    out = _output_console(126)
    n_win = summaries[0].n_windows
    table = Table(
        title=f"NautilusTrader 2.0 Latency & Risk-Guard Ablation ({n_win} windows)",
        show_header=True,
        header_style="bold cyan",
        padding=(0, 1),
    )
    table.add_column("Scenario", style="bold", no_wrap=True)
    table.add_column("Cancel RTT", justify="right", no_wrap=True)
    table.add_column("Total PnL", justify="right", no_wrap=True)
    table.add_column("Max DD", justify="right", no_wrap=True)
    table.add_column("Win Rate", justify="right", no_wrap=True)
    table.add_column("Maker/Taker", justify="right", no_wrap=True)
    table.add_column("Maker %", justify="right", no_wrap=True)
    table.add_column("Fees", justify="right", no_wrap=True)
    table.add_column("Merged", justify="right", no_wrap=True)
    table.add_column("Flips", justify="right", no_wrap=True)
    table.add_column("SELLs", justify="right", no_wrap=True)

    for s in summaries:
        st = "green" if s.total_pnl >= 0 else "red"
        table.add_row(
            s.name,
            f"{s.cancel_latency_ms}ms",
            f"[{st}]{s.total_pnl:+.2f}[/{st}]",
            f"{s.max_drawdown:.2f}",
            f"{s.win_rate:.1%}",
            f"{s.maker_fills}/{s.taker_fills}",
            f"{s.maker_ratio:.1%}",
            f"${s.total_fees:.2f}",
            f"{s.merged_shares:.0f}",
            str(s.total_flips),
            str(s.sell_orders_submitted),
        )
    out.print(table)

    # Per-regime PnL matrix across scenarios
    regimes = list(summaries[0].regime_breakdown.keys())
    if regimes:
        rt = Table(
            title="Per-Regime PnL Comparison (USDC)",
            show_header=True,
            header_style="bold magenta",
            padding=(0, 1),
        )
        rt.add_column("Scenario", style="bold", no_wrap=True)
        for reg in regimes:
            rt.add_column(reg, justify="right", no_wrap=True)
        rt.add_column("CoM Cancels", justify="right", no_wrap=True)

        for s in summaries:
            com_cancels = (
                s.cancels_by_reason.get("cancel_on_move_500ms", 0)
                + s.cancels_by_reason.get("cancel_on_move_1500ms", 0)
                + s.cancels_by_reason.get("cancel_on_move_3000ms", 0)
                + s.cancels_by_reason.get("cancel_on_move_burst", 0)
                + s.cancels_by_reason.get("fair_value_breach", 0)
            )
            row = [s.name]
            for reg in regimes:
                rs = s.regime_breakdown.get(reg)
                val = rs.net_pnl if rs is not None else 0.0
                st = "green" if val >= 0 else "red"
                row.append(f"[{st}]{val:+.2f}[/{st}]")
            row.append(str(com_cancels))
            rt.add_row(*row)
        out.print(rt)


# ----------------------------------------------------------------------
# CLI Commands
# ----------------------------------------------------------------------


@app.callback()
def main() -> None:
    """Polymarket Buy-Only Favorite-Side MM CLI (NautilusTrader 2.0)."""


@app.command()
def version() -> None:
    """Print poly-mm, Python, nautilus_trader, and polymarket-client versions."""
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    nt_ver = _pkg_version("nautilus-trader", "nautilus_trader")
    pm_ver = _pkg_version("polymarket-client", "polymarket")

    table = Table(title="poly-mm Runtime Versions", show_header=True, header_style="bold cyan")
    table.add_column("Component", style="bold")
    table.add_column("Version")
    table.add_row("poly-mm", __version__)
    table.add_row("Python", py_ver)
    table.add_row("nautilus_trader", nt_ver)
    table.add_row("polymarket-client", pm_ver)
    console.print(table)


@app.command()
def doctor() -> None:
    """Validate runtime versions, credentials, Nautilus 2.0 configs, and all config/*.json files."""
    report = check_live_readiness()
    checks = report["checks"]

    table = Table(title="poly-mm Doctor Diagnostics", show_header=True, header_style="bold cyan")
    table.add_column("Check", style="bold")
    table.add_column("Status", justify="center")
    table.add_column("Details")

    def _badge(ok: bool, *, warn_only: bool = False) -> str:
        if ok:
            return "[green]OK[/green]"
        return "[yellow]WARN[/yellow]" if warn_only else "[red]FAIL[/red]"

    py_chk = checks["python"]
    table.add_row(
        "Python",
        _badge(py_chk["ok"]),
        f"{py_chk['version']} (required {py_chk['required']})",
    )
    nt_chk = checks["nautilus_trader"]
    table.add_row(
        "NautilusTrader",
        _badge(nt_chk["ok"]),
        f"{nt_chk['version']} (required {nt_chk['required']})",
    )
    pm_chk = checks["polymarket_client"]
    table.add_row("polymarket-client", _badge(pm_chk["ok"]), str(pm_chk["version"]))

    cfg_chk = checks["configs"]
    cfg_detail = (
        f"heartbeat={cfg_chk['heartbeat_enabled']}, "
        f"binance_spot_mode={cfg_chk['binance_spot_mode']}"
        if cfg_chk["ok"]
        else str(cfg_chk["error"])
    )
    table.add_row("Nautilus 2.0 Clients", _badge(cfg_chk["ok"]), cfg_detail)

    cred_chk = checks["credentials"]
    cred_detail = (
        f"trader_id={cred_chk['trader_id']}, sig={cred_chk['signature_type']}, "
        f"relayer={'set' if cred_chk['relayer_configured'] else 'unset'}"
        if cred_chk["ok"]
        else f"Missing live env: {', '.join(cred_chk['missing'])}"
    )
    table.add_row("Live Credentials", _badge(cred_chk["ok"], warn_only=True), cred_detail)

    reg_chk = checks["region"]
    reg_detail = (
        f"DEPLOY_REGION={reg_chk['deploy_region'] or 'unset'} "
        f"(recommended: {reg_chk['recommended']})"
    )
    table.add_row("Deploy Region", _badge(reg_chk["ok"], warn_only=True), reg_detail)
    console.print(table)

    # Validate all config/*.json files via StrategyParams (extra="forbid")
    config_dir = _resolve_config_dir()
    json_files = sorted(config_dir.glob("*.json")) if config_dir.is_dir() else []

    cfg_table = Table(
        title=f"Strategy Config Validation ({config_dir})",
        show_header=True,
        header_style="bold magenta",
    )
    cfg_table.add_column("File", style="bold")
    cfg_table.add_column("Status", justify="center")
    cfg_table.add_column("Summary")

    all_configs_ok = True
    for path in json_files:
        try:
            params: StrategyParams = load_params(path)
            dyn_part = (
                f" | dyn=on(max={params.dynamic_max_clip_shares:.0f}/"
                f"{params.dynamic_max_net_shares_cap:.0f})"
                if params.dynamic_sizing_enabled
                else ""
            )
            summary = (
                f"{params.symbol} {params.interval_mins}m | "
                f"type={params.strategy_type} | "
                f"clip={params.clip_shares:.0f}/{params.max_net_shares:.0f} | "
                f"theta={params.taker_fee_theta} | max_flips={params.max_flips} | "
                f"pyramid<={params.max_pyramid_cents:.2f} | "
                f"ma={'on' if params.needs_ma_engine else 'off'}{dyn_part}"
            )
            cfg_table.add_row(path.name, "[green]OK[/green]", summary)
        except Exception as exc:
            all_configs_ok = False
            cfg_table.add_row(path.name, "[red]FAIL[/red]", str(exc))

    if not json_files:
        all_configs_ok = False
        cfg_table.add_row("config/*.json", "[red]FAIL[/red]", "No JSON config files found")

    console.print(cfg_table)
    console.print(
        Panel(
            REGION_LATENCY_HINT,
            title="AWS eu-west-1 Latency Guidance",
            border_style="cyan",
        )
    )

    if not (py_chk["ok"] and nt_chk["ok"] and cfg_chk["ok"] and all_configs_ok):
        raise typer.Exit(code=1)


@app.command()
def backtest(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to StrategyParams JSON config."),
    ] = Path("config/btc_5m_small.json"),
    ablation: Annotated[
        bool,
        typer.Option("--ablation", help="Run 4-scenario latency & risk-guard ablation suite."),
    ] = False,
    windows: Annotated[
        int,
        typer.Option("--windows", "-w", min=1, help="Number of market windows to simulate."),
    ] = 24,
    cancel_latency_ms: Annotated[
        int,
        typer.Option("--cancel-latency-ms", min=0, help="Polymarket cancel latency in ms."),
    ] = 50,
    base_latency_ms: Annotated[
        int,
        typer.Option("--base-latency-ms", min=0, help="Base network latency in ms."),
    ] = 20,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Deterministic random seed."),
    ] = 42,
    spot_file: Annotated[
        Path | None,
        typer.Option(
            "--spot-file",
            help="Optional path to Binance 1s JSON bars ({ts: [o, h, l, c, v]}).",
        ),
    ] = None,
    initial_bankroll: Annotated[
        float | None,
        typer.Option(
            "--initial-bankroll",
            min=1.0,
            help="Optional starting bankroll (USDC) override when dynamic sizing is enabled.",
        ),
    ] = None,
    catalog: Annotated[
        Path | None,
        typer.Option(
            "--catalog",
            help="Optional NautilusTrader ParquetDataCatalog directory to replay.",
        ),
    ] = None,
    tearsheet: Annotated[
        Path | None,
        typer.Option(
            "--tearsheet",
            help="Export default nautilus_trader[visualization] HTML/PNG tearsheet to this path.",
        ),
    ] = None,
    theme: Annotated[
        str | None,
        typer.Option(
            "--theme",
            help="NautilusTrader tearsheet theme (e.g. nautilus_dark, plotly_white).",
        ),
    ] = None,
) -> None:
    """Run NautilusTrader 2.0 BacktestEngine with PortfolioAnalyzer metrics and tearsheet."""
    params = load_params(config)
    spot_path_str = str(spot_file) if spot_file is not None else None

    if ablation:
        summaries = run_ablation_suite(
            params,
            n_windows=windows,
            seed=seed,
            spot_file=spot_path_str,
            base_latency_ms=base_latency_ms,
        )
        _render_ablation_tables(summaries)
    elif catalog is not None or tearsheet is not None:
        from poly_mm.analytics import run_framework_backtest
        from poly_mm.strategies import default_registry

        spec = default_registry().get(params.strategy_type)
        result = run_framework_backtest(
            params,
            n_windows=windows,
            seed=seed,
            base_latency_ms=base_latency_ms,
            cancel_latency_ms=cancel_latency_ms,
            initial_bankroll_usdc=initial_bankroll or 1000.0,
            output_tearsheet=tearsheet,
            tearsheet_theme=theme,
            catalog_path=catalog,
            strategy_cls=spec.strategy_cls,
        )
        _render_backtest_summary(result.summary)
        _render_nautilus_metrics(result.metrics)
        if result.tearsheet_path is not None:
            console.print(f"[green]Tearsheet saved:[/green] {result.tearsheet_path}")
    else:
        summary = run_backtest(
            params,
            cancel_latency_ms=cancel_latency_ms,
            base_latency_ms=base_latency_ms,
            n_windows=windows,
            seed=seed,
            spot_file=spot_path_str,
            name=config.stem,
            initial_bankroll_usdc=initial_bankroll,
        )
        _render_backtest_summary(summary)


def _resolve_cli_tg_detail_flags(
    *,
    summary_only: bool,
    tg_fills: bool | None,
    tg_settlements: bool | None,
    tg_circuit_breakers: bool | None,
) -> tuple[bool | None, bool | None, bool | None]:
    """Resolve CLI detail notification switches, applying ``--tg-summary-only`` shorthand."""
    eff_fills = False if (summary_only and tg_fills is None) else tg_fills
    eff_settlements = False if (summary_only and tg_settlements is None) else tg_settlements
    return eff_fills, eff_settlements, tg_circuit_breakers


@app.command()
def paper(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to StrategyParams JSON config."),
    ] = Path("config/btc_5m_paper.json"),
    proxy: Annotated[
        str | None,
        typer.Option(
            "--proxy",
            help="HTTP/SOCKS proxy URL for Polymarket (and Binance if --binance-feed).",
        ),
    ] = None,
    binance_feed: Annotated[
        bool,
        typer.Option(
            "--binance-feed/--no-binance-feed",
            help="Enable legacy Binance Spot feed + REST warmup (default: disabled).",
        ),
    ] = False,
    base_latency_ms: Annotated[
        int,
        typer.Option("--base-latency-ms", min=0, help="Simulated order submission latency (ms)."),
    ] = 120,
    cancel_latency_ms: Annotated[
        int,
        typer.Option("--cancel-latency-ms", min=0, help="Simulated Cancel-on-Move latency (ms)."),
    ] = 120,
    data_dir: Annotated[
        Path,
        typer.Option("--data-dir", help="Directory for paper JSONL events and status snapshots."),
    ] = Path("data/paper"),
    heartbeat_sec: Annotated[
        int,
        typer.Option("--heartbeat-sec", min=5, help="Interval (sec) between status snapshots."),
    ] = 60,
    periods: Annotated[
        int,
        typer.Option("--periods", min=2, max=12, help="Number of rolling Up/Down periods to load."),
    ] = 6,
    log_level: Annotated[
        str,
        typer.Option("--log-level", help="NautilusTrader stdout log level."),
    ] = "INFO",
    tg: Annotated[
        bool,
        typer.Option("--tg/--no-tg", help="Enable Telegram push alerts (requires TG env vars)."),
    ] = True,
    tg_summary_mins: Annotated[
        int,
        typer.Option("--tg-summary-mins", min=5, help="Interval (mins) between TG summary pushes."),
    ] = 30,
    tg_summary_only: Annotated[
        bool,
        typer.Option(
            "--tg-summary-only",
            help="Suppress per-fill & per-window detail alerts (keep summary only).",
        ),
    ] = False,
    tg_fills: Annotated[
        bool | None,
        typer.Option("--tg-fills/--no-tg-fills", help="Toggle per-fill detail TG alerts."),
    ] = None,
    tg_settlements: Annotated[
        bool | None,
        typer.Option(
            "--tg-settlements/--no-tg-settlements",
            help="Toggle per-window settlement detail TG alerts.",
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Build and validate data-only LiveNode without connecting."),
    ] = False,
    initial_bankroll: Annotated[
        float | None,
        typer.Option(
            "--initial-bankroll",
            min=1.0,
            help="Optional starting paper bankroll (USDC) override when dynamic sizing is enabled.",
        ),
    ] = None,
) -> None:
    """Run real-time paper trading against live Polymarket feeds (zero-Binance default)."""
    eff_fills, eff_settlements, _ = _resolve_cli_tg_detail_flags(
        summary_only=tg_summary_only,
        tg_fills=tg_fills,
        tg_settlements=tg_settlements,
        tg_circuit_breakers=None,
    )
    manifest = ServiceManifest(
        service_name="poly-mm-paper",
        mode="paper",
        use_binance_feed=binance_feed,
        log_level=log_level,
        tg_summary_mins=tg_summary_mins,
        strategies=[StrategySlotSpec(config=str(config))],
    )
    runtime = build_multi_strategy_runtime(
        manifest,
        dry_run=dry_run,
        use_binance_feed=binance_feed,
        log_level=log_level,
        tg_enabled=tg,
        tg_summary_mins=tg_summary_mins,
        tg_notify_fills=eff_fills,
        tg_notify_settlements=eff_settlements,
        proxy=proxy,
        periods=periods,
        data_dir=data_dir,
        base_latency_ms=base_latency_ms,
        cancel_latency_ms=cancel_latency_ms,
        heartbeat_sec=heartbeat_sec,
        initial_bankroll_usdc=initial_bankroll,
    )

    if dry_run:
        console.print(
            runtime.render_dry_run_table(
                "Paper Trading Dry-Run Validation (Native SandboxExecutionClient)"
            )
        )
        runtime.close()
        return

    try:
        runtime.run_paper(logger=console)
    except KeyboardInterrupt:
        console.print("[yellow]Paper trading stopped cleanly.[/yellow]")
    finally:
        runtime.close()


@app.command()
def live(
    config: Annotated[
        list[Path] | None,
        typer.Option(
            "--config",
            "-c",
            help=(
                "Path(s) to StrategyParams JSON config(s). Pass multiple --config flags to run "
                "independent strategies (e.g. BTC 5m + 15m + 1h) inside one LiveNode."
            ),
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Build and validate LiveNode + Strategy + MergeWorker wiring without connecting.",
        ),
    ] = False,
    backend: Annotated[
        RelayerBackendChoice,
        typer.Option("--backend", help="Gasless Relayer backend for Merge/Redeem worker."),
    ] = RelayerBackendChoice.AUTO,
    proxy: Annotated[
        str | None,
        typer.Option(
            "--proxy",
            help="HTTP/SOCKS proxy URL for Polymarket (and Binance if --binance-feed).",
        ),
    ] = None,
    binance_feed: Annotated[
        bool,
        typer.Option(
            "--binance-feed/--no-binance-feed",
            help="Enable legacy Binance Spot feed + REST warmup (default: disabled).",
        ),
    ] = False,
    tg: Annotated[
        bool,
        typer.Option("--tg/--no-tg", help="Enable Telegram push alerts (requires TG env vars)."),
    ] = True,
    tg_summary_mins: Annotated[
        int,
        typer.Option("--tg-summary-mins", min=5, help="Interval (mins) between TG summary pushes."),
    ] = 30,
    tg_summary_only: Annotated[
        bool,
        typer.Option(
            "--tg-summary-only",
            help="Suppress per-fill & per-window detail alerts (keep summary only).",
        ),
    ] = False,
    tg_fills: Annotated[
        bool | None,
        typer.Option("--tg-fills/--no-tg-fills", help="Toggle per-fill detail TG alerts."),
    ] = None,
    tg_settlements: Annotated[
        bool | None,
        typer.Option(
            "--tg-settlements/--no-tg-settlements",
            help="Toggle per-window settlement detail TG alerts.",
        ),
    ] = None,
    tg_circuit_breakers: Annotated[
        bool | None,
        typer.Option(
            "--tg-circuit-breakers/--no-tg-circuit-breakers",
            help="Toggle risk circuit-breaker TG alerts.",
        ),
    ] = None,
    db_path: Annotated[
        str | None,
        typer.Option("--db-path", help="PostgreSQL DSN for live fills & window PnL "
                     "(default: POLY_MM_PG_DSN env or local TimescaleDB)."),
    ] = None,
    log_level: Annotated[
        str,
        typer.Option("--log-level", help="NautilusTrader stdout log level."),
    ] = "INFO",
) -> None:
    """Wire and launch (or dry-run validate) the NautilusTrader 2.0 LiveNode."""
    eff_fills, eff_settlements, eff_cb = _resolve_cli_tg_detail_flags(
        summary_only=tg_summary_only,
        tg_fills=tg_fills,
        tg_settlements=tg_settlements,
        tg_circuit_breakers=tg_circuit_breakers,
    )
    config_paths = list(config) if config else [Path("config/btc_5m_small.json")]
    manifest = ServiceManifest(
        service_name="poly-mm",
        mode="live",
        use_binance_feed=binance_feed,
        pg_dsn=db_path,
        backend=backend.value,
        log_level=log_level,
        tg_summary_mins=tg_summary_mins,
        strategies=[StrategySlotSpec(config=str(p)) for p in config_paths],
    )
    try:
        runtime = build_multi_strategy_runtime(
            manifest,
            dry_run=dry_run,
            use_binance_feed=binance_feed,
            backend=backend.value,
            pg_dsn=db_path,
            log_level=log_level,
            tg_enabled=tg,
            tg_summary_mins=tg_summary_mins,
            tg_notify_fills=eff_fills,
            tg_notify_settlements=eff_settlements,
            tg_notify_circuit_breakers=eff_cb,
            proxy=proxy,
        )
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from None

    if dry_run:
        if not runtime.multi_strategy and runtime.worker is not None:
            assert runtime.strategies[0].config.merge_callback == runtime.worker.enqueue_merge
            assert runtime.worker.on_merge_confirmed == runtime.strategies[0].confirm_merge
        console.print(
            runtime.render_dry_run_table(
                "LiveNode Dry-Run Validation (No Network / No Orders)"
            )
        )
        runtime.close()
        return

    try:
        asyncio.run(runtime.run_async(logger=console))
    except KeyboardInterrupt:
        console.print("[yellow]Shutdown requested; merge worker flushed cleanly.[/yellow]")
    finally:
        runtime.close()


@app.command()
def service(
    manifest: Annotated[
        Path,
        typer.Option(
            "--manifest",
            "-m",
            help="Path to declarative ServiceManifest JSON defining parallel strategies.",
        ),
    ],
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Build and validate the multi-strategy service without connecting.",
        ),
    ] = False,
    backend: Annotated[
        RelayerBackendChoice | None,
        typer.Option("--backend", help="Override gasless Relayer backend from manifest."),
    ] = None,
    db_path: Annotated[
        str | None,
        typer.Option(
            "--db-path",
            help="PostgreSQL DSN (default: POLY_MM_PG_DSN env or local TimescaleDB).",
        ),
    ] = None,
    log_level: Annotated[
        str | None,
        typer.Option("--log-level", help="Override NautilusTrader stdout log level."),
    ] = None,
    env_file: Annotated[
        Path | None,
        typer.Option("--env-file", help="Optional .env file path for credentials & proxy."),
    ] = None,
    proxy: Annotated[
        str | None,
        typer.Option(
            "--proxy",
            help="HTTP/SOCKS proxy URL override for Polymarket (and Binance if enabled).",
        ),
    ] = None,
    binance_feed: Annotated[
        bool | None,
        typer.Option(
            "--binance-feed/--no-binance-feed",
            help="Override manifest use_binance_feed (default: disabled / Polymarket-native).",
        ),
    ] = None,
    tg: Annotated[
        bool,
        typer.Option("--tg/--no-tg", help="Enable Telegram push alerts (requires TG env vars)."),
    ] = True,
    tg_summary_mins: Annotated[
        int | None,
        typer.Option("--tg-summary-mins", min=5, help="Override TG summary interval (mins)."),
    ] = None,
    tg_summary_only: Annotated[
        bool,
        typer.Option(
            "--tg-summary-only",
            help="Suppress per-fill & per-window detail alerts (keep summary only).",
        ),
    ] = False,
    tg_fills: Annotated[
        bool | None,
        typer.Option("--tg-fills/--no-tg-fills", help="Override per-fill detail TG alerts."),
    ] = None,
    tg_settlements: Annotated[
        bool | None,
        typer.Option(
            "--tg-settlements/--no-tg-settlements",
            help="Override per-window settlement detail TG alerts.",
        ),
    ] = None,
    tg_circuit_breakers: Annotated[
        bool | None,
        typer.Option(
            "--tg-circuit-breakers/--no-tg-circuit-breakers",
            help="Override risk circuit-breaker TG alerts.",
        ),
    ] = None,
    tg_lifecycle: Annotated[
        bool | None,
        typer.Option(
            "--tg-lifecycle/--no-tg-lifecycle",
            help="Override service STARTED/STOPPED TG alerts.",
        ),
    ] = None,
    tg_summary: Annotated[
        bool | None,
        typer.Option(
            "--tg-summary/--no-tg-summary",
            help="Override periodic TG summary stats push.",
        ),
    ] = None,
    tg_paper_monitors: Annotated[
        bool | None,
        typer.Option(
            "--tg-paper-monitors/--no-tg-paper-monitors",
            help="Override inclusion of paper monitors in TG summary cards.",
        ),
    ] = None,
    base_latency_ms: Annotated[
        int | None,
        typer.Option(
            "--base-latency-ms",
            min=0,
            help="Override paper/sandbox base & taker latency in ms.",
        ),
    ] = None,
    cancel_latency_ms: Annotated[
        int | None,
        typer.Option(
            "--cancel-latency-ms",
            min=0,
            help="Override paper/sandbox cancel latency in ms.",
        ),
    ] = None,
) -> None:
    """Run (or dry-run validate) a multi-strategy parallel service from a JSON manifest."""
    eff_fills, eff_settlements, eff_cb = _resolve_cli_tg_detail_flags(
        summary_only=tg_summary_only,
        tg_fills=tg_fills,
        tg_settlements=tg_settlements,
        tg_circuit_breakers=tg_circuit_breakers,
    )
    try:
        loaded_manifest = load_service_manifest(manifest)
        runtime = build_multi_strategy_runtime(
            loaded_manifest,
            dry_run=dry_run,
            use_binance_feed=binance_feed,
            backend=backend.value if backend is not None else None,
            pg_dsn=db_path,
            log_level=log_level,
            tg_enabled=tg,
            tg_summary_mins=tg_summary_mins,
            tg_notify_fills=eff_fills,
            tg_notify_settlements=eff_settlements,
            tg_notify_circuit_breakers=eff_cb,
            tg_notify_lifecycle=tg_lifecycle,
            tg_notify_summary=tg_summary,
            tg_include_paper_monitors=tg_paper_monitors,
            proxy=proxy,
            env_file=env_file,
            base_latency_ms=base_latency_ms,
            cancel_latency_ms=cancel_latency_ms,
        )
    except Exception as exc:
        console.print(f"[red]Failed to initialize service manifest {manifest}:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if dry_run:
        title = (
            f"Service Dry-Run Validation: {loaded_manifest.service_name} "
            f"({loaded_manifest.mode.upper()})"
        )
        console.print(runtime.render_dry_run_table(title))
        runtime.close()
        return

    try:
        if loaded_manifest.mode == "paper":
            runtime.run_paper(logger=console)
        else:
            asyncio.run(runtime.run_async(logger=console))
    except KeyboardInterrupt:
        console.print("[yellow]Service shutdown requested; flushed cleanly.[/yellow]")
    finally:
        runtime.close()


DEFAULT_ALL_STRATEGIES_MANIFEST = Path("config/research/live_service_btc_hybrid_1h_har.json")


def _resolve_default_manifest(manifest: Path) -> Path:
    if manifest.exists():
        return manifest
    repo_candidate = Path(__file__).resolve().parent.parent.parent / manifest
    if repo_candidate.exists():
        return repo_candidate
    return manifest


@app.command("start")
def start_all(
    manifest: Annotated[
        Path,
        typer.Option(
            "--manifest",
            "-m",
            help="Manifest path (default: unified 9-strategy production manifest).",
        ),
    ] = DEFAULT_ALL_STRATEGIES_MANIFEST,
    paper: Annotated[
        bool,
        typer.Option(
            "--paper",
            help="Force ALL strategies in the manifest to run in simulated paper mode.",
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Validate all strategies without connecting or submitting orders.",
        ),
    ] = False,
    db_path: Annotated[
        str | None,
        typer.Option(
            "--db-path",
            help="PostgreSQL DSN (default: POLY_MM_PG_DSN env or local TimescaleDB).",
        ),
    ] = None,
    log_level: Annotated[
        str | None,
        typer.Option("--log-level", help="Override NautilusTrader stdout log level."),
    ] = None,
    env_file: Annotated[
        Path | None,
        typer.Option("--env-file", help="Optional .env file path for credentials & proxy."),
    ] = None,
    proxy: Annotated[
        str | None,
        typer.Option("--proxy", help="HTTP/SOCKS proxy URL override."),
    ] = None,
    tg: Annotated[
        bool,
        typer.Option("--tg/--no-tg", help="Enable Telegram alerts & command poller."),
    ] = True,
    tg_summary_mins: Annotated[
        int | None,
        typer.Option("--tg-summary-mins", min=5, help="Override TG summary interval (mins)."),
    ] = None,
    tg_summary_only: Annotated[
        bool,
        typer.Option(
            "--tg-summary-only",
            help="Suppress per-fill & per-window detail alerts (keep summary only).",
        ),
    ] = False,
) -> None:
    """One-command launcher for ALL configured strategies in a single NautilusTrader service."""
    resolved_manifest = _resolve_default_manifest(manifest)
    eff_fills, eff_settlements, eff_cb = _resolve_cli_tg_detail_flags(
        summary_only=tg_summary_only,
        tg_fills=None,
        tg_settlements=None,
        tg_circuit_breakers=None,
    )
    try:
        loaded_manifest = load_service_manifest(resolved_manifest)
        if paper:
            loaded_manifest = loaded_manifest.model_copy(
                update={
                    "mode": "paper",
                    "strategies": [
                        s.model_copy(update={"mode": "paper"})
                        for s in loaded_manifest.strategies
                    ],
                }
            )
        runtime = build_multi_strategy_runtime(
            loaded_manifest,
            dry_run=dry_run,
            pg_dsn=db_path,
            log_level=log_level,
            tg_enabled=tg,
            tg_summary_mins=tg_summary_mins,
            tg_notify_fills=eff_fills,
            tg_notify_settlements=eff_settlements,
            tg_notify_circuit_breakers=eff_cb,
            proxy=proxy,
            env_file=env_file,
        )
    except Exception as exc:
        console.print(f"[red]Failed to start all strategies ({resolved_manifest}):[/red] {exc}")
        raise typer.Exit(code=1) from None

    if dry_run:
        title = (
            f"All-Strategies Dry-Run: {loaded_manifest.service_name} "
            f"({loaded_manifest.mode.upper()}, {len(runtime.slots)} strategies)"
        )
        console.print(runtime.render_dry_run_table(title))
        runtime.close()
        return

    try:
        if loaded_manifest.mode == "paper":
            runtime.run_paper(logger=console)
        else:
            asyncio.run(runtime.run_async(logger=console))
    except KeyboardInterrupt:
        console.print("[yellow]All-strategies service stopped cleanly.[/yellow]")
    finally:
        runtime.close()


@app.command("test-merge")
def test_merge(
    condition_id: Annotated[
        str,
        typer.Option("--condition-id", help="Polymarket market condition_id (0x...)."),
    ],
    shares: Annotated[
        float,
        typer.Option("--shares", min=0.01, help="Matched Up+Down shares to merge."),
    ],
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run/--no-dry-run",
            help="Use in-memory DryRunRelayerBackend (default) or execute via live Relayer.",
        ),
    ] = True,
    backend: Annotated[
        RelayerBackendChoice,
        typer.Option("--backend", help="Relayer backend when --no-dry-run is set."),
    ] = RelayerBackendChoice.AUTO,
) -> None:
    """Test gasless batch merge execution (dry-run by default)."""
    creds = LiveCredentials.from_env()
    relayer_backend, backend_label = _select_relayer_backend(backend, creds, dry_run=dry_run)

    confirmed: list[tuple[str, float]] = []
    worker = BatchMergeRedeemWorker(
        backend=relayer_backend,
        min_merge_shares=0.0,
        on_merge_confirmed=lambda cid, qty: confirmed.append((cid, qty)),
    )
    worker.enqueue_merge(condition_id, shares)
    merged_markets = asyncio.run(worker.flush_merges())

    table = Table(title="Gasless Merge Execution Test", show_header=True, header_style="bold cyan")
    table.add_column("Field", style="bold")
    table.add_column("Value")
    table.add_row("Mode", "DRY-RUN" if dry_run else "LIVE RELAYER")
    table.add_row("Backend", backend_label)
    table.add_row("Condition ID", condition_id)
    table.add_row("Requested Shares", f"{shares:.4f}")
    table.add_row("Merged Markets", str(merged_markets))
    table.add_row("Total Merged Shares", f"{worker.stats.total_merged_shares:.4f}")
    table.add_row("Errors", str(worker.stats.errors))
    table.add_row("Confirmed Callbacks", str(len(confirmed)))
    console.print(table)

    if merged_markets < 1:
        raise typer.Exit(code=1)


@app.command("test-tg")
def test_tg(
    message: Annotated[
        str,
        typer.Option("--message", "-m", help="Test message text to send via Telegram."),
    ] = "🤖 [poly-mm] Telegram 推送通道测试成功！",
    proxy: Annotated[
        str | None,
        typer.Option("--proxy", help="Optional HTTP/SOCKS proxy URL."),
    ] = None,
) -> None:
    """Send a single synchronous test push to Telegram using TELEGRAM_BOT_TOKEN/CHAT_ID."""
    creds = LiveCredentials.from_env()
    notifier = TelegramNotifier.from_env(proxy_url=proxy or creds.polymarket_proxy_url)
    if not notifier.enabled:
        console.print("[red]TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set in environment.[/red]")
        raise typer.Exit(code=1)
    ok = notifier.send_sync(message)
    notifier.stop()
    if not ok:
        console.print("[red]Telegram push failed (check token/chat_id/proxy).[/red]")
        raise typer.Exit(code=1)
    console.print("[green]Telegram test message sent successfully.[/green]")


@app.command("tg-summary")
def tg_summary(
    manifest: Annotated[
        Path,
        typer.Option(
            "--manifest",
            "-m",
            help="Path to ServiceManifest JSON "
            "(reads live + paper strategy stats from PostgreSQL).",
        ),
    ] = Path("config/research/live_service_btc_hybrid_1h_har.json"),
    db_path: Annotated[
        str | None,
        typer.Option(
            "--db-path",
            help="PostgreSQL DSN (default: POLY_MM_PG_DSN env or local TimescaleDB).",
        ),
    ] = None,
    card: Annotated[
        str,
        typer.Option("--card", help="Card type to render: summary, paper, or help."),
    ] = "summary",
    send: Annotated[
        bool,
        typer.Option("--send/--no-send", help="Push rendered card to Telegram."),
    ] = False,
    proxy: Annotated[
        str | None,
        typer.Option("--proxy", help="Optional HTTP/SOCKS proxy URL."),
    ] = None,
) -> None:
    """Render (and optionally push) the beautified periodic Telegram summary card."""
    from datetime import datetime, timedelta, timezone

    from poly_mm.service import _read_paper_monitor_row, _resolve_unique_strategy_ids
    from poly_mm.telegram import (
        format_paper_monitors_card,
        format_service_lifecycle_alert,
        format_tg_help_card,
    )

    loaded = load_service_manifest(manifest)
    eff_dsn = db_path if db_path is not None else loaded.pg_dsn
    enabled = loaded.enabled_strategies
    params_list = [load_params(slot.config) for slot in enabled]
    sids = _resolve_unique_strategy_ids(enabled, params_list, mode=loaded.mode)

    rows: list[dict[str, object]] = []
    live_pnl = 0.0
    for slot, p, sid in zip(enabled, params_list, sids, strict=True):
        slot_mode = (slot.mode or loaded.mode).upper()
        w, lo, pnl = TradeStore.query_target_stats(
            eff_dsn,
            mode=slot_mode,
            symbol=p.symbol,
            interval_mins=p.interval_mins,
            strategy_id=sid.value,
        )
        if slot_mode == "LIVE":
            live_pnl += pnl
        row: dict[str, object] = {
            "id": sid.value,
            "label": slot.label or p.strategy_label or sid.value,
            "strategy_type": p.strategy_type,
            "symbol": p.symbol,
            "interval_mins": p.interval_mins,
            "mode": slot_mode,
            "wins": w,
            "losses": lo,
            "pnl": pnl,
        }
        if slot_mode == "LIVE":
            budget_pct = (
                slot.allocated_budget_pct
                if slot.allocated_budget_pct is not None
                else p.allocated_budget_pct
            )
            if budget_pct is not None:
                row["budget_pct"] = budget_pct
            else:
                budget = slot.allocated_budget_usdc or p.allocated_budget_usdc
                if budget is not None:
                    row["budget_usdc"] = budget
        rows.append(row)

    if loaded.tg_include_paper_monitors:
        for mon in loaded.enabled_paper_monitors:
            rows.append(_read_paper_monitor_row(mon))

    bj_now = datetime.now(timezone(timedelta(hours=8))).strftime("%m-%d %H:%M:%S")
    kind = card.strip().lower()
    if kind == "paper":
        paper_rows = [r for r in rows if str(r.get("mode") or "").upper() == "PAPER"]
        rendered = format_paper_monitors_card(time_bj=bj_now, paper_strategies=paper_rows)
    elif kind == "help":
        rendered = format_tg_help_card()
    else:
        rendered = format_service_lifecycle_alert(
            mode=loaded.mode.upper(),
            event="SUMMARY",
            time_bj=bj_now,
            service_name=loaded.service_name,
            strategies=rows,
            total_pnl=live_pnl,
        )

    console.print(rendered)
    if send:
        creds = LiveCredentials.from_env()
        notifier = TelegramNotifier.from_env(proxy_url=proxy or creds.polymarket_proxy_url)
        if not notifier.enabled:
            console.print("[red]TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set.[/red]")
            raise typer.Exit(code=1)
        ok = notifier.send_sync(rendered)
        notifier.stop()
        if not ok:
            console.print("[red]Telegram push failed.[/red]")
            raise typer.Exit(code=1)
        console.print("[green]Telegram summary card sent successfully.[/green]")


@app.command("stats")
def stats(
    db: Annotated[
        str | None,
        typer.Option(
            "--db",
            help="PostgreSQL DSN (default: POLY_MM_PG_DSN env or local TimescaleDB).",
        ),
    ] = None,
    mode: Annotated[
        str | None,
        typer.Option("--mode", help="Optional mode filter (LIVE or PAPER)."),
    ] = None,
    symbol: Annotated[
        str | None,
        typer.Option("--symbol", help="Optional symbol filter (e.g. BTC, ETH)."),
    ] = None,
) -> None:
    """Query PG trade history and window PnL summary (safe while bot is running).

    Without ``--mode``, LIVE and PAPER are rendered as separate tables so
    paper PnL never blends into live statistics.
    """
    if mode is None:
        for m in ("LIVE", "PAPER"):
            _stats_table(db=db, mode=m, symbol=symbol)
        return
    _stats_table(db=db, mode=mode.upper(), symbol=symbol)


def _stats_table(*, db: str | None, mode: str, symbol: str | None) -> None:
    """Render one stats table for a single mode (never mixes modes)."""
    from poly_mm.db import resolve_dsn

    dsn = db or resolve_dsn()
    dsn_display = dsn
    if "://" in dsn_display and "@" in dsn_display:
        scheme, rest = dsn_display.split("://", 1)
        creds, host = rest.split("@", 1)
        dsn_display = f"{scheme}://{creds.split(':', 1)[0]}:***@{host}"

    res = TradeStore.query_summary(db, mode=mode, symbol=symbol)
    if not res.get("exists"):
        console.print(f"[red]PostgreSQL ledger unreachable or empty:[/red] {dsn_display}")
        raise typer.Exit(code=1)

    w = res["windows"]
    f = res["fills"]
    traded = int(w.get("traded_windows") or 0)
    wins = int(w.get("wins") or 0)
    losses = int(w.get("losses") or 0)
    wr = (wins / traded * 100.0) if traded else 0.0
    vol = float(w.get("total_volume") or 0.0)
    pnl = float(w.get("total_pnl") or 0.0)
    roi = (pnl / vol * 100.0) if vol > 0 else 0.0
    tot_fills = int(f.get("total_fills") or 0)
    maker_fills = int(f.get("maker_fills") or 0)
    maker_pct = (maker_fills / tot_fills * 100.0) if tot_fills else 0.0

    filter_parts = [
        p
        for p in (mode, symbol.upper() if symbol else None)
        if p
    ]
    title_suffix = f" [{' '.join(filter_parts)}]" if filter_parts else ""
    table = Table(
        title=f"PG Trade Ledger ({dsn_display}){title_suffix}",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    pnl_color = "green" if pnl >= 0 else "red"
    table.add_row("Net PnL (USDC)", f"[{pnl_color}]{pnl:+.2f}[/{pnl_color}]")
    table.add_row("ROI / Volume", f"{roi:+.2f}% / ${vol:.2f}")
    table.add_row("Traded Windows (W/L)", f"{traded} ({wins}W / {losses}L · {wr:.1f}% WR)")
    table.add_row("Fills (Maker %)", f"{tot_fills} ({maker_pct:.1f}% Maker)")
    merged_sh = float(w.get("merged_shares") or 0.0)
    tot_fees = float(w.get("total_fees") or 0.0)
    table.add_row("Merged / Fees", f"{merged_sh:.1f} sh / ${tot_fees:.4f}")
    console.print(table)

    by_symbol = res.get("by_symbol") or []
    if len(by_symbol) > 1:
        st_table = Table(
            title="Per-Symbol Breakdown",
            show_header=True,
            header_style="bold blue",
        )
        st_table.add_column("Mode")
        st_table.add_column("Symbol", style="bold")
        st_table.add_column("Interval", justify="right")
        st_table.add_column("Traded (W/L · WR)", justify="right")
        st_table.add_column("Volume", justify="right")
        st_table.add_column("Net PnL", justify="right")
        st_table.add_column("ROI", justify="right")
        st_table.add_column("Fills (Maker %)", justify="right")
        st_table.add_column("Merged", justify="right")
        for row in by_symbol:
            s_traded = int(row.get("traded_windows") or 0)
            s_wins = int(row.get("wins") or 0)
            s_losses = int(row.get("losses") or 0)
            s_wr = (s_wins / s_traded * 100.0) if s_traded else 0.0
            s_vol = float(row.get("total_volume") or 0.0)
            s_pnl = float(row.get("total_pnl") or 0.0)
            s_roi = (s_pnl / s_vol * 100.0) if s_vol > 0 else 0.0
            s_fills = int(row.get("total_fills") or 0)
            s_maker = int(row.get("maker_fills") or 0)
            s_maker_pct = (s_maker / s_fills * 100.0) if s_fills else 0.0
            s_merged = float(row.get("merged_shares") or 0.0)
            s_color = "green" if s_pnl >= 0 else "red"
            st_table.add_row(
                str(row["mode"]),
                str(row["symbol"]),
                f"{row['interval_mins']}m",
                f"{s_traded} ({s_wins}W/{s_losses}L · {s_wr:.1f}%)",
                f"${s_vol:.2f}",
                f"[{s_color}]{s_pnl:+.2f}[/{s_color}]",
                f"{s_roi:+.2f}%",
                f"{s_fills} ({s_maker_pct:.1f}%)",
                f"{s_merged:.1f} sh",
            )
        console.print(st_table)

    recent = res.get("recent_windows") or []
    if recent:
        rt = Table(title="Recent Settled Windows", show_header=True, header_style="bold magenta")
        rt.add_column("Time (BJ)")
        rt.add_column("Target")
        rt.add_column("Cost", justify="right")
        rt.add_column("Net PnL", justify="right")
        rt.add_column("Cum PnL", justify="right")
        for r in recent:
            st = "green" if r["net_pnl"] >= 0 else "red"
            rt.add_row(
                str(r["settled_at_bj"]),
                f"{r['mode']} {r['symbol']} {r['interval_mins']}m",
                f"${r['total_cost']:.2f}",
                f"[{st}]{r['net_pnl']:+.2f}[/{st}]",
                f"{r['cumulative_pnl']:+.2f}",
            )
        console.print(rt)


def _render_nautilus_metrics(metrics: object) -> None:
    """Render native NautilusTrader PortfolioAnalyzer statistics table."""
    to_dict = getattr(metrics, "to_dict", None)
    if not callable(to_dict):
        return
    data = to_dict()
    mt = Table(
        title="NautilusTrader PortfolioAnalyzer Metrics",
        show_header=True,
        header_style="bold green",
    )
    mt.add_column("Group", style="bold")
    mt.add_column("Statistic", style="cyan")
    mt.add_column("Value", justify="right")
    for grp_key, grp_label in (
        ("stats_returns", "Returns"),
        ("stats_general", "General"),
    ):
        section = data.get(grp_key) or {}
        for k, v in section.items():
            val_str = f"{v:.4f}" if isinstance(v, float) else str(v)
            mt.add_row(grp_label, str(k), val_str)
    console.print(mt)


@app.command("strategies")
def list_strategies() -> None:
    """List all registered NautilusTrader Strategy classes in StrategyRegistry."""
    from poly_mm.strategies import default_registry

    registry = default_registry()
    table = Table(
        title="Registered NautilusTrader Strategies",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("strategy_type", style="bold")
    table.add_column("Strategy Class")
    table.add_column("Default Label")
    table.add_column("Binance Feed", justify="center")
    table.add_column("Description")
    for spec in registry.list_specs():
        cls_path = f"{spec.strategy_cls.__module__}.{spec.strategy_cls.__name__}"
        feed = "[yellow]yes[/yellow]" if spec.requires_binance_feed else "[green]no[/green]"
        table.add_row(
            spec.strategy_type,
            cls_path,
            spec.default_label,
            feed,
            spec.description,
        )
    console.print(table)


@app.command("catalog-ingest")
def catalog_ingest(
    db: Annotated[
        str | None,
        typer.Option(
            "--db",
            help="Source PostgreSQL DSN containing market_tape "
            "(default: POLY_MM_PG_DSN env or local TimescaleDB).",
        ),
    ] = None,
    catalog: Annotated[
        Path,
        typer.Option("--catalog", help="Target NautilusTrader ParquetDataCatalog directory."),
    ] = Path("data/catalog"),
    symbol: Annotated[
        str,
        typer.Option("--symbol", help="Market symbol to ingest (e.g. BTC, ETH, SOL)."),
    ] = "BTC",
    interval_mins: Annotated[
        int,
        typer.Option("--interval-mins", min=1, help="Window duration in minutes."),
    ] = 5,
    limit_windows: Annotated[
        int | None,
        typer.Option("--limit-windows", min=1, help="Optional max windows to ingest."),
    ] = None,
) -> None:
    """Ingest PG market_tape into a native NautilusTrader ParquetDataCatalog."""
    from poly_mm.data import PolymarketParquetCatalog

    cat = PolymarketParquetCatalog(catalog)
    summary = cat.ingest_pg_market_tape(
        db,
        symbol=symbol,
        interval_mins=interval_mins,
        limit_windows=limit_windows,
    )
    info = cat.summary()
    table = Table(title="NautilusTrader ParquetDataCatalog Ingest", header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Catalog Path", str(info["catalog_path"]))
    table.add_row("Windows Ingested", str(summary.windows_ingested))
    table.add_row("Instruments Written", str(summary.instruments_written))
    table.add_row("QuoteTicks Written", str(summary.quotes_written))
    table.add_row("Parquet Files", str(info["parquet_file_count"]))
    console.print(table)


@app.command("visualize")
def visualize(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to StrategyParams JSON config."),
    ] = Path("config/research/btc_5m_pure_taker_canary.json"),
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output HTML or PNG tearsheet path."),
    ] = Path("data/reports/tearsheet.html"),
    windows: Annotated[
        int,
        typer.Option("--windows", "-w", min=1, help="Number of windows to simulate."),
    ] = 16,
    catalog: Annotated[
        Path | None,
        typer.Option("--catalog", help="Optional ParquetDataCatalog path to replay."),
    ] = None,
    theme: Annotated[
        str | None,
        typer.Option("--theme", help="Tearsheet theme (e.g. nautilus_dark, plotly_white)."),
    ] = None,
    base_latency_ms: Annotated[
        int,
        typer.Option("--base-latency-ms", min=0, help="Base network latency (ms)."),
    ] = 50,
    cancel_latency_ms: Annotated[
        int,
        typer.Option("--cancel-latency-ms", min=0, help="Cancel latency (ms)."),
    ] = 50,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Random seed for synthetic window generation."),
    ] = 42,
) -> None:
    """Run NautilusTrader framework backtest and export default Plotly tearsheet."""
    from poly_mm.analytics import run_framework_backtest
    from poly_mm.strategies import default_registry

    params = load_params(config)
    spec = default_registry().get(params.strategy_type)
    result = run_framework_backtest(
        params,
        n_windows=windows,
        seed=seed,
        base_latency_ms=base_latency_ms,
        cancel_latency_ms=cancel_latency_ms,
        output_tearsheet=output,
        tearsheet_theme=theme,
        catalog_path=catalog,
        strategy_cls=spec.strategy_cls,
    )
    _render_backtest_summary(result.summary)
    _render_nautilus_metrics(result.metrics)
    console.print(
        Panel(
            "Default NautilusTrader tearsheet generated:\n"
            f"[bold cyan]{result.tearsheet_path}[/bold cyan]",
            title="nautilus_trader[visualization]",
            border_style="green",
        )
    )


# ------------------------------------------------------------------
# Permanent Portfolio Risk-Tiering & Dynamic Allocation CLI
# ------------------------------------------------------------------

risk_app = typer.Typer(
    help="Permanent portfolio risk-tiering, dynamic % pool allocation, and paper demotion controls."
)
app.add_typer(risk_app, name="risk")
app.add_typer(history_app, name="history")


def _evaluate_manifest_risk(
    manifest_path: Path,
    *,
    dsn: str | None = None,
    wallet_equity_usdc: float | None = None,
    apply: bool = False,
    allow_upgrades: bool = False,
) -> tuple[Any, Path]:
    from poly_mm.risk_allocator import (
        PersistedRiskState,
        evaluate_portfolio_risk,
    )
    from poly_mm.service import _resolve_unique_strategy_ids, load_service_manifest
    from poly_mm.storage import TradeStore

    loaded = load_service_manifest(manifest_path)
    eff_dsn = dsn if dsn is not None else loaded.pg_dsn
    enabled = loaded.enabled_strategies
    params_list = [load_params(slot.config) for slot in enabled]
    sids = _resolve_unique_strategy_ids(enabled, params_list, mode=loaded.mode)

    live_entries = [
        (slot, p, sid)
        for slot, p, sid in zip(enabled, params_list, sids, strict=True)
        if (slot.mode or loaded.mode) == "live"
    ]
    prev_states = TradeStore.query_strategy_risk_states(eff_dsn) if eff_dsn else {}

    raw_bases = [
        float(
            slot.allocated_budget_pct
            or p.allocated_budget_pct
            or (1.0 / max(1, len(live_entries)))
        )
        for slot, p, _ in live_entries
    ]
    base_sum = sum(raw_bases) or 1.0
    norm_bases = [b / base_sum if base_sum > 1.0 else b for b in raw_bases]

    metrics_list = []
    for (slot, p, sid), base_w in zip(live_entries, norm_bases, strict=True):
        prev = prev_states.get(sid.value)
        m = TradeStore.build_strategy_performance_metrics(
            eff_dsn,
            strategy_id=sid.value,
            label=slot.label or p.strategy_label or sid.value,
            base_weight_pct=base_w,
            rolling_window=loaded.portfolio_risk.rolling_window_trades,
            since_utc=prev.evaluation_epoch_utc if prev is not None else None,
            demoted_at_utc=prev.demoted_at_utc if prev is not None else None,
            dust_streak_min_cost_usdc=loaded.portfolio_risk.dust_streak_min_cost_usdc,
        )
        metrics_list.append(m)

    plan = evaluate_portfolio_risk(
        metrics_list,
        previous_states=prev_states,
        wallet_equity_usdc=wallet_equity_usdc,
        config=loaded.portfolio_risk,
        allow_upgrades=allow_upgrades,
    )
    if apply:
        for dec in plan.decisions.values():
            TradeStore.upsert_strategy_risk_state(
                eff_dsn,
                PersistedRiskState(
                    strategy_id=dec.strategy_id,
                    tier=dec.tier,
                    allocated_budget_pct=dec.allocated_budget_pct,
                    bet_size_mode=dec.bet_size_mode,
                    risk_scale=dec.risk_scale,
                    reason=dec.reason,
                    updated_at_utc=plan.evaluated_at_utc,
                    demoted_at_utc=dec.demoted_at_utc,
                    evaluation_epoch_utc=dec.evaluation_epoch_utc,
                    manual_override=dec.manual_override,
                ),
            )
            if dec.changed:
                TradeStore.record_risk_tier_event(
                    eff_dsn,
                    strategy_id=dec.strategy_id,
                    prev_tier=dec.previous_tier.value if dec.previous_tier else None,
                    new_tier=dec.tier.value,
                    allocated_budget_pct=dec.allocated_budget_pct,
                    bet_size_mode=dec.bet_size_mode.value,
                    reason=dec.reason,
                    wallet_equity_usdc=wallet_equity_usdc,
                    net_pnl=dec.metrics.net_pnl,
                    trades=dec.metrics.trades,
                )
    return plan, eff_dsn


def _render_risk_plan_table(plan: Any, dsn: str | None) -> None:
    from poly_mm.risk_allocator import format_tier_badge
    from poly_mm.storage import TradeStore

    eq_label = (
        f"Wallet=${plan.wallet_equity_usdc:.2f}"
        if plan.wallet_equity_usdc is not None
        else "Wallet=auto"
    )
    table = Table(
        title=(
            f"Portfolio Risk Allocation ({eq_label} | "
            f"Allocated={plan.total_allocated_pct * 100:.1f}% | "
            f"Idle={plan.idle_cash_pct * 100:.1f}%)"
        ),
        header_style="bold cyan",
    )
    table.add_column("Strategy", style="bold")
    table.add_column("Tier")
    table.add_column("W/L", justify="right")
    table.add_column("PnL / ROI", justify="right")
    table.add_column("Roll / DD", justify="right")
    table.add_column("Base -> Dyn%", justify="right")
    table.add_column("Pool $", justify="right")
    table.add_column("Bet Mode")
    table.add_column("Reason")

    for d in plan.decisions.values():
        m = d.metrics
        wl = f"{m.wins}W/{m.losses}L" if m.trades > 0 else "0/0"
        pnl_s = f"{m.net_pnl:+.2f} ({m.roi * 100:+.1f}%)" if m.trades > 0 else "-"
        roll_s = f"{m.rolling_pnl:+.2f} / DD${m.drawdown_usdc:.2f}" if m.trades > 0 else "-"
        pct_s = f"{d.base_weight_pct * 100:.0f}% -> {d.allocated_budget_pct * 100:.1f}%"
        pool_s = f"${d.allocated_budget_usdc:.2f}" if d.allocated_budget_usdc is not None else "-"
        bet_s = (
            f"{d.bet_size_mode.value} ({d.risk_scale:.2f}x)"
            if d.bet_size_mode.value == "PERCENTAGE"
            else d.bet_size_mode.value
        )
        table.add_row(
            f"{d.label}\n[dim]{d.strategy_id}[/dim]",
            format_tier_badge(d.tier),
            wl,
            pnl_s,
            roll_s,
            pct_s,
            pool_s,
            bet_s,
            d.reason,
        )
    console.print(table)

    events = TradeStore.query_recent_risk_events(dsn, limit=8) if dsn else []
    if events:
        ev_tbl = Table(title="Recent Risk Tier Events", header_style="bold magenta")
        ev_tbl.add_column("Time (BJ)")
        ev_tbl.add_column("Strategy")
        ev_tbl.add_column("Transition")
        ev_tbl.add_column("Dyn%")
        ev_tbl.add_column("Reason")
        for ev in events:
            ev_tbl.add_row(
                str(ev["ts_bj"]),
                str(ev["strategy_id"]),
                f"{ev['prev_tier'] or 'INIT'} -> {ev['new_tier']}",
                f"{float(ev['allocated_budget_pct']) * 100:.1f}%",
                str(ev["reason"]),
            )
        console.print(ev_tbl)


@risk_app.command("status")
def risk_status(
    manifest: Annotated[
        Path,
        typer.Option("--manifest", "-m", help="Path to ServiceManifest JSON."),
    ] = Path("config/research/live_service_btc_hybrid_1h_har.json"),
    db_path: Annotated[
        str | None,
        typer.Option(
            "--db-path",
            help="PostgreSQL DSN (default: POLY_MM_PG_DSN env or local TimescaleDB).",
        ),
    ] = None,
    wallet: Annotated[
        float | None,
        typer.Option("--wallet", help="Reference wallet equity (USDC) for dollar preview."),
    ] = None,
    allow_upgrades: Annotated[
        bool,
        typer.Option(
            "--allow-upgrades",
            help="Preview 06:00 daily-maintenance upgrade evaluation instead of intraday ratchet.",
        ),
    ] = False,
) -> None:
    """Inspect live portfolio risk tiers, dynamic % pools, bet modes, and audit history."""
    plan, eff_dsn = _evaluate_manifest_risk(
        manifest,
        dsn=db_path,
        wallet_equity_usdc=wallet,
        apply=False,
        allow_upgrades=allow_upgrades,
    )
    _render_risk_plan_table(plan, eff_dsn)


@risk_app.command("evaluate")
def risk_evaluate(
    manifest: Annotated[
        Path,
        typer.Option("--manifest", "-m", help="Path to ServiceManifest JSON."),
    ] = Path("config/research/live_service_btc_hybrid_1h_har.json"),
    db_path: Annotated[
        str | None,
        typer.Option(
            "--db-path",
            help="PostgreSQL DSN (default: POLY_MM_PG_DSN env or local TimescaleDB).",
        ),
    ] = None,
    wallet: Annotated[
        float | None,
        typer.Option("--wallet", help="Reference wallet equity (USDC) for evaluation."),
    ] = None,
    apply: Annotated[
        bool,
        typer.Option("--apply", help="Persist evaluated risk states & events into PostgreSQL."),
    ] = False,
    allow_upgrades: Annotated[
        bool,
        typer.Option(
            "--allow-upgrades",
            help="Allow tier upgrades & pool expansions (reserved for daily 06:00 maintenance).",
        ),
    ] = False,
) -> None:
    """Evaluate (dry-run by default, or --apply) portfolio risk tiers against the PG ledger."""
    plan, eff_dsn = _evaluate_manifest_risk(
        manifest,
        dsn=db_path,
        wallet_equity_usdc=wallet,
        apply=apply,
        allow_upgrades=allow_upgrades,
    )
    _render_risk_plan_table(plan, eff_dsn)
    if apply:
        console.print(f"[green]Persisted portfolio risk state to {eff_dsn}.[/green]")


@risk_app.command("demote")
def risk_demote(
    strategy_id: Annotated[str, typer.Argument(help="StrategyId to demote to Shadow Paper.")],
    manifest: Annotated[
        Path,
        typer.Option("--manifest", "-m", help="Path to ServiceManifest JSON."),
    ] = Path("config/research/live_service_btc_hybrid_1h_har.json"),
    db_path: Annotated[
        str | None,
        typer.Option(
            "--db-path",
            help="PostgreSQL DSN (default: POLY_MM_PG_DSN env or local TimescaleDB).",
        ),
    ] = None,
    reason: Annotated[
        str,
        typer.Option("--reason", "-r", help="Audit reason for manual demotion."),
    ] = "manual_demote_to_paper",
    lock_paper: Annotated[
        bool,
        typer.Option(
            "--lock-paper/--allow-daily-recovery",
            help="Lock in paper until manual promote (default) or allow 06:00 auto-recovery.",
        ),
    ] = True,
) -> None:
    """Demote a live strategy to Shadow Paper immediately (hot-applied by running service)."""
    from datetime import UTC, datetime

    from poly_mm.risk_allocator import BetSizeMode, PersistedRiskState, RiskTier
    from poly_mm.service import load_service_manifest
    from poly_mm.storage import TradeStore

    loaded = load_service_manifest(manifest)
    eff_dsn = db_path if db_path is not None else loaded.pg_dsn
    prev_map = TradeStore.query_strategy_risk_states(eff_dsn) if eff_dsn else {}
    prev = prev_map.get(strategy_id)
    now_utc = datetime.now(UTC).isoformat()

    TradeStore.upsert_strategy_risk_state(
        eff_dsn,
        PersistedRiskState(
            strategy_id=strategy_id,
            tier=RiskTier.DEMOTED_PAPER,
            allocated_budget_pct=0.0,
            bet_size_mode=BetSizeMode.PAPER_ONLY,
            risk_scale=0.0,
            reason=reason,
            updated_at_utc=now_utc,
            demoted_at_utc=now_utc,
            evaluation_epoch_utc=prev.evaluation_epoch_utc if prev else None,
            manual_override="FORCE_PAPER" if lock_paper else None,
        ),
    )
    TradeStore.record_risk_tier_event(
        eff_dsn,
        strategy_id=strategy_id,
        prev_tier=prev.tier.value if prev else None,
        new_tier=RiskTier.DEMOTED_PAPER.value,
        allocated_budget_pct=0.0,
        bet_size_mode=BetSizeMode.PAPER_ONLY.value,
        reason=reason,
    )
    console.print(
        f"[bold red]Demoted {strategy_id} -> DEMOTED_PAPER[/bold red] in {eff_dsn} "
        "(running service hot-applies on next rebalance tick)."
    )


@risk_app.command("promote")
def risk_promote(
    strategy_id: Annotated[
        str, typer.Argument(help="StrategyId to promote back to live probation.")
    ],
    manifest: Annotated[
        Path,
        typer.Option("--manifest", "-m", help="Path to ServiceManifest JSON."),
    ] = Path("config/research/live_service_btc_hybrid_1h_har.json"),
    db_path: Annotated[
        str | None,
        typer.Option(
            "--db-path",
            help="PostgreSQL DSN (default: POLY_MM_PG_DSN env or local TimescaleDB).",
        ),
    ] = None,
    reason: Annotated[
        str,
        typer.Option("--reason", "-r", help="Audit reason for promoting back to probation."),
    ] = "manual_promote_probation",
) -> None:
    """Promote a paper-demoted strategy back to live minimum-quota probation."""
    from datetime import UTC, datetime

    from poly_mm.risk_allocator import BetSizeMode, PersistedRiskState, RiskTier
    from poly_mm.service import load_service_manifest
    from poly_mm.storage import TradeStore

    loaded = load_service_manifest(manifest)
    eff_dsn = db_path if db_path is not None else loaded.pg_dsn
    prev_map = TradeStore.query_strategy_risk_states(eff_dsn) if eff_dsn else {}
    prev = prev_map.get(strategy_id)
    now_utc = datetime.now(UTC).isoformat()
    min_pct = loaded.portfolio_risk.small_loss_min_pct

    TradeStore.upsert_strategy_risk_state(
        eff_dsn,
        PersistedRiskState(
            strategy_id=strategy_id,
            tier=RiskTier.SMALL_LOSS,
            allocated_budget_pct=min_pct,
            bet_size_mode=BetSizeMode.MIN_FLOOR,
            risk_scale=0.5,
            reason=reason,
            updated_at_utc=now_utc,
            demoted_at_utc=None,
            evaluation_epoch_utc=now_utc,
            manual_override="PROBATION",
        ),
    )
    TradeStore.record_risk_tier_event(
        eff_dsn,
        strategy_id=strategy_id,
        prev_tier=prev.tier.value if prev else None,
        new_tier=RiskTier.SMALL_LOSS.value,
        allocated_budget_pct=min_pct,
        bet_size_mode=BetSizeMode.MIN_FLOOR.value,
        reason=reason,
    )
    console.print(
        f"[bold green]Promoted {strategy_id} -> SMALL_LOSS (probation {min_pct:.0%}, min-bet)"
        f"[/bold green] in {eff_dsn}.\n"
        "[dim]Note: if the strategy booted in ShadowPaper mode at service startup, "
        "restart poly-mm.service cleanly when flat to re-attach live execution.[/dim]"
    )


# ------------------------------------------------------------------
# Production Operations CLI: Health, Latency, Env Audit & Zero-Loss Upgrade
# ------------------------------------------------------------------

ops_app = typer.Typer(
    help="Server health, network latency benchmark, environment audit, and zero-loss upgrades."
)
app.add_typer(ops_app, name="ops")


def _render_server_health(srv: Any) -> None:
    table = Table(
        title=f"Server Health — {srv.hostname} ({srv.platform_summary})",
        header_style="bold cyan",
    )
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    la_s = f"{srv.load_avg[0]} / {srv.load_avg[1]} / {srv.load_avg[2]}" if srv.load_avg else "n/a"
    table.add_row("CPU / Load (1/5/15m)", f"{srv.cpu_count} vCPU | {la_s}")
    if srv.ram_total_mb is not None:
        table.add_row(
            "Memory",
            f"avail {srv.ram_avail_mb:.0f} MB / {srv.ram_total_mb:.0f} MB "
            f"({srv.ram_used_pct:.1f}% used)",
        )
    table.add_row(
        f"Disk ({srv.disk_path})",
        f"free {srv.disk_free_gb:.1f} GB / {srv.disk_total_gb:.1f} GB "
        f"({srv.disk_used_pct:.1f}% used)",
    )
    table.add_row("Open FD Limit", f"soft={srv.nofile_soft} | hard={srv.nofile_hard}")
    if srv.db_path:
        table.add_row(
            "PostgreSQL Ledger",
            (
                f"{srv.db_path} | size={srv.db_size_mb:.2f}MB "
                f"integrity={'OK' if srv.db_integrity_ok else 'FAIL'} "
                f"open_checkpoints={srv.open_checkpoints}"
            )
            if srv.db_exists
            else f"{srv.db_path} (unreachable)",
        )
    if srv.systemd.available:
        sd = srv.systemd
        table.add_row(
            f"systemd ({sd.unit})",
            f"state={sd.active_state}/{sd.sub_state} pid={sd.main_pid} "
            f"restarts={sd.n_restarts} rss={sd.memory_mb}MB err_1h={sd.recent_error_count}",
        )
    console.print(table)


def _render_latency_report(lat: Any) -> None:
    skew_tag = (
        f"Clock Skew={lat.clock_skew_ms:+.1f}ms ({lat.clock_source})"
        if lat.clock_skew_ms is not None
        else "Clock Skew=n/a"
    )
    table = Table(
        title=f"Network Latency Benchmark ({skew_tag})",
        header_style="bold cyan",
    )
    table.add_column("Endpoint", style="bold")
    table.add_column("OK", justify="right")
    table.add_column("TCP p50", justify="right")
    table.add_column("TLS p50", justify="right")
    table.add_column("TTFB p50", justify="right")
    table.add_column("TTFB p95", justify="right")
    table.add_column("Jitter", justify="right")
    table.add_column("Status / Note")

    for ep in lat.endpoints:
        ok_s = f"{ep.successes}/{ep.samples}"
        tcp_s = f"{ep.tcp_p50_ms:.1f}ms" if ep.tcp_p50_ms is not None else "-"
        tls_s = f"{ep.tls_p50_ms:.1f}ms" if ep.tls_p50_ms is not None else "-"
        p50_s = f"{ep.ttfb_p50_ms:.1f}ms" if ep.ttfb_p50_ms is not None else "-"
        p95_s = f"{ep.ttfb_p95_ms:.1f}ms" if ep.ttfb_p95_ms is not None else "-"
        jit_s = f"{ep.jitter_ms:.1f}ms" if ep.jitter_ms is not None else "-"
        note = ep.error or (f"HTTP {ep.http_status}" if ep.http_status else "OK")
        if ep.clock_skew_ms is not None:
            note += f" (skew {ep.clock_skew_ms:+.0f}ms)"
        table.add_row(ep.name, ok_s, tcp_s, tls_s, p50_s, p95_s, jit_s, note)
    console.print(table)


def _render_env_audit(report: Any) -> None:
    color = {"A": "green", "B": "cyan", "C": "yellow", "FAIL": "red"}[report.grade]
    table = Table(
        title=(
            f"Trading Environment Assessment — Grade [{color}]{report.grade}[/{color}] "
            f"({report.score}/100 | PASS={report.passed} WARN={report.warnings} "
            f"FAIL={report.failures})"
        ),
        header_style="bold cyan",
    )
    table.add_column("Category", style="bold")
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Detail")
    for item in report.checks:
        st_color = {"PASS": "green", "WARN": "yellow", "FAIL": "red"}[item.status]
        table.add_row(
            item.category,
            item.name,
            f"[{st_color}]{item.status}[/{st_color}]",
            item.detail,
        )
    console.print(table)


@ops_app.command("health")
def ops_health(
    manifest: Annotated[
        Path,
        typer.Option("--manifest", "-m", help="Path to ServiceManifest JSON."),
    ] = Path("config/research/live_service_btc_hybrid_1h_har.json"),
    db_path: Annotated[
        str | None,
        typer.Option(
            "--db-path",
            help="PostgreSQL DSN (default: POLY_MM_PG_DSN env or local TimescaleDB).",
        ),
    ] = None,
    service_name: Annotated[
        str,
        typer.Option("--service", help="Systemd service unit name."),
    ] = "poly-mm.service",
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Print JSON output."),
    ] = False,
) -> None:
    """Inspect server CPU/RAM/Disk, PG ledger size/integrity, checkpoints, and systemd status."""
    from poly_mm.ops import collect_server_health
    from poly_mm.service import load_service_manifest

    eff_dsn = db_path
    if eff_dsn is None and manifest.exists():
        eff_dsn = load_service_manifest(manifest).pg_dsn
    srv = collect_server_health(dsn=eff_dsn, service_name=service_name)
    if as_json:
        console.print(json.dumps(srv.to_dict(), indent=2))
        return
    _render_server_health(srv)


@ops_app.command("latency")
def ops_latency(
    samples: Annotated[
        int,
        typer.Option("--samples", "-n", min=1, max=20, help="Probes per endpoint."),
    ] = 5,
    timeout: Annotated[
        float,
        typer.Option("--timeout", min=1.0, max=30.0, help="Per-probe timeout seconds."),
    ] = 5.0,
    proxy: Annotated[
        str | None,
        typer.Option("--proxy", help="Optional HTTP/HTTPS proxy URL."),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Print JSON output."),
    ] = False,
) -> None:
    """Benchmark TCP/TLS/HTTP/WS latency and clock skew against Polymarket, Binance & TG."""
    from poly_mm.ops import run_network_latency_suite

    lat = run_network_latency_suite(samples=samples, timeout_sec=timeout, proxy_url=proxy)
    if as_json:
        console.print(json.dumps(lat.to_dict(), indent=2))
        return
    _render_latency_report(lat)


@ops_app.command("env-check")
def ops_env_check(
    manifest: Annotated[
        Path,
        typer.Option("--manifest", "-m", help="Path to ServiceManifest JSON."),
    ] = Path("config/research/live_service_btc_hybrid_1h_har.json"),
    db_path: Annotated[
        str | None,
        typer.Option(
            "--db-path",
            help="PostgreSQL DSN (default: POLY_MM_PG_DSN env or local TimescaleDB).",
        ),
    ] = None,
    service_name: Annotated[
        str,
        typer.Option("--service", help="Systemd service unit name."),
    ] = "poly-mm.service",
    skip_latency: Annotated[
        bool,
        typer.Option("--skip-latency", help="Skip live network latency probes."),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Print JSON output."),
    ] = False,
) -> None:
    """Evaluate trading environment readiness (0-100 score and A/B/C/FAIL grade)."""
    from poly_mm.ops import evaluate_environment

    report = evaluate_environment(
        manifest_path=manifest if manifest.exists() else None,
        dsn=db_path,
        service_name=service_name,
        include_latency=not skip_latency,
    )
    if as_json:
        console.print(json.dumps(report.to_dict(), indent=2))
        return
    _render_env_audit(report)


@ops_app.command("audit")
def ops_audit(
    manifest: Annotated[
        Path,
        typer.Option("--manifest", "-m", help="Path to ServiceManifest JSON."),
    ] = Path("config/research/live_service_btc_hybrid_1h_har.json"),
    db_path: Annotated[
        str | None,
        typer.Option(
            "--db-path",
            help="PostgreSQL DSN (default: POLY_MM_PG_DSN env or local TimescaleDB).",
        ),
    ] = None,
    service_name: Annotated[
        str,
        typer.Option("--service", help="Systemd service unit name."),
    ] = "poly-mm.service",
    samples: Annotated[
        int,
        typer.Option("--samples", "-n", min=1, max=20, help="Latency probes per endpoint."),
    ] = 5,
    proxy: Annotated[
        str | None,
        typer.Option("--proxy", help="Optional proxy URL for latency probes."),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Print JSON output."),
    ] = False,
) -> None:
    """Run all-in-one Server Health + Network Latency + Environment Readiness Audit."""
    from poly_mm.ops import evaluate_environment, run_network_latency_suite

    lat = run_network_latency_suite(samples=samples, proxy_url=proxy)
    report = evaluate_environment(
        manifest_path=manifest if manifest.exists() else None,
        dsn=db_path,
        service_name=service_name,
        latency_report=lat,
        include_latency=True,
    )
    if as_json:
        console.print(json.dumps(report.to_dict(), indent=2))
        return
    if report.server is not None:
        _render_server_health(report.server)
    if report.latency is not None:
        _render_latency_report(report.latency)
    _render_env_audit(report)


@ops_app.command("checkpoints")
def ops_checkpoints(
    manifest: Annotated[
        Path,
        typer.Option("--manifest", "-m", help="Path to ServiceManifest JSON."),
    ] = Path("config/research/live_service_btc_hybrid_1h_har.json"),
    db_path: Annotated[
        str | None,
        typer.Option(
            "--db-path",
            help="PostgreSQL DSN (default: POLY_MM_PG_DSN env or local TimescaleDB).",
        ),
    ] = None,
) -> None:
    """List crash-safe / zero-loss upgrade open-position checkpoints in PostgreSQL."""
    from poly_mm.service import load_service_manifest
    from poly_mm.storage import TradeStore

    eff_dsn = db_path if db_path is not None else load_service_manifest(manifest).pg_dsn
    rows = TradeStore.query_open_position_checkpoints(eff_dsn)
    table = Table(
        title=f"Open Position Checkpoints ({eff_dsn})",
        header_style="bold cyan",
    )
    table.add_column("Strategy", style="bold")
    table.add_column("Market")
    table.add_column("Condition ID")
    table.add_column("Up / Dn / Merged", justify="right")
    table.add_column("Cost $", justify="right")
    table.add_column("Pend Redeem $", justify="right")
    table.add_column("Updated (UTC)")
    for r in rows:
        table.add_row(
            str(r["strategy_id"]),
            f"{r['symbol']} {r['interval_mins']}m",
            str(r["condition_id"])[:14],
            f"{r['up_shares']:.1f} / {r['dn_shares']:.1f} / {r['merged_shares']:.1f}",
            f"${r['total_cost']:.2f}",
            f"${r['pending_redeem_usdc']:.2f}",
            str(r["updated_at_utc"])[:19],
        )
    if not rows:
        console.print(f"[dim]No active open-position checkpoints in {eff_dsn} (all flat).[/dim]")
        return
    console.print(table)


@ops_app.command("upgrade")
def ops_upgrade(
    manifest: Annotated[
        Path,
        typer.Option("--manifest", "-m", help="Path to ServiceManifest JSON."),
    ] = Path("config/research/live_service_btc_hybrid_1h_har.json"),
    service_name: Annotated[
        str,
        typer.Option("--service", help="Systemd service unit name."),
    ] = "poly-mm.service",
    mode: Annotated[
        str,
        typer.Option("--mode", help="Restart mode: 'checkpoint' (instant zero-loss) or 'drain'."),
    ] = "checkpoint",
    drain_timeout: Annotated[
        float,
        typer.Option("--drain-timeout", min=5.0, help="Max wait seconds in drain mode."),
    ] = 180.0,
    verify_sec: Annotated[
        float,
        typer.Option("--verify-sec", min=1.0, help="Post-restart health verification window."),
    ] = 12.0,
    skip_dry_run: Annotated[
        bool,
        typer.Option("--skip-dry-run", help="Skip pre-flight manifest dry-run."),
    ] = False,
    dry_run_only: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate pre-flight without restarting systemd."),
    ] = False,
    force_unverified_live: Annotated[
        bool,
        typer.Option(
            "--force-unverified-live",
            help="Override Shadow-Paper promotion gate for structural LIVE changes (audited).",
        ),
    ] = False,
    skip_promotion_gate: Annotated[
        bool,
        typer.Option("--skip-promotion-gate", help="Disable Layer-1 promotion gate check."),
    ] = False,
) -> None:
    """Zero-loss upgrade & restart (pre-flight dry-run -> promotion gate -> restart -> verify)."""
    from poly_mm.ops import safe_upgrade_restart

    clean_mode = mode.strip().lower()
    if clean_mode not in ("checkpoint", "drain"):
        console.print("[red]--mode must be 'checkpoint' or 'drain'[/red]")
        raise typer.Exit(code=2)

    res = safe_upgrade_restart(
        manifest_path=manifest,
        service_name=service_name,
        mode=clean_mode,  # type: ignore[arg-type]
        drain_timeout_sec=drain_timeout,
        verify_sec=verify_sec,
        skip_dry_run=skip_dry_run,
        execute_restart=not dry_run_only,
        enforce_promotion_gate=not skip_promotion_gate,
        force_unverified_live=force_unverified_live,
    )
    border = "green" if res.ok else "red"
    console.print(
        Panel(
            f"Mode: {res.mode} | Service: {res.service_name}\n"
            f"Dry-Run: {'PASS' if res.dry_run_ok else 'FAIL'} | "
            f"PID: {res.new_pid} | State: {res.active_state} | "
            f"Restarts: {res.n_restarts} | ERR(1h): {res.recent_errors}\n"
            f"Checkpoints: pre={res.pre_checkpoints} -> post={res.post_checkpoints} | "
            f"Duration: {res.duration_sec:.1f}s\n"
            f"Result: {res.message}",
            title="Zero-Loss Upgrade / Restart",
            border_style=border,
        )
    )
    if not res.ok:
        raise typer.Exit(code=1)


@ops_app.command("archive-cold")
def ops_archive_cold(
    manifest: Annotated[
        Path,
        typer.Option("--manifest", "-m", help="Path to ServiceManifest JSON."),
    ] = Path("config/research/live_service_btc_hybrid_1h_har.json"),
    db_path: Annotated[
        str | None,
        typer.Option(
            "--db-path",
            help="PostgreSQL DSN (default: POLY_MM_PG_DSN env or local TimescaleDB).",
        ),
    ] = None,
    cold_dir: Annotated[
        Path | None,
        typer.Option(
            "--cold-dir",
            help="Kept for CLI compatibility; cold data lives in PG *_cold tables (ignored).",
        ),
    ] = None,
    tape_hot_days: Annotated[
        int,
        typer.Option("--tape-hot-days", min=1, help="Days to retain market_tape in hot DB."),
    ] = 7,
    order_events_hot_days: Annotated[
        int,
        typer.Option(
            "--order-events-hot-days", min=1, help="Days to retain order_events in hot DB."
        ),
    ] = 14,
) -> None:
    """Zero-loss hot->cold archive: move aged telemetry to PG *_cold tables."""
    from poly_mm.service import load_service_manifest
    from poly_mm.storage import TradeStore

    eff_dsn = db_path if db_path is not None else load_service_manifest(manifest).pg_dsn
    res = TradeStore.archive_cold_telemetry(
        eff_dsn,
        cold_dir=cold_dir,
        market_tape_hot_days=tape_hot_days,
        order_events_hot_days=order_events_hot_days,
        wal_truncate=True,
    )
    console.print(
        f"[green]Cold-archived {eff_dsn}[/green]: "
        f"market_tape={res['tape_archived']} rows, "
        f"order_events={res['order_events_archived']} rows -> {res['cold_files'] or 'none'} | "
        f"hot size {res['size_before_mb']:.2f}MB -> {res['size_after_mb']:.2f}MB"
    )


@ops_app.command("prune-db")
def ops_prune_db(
    manifest: Annotated[
        Path,
        typer.Option("--manifest", "-m", help="Path to ServiceManifest JSON."),
    ] = Path("config/research/live_service_btc_hybrid_1h_har.json"),
    db_path: Annotated[
        str | None,
        typer.Option(
            "--db-path",
            help="PostgreSQL DSN (default: POLY_MM_PG_DSN env or local TimescaleDB).",
        ),
    ] = None,
    tape_days: Annotated[
        int,
        typer.Option("--tape-days", min=1, help="Retention days for market_tape rows."),
    ] = 7,
    order_events_days: Annotated[
        int,
        typer.Option("--order-events-days", min=1, help="Retention days for order_events rows."),
    ] = 14,
    vacuum: Annotated[
        bool,
        typer.Option(
            "--vacuum",
            help="Kept for CLI compatibility; autovacuum handles space reuse (no-op).",
        ),
    ] = False,
) -> None:
    """Prune old market_tape/order_events while preserving all fills, windows & risk ledgers."""
    from poly_mm.service import load_service_manifest
    from poly_mm.storage import TradeStore

    eff_dsn = db_path if db_path is not None else load_service_manifest(manifest).pg_dsn
    res = TradeStore.prune_old_telemetry(
        eff_dsn,
        market_tape_days=tape_days,
        order_events_days=order_events_days,
        wal_truncate=True,
        vacuum=vacuum,
    )
    console.print(
        f"[green]Pruned {eff_dsn}[/green]: "
        f"market_tape=-{res['tape_deleted']} rows, "
        f"order_events=-{res['order_events_deleted']} rows | "
        f"size {res['size_before_mb']:.2f}MB -> {res['size_after_mb']:.2f}MB"
    )


@ops_app.command("daily-maintenance")
def ops_daily_maintenance(
    manifest: Annotated[
        Path,
        typer.Option("--manifest", "-m", help="Path to ServiceManifest JSON."),
    ] = Path("config/research/live_service_btc_hybrid_1h_har.json"),
    db_path: Annotated[
        str | None,
        typer.Option(
            "--db-path",
            help="PostgreSQL DSN (default: POLY_MM_PG_DSN env or local TimescaleDB).",
        ),
    ] = None,
    env_file: Annotated[
        Path | None,
        typer.Option("--env-file", help="Optional .env file for live credentials."),
    ] = None,
    wallet_equity: Annotated[
        float | None,
        typer.Option("--wallet", help="Optional reference wallet equity for CLI rebalance."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Discover unclaimed winnings & audit without mutating."),
    ] = False,
    no_redeem: Annotated[
        bool,
        typer.Option("--no-redeem", help="Skip on-chain unclaimed redeem sweep."),
    ] = False,
    no_audit: Annotated[
        bool,
        typer.Option("--no-audit", help="Skip network latency & environment audit."),
    ] = False,
    send_tg: Annotated[
        bool,
        typer.Option("--send-tg", help="Send the formatted briefing card to Telegram."),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Output structured JSON report."),
    ] = False,
) -> None:
    """Run 24h daily ops now (unclaimed redeem sweep + rebalance + prune + backup + audit)."""
    from datetime import timedelta, timezone

    from poly_mm.ops.maintenance import resolve_wallet_address, run_daily_maintenance
    from poly_mm.service import load_service_manifest, select_relayer_backend
    from poly_mm.telegram import format_daily_maintenance_card

    loaded = load_service_manifest(manifest)
    eff_dsn = db_path if db_path is not None else loaded.pg_dsn
    dm_cfg = loaded.daily_maintenance.model_copy(
        update={
            "sweep_unclaimed_redeems": loaded.daily_maintenance.sweep_unclaimed_redeems
            and not no_redeem,
            "run_env_audit": loaded.daily_maintenance.run_env_audit and not no_audit,
        }
    )
    creds = LiveCredentials.from_env(env_file=env_file)
    backend = None
    if dm_cfg.sweep_unclaimed_redeems and not dry_run:
        backend, _ = select_relayer_backend(loaded.backend, creds, dry_run=False)

    def _cli_rebalance() -> Any:
        plan, _ = _evaluate_manifest_risk(
            manifest,
            dsn=eff_dsn,
            wallet_equity_usdc=wallet_equity,
            apply=not dry_run,
            allow_upgrades=True,
        )
        return plan

    report = asyncio.run(
        run_daily_maintenance(
            config=dm_cfg,
            dsn=eff_dsn,
            manifest_path=manifest,
            wallet_address=resolve_wallet_address(creds),
            relayer_backend=backend,
            proxy_url=creds.polymarket_proxy_url,
            trigger="manual_cli",
            dry_run=dry_run,
            get_wallet_equity_fn=(lambda: wallet_equity),
            rebalance_fn=_cli_rebalance if dm_cfg.rebalance_portfolio else None,
        )
    )

    if as_json:
        console.print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        return

    from datetime import datetime

    bj_now = datetime.now(timezone(timedelta(hours=8))).strftime("%m-%d %H:%M:%S")
    card = format_daily_maintenance_card(time_bj=bj_now, report=report)
    console.print(Panel(card, title="Daily Maintenance & Treasury Sweep", border_style="cyan"))
    if send_tg:
        notifier = TelegramNotifier.from_env(proxy_url=creds.polymarket_proxy_url)
        if notifier.enabled:
            notifier.send_sync(card)
            notifier.stop()
        else:
            console.print("[yellow]Telegram not configured in env; skipping push.[/yellow]")


@ops_app.command("fingerprints")
def ops_fingerprints(
    manifest: Annotated[
        Path,
        typer.Option("--manifest", "-m", help="Path to ServiceManifest JSON."),
    ] = Path("config/research/live_service_btc_hybrid_1h_har.json"),
    db_path: Annotated[
        str | None,
        typer.Option(
            "--db-path",
            help="PostgreSQL DSN (default: POLY_MM_PG_DSN env or local TimescaleDB).",
        ),
    ] = None,
    min_trades: Annotated[
        int,
        typer.Option("--min-trades", min=1, help="Minimum PAPER trades to mark promo-ready."),
    ] = 20,
    min_roi: Annotated[
        float,
        typer.Option("--min-roi", help="Minimum PAPER ROI (e.g. 0.0 for breakeven)."),
    ] = 0.0,
    max_dd: Annotated[
        float,
        typer.Option("--max-dd", min=0.0, help="Maximum PAPER drawdown (USDC)."),
    ] = 12.0,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Output structured JSON."),
    ] = False,
) -> None:
    """Inspect config fingerprints, live diff status, and Shadow-Paper promotion readiness."""
    from poly_mm.promotion import PromotionGatePolicy, summarize_manifest_fingerprints

    rows = summarize_manifest_fingerprints(
        manifest_path=manifest,
        dsn=db_path,
        policy=PromotionGatePolicy(
            min_paper_trades=min_trades,
            min_paper_roi=min_roi,
            max_paper_drawdown_usdc=max_dd,
        ),
    )
    if as_json:
        typer.echo(json.dumps([r.to_dict() for r in rows], indent=2, ensure_ascii=False))
        return

    table = Table(title=f"Strategy Config Fingerprints & Promotion Readiness ({manifest.name})")
    table.add_column("Strategy ID", style="cyan")
    table.add_column("Mode", justify="center")
    table.add_column("Group", justify="center")
    table.add_column("Target", justify="center")
    table.add_column("Fingerprint", style="magenta")
    table.add_column("Live Diff", justify="center")
    table.add_column("Paper N", justify="right")
    table.add_column("Paper ROI", justify="right")
    table.add_column("Paper DD", justify="right")
    table.add_column("Promo Ready", justify="center")
    for r in rows:
        diff_style = (
            "green"
            if r.change_kind in ("unchanged", "bootstrap", "risk_tightening")
            else ("yellow" if r.change_kind == "paper_slot" else "red")
        )
        ready_str = "[green]YES[/green]" if r.promo_ready else "[dim]NO[/dim]"
        table.add_row(
            r.strategy_id,
            r.mode,
            r.risk_group,
            f"{r.symbol} {r.interval_mins}m",
            r.fingerprint,
            f"[{diff_style}]{r.change_kind}[/{diff_style}]",
            str(r.paper_trades),
            f"{r.paper_roi:+.2%}" if r.paper_trades > 0 else "-",
            f"${r.paper_max_dd_usdc:.2f}" if r.paper_trades > 0 else "-",
            ready_str,
        )
    console.print(table)


@ops_app.command("promo-check")
def ops_promo_check(
    manifest: Annotated[
        Path,
        typer.Option("--manifest", "-m", help="Path to ServiceManifest JSON."),
    ] = Path("config/research/live_service_btc_hybrid_1h_har.json"),
    db_path: Annotated[
        str | None,
        typer.Option(
            "--db-path",
            help="PostgreSQL DSN (default: POLY_MM_PG_DSN env or local TimescaleDB).",
        ),
    ] = None,
    min_trades: Annotated[
        int,
        typer.Option("--min-trades", min=1, help="Minimum PAPER trades for structural promotion."),
    ] = 20,
    min_roi: Annotated[
        float,
        typer.Option("--min-roi", help="Minimum PAPER ROI for structural promotion."),
    ] = 0.0,
    max_dd: Annotated[
        float,
        typer.Option("--max-dd", min=0.0, help="Maximum PAPER drawdown (USDC)."),
    ] = 12.0,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Output structured JSON."),
    ] = False,
) -> None:
    """Dry-run the Layer-1 Shadow-Paper promotion gate against all LIVE manifest slots."""
    from poly_mm.promotion import PromotionGatePolicy, evaluate_live_promotion_gate
    from poly_mm.service import load_service_manifest

    loaded = load_service_manifest(manifest)
    eff_dsn = db_path if db_path is not None else loaded.pg_dsn
    live_pairs = [
        (slot.id, load_params(slot.config))
        for slot in loaded.enabled_strategies
        if (slot.mode or loaded.mode) == "live"
    ]
    report = evaluate_live_promotion_gate(
        live_slots=live_pairs,
        dsn=eff_dsn,
        policy=PromotionGatePolicy(
            min_paper_trades=min_trades,
            min_paper_roi=min_roi,
            max_paper_drawdown_usdc=max_dd,
        ),
        allow_risk_tightening=True,
        force_unverified_live=False,
    )
    if as_json:
        typer.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        if not report.ok:
            raise typer.Exit(code=1)
        return

    table = Table(title="Layer-1 Live Promotion Gate Check")
    table.add_column("Strategy ID", style="cyan")
    table.add_column("New FP", style="magenta")
    table.add_column("Prev FP", style="dim")
    table.add_column("Change", justify="center")
    table.add_column("Paper N/ROI/DD", justify="right")
    table.add_column("Status", justify="center")
    table.add_column("Reason")
    for d in report.decisions:
        st = "[green]PASS[/green]" if d.passed else "[red]BLOCKED[/red]"
        p_info = (
            f"{d.paper_trades} / {d.paper_roi:+.1%} / ${d.paper_max_dd_usdc:.2f}"
            if d.paper_trades > 0
            else "0"
        )
        table.add_row(
            d.strategy_id,
            d.new_fingerprint,
            d.prev_fingerprint or "-",
            d.change_kind,
            p_info,
            st,
            d.reason,
        )
    console.print(table)
    console.print(
        Panel(
            report.summary,
            title="Promotion Gate Verdict",
            border_style="green" if report.ok else "red",
        )
    )
    if not report.ok:
        raise typer.Exit(code=1)


@ops_app.command("guardrails")
def ops_guardrails(
    manifest: Annotated[
        Path,
        typer.Option("--manifest", "-m", help="Path to ServiceManifest JSON."),
    ] = Path("config/research/live_service_btc_hybrid_1h_har.json"),
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Output structured JSON."),
    ] = False,
) -> None:
    """Run all Layer-5 static & dynamic framework safety proofs (Hard-SL, IV, dual_band)."""
    from poly_mm.promotion import run_manifest_guardrails

    report = run_manifest_guardrails(manifest)
    if as_json:
        typer.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        if not report.ok:
            raise typer.Exit(code=1)
        return

    table = Table(title=f"Layer-5 Framework Guardrails ({manifest.name})")
    table.add_column("Check", style="cyan")
    table.add_column("Result", justify="center")
    table.add_column("Detail")
    for item in report.checks:
        res_txt = "[green]PASS[/green]" if item.passed else "[red]FAIL[/red]"
        table.add_row(item.name, res_txt, item.detail)
    console.print(table)
    console.print(
        Panel(
            report.summary,
            title="Guardrails Verdict",
            border_style="green" if report.ok else "red",
        )
    )
    if not report.ok:
        raise typer.Exit(code=1)


@ops_app.command("replay")
def ops_replay(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to strategy StrategyParams JSON."),
    ],
    db_path: Annotated[
        str | None,
        typer.Option(
            "--db-path",
            "-d",
            help="PostgreSQL DSN containing market_tape "
            "(default: POLY_MM_PG_DSN env or local TimescaleDB).",
        ),
    ] = None,
    symbol: Annotated[
        str | None,
        typer.Option("--symbol", help="Override symbol filter (default from config)."),
    ] = None,
    interval: Annotated[
        int | None,
        typer.Option("--interval", help="Override interval_mins filter (default from config)."),
    ] = None,
    maker_rtt_ms: Annotated[
        int,
        typer.Option("--maker-rtt-ms", min=0, help="Simulated Maker accept latency (ms)."),
    ] = 150,
    cancel_rtt_ms: Annotated[
        int,
        typer.Option("--cancel-rtt-ms", min=0, help="Simulated cancel-race RTT window (ms)."),
    ] = 800,
    strict_cross: Annotated[
        bool,
        typer.Option(
            "--strict-cross/--touch-fill",
            help="Require strict price-through (ask<=bid-tick) for normal resting Maker fills.",
        ),
    ] = True,
    max_windows: Annotated[
        int,
        typer.Option("--max-windows", min=0, help="Limit to most recent N tape windows (0=all)."),
    ] = 0,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Output structured JSON report."),
    ] = False,
) -> None:
    """Layer-2 canonical 1s L1 market_tape strict replay with cancel-race & regime audit."""
    from poly_mm.ops.replay import run_tape_replay

    try:
        rep = run_tape_replay(
            config_path=config,
            dsn=db_path,
            symbol=symbol,
            interval_mins=interval,
            maker_rtt_ms=maker_rtt_ms,
            cancel_rtt_ms=cancel_rtt_ms,
            strict_cross=strict_cross,
            max_windows=max_windows,
        )
    except Exception as exc:
        console.print(f"[red]Replay error: {exc}[/red]")
        raise typer.Exit(code=2) from exc

    if as_json:
        typer.echo(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
        return

    fill_mode = "STRICT_CROSS" if rep.strict_cross else "TOUCH_FILL"
    border = "green" if rep.verdict == "GO" else ("yellow" if "CAUTION" in rep.verdict else "red")
    reg_str = (
        ", ".join(f"{k}={v:.0%}" for k, v in rep.vol_regime_pct.items())
        if rep.vol_regime_pct
        else "n/a"
    )
    console.print(
        Panel(
            f"Config: {config.name} (fp={rep.config_fingerprint}) | "
            f"Target: {rep.symbol} {rep.interval_mins}m | Mode: {fill_mode} "
            f"(maker={rep.maker_rtt_ms}ms, cancel_race={rep.cancel_rtt_ms}ms)\n"
            f"Windows: {rep.windows_traded}/{rep.windows_total} traded | "
            f"W/L: {rep.wins}W/{rep.losses}L ({rep.win_rate:.1%}) | "
            f"Net PnL: {rep.net_pnl:+.2f} USDC ({rep.roi:+.2%} ROI) | "
            f"MaxDD: ${rep.max_dd_usdc:.2f}\n"
            f"Fills: {rep.maker_fills}M/{rep.taker_fills}T | PO Rejects: {rep.po_rejects} | "
            f"Adverse Cancel-Race Fills: {rep.adverse_cancel_fills} | Fees: ${rep.total_fees:.3f}\n"
            f"Intel VolRegime Distribution: {reg_str}\n"
            f"Verdict: {rep.verdict}",
            title="Layer-2 Canonical 1s Tape Replay",
            border_style=border,
        )
    )
    if rep.sub_modes:
        tbl = Table(title="Per Sub-Mode Attribution & Payoff Audit")
        tbl.add_column("Sub-Mode", style="cyan")
        tbl.add_column("Traded", justify="right")
        tbl.add_column("W/L (WR)", justify="right")
        tbl.add_column("Net PnL", justify="right")
        tbl.add_column("ROI", justify="right")
        tbl.add_column("Max DD", justify="right")
        tbl.add_column("Avg Win", justify="right")
        tbl.add_column("Worst Loss", justify="right")
        tbl.add_column("BE WR", justify="right")
        tbl.add_column("Adv Cancel", justify="right")
        for s in rep.sub_modes:
            tbl.add_row(
                s.sub_mode,
                str(s.windows_traded),
                f"{s.wins}/{s.losses} ({s.win_rate:.1%})",
                f"{s.net_pnl:+.2f}",
                f"{s.roi:+.2%}",
                f"${s.max_dd_usdc:.2f}",
                f"+${s.avg_win_usdc:.2f}",
                f"${s.worst_loss_usdc:.2f}",
                f"{s.breakeven_wr:.1%}" if s.breakeven_wr > 0 else "-",
                str(s.adverse_cancel_fills),
            )
        console.print(tbl)
    for w in rep.warnings:
        console.print(f"[yellow]WARNING:[/yellow] {w}")


# ------------------------------------------------------------------
# Web Console Server (FastAPI + Uvicorn)
# ------------------------------------------------------------------


def _run_web_console(
    *,
    manifest: Path,
    pg_dsn: str | None,
    host: str,
    port: int,
    wallet: float | None,
    demo: bool,
    static_dir: Path | None,
    reload: bool,
) -> None:
    import os

    import uvicorn

    from poly_mm.api.server import create_app

    resolved_manifest = _resolve_default_manifest(manifest)
    eff_static = static_dir
    if eff_static is None:
        default_static = Path("web/out")
        if default_static.is_dir():
            eff_static = default_static
        else:
            repo_static = Path(__file__).resolve().parent.parent.parent / "web" / "out"
            if repo_static.is_dir():
                eff_static = repo_static

    fastapi_app = create_app(
        manifest_path=resolved_manifest,
        pg_dsn=pg_dsn,
        wallet_equity_usdc=wallet,
        demo_fallback=demo,
        static_dir=eff_static,
    )
    backend = fastapi_app.state.backend
    data_src = backend.data_source()

    from poly_mm.db import connect as _pg_connect

    try:
        _probe = _pg_connect(backend.pg_dsn)
        _probe.close()
        db_status = "reachable"
    except Exception:
        db_status = "unreachable"
    summary_lines = [
        f"[bold cyan]API URL:[/bold cyan]      http://{host}:{port}/api/health",
        f"[bold cyan]OpenAPI Docs:[/bold cyan] http://{host}:{port}/docs",
        f"[bold cyan]Manifest:[/bold cyan]     {backend.manifest_path}",
        f"[bold cyan]PostgreSQL:[/bold cyan]   {backend.pg_dsn} ({db_status})",
        f"[bold cyan]Data Source:[/bold cyan]  {data_src} (demo_fallback={demo})",
    ]
    if eff_static is not None and eff_static.is_dir():
        summary_lines.append(f"[bold cyan]Static UI:[/bold cyan]    {eff_static.resolve()}")
    console.print(
        Panel(
            "\n".join(summary_lines),
            title="Poly-MM v1.0 Web Console",
            border_style="cyan",
        )
    )

    if reload:
        os.environ["POLY_MM_WEB_MANIFEST"] = str(backend.manifest_path)
        if pg_dsn is not None:
            os.environ["POLY_MM_WEB_PG_DSN"] = pg_dsn
        else:
            os.environ.pop("POLY_MM_WEB_PG_DSN", None)
        if wallet is not None:
            os.environ["POLY_MM_WEB_WALLET"] = str(wallet)
        else:
            os.environ.pop("POLY_MM_WEB_WALLET", None)
        os.environ["POLY_MM_WEB_DEMO"] = "1" if demo else "0"
        if eff_static is not None:
            os.environ["POLY_MM_WEB_STATIC_DIR"] = str(eff_static)
        else:
            os.environ.pop("POLY_MM_WEB_STATIC_DIR", None)
        uvicorn.run(
            "poly_mm.api.server:create_app_from_env",
            factory=True,
            host=host,
            port=port,
            reload=True,
        )
        return

    uvicorn.run(fastapi_app, host=host, port=port)


@app.command("web")
def web_console(
    manifest: Annotated[
        Path,
        typer.Option("--manifest", "-m", help="Path to ServiceManifest JSON."),
    ] = DEFAULT_ALL_STRATEGIES_MANIFEST,
    db_path: Annotated[
        str | None,
        typer.Option(
            "--db-path",
            help="PostgreSQL DSN (default: POLY_MM_PG_DSN env or local TimescaleDB).",
        ),
    ] = None,
    host: Annotated[
        str,
        typer.Option("--host", help="Bind host address."),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", "-p", help="Bind TCP port."),
    ] = 8000,
    wallet: Annotated[
        float | None,
        typer.Option("--wallet", help="Reference wallet equity (USDC) for risk preview."),
    ] = None,
    demo: Annotated[
        bool,
        typer.Option(
            "--demo/--no-demo",
            help="Enable transparent demo fallback when the PG ledger is unreachable or empty.",
        ),
    ] = True,
    static_dir: Annotated[
        Path | None,
        typer.Option(
            "--static-dir",
            help="Static Next.js export directory to mount (e.g. web/out).",
        ),
    ] = None,
    reload: Annotated[
        bool,
        typer.Option("--reload", help="Enable auto-reload for development."),
    ] = False,
) -> None:
    """Launch the Poly-MM v1.0 FastAPI console backend (and optional static Next.js UI)."""
    _run_web_console(
        manifest=manifest,
        pg_dsn=db_path,
        host=host,
        port=port,
        wallet=wallet,
        demo=demo,
        static_dir=static_dir,
        reload=reload,
    )


@app.command("console")
def console_alias(
    manifest: Annotated[
        Path,
        typer.Option("--manifest", "-m", help="Path to ServiceManifest JSON."),
    ] = DEFAULT_ALL_STRATEGIES_MANIFEST,
    db_path: Annotated[
        str | None,
        typer.Option(
            "--db-path",
            help="PostgreSQL DSN (default: POLY_MM_PG_DSN env or local TimescaleDB).",
        ),
    ] = None,
    host: Annotated[
        str,
        typer.Option("--host", help="Bind host address."),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", "-p", help="Bind TCP port."),
    ] = 8000,
    wallet: Annotated[
        float | None,
        typer.Option("--wallet", help="Reference wallet equity (USDC) for risk preview."),
    ] = None,
    demo: Annotated[
        bool,
        typer.Option(
            "--demo/--no-demo",
            help="Enable transparent demo fallback when the PG ledger is unreachable or empty.",
        ),
    ] = True,
    static_dir: Annotated[
        Path | None,
        typer.Option(
            "--static-dir",
            help="Static Next.js export directory to mount (e.g. web/out).",
        ),
    ] = None,
    reload: Annotated[
        bool,
        typer.Option("--reload", help="Enable auto-reload for development."),
    ] = False,
) -> None:
    """Alias for ``poly-mm web`` to launch the Poly-MM v1.0 web console."""
    _run_web_console(
        manifest=manifest,
        pg_dsn=db_path,
        host=host,
        port=port,
        wallet=wallet,
        demo=demo,
        static_dir=static_dir,
        reload=reload,
    )
