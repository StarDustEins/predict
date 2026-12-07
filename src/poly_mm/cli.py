"""Rich Typer CLI for poly-mm (NautilusTrader 2.0 Polymarket Buy-Only MM)."""

from __future__ import annotations

import asyncio
import importlib.metadata
import sys
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from poly_mm import __version__
from poly_mm.backtest import BacktestSummary, run_ablation_suite, run_backtest
from poly_mm.config import StrategyParams, load_params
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
        Path,
        typer.Option("--db-path", help="SQLite database path for live fills & window PnL."),
    ] = Path("data/live/trades.db"),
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
        db_path=str(db_path),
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
            db_path=db_path,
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
        Path | None,
        typer.Option("--db-path", help="Override SQLite trade DB path from manifest."),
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
            db_path=db_path,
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
        Path | None,
        typer.Option("--db-path", help="Override SQLite trade DB path from manifest."),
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
            db_path=db_path,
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
            help="Path to ServiceManifest JSON (reads live + paper strategy stats from SQLite).",
        ),
    ] = Path("config/research/live_service_btc_hybrid_1h_har.json"),
    db_path: Annotated[
        Path | None,
        typer.Option("--db-path", help="Optional SQLite trades.db override."),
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
    eff_db = db_path if db_path is not None else Path(loaded.db_path)
    enabled = loaded.enabled_strategies
    params_list = [load_params(slot.config) for slot in enabled]
    sids = _resolve_unique_strategy_ids(enabled, params_list, mode=loaded.mode)

    rows: list[dict[str, object]] = []
    live_pnl = 0.0
    for slot, p, sid in zip(enabled, params_list, sids, strict=True):
        slot_mode = (slot.mode or loaded.mode).upper()
        w, lo, pnl = TradeStore.query_target_stats(
            eff_db,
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
        Path,
        typer.Option("--db", help="Path to SQLite trades.db file."),
    ] = Path("data/live/trades.db"),
    mode: Annotated[
        str | None,
        typer.Option("--mode", help="Optional mode filter (LIVE or PAPER)."),
    ] = None,
    symbol: Annotated[
        str | None,
        typer.Option("--symbol", help="Optional symbol filter (e.g. BTC, ETH)."),
    ] = None,
) -> None:
    """Query SQLite trade history and window PnL summary (safe while bot is running)."""
    res = TradeStore.query_summary(db, mode=mode, symbol=symbol)
    if not res.get("exists"):
        console.print(f"[red]SQLite database not found:[/red] {db}")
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
        for p in (mode.upper() if mode else None, symbol.upper() if symbol else None)
        if p
    ]
    title_suffix = f" [{' '.join(filter_parts)}]" if filter_parts else ""
    table = Table(
        title=f"SQLite Trade Ledger ({db}){title_suffix}",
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
        Path,
        typer.Option("--db", help="Source SQLite TradeStore database containing market_tape."),
    ] = Path("data/trades.db"),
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
    """Ingest SQLite market_tape into a native NautilusTrader ParquetDataCatalog."""
    from poly_mm.data import PolymarketParquetCatalog

    cat = PolymarketParquetCatalog(catalog)
    summary = cat.ingest_sqlite_market_tape(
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
