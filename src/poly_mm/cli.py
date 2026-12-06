"""Rich Typer CLI for poly-mm (NautilusTrader 2.0 Polymarket Buy-Only MM)."""

from __future__ import annotations

import asyncio
import gc
import importlib.metadata
import sys
from dataclasses import replace
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from nautilus_trader.common import Environment
from nautilus_trader.model import InstrumentId, StrategyId
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from poly_mm import __version__
from poly_mm.backtest import BacktestSummary, run_ablation_suite, run_backtest
from poly_mm.config import BuyOnlyMMConfig, StrategyParams, load_params
from poly_mm.merge_worker import (
    BatchMergeRedeemWorker,
    DryRunRelayerBackend,
    NautilusPositionBackend,
    PolymarketClientBackend,
    RelayerBackend,
)
from poly_mm.node import (
    REGION_LATENCY_HINT,
    LiveCredentials,
    build_live_node,
    build_sandbox_exec_config,
    check_live_readiness,
)
from poly_mm.paper import PaperBuyOnlyMMStrategy
from poly_mm.strategy import BuyOnlyFavoriteMMStrategy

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


def _spot_instrument_id(symbol: str) -> InstrumentId:
    clean = symbol.strip().upper()
    pair = clean if clean.endswith("USDT") else f"{clean}USDT"
    return InstrumentId.from_str(f"{pair}.BINANCE")


def _select_relayer_backend(
    choice: RelayerBackendChoice,
    creds: LiveCredentials,
    *,
    dry_run: bool,
) -> tuple[RelayerBackend, str]:
    if dry_run or choice == RelayerBackendChoice.DRY_RUN:
        return DryRunRelayerBackend(), "DryRunRelayerBackend"

    if choice == RelayerBackendChoice.NAUTILUS:
        return (
            NautilusPositionBackend(
                private_key=creds.private_key,
                funder=creds.funder,
                relayer_api_key=creds.relayer_api_key,
                relayer_api_key_address=creds.relayer_api_key_address,
                proxy_url=creds.polymarket_proxy_url,
            ),
            "NautilusPositionBackend",
        )

    if choice == RelayerBackendChoice.POLYMARKET:
        return (
            PolymarketClientBackend(
                private_key=creds.private_key,
                wallet=creds.funder,
                relayer_api_key=creds.relayer_api_key,
                relayer_api_key_address=creds.relayer_api_key_address,
            ),
            "PolymarketClientBackend",
        )

    # Auto selection: prefer PolymarketClientBackend (multi-market single-tx batch merge)
    if creds.private_key and creds.has_relayer_credentials():
        return (
            PolymarketClientBackend(
                private_key=creds.private_key,
                wallet=creds.funder,
                relayer_api_key=creds.relayer_api_key,
                relayer_api_key_address=creds.relayer_api_key_address,
            ),
            "PolymarketClientBackend (auto)",
        )
    if creds.private_key:
        return (
            NautilusPositionBackend(
                private_key=creds.private_key,
                funder=creds.funder,
                relayer_api_key=creds.relayer_api_key,
                relayer_api_key_address=creds.relayer_api_key_address,
                proxy_url=creds.polymarket_proxy_url,
            ),
            "NautilusPositionBackend (auto)",
        )
    return DryRunRelayerBackend(), "DryRunRelayerBackend (auto fallback)"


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
            summary = (
                f"{params.symbol} {params.interval_mins}m | "
                f"clip={params.clip_shares:.0f}/{params.max_net_shares:.0f} | "
                f"theta={params.taker_fee_theta} | max_flips={params.max_flips} | "
                f"pyramid<={params.max_pyramid_cents:.2f}"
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
) -> None:
    """Run NautilusTrader 2.0 BacktestEngine simulation or 4-scenario latency ablation suite."""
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
    else:
        summary = run_backtest(
            params,
            cancel_latency_ms=cancel_latency_ms,
            base_latency_ms=base_latency_ms,
            n_windows=windows,
            seed=seed,
            spot_file=spot_path_str,
            name=config.stem,
        )
        _render_backtest_summary(summary)


@app.command()
def paper(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to StrategyParams JSON config."),
    ] = Path("config/btc_5m_paper.json"),
    proxy: Annotated[
        str | None,
        typer.Option("--proxy", help="HTTP/SOCKS proxy URL for both Binance and Polymarket feeds."),
    ] = None,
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
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Build and validate data-only LiveNode without connecting."),
    ] = False,
) -> None:
    """Run real-time paper trading against live Binance + Polymarket feeds (zero real orders)."""
    params = load_params(config)
    creds = LiveCredentials.from_env()
    if proxy:
        creds = replace(creds, binance_proxy_url=proxy, polymarket_proxy_url=proxy)

    spot_id = _spot_instrument_id(params.symbol)
    strategy_id = StrategyId(f"POLY-PAPER-{params.symbol.upper()}-{params.interval_mins}M")
    strategy_cfg = BuyOnlyMMConfig(
        spot_instrument_id=spot_id,
        params=params,
        strategy_id=strategy_id,
    )
    strategy = PaperBuyOnlyMMStrategy(
        strategy_cfg,
        base_latency_ms=base_latency_ms,
        cancel_latency_ms=cancel_latency_ms,
        merge_delay_sec=params.merge_poll_sec,
        data_dir=data_dir,
        heartbeat_sec=heartbeat_sec,
    )
    sandbox_exec_cfg = build_sandbox_exec_config(
        taker_fee_theta=params.taker_fee_theta,
        base_latency_ms=base_latency_ms,
        cancel_latency_ms=cancel_latency_ms,
    )

    node = build_live_node(
        symbol=params.symbol,
        interval_mins=params.interval_mins,
        periods=periods,
        credentials=creds,
        strategy=strategy,
        node_name=f"poly-mm-paper-{params.symbol.lower()}-{params.interval_mins}m",
        trader_id=f"POLY-PAPER-{params.interval_mins}M",
        reconciliation=False,
        log_level=log_level,
        bypass_logging=dry_run,
        include_exec_client=False,
        environment=Environment.SANDBOX,
        sandbox_exec_config=sandbox_exec_cfg,
    )

    if dry_run:
        table = Table(
            title="Paper Trading Dry-Run Validation (Native SandboxExecutionClient)",
            show_header=True,
            header_style="bold green",
        )
        table.add_column("Component", style="bold")
        table.add_column("Configuration")
        table.add_row("Config", f"{config} ({params.symbol} {params.interval_mins}m)")
        table.add_row("Strategy", f"{strategy.__class__.__name__} ({strategy.strategy_id})")
        table.add_row("Execution Engine", "NautilusTrader 2.0 SandboxExecutionClient (pUSD + USDC)")
        table.add_row("Spot Feed", f"{spot_id} (Binance Spot JSON public)")
        table.add_row("Proxy URL", creds.polymarket_proxy_url or "(direct)")
        table.add_row("Sim Latency", f"base={base_latency_ms}ms | cancel={cancel_latency_ms}ms")
        table.add_row("Data Dir", str(data_dir))
        console.print(table)
        node = None
        gc.collect()
        return

    try:
        node.run()
    except KeyboardInterrupt:
        console.print("[yellow]Paper trading stopped cleanly.[/yellow]")
    finally:
        node = None
        gc.collect()


@app.command()
def live(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to StrategyParams JSON config."),
    ] = Path("config/btc_5m_small.json"),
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
    log_level: Annotated[
        str,
        typer.Option("--log-level", help="NautilusTrader stdout log level."),
    ] = "INFO",
) -> None:
    """Wire and launch (or dry-run validate) the NautilusTrader 2.0 LiveNode."""
    params = load_params(config)
    creds = LiveCredentials.from_env()
    missing = creds.missing_live_fields()

    if not dry_run and missing:
        console.print(
            f"[red]Missing required live credentials in environment:[/red] {', '.join(missing)}"
        )
        raise typer.Exit(code=1)

    relayer_backend, backend_label = _select_relayer_backend(backend, creds, dry_run=dry_run)
    worker = BatchMergeRedeemWorker(
        backend=relayer_backend,
        min_merge_shares=params.min_merge_shares,
        merge_poll_sec=params.merge_poll_sec,
        redeem_poll_sec=params.redeem_poll_sec,
        min_redeem_usdc=params.min_redeem_usdc,
    )

    spot_id = _spot_instrument_id(params.symbol)
    strategy_id = StrategyId(f"POLY-MM-{params.symbol.upper()}-{params.interval_mins}M")
    strategy_cfg = BuyOnlyMMConfig(
        spot_instrument_id=spot_id,
        params=params,
        merge_callback=worker.enqueue_merge,
        strategy_id=strategy_id,
    )
    strategy = BuyOnlyFavoriteMMStrategy(strategy_cfg)
    worker.on_merge_confirmed = strategy.confirm_merge

    include_exec = (not dry_run) or (len(missing) == 0)
    node = build_live_node(
        symbol=params.symbol,
        interval_mins=params.interval_mins,
        credentials=creds,
        strategy=strategy,
        log_level=log_level,
        bypass_logging=dry_run,
        include_exec_client=include_exec,
    )

    if dry_run:
        # Validate full bidirectional strategy <-> merge worker wiring
        assert strategy.config.merge_callback == worker.enqueue_merge
        assert worker.on_merge_confirmed == strategy.confirm_merge

        table = Table(
            title="LiveNode Dry-Run Validation (No Network / No Orders)",
            show_header=True,
            header_style="bold green",
        )
        table.add_column("Component", style="bold")
        table.add_column("Status / Configuration")
        table.add_row("Config", f"{config} ({params.symbol} {params.interval_mins}m)")
        table.add_row("LiveNode TraderId", str(node.trader_id))
        table.add_row("Strategy", f"{strategy.__class__.__name__} ({strategy.strategy_id})")
        table.add_row("Spot Feed", f"{spot_id} (Binance Spot JSON public mode)")
        table.add_row(
            "Polymarket Exec Client",
            "Wired (heartbeat_enabled=True)"
            if include_exec
            else f"Skipped in dry-run (missing env: {', '.join(missing)})",
        )
        table.add_row(
            "Merge/Redeem Worker",
            f"{backend_label} | min_merge={params.min_merge_shares} | "
            f"merge_poll={params.merge_poll_sec}s | redeem_poll={params.redeem_poll_sec}s",
        )
        table.add_row(
            "Callback Wiring",
            "strategy.merge_callback -> worker.enqueue_merge; "
            "worker.on_merge_confirmed -> strategy.confirm_merge",
        )
        console.print(table)

        # Release PyO3 single-LiveNode-per-process handle cleanly
        node = None
        gc.collect()
        return

    async def _run_live(live_node: object) -> None:
        await worker.start()
        try:
            await live_node.run_async()  # type: ignore[attr-defined]
        finally:
            await worker.stop(flush=True)

    try:
        asyncio.run(_run_live(node))
    except KeyboardInterrupt:
        console.print("[yellow]Shutdown requested; merge worker flushed cleanly.[/yellow]")
    finally:
        node = None
        gc.collect()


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
