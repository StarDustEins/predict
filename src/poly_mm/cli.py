"""Rich Typer CLI for poly-mm (NautilusTrader 2.0 Polymarket Buy-Only MM)."""

from __future__ import annotations

import asyncio
import gc
import importlib.metadata
import sys
import time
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
from poly_mm.chop_regime import ChopRegimeMonitor
from poly_mm.config import BuyOnlyMMConfig, StrategyParams, load_params
from poly_mm.ma_regime import ALL_TIMEFRAMES, MultiTimeframeMAEngine
from poly_mm.ma_warmup import (
    warmup_chop_monitor_async,
    warmup_chop_monitor_sync,
    warmup_ma_engine_async,
    warmup_ma_engine_sync,
)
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
    build_polymarket_multi_interval_instrument_config,
    build_sandbox_exec_config,
    check_live_readiness,
)
from poly_mm.paper import PaperBuyOnlyMMStrategy
from poly_mm.storage import TradeStore
from poly_mm.strategy import BuyOnlyFavoriteMMStrategy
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
            initial_bankroll_usdc=initial_bankroll,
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
    tg: Annotated[
        bool,
        typer.Option("--tg/--no-tg", help="Enable Telegram push alerts (requires TG env vars)."),
    ] = True,
    tg_summary_mins: Annotated[
        int,
        typer.Option("--tg-summary-mins", min=5, help="Interval (mins) between TG summary pushes."),
    ] = 30,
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
    """Run real-time paper trading against live Binance + Polymarket feeds (zero real orders)."""
    params = load_params(config)
    creds = LiveCredentials.from_env()
    if proxy:
        creds = replace(creds, binance_proxy_url=proxy, polymarket_proxy_url=proxy)

    notifier = TelegramNotifier.from_env(
        proxy_url=creds.polymarket_proxy_url,
        enabled=(tg and not dry_run),
    )

    spot_id = _spot_instrument_id(params.symbol)
    cross_id = (
        _spot_instrument_id(params.cross_asset_symbol)
        if params.cross_asset_enabled
        else None
    )
    if cross_id == spot_id:
        cross_id = None
    extra_spots = (params.cross_asset_symbol,) if cross_id is not None else ()
    sym = params.symbol.strip().upper().removesuffix("USDT")
    strategy_id = StrategyId(f"POLY-PAPER-{sym}{params.interval_mins}M")
    ma_engine: MultiTimeframeMAEngine | None = (
        MultiTimeframeMAEngine.from_params(params) if params.needs_ma_engine else None
    )
    chop_monitor: ChopRegimeMonitor | None = (
        ChopRegimeMonitor(
            lookback_bars=params.chop_lookback_bars,
            min_bars=params.chop_min_bars,
        )
        if params.chop_regime_enabled
        else None
    )
    if not dry_run:
        if ma_engine is not None:
            warmup_ma_engine_sync(
                ma_engine,
                symbol=params.symbol,
                limit=params.ma_warmup_limit,
                proxy_url=creds.binance_proxy_url,
                timeout_sec=params.ma_warmup_timeout_sec,
                logger=console,
                chop_monitor=chop_monitor,
            )
        elif chop_monitor is not None:
            warmup_chop_monitor_sync(
                chop_monitor,
                symbol=params.symbol,
                limit=max(60, params.chop_lookback_bars + 10),
                proxy_url=creds.binance_proxy_url,
                timeout_sec=params.ma_warmup_timeout_sec,
                logger=console,
            )
    strategy_cfg = BuyOnlyMMConfig(
        spot_instrument_id=spot_id,
        cross_asset_instrument_id=cross_id,
        params=params,
        notifier=notifier if notifier.enabled else None,
        tg_summary_mins=tg_summary_mins,
        ma_engine=ma_engine,
        chop_monitor=chop_monitor,
        strategy_id=strategy_id,
    )
    strategy = PaperBuyOnlyMMStrategy(
        strategy_cfg,
        base_latency_ms=base_latency_ms,
        cancel_latency_ms=cancel_latency_ms,
        merge_delay_sec=params.merge_poll_sec,
        data_dir=data_dir,
        heartbeat_sec=heartbeat_sec,
        initial_bankroll_usdc=initial_bankroll,
        enable_store=not dry_run,
    )
    sandbox_exec_cfg = build_sandbox_exec_config(
        taker_fee_theta=params.taker_fee_theta,
        base_latency_ms=base_latency_ms,
        cancel_latency_ms=cancel_latency_ms,
    )

    node = build_live_node(
        symbol=params.symbol,
        extra_spot_symbols=extra_spots,
        interval_mins=params.interval_mins,
        periods=periods,
        credentials=creds,
        strategy=strategy,
        node_name=f"poly-mm-paper-{params.symbol.lower()}-{params.interval_mins}m",
        trader_id=f"POLY-PAPER-{sym}-{params.interval_mins}M",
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
        table.add_row("Strategy Type", params.strategy_type)
        table.add_row("Execution Engine", "NautilusTrader 2.0 SandboxExecutionClient (pUSD + USDC)")
        table.add_row("Spot Feed", f"{spot_id} (Binance Spot JSON public)")
        table.add_row(
            "Cross-Asset Feed",
            f"{cross_id} (lookback={params.cross_asset_lookback_sec:.0f}s)"
            if cross_id is not None
            else "Disabled",
        )
        table.add_row(
            "Session Regime",
            (
                f"Enabled (night_utc={list(params.session_night_utc_hours)}, "
                f"risk={params.session_night_risk_mult:.2f}x, "
                f"min_sig={params.session_night_min_sigma_1m_bps:.0f}bp)"
                if params.session_regime_enabled
                else "Disabled"
            ),
        )
        table.add_row(
            "Chop Regime",
            (
                f"Enabled (wick>={params.chop_wick_ratio_thresh:.2f}, "
                f"dead_rv<{params.chop_dead_rv_max_bps:.1f}bp "
                f"pause={params.chop_dead_pause_build}, "
                f"wide_risk={params.chop_wide_risk_mult:.2f}x)"
                if params.chop_regime_enabled
                else "Disabled"
            ),
        )
        table.add_row(
            "Market Tape",
            f"Enabled ({params.record_market_tape_interval_ms}ms SQLite WAL)"
            if params.record_market_tape
            else "Disabled",
        )
        table.add_row("Proxy URL", creds.polymarket_proxy_url or "(direct)")
        table.add_row("Sim Latency", f"base={base_latency_ms}ms | cancel={cancel_latency_ms}ms")
        table.add_row(
            "MA Regime",
            "Enabled (warmup skipped in dry-run)" if params.needs_ma_engine else "Disabled",
        )
        table.add_row(
            "Dynamic Sizing",
            (
                f"Enabled (risk={params.dynamic_max_risk_pct:.1%}, "
                f"cap={params.dynamic_max_clip_shares:.0f}/"
                f"{params.dynamic_max_net_shares_cap:.0f}, "
                f"bankroll=${strategy._paper_initial_bankroll_usdc:.2f})"
                if params.dynamic_sizing_enabled
                else "Disabled (static clip/max_net)"
            ),
        )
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
        typer.Option("--proxy", help="HTTP/SOCKS proxy URL for both Binance and Polymarket feeds."),
    ] = None,
    tg: Annotated[
        bool,
        typer.Option("--tg/--no-tg", help="Enable Telegram push alerts (requires TG env vars)."),
    ] = True,
    tg_summary_mins: Annotated[
        int,
        typer.Option("--tg-summary-mins", min=5, help="Interval (mins) between TG summary pushes."),
    ] = 30,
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
    config_paths = list(config) if config else [Path("config/btc_5m_small.json")]
    params_list = [load_params(p) for p in config_paths]

    # Enforce strict target separation when hosting multiple strategies in one LiveNode
    seen_targets: set[tuple[str, int]] = set()
    unique_symbols: set[str] = set()
    for path_item, p in zip(config_paths, params_list, strict=True):
        sym_norm = p.symbol.strip().upper().removesuffix("USDT")
        key = (sym_norm, p.interval_mins)
        if key in seen_targets:
            console.print(
                f"[red]Duplicate (symbol, interval_mins) target {key} in {path_item}; "
                "each strategy in a shared LiveNode must target a distinct market interval.[/red]"
            )
            raise typer.Exit(code=1)
        seen_targets.add(key)
        unique_symbols.add(sym_norm)
    if len(unique_symbols) > 1:
        console.print(
            f"[red]Multi-strategy LiveNode currently requires a shared spot symbol, "
            f"got {sorted(unique_symbols)}.[/red]"
        )
        raise typer.Exit(code=1)

    primary_params = params_list[0]
    creds = LiveCredentials.from_env()
    if proxy:
        creds = replace(creds, binance_proxy_url=proxy, polymarket_proxy_url=proxy)
    missing = creds.missing_live_fields()

    if not dry_run and missing:
        console.print(
            f"[red]Missing required live credentials in environment:[/red] {', '.join(missing)}"
        )
        raise typer.Exit(code=1)

    notifier = TelegramNotifier.from_env(
        proxy_url=creds.polymarket_proxy_url,
        enabled=(tg and not dry_run),
    )
    store = None if dry_run else TradeStore(db_path)

    relayer_backend, backend_label = _select_relayer_backend(backend, creds, dry_run=dry_run)
    worker = BatchMergeRedeemWorker(
        backend=relayer_backend,
        min_merge_shares=min(p.min_merge_shares for p in params_list),
        merge_poll_sec=min(p.merge_poll_sec for p in params_list),
        redeem_poll_sec=min(p.redeem_poll_sec for p in params_list),
        min_redeem_usdc=min(p.min_redeem_usdc for p in params_list),
        merge_settle_debounce_sec=min(p.merge_settle_debounce_sec for p in params_list),
        redeem_grace_sec=min(p.redeem_grace_sec for p in params_list),
    )

    strategies: list[BuyOnlyFavoriteMMStrategy] = []
    ma_engines: list[tuple[StrategyParams, MultiTimeframeMAEngine]] = []
    chop_monitors: list[tuple[StrategyParams, ChopRegimeMonitor]] = []
    extra_spot_syms: list[str] = []
    cid_owner: dict[str, BuyOnlyFavoriteMMStrategy] = {}
    multi_strategy = len(params_list) > 1

    for idx, p in enumerate(params_list):
        spot_id = _spot_instrument_id(p.symbol)
        cross_id = (
            _spot_instrument_id(p.cross_asset_symbol)
            if p.cross_asset_enabled
            else None
        )
        if cross_id == spot_id:
            cross_id = None
        if cross_id is not None and p.cross_asset_symbol not in extra_spot_syms:
            extra_spot_syms.append(p.cross_asset_symbol)
        sym = p.symbol.strip().upper().removesuffix("USDT")
        sid_prefix = "POLY-SNIPER" if p.strategy_type == "mtf_sniper" else "POLY-MM"
        strategy_id = StrategyId(f"{sid_prefix}-{sym}{p.interval_mins}M")
        ma_eng: MultiTimeframeMAEngine | None = (
            MultiTimeframeMAEngine.from_params(p) if p.needs_ma_engine else None
        )
        if ma_eng is not None:
            ma_engines.append((p, ma_eng))
        chop_mon: ChopRegimeMonitor | None = (
            ChopRegimeMonitor(
                lookback_bars=p.chop_lookback_bars,
                min_bars=p.chop_min_bars,
            )
            if p.chop_regime_enabled
            else None
        )
        if chop_mon is not None:
            chop_monitors.append((p, chop_mon))

        if multi_strategy:
            def _make_merge_cb(owner_idx: int):
                def _cb(cid: str, shares: float) -> None:
                    cid_owner[cid] = strategies[owner_idx]
                    worker.enqueue_merge(cid, shares)

                return _cb

            def _make_redeem_cb(owner_idx: int):
                def _cb(cid: str, est_usdc: float) -> None:
                    cid_owner[cid] = strategies[owner_idx]
                    worker.enqueue_redeem(cid, est_usdc)

                return _cb

            def _make_sibling_locked(owner_idx: int):
                def _fn() -> float:
                    return sum(
                        s.locked_collateral_usdc()
                        for j, s in enumerate(strategies)
                        if j != owner_idx
                    )

                return _fn

            def _make_sibling_pnl(owner_idx: int):
                def _fn() -> float:
                    return sum(
                        s._live_cumulative_pnl
                        for j, s in enumerate(strategies)
                        if j != owner_idx
                    )

                return _fn

            merge_cb = _make_merge_cb(idx)
            redeem_cb = _make_redeem_cb(idx)
            sib_locked_fn = _make_sibling_locked(idx)
            sib_pnl_fn = _make_sibling_pnl(idx)
        else:
            merge_cb = worker.enqueue_merge
            redeem_cb = worker.enqueue_redeem
            sib_locked_fn = None
            sib_pnl_fn = None

        strategy_cfg = BuyOnlyMMConfig(
            spot_instrument_id=spot_id,
            cross_asset_instrument_id=cross_id,
            params=p,
            merge_callback=merge_cb,
            redeem_callback=redeem_cb,
            notifier=notifier if notifier.enabled else None,
            tg_summary_mins=tg_summary_mins,
            store=store,
            ma_engine=ma_eng,
            chop_monitor=chop_mon,
            sibling_locked_collateral_fn=sib_locked_fn,
            sibling_cumulative_pnl_fn=sib_pnl_fn,
            strategy_id=strategy_id,
        )
        strategies.append(BuyOnlyFavoriteMMStrategy(strategy_cfg))

    if multi_strategy:
        def _route_merge_confirmed(cid: str, shares: float) -> None:
            owner = cid_owner.get(cid)
            if owner is not None:
                owner.confirm_merge(cid, shares)
                return
            for s in strategies:
                if cid in s._windows or cid in s._merge_enqueue_acct_free:
                    s.confirm_merge(cid, shares)
                    return

        def _route_redeem_confirmed(cid: str, usdc: float) -> None:
            owner = cid_owner.pop(cid, None)
            if owner is not None:
                owner.confirm_redeem(cid, usdc)
                return
            for s in strategies:
                if cid in s._pending_redeem_usdc or cid in s._redeem_enqueue_acct_free:
                    s.confirm_redeem(cid, usdc)
                    return

        def _route_redeem_dropped(cid: str) -> None:
            owner = cid_owner.pop(cid, None)
            if owner is not None:
                owner.clear_pending_redeem(cid)
                return
            for s in strategies:
                if cid in s._pending_redeem_usdc:
                    s.clear_pending_redeem(cid)
                    return

        worker.on_merge_confirmed = _route_merge_confirmed
        worker.on_redeem_confirmed = _route_redeem_confirmed
        worker.on_redeem_dropped = _route_redeem_dropped
    else:
        primary_strat = strategies[0]
        worker.on_merge_confirmed = primary_strat.confirm_merge
        worker.on_redeem_confirmed = primary_strat.confirm_redeem
        worker.on_redeem_dropped = primary_strat.clear_pending_redeem

    inst_cfg = build_polymarket_multi_interval_instrument_config(
        [(p.symbol, p.interval_mins) for p in params_list]
    )
    min_interval = min(p.interval_mins for p in params_list)
    include_exec = (not dry_run) or (len(missing) == 0)
    node = build_live_node(
        symbol=primary_params.symbol,
        extra_spot_symbols=tuple(extra_spot_syms),
        interval_mins=min_interval,
        credentials=creds,
        strategies=strategies,
        instrument_config=inst_cfg,
        log_level=log_level,
        bypass_logging=dry_run,
        include_exec_client=include_exec,
    )

    if dry_run:
        if not multi_strategy:
            assert strategies[0].config.merge_callback == worker.enqueue_merge
            assert worker.on_merge_confirmed == strategies[0].confirm_merge

        table = Table(
            title="LiveNode Dry-Run Validation (No Network / No Orders)",
            show_header=True,
            header_style="bold green",
        )
        table.add_column("Component", style="bold")
        table.add_column("Status / Configuration")
        table.add_row(
            "Config(s)",
            ", ".join(
                f"{cfg_p} ({p.symbol} {p.interval_mins}m/{p.strategy_type})"
                for cfg_p, p in zip(config_paths, params_list, strict=True)
            ),
        )
        table.add_row("LiveNode TraderId", str(node.trader_id))
        table.add_row(
            "Strategy" if not multi_strategy else "Strategies",
            (
                f"{strategies[0].__class__.__name__} ({strategies[0].strategy_id})"
                if not multi_strategy
                else " | ".join(f"{s.strategy_id} ({s.params.strategy_type})" for s in strategies)
            ),
        )
        table.add_row("Strategy Type", ", ".join(p.strategy_type for p in params_list))
        table.add_row(
            "Spot Feed",
            f"{_spot_instrument_id(primary_params.symbol)} (Binance Spot JSON public mode)",
        )
        table.add_row(
            "Cross-Asset Feed",
            ", ".join(f"{_spot_instrument_id(s)}" for s in extra_spot_syms)
            if extra_spot_syms
            else "Disabled",
        )
        table.add_row(
            "Session Regime",
            (
                f"Enabled (night_utc={list(primary_params.session_night_utc_hours)}, "
                f"risk={primary_params.session_night_risk_mult:.2f}x, "
                f"min_sig={primary_params.session_night_min_sigma_1m_bps:.0f}bp)"
                if primary_params.session_regime_enabled
                else "Disabled"
            ),
        )
        table.add_row(
            "Chop Regime",
            (
                f"Enabled (wick>={primary_params.chop_wick_ratio_thresh:.2f}, "
                f"dead_rv<{primary_params.chop_dead_rv_max_bps:.1f}bp "
                f"pause={primary_params.chop_dead_pause_build}, "
                f"wide_risk={primary_params.chop_wide_risk_mult:.2f}x)"
                if primary_params.chop_regime_enabled
                else "Disabled"
            ),
        )
        table.add_row(
            "Market Tape",
            f"Enabled ({primary_params.record_market_tape_interval_ms}ms SQLite WAL)"
            if any(p.record_market_tape for p in params_list)
            else "Disabled",
        )
        table.add_row(
            "Polymarket Exec Client",
            "Wired (heartbeat_enabled=True)"
            if include_exec
            else f"Skipped in dry-run (missing env: {', '.join(missing)})",
        )
        table.add_row(
            "Merge/Redeem Worker",
            f"{backend_label} | min_merge={worker.min_merge_shares} | "
            f"merge_poll={worker.merge_poll_sec}s "
            f"(debounce={worker.merge_settle_debounce_sec}s) | "
            f"redeem_poll={worker.redeem_poll_sec}s "
            f"(grace={worker.redeem_grace_sec}s)",
        )
        table.add_row(
            "Callback Wiring",
            (
                f"cid-routed ({len(strategies)} isolated strategies) <-> BatchMergeRedeemWorker"
                if multi_strategy
                else "strategy.merge_callback -> worker.enqueue_merge; "
                "worker.on_merge_confirmed -> strategy.confirm_merge"
            ),
        )
        table.add_row(
            "MA Regime",
            (
                "Enabled (warmup skipped in dry-run)"
                if not multi_strategy
                else f"Enabled on {len(ma_engines)}/{len(strategies)} strategy(ies) "
                "(warmup skipped in dry-run)"
            )
            if ma_engines
            else "Disabled",
        )
        table.add_row(
            "Dynamic Sizing",
            " | ".join(
                (
                    f"{p.interval_mins}m: dyn({p.dynamic_max_risk_pct:.1%}, "
                    f"cap={p.dynamic_max_clip_shares:.0f}/{p.dynamic_max_net_shares_cap:.0f})"
                    if p.dynamic_sizing_enabled
                    else f"{p.interval_mins}m: static({p.clip_shares:.0f}/{p.max_net_shares:.0f})"
                )
                for p in params_list
            ),
        )
        console.print(table)

        # Release PyO3 single-LiveNode-per-process handle cleanly
        node = None
        gc.collect()
        return

    async def _run_live(live_node: object) -> None:
        if ma_engines:
            first_params, first_eng = ma_engines[0]
            max_limit = max(p.ma_warmup_limit for p, _ in ma_engines)
            max_timeout = max(p.ma_warmup_timeout_sec for p, _ in ma_engines)
            first_chop = chop_monitors[0][1] if chop_monitors else None
            await warmup_ma_engine_async(
                first_eng,
                symbol=first_params.symbol,
                limit=max_limit,
                proxy_url=creds.binance_proxy_url,
                timeout_sec=max_timeout,
                logger=console,
                chop_monitor=first_chop,
            )
            bars_by_tf = first_eng.closed_bars_by_tf()
            if len(ma_engines) > 1:
                now_ns = time.time_ns()
                for _, eng in ma_engines[1:]:
                    for tf in ALL_TIMEFRAMES:
                        tf_bars = bars_by_tf.get(tf)
                        if tf_bars:
                            eng.seed_klines(tf, tf_bars, now_ns=now_ns)
                    eng.seed_partial_htf_from_1m(now_ns)
            if len(chop_monitors) > 1 and bars_by_tf.get("1m"):
                for _, cm in chop_monitors[1:]:
                    cm.seed_bars(bars_by_tf["1m"])
        elif chop_monitors:
            first_cp, first_cm = chop_monitors[0]
            max_limit = max(60, max(p.chop_lookback_bars + 10 for p, _ in chop_monitors))
            max_timeout = max(p.ma_warmup_timeout_sec for p, _ in chop_monitors)
            await warmup_chop_monitor_async(
                first_cm,
                symbol=first_cp.symbol,
                limit=max_limit,
                proxy_url=creds.binance_proxy_url,
                timeout_sec=max_timeout,
                logger=console,
            )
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
