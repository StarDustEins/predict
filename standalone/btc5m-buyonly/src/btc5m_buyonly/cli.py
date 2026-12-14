"""Minimal Typer CLI for btc5m-buyonly (live, paper, stats, doctor)."""

from __future__ import annotations

import asyncio
import gc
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

from btc5m_buyonly.config import BuyOnlyMMConfig, StrategyParams, load_params
from btc5m_buyonly.ma_regime import MultiTimeframeMAEngine
from btc5m_buyonly.ma_warmup import warmup_ma_engine_async, warmup_ma_engine_sync
from btc5m_buyonly.merge_worker import (
    BatchMergeRedeemWorker,
    DryRunRelayerBackend,
    NautilusPositionBackend,
    PolymarketClientBackend,
    RelayerBackend,
)
from btc5m_buyonly.node import (
    REGION_LATENCY_HINT,
    LiveCredentials,
    build_live_node,
    build_sandbox_exec_config,
    check_live_readiness,
)
from btc5m_buyonly.paper import PaperBuyOnlyMMStrategy
from btc5m_buyonly.storage import TradeStore
from btc5m_buyonly.strategy import BuyOnlyFavoriteMMStrategy, _bj_time_str, hwm_state_key
from btc5m_buyonly.telegram import TelegramNotifier, format_stats_summary

app = typer.Typer(
    name="btc5m-buyonly",
    help="Standalone Polymarket BTC 5m Buy-Only Favorite-Side Market Making CLI.",
    no_args_is_help=True,
)
console = Console()

DEFAULT_DB_PATH = Path("data/trades.db")
DEFAULT_CONFIG_PATH = Path("configs/btc_5m_dec6_segment1.json")


class RelayerBackendChoice(StrEnum):
    """Selectable execution backend for gasless Merge/Redeem operations."""

    AUTO = "auto"
    NAUTILUS = "nautilus"
    POLYMARKET = "polymarket"
    DRY_RUN = "dry-run"


def _resolve_config_dir() -> Path:
    cwd_cfg = Path.cwd() / "configs"
    if cwd_cfg.is_dir():
        return cwd_cfg
    return Path(__file__).resolve().parent.parent.parent / "configs"


def _resolve_config_path(config: Path) -> Path:
    if config.exists():
        return config
    candidate = _resolve_config_dir() / config.name
    if candidate.exists():
        return candidate
    return config


def _spot_instrument_id(symbol: str) -> InstrumentId:
    clean = symbol.strip().upper()
    pair = clean if clean.endswith("USDT") else f"{clean}USDT"
    return InstrumentId.from_str(f"{pair}.BINANCE")


def _load_initial_hwm(
    store: TradeStore | None,
    db_path: Path,
    *,
    mode: str,
    params: StrategyParams,
) -> float | None:
    key = hwm_state_key(mode, params.symbol, params.interval_mins)
    raw: str | None = None
    if store is not None:
        raw = store.load_runtime_state(key)
    elif db_path.exists():
        raw = TradeStore.query_runtime_state(db_path, key)
    if raw is None:
        return None
    try:
        val = float(raw)
        return val if val > 0.0 else None
    except ValueError:
        return None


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


@app.callback()
def main() -> None:
    """Standalone Polymarket BTC 5m Buy-Only Favorite-Side MM CLI."""


@app.command()
def doctor() -> None:
    """Validate runtime versions, credentials, Nautilus 2.0 configs, and configs/*.json."""
    report = check_live_readiness()
    checks = report["checks"]

    table = Table(
        title="btc5m-buyonly Doctor Diagnostics",
        show_header=True,
        header_style="bold cyan",
    )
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
                f"clip={params.clip_shares:.0f}/{params.max_net_shares:.0f} | "
                f"theta={params.taker_fee_theta} | max_flips={params.max_flips} | "
                f"pyramid<={params.max_pyramid_cents:.2f} | "
                f"ma={'on' if params.ma_enabled else 'off'}{dyn_part}"
            )
            cfg_table.add_row(path.name, "[green]OK[/green]", summary)
        except Exception as exc:
            all_configs_ok = False
            cfg_table.add_row(path.name, "[red]FAIL[/red]", str(exc))

    if not json_files:
        all_configs_ok = False
        cfg_table.add_row("configs/*.json", "[red]FAIL[/red]", "No JSON config files found")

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
def paper(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to StrategyParams JSON config."),
    ] = DEFAULT_CONFIG_PATH,
    proxy: Annotated[
        str | None,
        typer.Option("--proxy", help="HTTP/SOCKS proxy URL for both Binance and Polymarket feeds."),
    ] = None,
    binance_market_data_only: Annotated[
        bool,
        typer.Option("--binance-market-data-only", help="Use Binance public data-only URLs."),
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
    db_path: Annotated[
        Path,
        typer.Option("--db-path", help="SQLite database path for paper fills, PnL & HWM state."),
    ] = DEFAULT_DB_PATH,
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
    initial_bankroll: Annotated[
        float | None,
        typer.Option(
            "--initial-bankroll",
            min=1.0,
            help="Optional starting paper bankroll (USDC) override when dynamic sizing is enabled.",
        ),
    ] = None,
    tg: Annotated[
        bool,
        typer.Option(
            "--tg/--no-tg",
            help="Enable Telegram fill/settlement/summary alerts when TG env vars are set.",
        ),
    ] = True,
    tg_summary_mins: Annotated[
        int,
        typer.Option(
            "--tg-summary-mins",
            min=5,
            help="Interval (minutes) for periodic Telegram performance summary pushes.",
        ),
    ] = 30,
) -> None:
    """Run real-time paper trading against live Binance + Polymarket feeds (zero real orders)."""
    resolved_cfg = _resolve_config_path(config)
    params = load_params(resolved_cfg)
    creds = LiveCredentials.from_env()
    if proxy:
        creds = replace(creds, binance_proxy_url=proxy, polymarket_proxy_url=proxy)

    notifier = TelegramNotifier.from_env(
        proxy_url=proxy,
        enabled=(tg and not dry_run),
    )

    store = None if dry_run else TradeStore(db_path)
    initial_peak_hwm = _load_initial_hwm(store, db_path, mode="PAPER", params=params)

    spot_id = _spot_instrument_id(params.symbol)
    sym = params.symbol.strip().upper().removesuffix("USDT")
    strategy_id = StrategyId(f"POLY-PAPER-{sym}{params.interval_mins}M")
    ma_engine: MultiTimeframeMAEngine | None = (
        MultiTimeframeMAEngine.from_params(params) if params.ma_enabled else None
    )
    if ma_engine is not None and not dry_run:
        warmup_ma_engine_sync(
            ma_engine,
            symbol=params.symbol,
            limit=params.ma_warmup_limit,
            proxy_url=creds.binance_proxy_url,
            timeout_sec=params.ma_warmup_timeout_sec,
            logger=console,
        )
    strategy_cfg = BuyOnlyMMConfig(
        spot_instrument_id=spot_id,
        params=params,
        notifier=notifier,
        tg_summary_mins=tg_summary_mins,
        store=store,
        ma_engine=ma_engine,
        initial_peak_equity_usdc=initial_peak_hwm,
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
        node_name=f"btc5m-buyonly-paper-{params.symbol.lower()}-{params.interval_mins}m",
        trader_id=f"POLY-PAPER-{sym}-{params.interval_mins}M",
        reconciliation=False,
        log_level=log_level,
        bypass_logging=dry_run,
        include_exec_client=False,
        environment=Environment.SANDBOX,
        sandbox_exec_config=sandbox_exec_cfg,
        paper_market_data_only=binance_market_data_only,
    )

    if dry_run:
        table = Table(
            title="Paper Trading Dry-Run Validation (Native SandboxExecutionClient)",
            show_header=True,
            header_style="bold green",
        )
        table.add_column("Component", style="bold")
        table.add_column("Configuration")
        table.add_row("Config", f"{resolved_cfg} ({params.symbol} {params.interval_mins}m)")
        table.add_row("Strategy", f"{strategy.__class__.__name__} ({strategy.strategy_id})")
        table.add_row("Execution Engine", "NautilusTrader 2.0 SandboxExecutionClient (pUSD + USDC)")
        table.add_row("Spot Feed", f"{spot_id} (Binance Spot JSON public)")
        table.add_row("Proxy URL", creds.polymarket_proxy_url or "(direct)")
        table.add_row("Sim Latency", f"base={base_latency_ms}ms | cancel={cancel_latency_ms}ms")
        table.add_row(
            "MA Regime",
            "Enabled (warmup skipped in dry-run)" if params.ma_enabled else "Disabled",
        )
        table.add_row(
            "Dynamic Sizing",
            (
                f"Enabled (risk={params.dynamic_max_risk_pct:.1%}, "
                f"cap={params.dynamic_max_clip_shares:.0f}/"
                f"{params.dynamic_max_net_shares_cap:.0f}, "
                f"bankroll=${strategy._paper_initial_bankroll_usdc:.2f}, "
                f"hwm={initial_peak_hwm or 'init'})"
                if params.dynamic_sizing_enabled
                else "Disabled (static clip/max_net)"
            ),
        )
        table.add_row("Data Dir / DB", f"{data_dir} | {db_path}")
        console.print(table)
        if strategy._store is not None:
            strategy._store.close(wait_sec=2.0)
        node = None
        gc.collect()
        return

    try:
        node.run()
    except KeyboardInterrupt:
        console.print("[yellow]Paper trading stopped cleanly.[/yellow]")
    finally:
        if store is not None:
            store.close(wait_sec=5.0)
        node = None
        gc.collect()


@app.command()
def live(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to StrategyParams JSON config."),
    ] = DEFAULT_CONFIG_PATH,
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
    db_path: Annotated[
        Path,
        typer.Option("--db-path", help="SQLite database path for live fills, PnL & HWM state."),
    ] = DEFAULT_DB_PATH,
    log_level: Annotated[
        str,
        typer.Option("--log-level", help="NautilusTrader stdout log level."),
    ] = "INFO",
    tg: Annotated[
        bool,
        typer.Option(
            "--tg/--no-tg",
            help="Enable Telegram fill/settlement alerts when TG env vars are set.",
        ),
    ] = True,
    tg_summary_mins: Annotated[
        int,
        typer.Option(
            "--tg-summary-mins",
            min=5,
            help="Interval (minutes) for periodic Telegram summary pushes.",
        ),
    ] = 30,
) -> None:
    """Wire and launch (or dry-run validate) the NautilusTrader 2.0 LiveNode."""
    resolved_cfg = _resolve_config_path(config)
    params = load_params(resolved_cfg)
    if params.entry_guard and not dry_run:
        console.print("[red]This research configuration is paper-only.[/red]")
        raise typer.Exit(code=1)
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
        proxy_url=proxy,
        enabled=(tg and not dry_run),
    )

    store = None if dry_run else TradeStore(db_path)
    initial_peak_hwm = _load_initial_hwm(store, db_path, mode="LIVE", params=params)

    relayer_backend, backend_label = _select_relayer_backend(backend, creds, dry_run=dry_run)
    worker = BatchMergeRedeemWorker(
        backend=relayer_backend,
        min_merge_shares=params.min_merge_shares,
        merge_poll_sec=params.merge_poll_sec,
        redeem_poll_sec=params.redeem_poll_sec,
        min_redeem_usdc=params.min_redeem_usdc,
        merge_settle_debounce_sec=params.merge_settle_debounce_sec,
        redeem_grace_sec=params.redeem_grace_sec,
    )

    spot_id = _spot_instrument_id(params.symbol)
    sym = params.symbol.strip().upper().removesuffix("USDT")
    strategy_id = StrategyId(f"POLY-MM-{sym}{params.interval_mins}M")
    ma_engine: MultiTimeframeMAEngine | None = (
        MultiTimeframeMAEngine.from_params(params) if params.ma_enabled else None
    )
    strategy_cfg = BuyOnlyMMConfig(
        spot_instrument_id=spot_id,
        params=params,
        merge_callback=worker.enqueue_merge,
        redeem_callback=worker.enqueue_redeem,
        notifier=notifier,
        tg_summary_mins=tg_summary_mins,
        store=store,
        ma_engine=ma_engine,
        initial_peak_equity_usdc=initial_peak_hwm,
        strategy_id=strategy_id,
    )
    strategy = BuyOnlyFavoriteMMStrategy(strategy_cfg)
    worker.on_merge_confirmed = strategy.confirm_merge
    worker.on_redeem_confirmed = strategy.confirm_redeem
    worker.on_redeem_dropped = strategy.clear_pending_redeem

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
        assert strategy.config.merge_callback == worker.enqueue_merge
        assert worker.on_merge_confirmed == strategy.confirm_merge

        table = Table(
            title="LiveNode Dry-Run Validation (No Network / No Orders)",
            show_header=True,
            header_style="bold green",
        )
        table.add_column("Component", style="bold")
        table.add_column("Status / Configuration")
        table.add_row("Config", f"{resolved_cfg} ({params.symbol} {params.interval_mins}m)")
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
            f"merge_poll={params.merge_poll_sec}s "
            f"(debounce={params.merge_settle_debounce_sec}s) | "
            f"redeem_poll={params.redeem_poll_sec}s "
            f"(grace={params.redeem_grace_sec}s)",
        )
        table.add_row("SQLite Store", str(db_path))
        table.add_row(
            "MA Regime",
            "Enabled (warmup skipped in dry-run)" if params.ma_enabled else "Disabled",
        )
        table.add_row(
            "Dynamic Sizing",
            (
                f"Enabled (risk={params.dynamic_max_risk_pct:.1%}, "
                f"cap={params.dynamic_max_clip_shares:.0f}/"
                f"{params.dynamic_max_net_shares_cap:.0f}, "
                f"reserve={params.dynamic_min_free_reserve_pct:.0%}, "
                f"dd_stop={params.dynamic_max_drawdown_stop_pct:.0%}, "
                f"hwm={initial_peak_hwm or 'init'})"
                if params.dynamic_sizing_enabled
                else "Disabled (static clip/max_net)"
            ),
        )
        console.print(table)
        node = None
        gc.collect()
        return

    async def _run_live(live_node: object) -> None:
        if ma_engine is not None:
            await warmup_ma_engine_async(
                ma_engine,
                symbol=params.symbol,
                limit=params.ma_warmup_limit,
                proxy_url=creds.binance_proxy_url,
                timeout_sec=params.ma_warmup_timeout_sec,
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
        if store is not None:
            store.close(wait_sec=5.0)
        node = None
        gc.collect()


@app.command("stats")
def stats(
    db_path: Annotated[
        Path,
        typer.Option("--db-path", "--db", help="Path to SQLite trades.db file."),
    ] = DEFAULT_DB_PATH,
    mode: Annotated[
        str | None,
        typer.Option("--mode", help="Optional mode filter (LIVE or PAPER)."),
    ] = None,
    symbol: Annotated[
        str | None,
        typer.Option("--symbol", help="Optional symbol filter (e.g. BTC)."),
    ] = None,
    send_tg: Annotated[
        bool,
        typer.Option("--send-tg", help="Push the SQLite summary to Telegram."),
    ] = False,
) -> None:
    """Query SQLite trade history and window PnL summary (safe while bot is running)."""
    res = TradeStore.query_summary(db_path, mode=mode, symbol=symbol)
    if not res.get("exists"):
        console.print(f"[red]SQLite database not found:[/red] {db_path}")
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
        title=f"SQLite Trade Ledger ({db_path}){title_suffix}",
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

    if send_tg:
        notifier = TelegramNotifier.from_env(enabled=True)
        if not notifier.enabled:
            console.print("[yellow]Telegram env vars unset; skipping --send-tg push.[/yellow]")
        else:
            msg = format_stats_summary(
                mode=(mode or "PAPER").upper(),
                time_bj=_bj_time_str(),
                symbol=(symbol or "BTC").upper(),
                interval_mins=5,
                traded_windows=traded,
                wins=wins,
                losses=losses,
                total_volume=vol,
                total_pnl=pnl,
                maker_fills=maker_fills,
                taker_fills=max(0, tot_fills - maker_fills),
                merged_shares=merged_sh,
            )
            ok = notifier.send_sync(msg)
            notifier.stop(wait_sec=1.0)
            console.print(
                "[green]Telegram summary sent.[/green]"
                if ok
                else "[red]Telegram summary send failed.[/red]"
            )

    by_symbol = res.get("by_symbol") or []
    if symbol is None and len(by_symbol) > 1:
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


__all__ = ["app"]

if __name__ == "__main__":
    app()
