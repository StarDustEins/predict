"""Typer CLI for running the unified live service with the FastAPI control plane."""

from __future__ import annotations

import ipaddress
import os
from pathlib import Path
from typing import Annotated

import typer

from predict.core.util import read_dotenv_values

LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


def _resolve_api_token(explicit: str | None) -> str | None:
    """Resolve API token: CLI flag > PREDICT_API_TOKEN env > repo .env."""
    tok = (
        explicit
        or os.environ.get("PREDICT_API_TOKEN")
        or read_dotenv_values().get("PREDICT_API_TOKEN")
    )
    return tok.strip() if tok and tok.strip() else None


def _is_loopback(host: str) -> bool:
    if host.strip().lower() in LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False

app = typer.Typer(
    help="FastAPI 控制面服务：动态参数、单策略开关、独立下注额热调整。",
    no_args_is_help=True,
)


@app.command("live")
def serve_live_cmd(
    host: Annotated[str, typer.Option("--host", help="API 监听地址")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="API 监听端口")] = 8000,
    api_token: Annotated[
        str | None,
        typer.Option(
            "--api-token",
            help="API Bearer token；也可用 PREDICT_API_TOKEN 环境变量或 .env"
            "（避免出现在进程列表）。不设置则仅限本机无鉴权访问",
        ),
    ] = None,
    strategies: Annotated[
        str | None, typer.Option("--strategies", help="逗号分隔策略 ID，默认全部启用策略")
    ] = None,
    execute: Annotated[
        bool, typer.Option("--execute", help="开启真实资金实盘下单（须配合 --yes）")
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", help="显式确认实盘下单")] = False,
    probe: Annotated[
        bool, typer.Option("--probe", help="只读行情 + FastAPI；不加载钱包、不创建交易执行器")
    ] = False,
    probe_secs: Annotated[float, typer.Option("--probe-secs")] = 25.0,
    env_file: Annotated[Path | None, typer.Option("--env-file", help="凭证 .env 路径")] = None,
    data_dir: Annotated[Path | None, typer.Option("--data-dir", help="数据与账本目录")] = None,
    strategy: Annotated[str | None, typer.Option("--strategy")] = None,
    symbols: Annotated[str | None, typer.Option("--symbols")] = None,
    duration_hours: Annotated[float, typer.Option("--duration-hours")] = 0.0,
    stake: Annotated[float | None, typer.Option("--stake")] = None,
    sizing_mode: Annotated[str | None, typer.Option("--sizing-mode")] = None,
    min_stake_mult: Annotated[float | None, typer.Option("--min-stake-mult")] = None,
    max_stake_mult: Annotated[float | None, typer.Option("--max-stake-mult")] = None,
    max_order_usdc: Annotated[float | None, typer.Option("--max-order-usdc")] = None,
    max_equity_pct: Annotated[float | None, typer.Option("--max-equity-pct")] = None,
    daily_loss_limit: Annotated[float | None, typer.Option("--daily-loss-limit")] = None,
    max_same_side_losses: Annotated[int | None, typer.Option("--max-same-side-losses")] = None,
    min_cash_reserve: Annotated[float | None, typer.Option("--min-cash-reserve")] = None,
    order_type: Annotated[str | None, typer.Option("--order-type")] = None,
    min_ev: Annotated[float | None, typer.Option("--min-ev")] = None,
    min_ask: Annotated[float | None, typer.Option("--min-ask")] = None,
    max_ask: Annotated[float | None, typer.Option("--max-ask")] = None,
    tick_buffer: Annotated[float | None, typer.Option("--tick-buffer")] = None,
    tilt_weight: Annotated[float | None, typer.Option("--tilt-weight")] = None,
    max_vol_shock: Annotated[float | None, typer.Option("--max-vol-shock")] = None,
    trigger_secs: Annotated[float | None, typer.Option("--trigger-secs")] = None,
    early_cutoff_secs: Annotated[float | None, typer.Option("--early-cutoff-secs")] = None,
    min_secs: Annotated[float, typer.Option("--min-secs")] = 1.0,
    scan_interval: Annotated[float | None, typer.Option("--scan-interval")] = None,
    confirm_scans: Annotated[int | None, typer.Option("--confirm-scans")] = None,
    instant_ev: Annotated[float | None, typer.Option("--instant-ev")] = None,
    no_auto_redeem: Annotated[bool, typer.Option("--no-auto-redeem")] = False,
    inplay_shadow: Annotated[
        bool, typer.Option("--inplay-shadow", help="同进程启用七币种 InPlay 影子")
    ] = False,
    inplay_symbols: Annotated[str | None, typer.Option("--inplay-symbols")] = None,
    inplay_profile: Annotated[str, typer.Option("--inplay-profile")] = "universal",
    inplay_stake: Annotated[float, typer.Option("--inplay-stake")] = 10.0,
    inplay_maker_shadow: Annotated[bool, typer.Option("--inplay-maker-shadow")] = False,
    telegram: Annotated[bool, typer.Option("--telegram", help="开启 Telegram 推送")] = False,
    telegram_include_skips: Annotated[bool, typer.Option("--telegram-include-skips")] = False,
    no_telegram_card: Annotated[
        bool, typer.Option("--no-telegram-card", help="关闭 TG 底部状态卡片")
    ] = False,
    log_file: Annotated[Path | None, typer.Option("--log-file", help="可选日志文件")] = None,
) -> None:
    """启动 FastAPI 控制面 + 统一多策略实盘服务（同一进程、同一事件循环）。

    启动后可通过 HTTP 动态管理：
    - GET  /report /report/data（可视化成交复盘与脱敏账本数据）
    - GET  /status /strategies /params /orders
    - PATCH /strategies/{id}  单策略开关(enabled)、独立下注额(stake_usdc)、min_ev 等
    - PATCH /params           全局动态参数(min_ev、max_ask、风控阈值等)
    """
    from predict.strategies.preopen_alpha.live.report import serve_main

    if execute and probe:
        raise typer.BadParameter("--execute 与 --probe 不能同时使用")
    argv: list[str] = [
        "--duration-hours", str(duration_hours), "--min-secs", str(min_secs),
        "--probe-secs", str(probe_secs),
    ]
    for flag, val in (
        ("--strategies", strategies),
        ("--strategy", strategy),
        ("--symbols", symbols),
        ("--env-file", env_file),
        ("--data-dir", data_dir),
        ("--stake", stake),
        ("--sizing-mode", sizing_mode),
        ("--min-stake-mult", min_stake_mult),
        ("--max-stake-mult", max_stake_mult),
        ("--max-order-usdc", max_order_usdc),
        ("--max-equity-pct", max_equity_pct),
        ("--daily-loss-limit", daily_loss_limit),
        ("--max-same-side-losses", max_same_side_losses),
        ("--min-cash-reserve", min_cash_reserve),
        ("--order-type", order_type),
        ("--min-ev", min_ev),
        ("--min-ask", min_ask),
        ("--max-ask", max_ask),
        ("--tick-buffer", tick_buffer),
        ("--tilt-weight", tilt_weight),
        ("--max-vol-shock", max_vol_shock),
        ("--trigger-secs", trigger_secs),
        ("--early-cutoff-secs", early_cutoff_secs),
        ("--scan-interval", scan_interval),
        ("--confirm-scans", confirm_scans),
        ("--instant-ev", instant_ev),
        ("--inplay-symbols", inplay_symbols),
        ("--inplay-profile", inplay_profile),
        ("--inplay-stake", inplay_stake),
        ("--log-file", log_file),
    ):
        if val is not None:
            argv.extend([flag, str(val)])
    if execute:
        argv.append("--execute")
    if yes:
        argv.append("--yes")
    if probe:
        argv.append("--probe")
    if telegram:
        argv.append("--telegram")
    if telegram_include_skips:
        argv.append("--telegram-include-skips")
    if no_auto_redeem:
        argv.append("--no-auto-redeem")
    if inplay_shadow:
        argv.extend(["--inplay-shadow", "--no-inplay-module-a"])
    if inplay_maker_shadow:
        argv.append("--inplay-maker-shadow")
    if no_telegram_card:
        argv.append("--no-telegram-card")
    token = _resolve_api_token(api_token)
    if not _is_loopback(host) and not token:
        typer.secho(
            f"安全拒绝: 绑定非本机地址 {host} 时必须设置 API token"
            "（--api-token / PREDICT_API_TOKEN 环境变量 / .env）。",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(2)
    serve_main(argv, host=host, port=port, token=token)
