"""Typer CLI for ``preopen-alpha-5m`` paper, in-play shadow, live trading, probe, and reports."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(
    help="PreOpen Alpha 5m（v7.1-Clean）模拟盘、盘中 Shadow 与实盘交易命令。",
    no_args_is_help=True,
)


@app.command("paper")
def paper_cmd(
    symbols: Annotated[str, typer.Option("--symbols", help="逗号分隔标的")] = "ETH,BTC",
    data_dir: Annotated[Path, typer.Option("--data-dir", help="输出数据目录")] = Path(
        "data/preopen_paper"
    ),
    duration_hours: Annotated[
        float, typer.Option("--duration-hours", help="运行时长(小时)，0为持续运行")
    ] = 24.0,
    stake: Annotated[float, typer.Option("--stake", help="基准单笔金额(USDC)")] = 10.0,
    sizing_mode: Annotated[
        str, typer.Option("--sizing-mode", help="仓位模式: dynamic / fixed / kelly")
    ] = "dynamic",
    min_stake_mult: Annotated[float, typer.Option("--min-stake-mult")] = 0.40,
    max_stake_mult: Annotated[float, typer.Option("--max-stake-mult")] = 2.20,
    min_ev: Annotated[float, typer.Option("--min-ev", help="最低净期望 EV 门槛")] = 0.02,
    min_ask: Annotated[float, typer.Option("--min-ask")] = 0.25,
    max_ask: Annotated[float, typer.Option("--max-ask")] = 0.66,
    trigger_secs: Annotated[float, typer.Option("--trigger-secs")] = 45.0,
    min_secs: Annotated[float, typer.Option("--min-secs")] = 1.0,
    scan_interval: Annotated[float, typer.Option("--scan-interval")] = 1.5,
    confirm_scans: Annotated[int, typer.Option("--confirm-scans")] = 2,
    instant_ev: Annotated[float, typer.Option("--instant-ev")] = 0.045,
    use_bayesian: Annotated[bool, typer.Option("--use-bayesian")] = False,
    use_kelly: Annotated[bool, typer.Option("--use-kelly")] = False,
    allow_contrarian: Annotated[bool, typer.Option("--allow-contrarian")] = False,
    inplay_shadow: Annotated[
        bool, typer.Option("--inplay-shadow", help="开启盘中最后60秒 LightGBM Shadow 模拟")
    ] = False,
    no_inplay_module_a: Annotated[bool, typer.Option("--no-inplay-module-a")] = False,
    no_inplay_module_b: Annotated[bool, typer.Option("--no-inplay-module-b")] = False,
    inplay_stake: Annotated[float, typer.Option("--inplay-stake")] = 10.0,
    telegram: Annotated[bool, typer.Option("--telegram", help="开启 Telegram 异步推送")] = False,
    telegram_include_skips: Annotated[
        bool, typer.Option("--telegram-include-skips", help="同时推送 SKIP 跳过决策")
    ] = False,
    log_file: Annotated[Path | None, typer.Option("--log-file")] = None,
) -> None:
    """运行纯只读模拟盘（可选开启盘中最后60s Shadow 与 Telegram 推送）。"""
    from predict.strategies.preopen_alpha.paper import main as paper_main

    argv = [
        "--symbols",
        symbols,
        "--data-dir",
        str(data_dir),
        "--duration-hours",
        str(duration_hours),
        "--stake",
        str(stake),
        "--sizing-mode",
        sizing_mode,
        "--min-stake-mult",
        str(min_stake_mult),
        "--max-stake-mult",
        str(max_stake_mult),
        "--min-ev",
        str(min_ev),
        "--min-ask",
        str(min_ask),
        "--max-ask",
        str(max_ask),
        "--trigger-secs",
        str(trigger_secs),
        "--min-secs",
        str(min_secs),
        "--scan-interval",
        str(scan_interval),
        "--confirm-scans",
        str(confirm_scans),
        "--instant-ev",
        str(instant_ev),
        "--inplay-stake",
        str(inplay_stake),
    ]
    if use_bayesian:
        argv.append("--use-bayesian")
    if use_kelly:
        argv.append("--use-kelly")
    if allow_contrarian:
        argv.append("--allow-contrarian")
    if inplay_shadow:
        argv.append("--inplay-shadow")
    if no_inplay_module_a:
        argv.append("--no-inplay-module-a")
    if no_inplay_module_b:
        argv.append("--no-inplay-module-b")
    if telegram:
        argv.append("--telegram")
    if telegram_include_skips:
        argv.append("--telegram-include-skips")
    if log_file is not None:
        argv.extend(["--log-file", str(log_file)])
    paper_main(argv)


@app.command("live")
def live_cmd(
    execute: Annotated[
        bool, typer.Option("--execute", help="开启真实资金实盘下单（须配合 --yes）")
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", help="显式确认实盘下单")] = False,
    env_file: Annotated[Path | None, typer.Option("--env-file", help="凭证 .env 路径")] = None,
    symbols: Annotated[str, typer.Option("--symbols")] = "ETH,BTC",
    data_dir: Annotated[Path, typer.Option("--data-dir")] = Path("data/preopen_live"),
    duration_hours: Annotated[float, typer.Option("--duration-hours")] = 0.0,
    stake: Annotated[float, typer.Option("--stake")] = 10.0,
    sizing_mode: Annotated[str, typer.Option("--sizing-mode")] = "dynamic",
    min_stake_mult: Annotated[float, typer.Option("--min-stake-mult")] = 0.40,
    max_stake_mult: Annotated[float, typer.Option("--max-stake-mult")] = 2.20,
    max_order_usdc: Annotated[float, typer.Option("--max-order-usdc")] = 22.0,
    daily_loss_limit: Annotated[float, typer.Option("--daily-loss-limit")] = 50.0,
    min_cash_reserve: Annotated[float, typer.Option("--min-cash-reserve")] = 2.0,
    order_type: Annotated[str, typer.Option("--order-type")] = "FAK",
    min_ev: Annotated[float, typer.Option("--min-ev")] = 0.02,
    min_ask: Annotated[float, typer.Option("--min-ask")] = 0.25,
    max_ask: Annotated[float, typer.Option("--max-ask")] = 0.66,
    max_vol_shock: Annotated[float, typer.Option("--max-vol-shock")] = 0.80,
    trigger_secs: Annotated[float, typer.Option("--trigger-secs")] = 45.0,
    early_cutoff_secs: Annotated[float, typer.Option("--early-cutoff-secs")] = 20.0,
    min_secs: Annotated[float, typer.Option("--min-secs")] = 1.0,
    scan_interval: Annotated[float, typer.Option("--scan-interval")] = 1.5,
    confirm_scans: Annotated[int, typer.Option("--confirm-scans")] = 2,
    instant_ev: Annotated[float, typer.Option("--instant-ev")] = 0.045,
    no_auto_redeem: Annotated[bool, typer.Option("--no-auto-redeem")] = False,
    telegram: Annotated[bool, typer.Option("--telegram", help="开启 Telegram 实盘推送")] = False,
    telegram_include_skips: Annotated[
        bool, typer.Option("--telegram-include-skips", help="同时推送 SKIP 跳过决策")
    ] = False,
    log_file: Annotated[Path | None, typer.Option("--log-file")] = None,
) -> None:
    """运行受控实盘交易（强制要求 --execute --yes 双确认）。"""
    from predict.strategies.preopen_alpha.live import main as live_main

    argv = [
        "--symbols",
        symbols,
        "--data-dir",
        str(data_dir),
        "--duration-hours",
        str(duration_hours),
        "--stake",
        str(stake),
        "--sizing-mode",
        sizing_mode,
        "--min-stake-mult",
        str(min_stake_mult),
        "--max-stake-mult",
        str(max_stake_mult),
        "--max-order-usdc",
        str(max_order_usdc),
        "--daily-loss-limit",
        str(daily_loss_limit),
        "--min-cash-reserve",
        str(min_cash_reserve),
        "--order-type",
        order_type,
        "--min-ev",
        str(min_ev),
        "--min-ask",
        str(min_ask),
        "--max-ask",
        str(max_ask),
        "--max-vol-shock",
        str(max_vol_shock),
        "--trigger-secs",
        str(trigger_secs),
        "--early-cutoff-secs",
        str(early_cutoff_secs),
        "--min-secs",
        str(min_secs),
        "--scan-interval",
        str(scan_interval),
        "--confirm-scans",
        str(confirm_scans),
        "--instant-ev",
        str(instant_ev),
    ]
    if execute:
        argv.append("--execute")
    if yes:
        argv.append("--yes")
    if env_file is not None:
        argv.extend(["--env-file", str(env_file)])
    if no_auto_redeem:
        argv.append("--no-auto-redeem")
    if telegram:
        argv.append("--telegram")
    if telegram_include_skips:
        argv.append("--telegram-include-skips")
    if log_file is not None:
        argv.extend(["--log-file", str(log_file)])
    live_main(argv)


@app.command("probe")
def probe_cmd(
    symbols: Annotated[str, typer.Option("--symbols")] = "ETH,BTC",
    probe_secs: Annotated[float, typer.Option("--probe-secs", help="探针运行时长(秒)")] = 25.0,
    data_dir: Annotated[Path, typer.Option("--data-dir")] = Path("data/preopen_probe"),
    log_file: Annotated[Path | None, typer.Option("--log-file")] = None,
) -> None:
    """运行只读行情探针，验证五路 WebSocket 连通性与延迟（不碰钱包）。"""
    from predict.strategies.preopen_alpha.live import main as live_main

    argv = [
        "--probe",
        "--probe-secs",
        str(probe_secs),
        "--symbols",
        symbols,
        "--data-dir",
        str(data_dir),
    ]
    if log_file is not None:
        argv.extend(["--log-file", str(log_file)])
    live_main(argv)


@app.command("check")
def check_cmd(
    env_file: Annotated[Path | None, typer.Option("--env-file", help="凭证 .env 路径")] = None,
) -> None:
    """核验 Polymarket 钱包余额、授权与 CLOB 连接。"""
    from predict.strategies.preopen_alpha.live import run_account_check

    raise typer.Exit(run_account_check(env_file))


@app.command("report")
def report_cmd(
    data_dir: Annotated[Path, typer.Option("--data-dir", help="数据目录")] = Path(
        "data/inplay_shadow_local"
    ),
    mode: Annotated[str, typer.Option("--mode", help="报告类型: paper / live")] = "paper",
) -> None:
    """查看模拟盘（含盘中 Shadow）或实盘账本统计报告。"""
    if mode.lower() == "live":
        from predict.strategies.preopen_alpha.live import print_live_report

        print_live_report(data_dir)
    else:
        from predict.strategies.preopen_alpha.paper import print_report

        print_report(data_dir)


@app.command("backtest")
def backtest_cmd(
    symbol: Annotated[str, typer.Option("--symbol", help="回测标的 ETH / BTC")] = "ETH",
) -> None:
    """运行 preopen-alpha-5m 历史样本外回测。"""
    from predict.strategies.preopen_alpha.__main__ import main as bt_main

    bt_main(["--symbol", symbol.upper()])
