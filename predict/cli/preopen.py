"""Typer CLI for ``preopen-alpha-5m`` paper, in-play shadow, live trading, probe, and reports."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(
    help="PreOpen Alpha 5m（v7.3-Unified）多策略同服模拟盘、盘中 Shadow 与实盘交易命令。",
    no_args_is_help=True,
)


def _build_argv(
    base: list[str],
    opt_pairs: list[tuple[str, object]],
    flags: list[tuple[str, bool]],
) -> list[str]:
    """Assemble an argparse argv list from optional values and boolean flags."""
    argv = list(base)
    for flag, val in opt_pairs:
        if val is not None:
            argv.extend([flag, str(val)])
    for flag, on in flags:
        if on:
            argv.append(flag)
    return argv


@app.command("paper")
def paper_cmd(
    strategies: Annotated[
        str | None,
        typer.Option(
            "--strategies",
            help="逗号分隔策略 ID（如 eth-5min,btc-5min），默认加载全部启用策略",
        ),
    ] = None,
    strategy: Annotated[
        str | None, typer.Option("--strategy", help="单策略预设: eth-5min / eth / btc-5min / btc")
    ] = None,
    symbols: Annotated[str | None, typer.Option("--symbols", help="逗号分隔标的")] = None,
    data_dir: Annotated[Path | None, typer.Option("--data-dir", help="输出数据目录")] = None,
    duration_hours: Annotated[
        float, typer.Option("--duration-hours", help="运行时长(小时)，0为持续运行")
    ] = 24.0,
    stake: Annotated[
        float | None, typer.Option("--stake", help="基准单笔金额(USDC，默认10)")
    ] = None,
    sizing_mode: Annotated[
        str | None,
        typer.Option("--sizing-mode", help="仓位模式: fixed / dynamic / kelly（默认随预设 fixed）"),
    ] = None,
    min_stake_mult: Annotated[float | None, typer.Option("--min-stake-mult")] = None,
    max_stake_mult: Annotated[float | None, typer.Option("--max-stake-mult")] = None,
    max_order_usdc: Annotated[float | None, typer.Option("--max-order-usdc")] = None,
    max_equity_pct: Annotated[float | None, typer.Option("--max-equity-pct")] = None,
    min_ev: Annotated[float | None, typer.Option("--min-ev", help="最低净期望 EV 门槛")] = None,
    min_ask: Annotated[float | None, typer.Option("--min-ask")] = None,
    max_ask: Annotated[float | None, typer.Option("--max-ask")] = None,
    tick_buffer: Annotated[float | None, typer.Option("--tick-buffer")] = None,
    tilt_weight: Annotated[float | None, typer.Option("--tilt-weight")] = None,
    trigger_secs: Annotated[float | None, typer.Option("--trigger-secs")] = None,
    early_cutoff_secs: Annotated[float | None, typer.Option("--early-cutoff-secs")] = None,
    min_secs: Annotated[float, typer.Option("--min-secs")] = 1.0,
    scan_interval: Annotated[float | None, typer.Option("--scan-interval")] = None,
    confirm_scans: Annotated[int | None, typer.Option("--confirm-scans")] = None,
    instant_ev: Annotated[float | None, typer.Option("--instant-ev")] = None,
    use_bayesian: Annotated[bool, typer.Option("--use-bayesian")] = False,
    use_kelly: Annotated[bool, typer.Option("--use-kelly")] = False,
    allow_contrarian: Annotated[bool, typer.Option("--allow-contrarian")] = False,
    inplay_shadow: Annotated[
        bool, typer.Option("--inplay-shadow", help="开启盘中最后60秒 LightGBM Shadow 模拟")
    ] = False,
    inplay_only: Annotated[
        bool,
        typer.Option("--inplay-only", help="仅运行盘中 Shadow（关闭 PreOpen 决策循环）"),
    ] = False,
    inplay_profile: Annotated[
        str,
        typer.Option("--inplay-profile", help="盘中配置档: default / eth-opt / universal"),
    ] = "default",
    inplay_symbols: Annotated[
        str | None,
        typer.Option(
            "--inplay-symbols",
            help="仅对指定标的运行盘中 Shadow（如 ETH,BTC,SOL,XRP,BNB,HYPE,DOGE）",
        ),
    ] = None,
    inplay_maker_shadow: Annotated[
        bool,
        typer.Option("--inplay-maker-shadow", help="同时运行 0% 费率被动 Maker 挂单 Shadow"),
    ] = False,
    no_inplay_module_a: Annotated[bool, typer.Option("--no-inplay-module-a")] = False,
    no_inplay_module_b: Annotated[bool, typer.Option("--no-inplay-module-b")] = False,
    inplay_stake: Annotated[float, typer.Option("--inplay-stake")] = 10.0,
    env_file: Annotated[
        Path | None, typer.Option("--env-file", help="可选 Telegram 凭证 .env 路径")
    ] = None,
    telegram: Annotated[bool, typer.Option("--telegram", help="开启 Telegram 异步推送")] = False,
    telegram_include_skips: Annotated[
        bool, typer.Option("--telegram-include-skips", help="同时推送 SKIP 跳过决策")
    ] = False,
    telegram_card: Annotated[
        bool, typer.Option("--telegram-card", help="开启 Telegram 底部实时状态卡片")
    ] = False,
    log_file: Annotated[Path | None, typer.Option("--log-file")] = None,
) -> None:
    """运行纯只读模拟盘（默认加载 eth-5min,btc-5min 统一多策略，支持 --strategies 覆盖）。"""
    from predict.strategies.preopen_alpha.paper import main as paper_main

    opt_pairs: list[tuple[str, object]] = [
        ("--strategies", strategies),
        ("--strategy", strategy),
        ("--symbols", symbols),
        ("--data-dir", data_dir),
        ("--stake", stake),
        ("--sizing-mode", sizing_mode),
        ("--min-stake-mult", min_stake_mult),
        ("--max-stake-mult", max_stake_mult),
        ("--max-order-usdc", max_order_usdc),
        ("--max-equity-pct", max_equity_pct),
        ("--min-ev", min_ev),
        ("--min-ask", min_ask),
        ("--max-ask", max_ask),
        ("--tick-buffer", tick_buffer),
        ("--tilt-weight", tilt_weight),
        ("--trigger-secs", trigger_secs),
        ("--early-cutoff-secs", early_cutoff_secs),
        ("--scan-interval", scan_interval),
        ("--confirm-scans", confirm_scans),
        ("--instant-ev", instant_ev),
        ("--inplay-profile", inplay_profile),
        ("--inplay-symbols", inplay_symbols),
        ("--env-file", env_file),
        ("--log-file", log_file),
    ]
    argv = _build_argv(
        [
            "--duration-hours",
            str(duration_hours),
            "--min-secs",
            str(min_secs),
            "--inplay-stake",
            str(inplay_stake),
        ],
        opt_pairs,
        [
            ("--use-bayesian", use_bayesian),
            ("--use-kelly", use_kelly),
            ("--allow-contrarian", allow_contrarian),
            ("--inplay-shadow", inplay_shadow),
            ("--inplay-only", inplay_only),
            ("--inplay-maker-shadow", inplay_maker_shadow),
            ("--no-inplay-module-a", no_inplay_module_a),
            ("--no-inplay-module-b", no_inplay_module_b),
            ("--telegram", telegram),
            ("--telegram-include-skips", telegram_include_skips),
            ("--telegram-card", telegram_card),
        ],
    )
    paper_main(argv)


@app.command("live")
def live_cmd(
    strategies: Annotated[
        str | None,
        typer.Option(
            "--strategies",
            help="逗号分隔策略 ID（如 eth-5min,btc-5min），默认加载全部启用策略",
        ),
    ] = None,
    strategy: Annotated[
        str | None, typer.Option("--strategy", help="单策略预设: eth-5min / eth / btc-5min / btc")
    ] = None,
    execute: Annotated[
        bool, typer.Option("--execute", help="开启真实资金实盘下单（须配合 --yes）")
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", help="显式确认实盘下单")] = False,
    env_file: Annotated[Path | None, typer.Option("--env-file", help="凭证 .env 路径")] = None,
    symbols: Annotated[str | None, typer.Option("--symbols")] = None,
    data_dir: Annotated[Path | None, typer.Option("--data-dir")] = None,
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
        bool, typer.Option("--inplay-shadow", help="同进程启用最后60秒只读影子")
    ] = False,
    inplay_symbols: Annotated[
        str | None, typer.Option("--inplay-symbols", help="影子币种，默认全七币种")
    ] = None,
    inplay_profile: Annotated[str, typer.Option("--inplay-profile")] = "universal",
    inplay_stake: Annotated[float, typer.Option("--inplay-stake")] = 10.0,
    inplay_module_a: Annotated[
        bool, typer.Option("--inplay-module-a/--no-inplay-module-a")
    ] = False,
    inplay_maker_shadow: Annotated[bool, typer.Option("--inplay-maker-shadow")] = False,
    telegram: Annotated[bool, typer.Option("--telegram", help="开启 Telegram 实盘推送")] = False,
    telegram_include_skips: Annotated[
        bool, typer.Option("--telegram-include-skips", help="同时推送 SKIP 跳过决策")
    ] = False,
    telegram_card: Annotated[
        bool,
        typer.Option(
            "--telegram-card/--no-telegram-card",
            help="开启 Telegram 底部实时状态看板卡片",
        ),
    ] = True,
    log_file: Annotated[Path | None, typer.Option("--log-file")] = None,
) -> None:
    """运行统一多策略实盘交易（默认 eth-5min,btc-5min，定额 10u，强制 --execute --yes 双确认）。"""
    from predict.strategies.preopen_alpha.live import main as live_main

    opt_pairs: list[tuple[str, object]] = [
        ("--strategies", strategies),
        ("--strategy", strategy),
        ("--env-file", env_file),
        ("--symbols", symbols),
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
    ]
    argv = _build_argv(
        ["--duration-hours", str(duration_hours), "--min-secs", str(min_secs)],
        opt_pairs,
        [
            ("--execute", execute),
            ("--yes", yes),
            ("--no-auto-redeem", no_auto_redeem),
            ("--inplay-shadow", inplay_shadow),
            ("--no-inplay-module-a", not inplay_module_a),
            ("--inplay-maker-shadow", inplay_maker_shadow),
            ("--telegram", telegram),
            ("--telegram-include-skips", telegram_include_skips),
            ("--no-telegram-card", not telegram_card),
        ],
    )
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
