"""Account checks, live report printing, and CLI entrypoint."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

from ....core.account import trading_approvals_state
from ....core.clients import create_secure_client
from ....core.config import load_settings
from ....core.logging import setup_service_logging
from ....core.trading import Trader
from ..paper import LOG
from ..paper.constants import ALL_INPLAY_SYMBOLS
from ..profiles import (
    SERVICE_VARIANT,
    apply_profile_overrides,
    default_service_profiles,
    get_profile,
    profile_for_symbol,
    resolve_strategies,
)
from .executor import LiveOrderExecutor
from .runner import PreOpenLiveRunner
from .store import DEFAULT_LIVE_DATA_DIR, LiveOrderStore, _mask_address


def run_account_check(env_file: Path | None) -> int:
    """Verify wallet credentials, USDC collateral balance, approvals, and open orders."""
    settings = load_settings(env_file)
    if not settings.can_trade:
        print(
            "账户核验失败: 缺少 POLYMARKET_PRIVATE_KEY 或 POLYMARKET_DEPOSIT_WALLET",
            file=sys.stderr,
        )
        return 1
    with create_secure_client(settings) as client:
        ba = client.get_balance_allowance(asset_type="COLLATERAL")
        usdc = Decimal(ba.balance) / Decimal(1_000_000)
        approvals = trading_approvals_state(client)
        open_orders = list(client.list_open_orders().iter_items())
        out = {
            "ok": True,
            "wallet": _mask_address(settings.deposit_wallet),
            "collateral_usdc": round(float(usdc), 4),
            "approvals": str(approvals),
            "has_relayer": settings.has_relayer,
            "open_orders": len(open_orders),
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def print_live_report(data_dir: Path) -> None:
    db_path = data_dir / "live.sqlite3"
    if not db_path.exists():
        print(f"未找到实盘订单账本: {db_path}")
        return
    store = LiveOrderStore(db_path)
    summary = store.summary()
    uncertain = store.uncertain_orders()
    store.close()
    print(f"=== preopen-alpha-5m ({SERVICE_VARIANT}) 实盘账本报告 ({db_path}) ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if uncertain:
        print(f"警告: 存在 {len(uncertain)} 笔未决/异常订单: {uncertain}")


def main(argv: list[str] | None = None) -> None:
    run_live_service(argv)


def serve_main(
    argv: list[str] | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    token: str | None = None,
) -> None:
    """Run the live service with the FastAPI control plane in the same process."""
    run_live_service(argv, serve={"host": host, "port": port, "token": token})


def run_live_service(
    argv: list[str] | None = None,
    *,
    serve: dict[str, Any] | None = None,
) -> None:
    parser = argparse.ArgumentParser(
        description="Controlled real-money live trader for preopen-alpha-5m (v7.1-Clean)."
    )
    parser.add_argument(
        "--strategies",
        default=None,
        help="逗号分隔策略 ID 或别名（如 eth-5min,btc-5min）；默认加载注册表中全部启用策略",
    )
    parser.add_argument(
        "--strategy",
        default=None,
        help="单策略预设名/ID (eth-5min/eth/btc-5min/btc)",
    )
    parser.add_argument(
        "--symbols",
        default=None,
        help="逗号分隔标的，默认随 --strategies/--strategy 或全部注册策略",
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="数据与账本目录")
    parser.add_argument("--env-file", type=Path, default=None, help="Polymarket 凭证 .env 路径")
    parser.add_argument("--check", action="store_true", help="仅核验账户余额、授权与连接后退出")
    parser.add_argument(
        "--probe", action="store_true", help="只读行情探针模式（不连接签名钱包、不下单）"
    )
    parser.add_argument("--probe-secs", type=float, default=25.0, help="探针运行时长（秒）")
    parser.add_argument(
        "--execute", action="store_true", help="开启真实资金实盘下单（须配合 --yes）"
    )
    parser.add_argument("--yes", action="store_true", help="显式确认启动实盘下单")
    parser.add_argument(
        "--duration-hours", type=float, default=0.0, help="运行时长(小时)，0为24/7持续运行"
    )
    parser.add_argument("--stake", type=float, default=None, help="基准单笔金额(USDC，默认10)")
    parser.add_argument(
        "--sizing-mode",
        choices=("dynamic", "fixed", "kelly"),
        default=None,
        help="仓位模式: fixed/dynamic/kelly（默认随策略预设 fixed）",
    )
    parser.add_argument(
        "--min-stake-mult", type=float, default=None, help="动态仓位最低倍数(fixed=1.0)"
    )
    parser.add_argument(
        "--max-stake-mult", type=float, default=None, help="动态仓位最高倍数(fixed=1.0)"
    )
    parser.add_argument(
        "--max-order-usdc", type=float, default=None, help="单笔硬上限(USDC，默认10)"
    )
    parser.add_argument(
        "--max-equity-pct", type=float, default=None, help="单笔占可用净值比例上限(默认1.0)"
    )
    parser.add_argument(
        "--daily-loss-limit", type=float, default=None, help="UTC当日最大亏损熔断(USDC)"
    )
    parser.add_argument(
        "--min-cash-reserve", type=float, default=None, help="钱包保留最低USDC缓冲"
    )
    parser.add_argument(
        "--order-type", choices=("FAK", "FOK"), default=None, help="市价限价保护类型(默认FAK)"
    )
    parser.add_argument("--min-ev", type=float, default=None, help="最低净期望 EV 门槛")
    parser.add_argument("--min-ask", type=float, default=None, help="最低允许买入 Ask 价格")
    parser.add_argument("--max-ask", type=float, default=None, help="最高允许买入 Ask 价格")
    parser.add_argument(
        "--tick-buffer", type=float, default=None, help="FAK 限价滑点缓冲(默认0.01)"
    )
    parser.add_argument(
        "--tilt-weight", type=float, default=None, help="模型对数赔率偏移权重(默认1.0)"
    )
    parser.add_argument(
        "--max-same-side-losses",
        type=int,
        default=3,
        help="同向(YES/NO)连续亏损冷却笔数(默认3，0关闭)",
    )
    parser.add_argument("--max-vol-shock", type=float, default=None, help="1h/7d波动冲击硬熔断上限")
    parser.add_argument(
        "--trigger-secs", type=float, default=None, help="开盘前开始扫描秒数(默认15)"
    )
    parser.add_argument(
        "--early-cutoff-secs", type=float, default=None, help="早段置信分界秒数(默认8)"
    )
    parser.add_argument("--min-secs", type=float, default=1.0, help="开盘前最小缓冲秒数(>=1.0)")
    parser.add_argument("--scan-interval", type=float, default=None, help="扫描间隔(秒，默认1.0)")
    parser.add_argument("--confirm-scans", type=int, default=None, help="连续确认次数(默认2)")
    parser.add_argument("--instant-ev", type=float, default=None, help="晚段免等待强信号EV阈值")
    parser.add_argument("--no-auto-redeem", action="store_true", help="禁用盈利头寸自动赎回")
    parser.add_argument(
        "--inplay-shadow", action="store_true", help="在同一进程运行最后60秒只读影子策略"
    )
    parser.add_argument(
        "--inplay-symbols",
        default=None,
        help="InPlay 标的列表；启用影子时默认全七币种",
    )
    parser.add_argument(
        "--inplay-profile",
        choices=("default", "eth-opt", "universal"),
        default="universal",
    )
    parser.add_argument("--inplay-stake", type=float, default=10.0, help="InPlay 默认模拟注额")
    parser.add_argument("--no-inplay-module-a", action="store_true", help="关闭 InPlay Module A")
    parser.add_argument(
        "--inplay-maker-shadow", action="store_true", help="启用 0% 费率 Maker 影子"
    )
    parser.add_argument(
        "--telegram",
        action="store_true",
        help="开启 Telegram 异步推送（从 --env-file / 环境变量 / .env 读取凭证）",
    )
    parser.add_argument(
        "--telegram-include-skips",
        action="store_true",
        help="Telegram 同时推送每个 SKIP 跳过决策（默认只推成交/影子信号/结算/赎回/熔断）",
    )
    parser.add_argument(
        "--no-telegram-card",
        action="store_true",
        help="关闭 Telegram 底部实时状态看板卡片（实盘开启 --telegram 时默认启用）",
    )
    parser.add_argument("--log-file", type=Path, default=None, help="可选日志文件路径")
    parser.add_argument("--report-only", action="store_true", help="只输出当前实盘账本报告")
    args = parser.parse_args(argv)

    if args.strategies:
        base_profiles = resolve_strategies(args.strategies)
    elif args.strategy:
        base_profiles = [get_profile(args.strategy)]
    elif args.symbols:
        req_syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
        base_profiles = [p for sym in req_syms if (p := profile_for_symbol(sym)) is not None]
    else:
        base_profiles = default_service_profiles()

    cli_overrides = {
        "sizing_mode": args.sizing_mode,
        "stake_usdc": args.stake,
        "min_stake_mult": args.min_stake_mult,
        "max_stake_mult": args.max_stake_mult,
        "max_order_usdc": args.max_order_usdc,
        "max_equity_pct": args.max_equity_pct,
        "daily_loss_limit_usdc": args.daily_loss_limit,
        "min_cash_reserve_usdc": args.min_cash_reserve,
        "order_type": args.order_type,
        "min_ev": args.min_ev,
        "min_ask": args.min_ask,
        "max_ask": args.max_ask,
        "tick_buffer": args.tick_buffer,
        "tilt_weight": args.tilt_weight,
        "max_vol_shock": args.max_vol_shock,
        "trigger_secs": args.trigger_secs,
        "early_confirm_cutoff_secs": args.early_cutoff_secs,
        "scan_interval_secs": args.scan_interval,
        "confirm_scans": args.confirm_scans,
        "instant_ev": args.instant_ev,
    }
    profiles_list = [apply_profile_overrides(p, cli_overrides) for p in base_profiles]
    profiles = {p.symbol: p for p in profiles_list}
    prof = profiles_list[0] if profiles_list else None

    data_dir = (
        args.data_dir
        if args.data_dir is not None
        else (
            DEFAULT_LIVE_DATA_DIR / prof.name
            if args.strategy and not args.strategies and prof is not None
            else DEFAULT_LIVE_DATA_DIR
        )
    )

    if args.report_only:
        print_live_report(data_dir)
        return

    if args.check:
        sys.exit(run_account_check(args.env_file))

    if args.execute and not args.yes:
        print("安全拒绝: 实盘模式必须同时传入 --execute 与 --yes", file=sys.stderr)
        sys.exit(2)

    if not args.execute and not args.probe:
        print("请明确指定 --check、--probe 或 --execute --yes", file=sys.stderr)
        sys.exit(2)

    inplay_syms = (
        [s.strip().upper() for s in args.inplay_symbols.split(",") if s.strip()]
        if args.inplay_symbols
        else list(ALL_INPLAY_SYMBOLS)
        if args.inplay_shadow
        else []
    )
    preopen_symbols = [p.symbol for p in profiles_list]
    symbols = list(dict.fromkeys([*preopen_symbols, *inplay_syms]))
    if args.symbols:
        requested = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
        unknown = [s for s in requested if s not in symbols]
        if unknown:
            raise ValueError(f"--symbols 包含未启用的策略标的: {unknown}")
        symbols = requested
        preopen_symbols = [s for s in preopen_symbols if s in symbols]
        inplay_syms = [s for s in inplay_syms if s in symbols]
    sizing_mode = (
        args.sizing_mode
        if args.sizing_mode is not None
        else (prof.sizing_mode if prof else "fixed")
    )
    stake = args.stake if args.stake is not None else (prof.stake_usdc if prof else 10.0)
    min_stake_mult = (
        args.min_stake_mult
        if args.min_stake_mult is not None
        else (prof.min_stake_mult if prof else 1.0)
    )
    max_stake_mult = (
        args.max_stake_mult
        if args.max_stake_mult is not None
        else (prof.max_stake_mult if prof else 1.0)
    )
    max_order_usdc = (
        args.max_order_usdc
        if args.max_order_usdc is not None
        else (prof.max_order_usdc if prof else 10.0)
    )
    max_equity_pct = (
        args.max_equity_pct
        if args.max_equity_pct is not None
        else (prof.max_equity_pct if prof else 1.0)
    )
    daily_loss_limit = (
        args.daily_loss_limit
        if args.daily_loss_limit is not None
        else (prof.daily_loss_limit_usdc if prof else 20.0)
    )
    min_cash_reserve = (
        args.min_cash_reserve
        if args.min_cash_reserve is not None
        else (prof.min_cash_reserve_usdc if prof else 2.0)
    )
    order_type = args.order_type or (prof.order_type if prof else "FAK")
    min_ev = args.min_ev if args.min_ev is not None else (prof.min_ev if prof else 0.02)
    min_ask = args.min_ask if args.min_ask is not None else (prof.min_ask if prof else 0.25)
    max_ask = args.max_ask if args.max_ask is not None else (prof.max_ask if prof else 0.66)
    tick_buffer = (
        args.tick_buffer if args.tick_buffer is not None else (prof.tick_buffer if prof else 0.01)
    )
    tilt_weight = (
        args.tilt_weight if args.tilt_weight is not None else (prof.tilt_weight if prof else 1.0)
    )
    max_vol_shock = (
        args.max_vol_shock
        if args.max_vol_shock is not None
        else (prof.max_vol_shock if prof else 0.80)
    )
    trigger_secs = (
        args.trigger_secs
        if args.trigger_secs is not None
        else (prof.trigger_secs if prof else 15.0)
    )
    early_cutoff_secs = (
        args.early_cutoff_secs
        if args.early_cutoff_secs is not None
        else (prof.early_confirm_cutoff_secs if prof else 8.0)
    )
    scan_interval = (
        args.scan_interval
        if args.scan_interval is not None
        else (prof.scan_interval_secs if prof else 1.0)
    )
    confirm_scans = (
        args.confirm_scans
        if args.confirm_scans is not None
        else (prof.confirm_scans if prof else 2)
    )
    instant_ev = (
        args.instant_ev if args.instant_ev is not None else (prof.instant_ev if prof else 0.045)
    )

    data_dir.mkdir(parents=True, exist_ok=True)
    lock_path = data_dir / "live.lock"
    lock_fh = lock_path.open("a+")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"实盘进程已在运行中（锁文件: {lock_path}）", file=sys.stderr)
        sys.exit(1)

    setup_service_logging(args.log_file)

    duration_hours = 0.0 if args.probe else args.duration_hours

    ledger: LiveOrderStore | None = None
    trader: Trader | None = None
    executor: LiveOrderExecutor | None = None
    try:
        if args.execute:
            settings = load_settings(args.env_file)
            if not settings.can_trade:
                raise RuntimeError("缺少 POLYMARKET_PRIVATE_KEY / POLYMARKET_DEPOSIT_WALLET")
            ledger = LiveOrderStore(data_dir / "live.sqlite3")
            trader = Trader(settings=settings)
            trader.__enter__()
            max_ord_cap = (
                max(p.max_order_usdc for p in profiles.values()) if profiles else max_order_usdc
            )
            max_eq_cap = (
                max(p.max_equity_pct for p in profiles.values()) if profiles else max_equity_pct
            )
            min_daily_stop = (
                min(p.daily_loss_limit_usdc for p in profiles.values())
                if profiles
                else daily_loss_limit
            )
            executor = LiveOrderExecutor(
                trader=trader,
                ledger=ledger,
                wallet_address=settings.deposit_wallet,
                has_relayer=settings.has_relayer,
                max_order_usdc=max_ord_cap,
                sizing_mode=sizing_mode,
                fixed_stake_usdc=stake,
                max_equity_pct=max_eq_cap,
                daily_loss_limit_usdc=min_daily_stop,
                max_same_side_losses=args.max_same_side_losses,
                min_cash_reserve_usdc=min_cash_reserve,
                order_type=order_type,
            )
            init_bal = executor._read_collateral_sync()
            executor.collateral_usdc = round(init_bal, 4)
            executor.collateral_updated_ms = int(time.time() * 1000)
            LOG.info(
                "实盘钱包连接成功 | wallet=%s | collateral=%.2fu | relayer=%s | "
                "max_eq=%.0f%% | daily_stop=%.1fu",
                _mask_address(settings.deposit_wallet),
                init_bal,
                settings.has_relayer,
                executor.max_equity_pct * 100.0,
                executor.daily_loss_limit_usdc,
            )
            if executor.hard_halted:
                LOG.error("实盘启动被风控阻断: %s", executor.hard_halt_reason)
                sys.exit(1)

        runner = PreOpenLiveRunner(
            executor=executor,
            live_mode=bool(args.execute),
            auto_redeem=not args.no_auto_redeem,
            symbols=symbols,
            preopen_symbols=preopen_symbols,
            data_dir=data_dir,
            duration_hours=duration_hours,
            stake_usdc=stake,
            sizing_mode=sizing_mode,
            min_stake_mult=min_stake_mult,
            max_stake_mult=max_stake_mult,
            max_order_usdc=max_order_usdc,
            max_equity_pct=max_equity_pct,
            min_ev=min_ev,
            min_ask=min_ask,
            max_ask=max_ask,
            tick_buffer=tick_buffer,
            tilt_weight=tilt_weight,
            max_vol_shock=max_vol_shock,
            trigger_secs=trigger_secs,
            early_confirm_cutoff_secs=early_cutoff_secs,
            min_secs_before_open=args.min_secs,
            scan_interval_secs=scan_interval,
            confirm_scans=confirm_scans,
            instant_ev=instant_ev,
            allow_contrarian=(
                bool(profiles_list[0].allow_contrarian) if profiles_list else False
            ),
            enable_inplay_shadow=args.inplay_shadow,
            enable_inplay_module_a=not args.no_inplay_module_a,
            inplay_snipe_usdc=args.inplay_stake,
            inplay_profile=args.inplay_profile,
            inplay_symbols=inplay_syms,
            enable_inplay_maker_shadow=args.inplay_maker_shadow,
            enable_telegram=bool(args.telegram and not args.probe),
            telegram_include_skips=bool(args.telegram_include_skips),
            telegram_env_file=args.env_file,
            enable_telegram_card=bool(args.telegram and args.execute and not args.no_telegram_card),
            strategy_profiles=profiles_list or None,
        )
        runner.telegram_quiet_shadow = bool(runner.enable_inplay_shadow)
        LOG.info(
            "启动 preopen-alpha-5m (%s) %s | strategies=%s | symbols=%s | "
            "preopen=%s | inplay=%s(profile=%s,maker=%s) | "
            "sizing=%s(base=%.1fu,[%.2fx,%.2fx],cap=%.1fu,eq<=%.0f%%) | "
            "min_ev=%.3f | tick_buf=%.2f | window=T-%.1fs~T-%.1fs (early=%.0fs) | "
            "vol_shock<=%.2f | order=%s | daily_stop=%.1fu | telegram=%s(skips=%s,card=%s)",
            SERVICE_VARIANT,
            "实盘交易" if args.execute else "只读探针",
            ",".join(runner.strategy_ids),
            ",".join(symbols),
            ",".join(preopen_symbols),
            ",".join(inplay_syms),
            args.inplay_profile,
            args.inplay_maker_shadow,
            runner.sizing_mode,
            stake,
            min_stake_mult,
            max_stake_mult,
            max_order_usdc,
            max_equity_pct * 100.0,
            min_ev,
            tick_buffer,
            trigger_secs,
            args.min_secs,
            early_cutoff_secs,
            max_vol_shock,
            order_type,
            daily_loss_limit,
            runner.notifier.enabled,
            args.telegram_include_skips,
            runner.notifier.card_enabled,
        )

        if serve is not None:
            from ....api import run_api_server

            asyncio.run(
                run_api_server(
                    runner,
                    host=str(serve["host"]),
                    port=int(serve["port"]),
                    token=serve.get("token"),
                )
            )
            return

        async def _run_with_probe_timer() -> None:
            if args.probe:

                async def _stop_after() -> None:
                    await asyncio.sleep(args.probe_secs)
                    runner._stop_event.set()

                stopper = asyncio.create_task(_stop_after())
                try:
                    await runner.run()
                finally:
                    stopper.cancel()
            else:
                await runner.run()

        asyncio.run(_run_with_probe_timer())
    finally:
        if trader is not None:
            trader.__exit__(None, None, None)
        if ledger is not None:
            ledger.close()
        lock_fh.close()


if __name__ == "__main__":
    main()
