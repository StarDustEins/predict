"""Paper report printing and CLI entrypoint."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import sys
from pathlib import Path

from ....core.logging import setup_service_logging
from ..profiles import (
    SERVICE_VARIANT,
    apply_profile_overrides,
    default_service_profiles,
    get_profile,
    profile_for_symbol,
    resolve_strategies,
)
from .constants import DEFAULT_DATA_DIR, LOG
from .runner import PreOpenPaperRunner
from .store import PaperStore


def print_report(data_dir: Path) -> None:
    db_path = data_dir / "paper.sqlite3"
    if not db_path.exists():
        print(f"未找到模拟盘数据库: {db_path}")
        return
    store = PaperStore(db_path)
    summary = store.summary()
    store.close()

    print(f"=== preopen-alpha-5m 模拟盘报告 ({db_path}) ===")
    print(f"总评估窗口数: {summary['total_windows']}")
    for sym, st in summary["by_symbol"].items():
        print(
            f"\n[{sym}] 窗口={st['windows_evaluated']} (已结算={st['windows_settled']}) | "
            f"交易={st['trades_total']} (已结算={st['trades_settled']}, "
            f"覆盖率={st['coverage'] * 100:.1f}%)"
        )
        print(
            f"  胜率={st['win_rate'] * 100:.2f}% vs 平均全成本={st['avg_unit_cost'] * 100:.2f}% | "
            f"ROI={st['roi'] * 100:+.2f}% | PnL={st['total_pnl_usdc']:+.3f}u | "
            f"DD={st['max_drawdown_usdc']:.3f}u | z={st['z_vs_cost']:+.2f}"
        )
        if st.get("avg_stake_usdc") is not None:
            print(
                f"  动态下注: 均值={st['avg_stake_usdc']:.2f}u "
                f"[{st['min_stake_usdc']:.2f}u, {st['max_stake_usdc']:.2f}u] | "
                f"平均入场时机=开盘前 {st['avg_entry_secs']:.1f}s"
            )
        if st["avg_spread"] is not None:
            print(f"  实盘盘口平均点差: {st['avg_spread'] * 100:.2f}c")
        if st["regimes"]:
            parts = [
                f"{k}:{v['trades']}({v['roi'] * 100:+.1f}%@{v['avg_ask']:.2f})"
                for k, v in st["regimes"].items()
            ]
            print("  分状态 -> " + " | ".join(parts))
        if st.get("shadow_total", 0) > 0:
            print(
                f"  影子信号: 捕获={st['shadow_total']} (已结算={st['shadow_settled']}, "
                f"{st['shadow_wins']}W/{st['shadow_losses']}L, "
                f"胜率={st['shadow_win_rate'] * 100:.1f}%) | "
                f"模拟PnL={st['shadow_pnl_usdc']:+.3f}u (ROI={st['shadow_roi'] * 100:+.1f}%)"
            )
            if st.get("shadow_reasons"):
                print("  影子原因 -> " + json.dumps(st["shadow_reasons"], ensure_ascii=False))
        if st["skip_counts"]:
            print("  跳过统计 -> " + json.dumps(st["skip_counts"], ensure_ascii=False))

    ip = summary.get("inplay_shadow") or {}
    if ip.get("total", 0) > 0:
        lat = ip.get("latency_us") or {}
        print(
            f"\n[盘中最后60秒 Shadow] 总触发={ip['total']} | "
            f"计算延迟 p50={lat.get('p50_compute_us')}us p95={lat.get('p95_compute_us')}us"
        )
        for label, key in (("模块A(跳车+反手)", "module_a"), ("模块B(空窗捡漏)", "module_b")):
            m = ip.get(key) or {}
            if m.get("triggered", 0) > 0:
                s_roi = float(m.get("snipe_roi") or 0.0) * 100.0
                print(
                    f"  {label}: 触发={m['triggered']} (已结算={m['settled']}) | "
                    f"捡漏胜率={m['snipe_win_rate'] * 100:.1f}% "
                    f"({m['snipe_wins']}W/{m['snipe_losses']}L) | "
                    f"跳车增量={m['salvage_delta_pnl']:+.3f}u | "
                    f"捡漏PnL={m['snipe_pnl']:+.3f}u (ROI={s_roi:+.2f}%) | "
                    f"合计={m['total_pnl']:+.3f}u"
                )
        ip_by_sym = ip.get("by_symbol") or {}
        if len(ip_by_sym) > 1:
            print("  分币种 Taker:")
            for sym, m in ip_by_sym.items():
                s_roi = float(m.get("snipe_roi") or 0.0) * 100.0
                print(
                    f"    {sym:<5}: 触发={m['triggered']} (已结={m['settled']}) | "
                    f"{m['snipe_wins']}W/{m['snipe_losses']}L "
                    f"({m['snipe_win_rate'] * 100:.1f}%) | "
                    f"PnL={m['snipe_pnl']:+.3f}u (ROI={s_roi:+.2f}%)"
                )

    mk = summary.get("inplay_maker_shadow") or {}
    by_tier = mk.get("by_tier") or ({mk.get("primary_tier", "d5c"): mk} if mk.get("placed") else {})
    if by_tier:
        print("\n[盘中0费率 Maker 挂单 Shadow]")
        for tier, tm in by_tier.items():
            label = {"d5c": "d5c (-5c)", "d3c": "d3c (-3c)"}.get(tier, tier)
            print(f"  [{label}] 挂单={tm['placed']} (已结算={tm['settled']})")
            print(
                f"    严格穿透(ask<lim): {tm['strict_fills']}笔 "
                f"(成交率={tm.get('strict_fill_rate', 0.0) * 100:.1f}%) | "
                f"胜率={tm.get('strict_win_rate', 0.0) * 100:.1f}% "
                f"({tm.get('strict_wins', 0)}W/{tm.get('strict_losses', 0)}L) | "
                f"PnL={tm.get('strict_pnl_usdc', 0.0):+.3f}u "
                f"(ROI={tm.get('strict_roi', 0.0) * 100:+.2f}%)"
            )
            print(
                f"    触价成交(ask<=lim): {tm['touch_fills']}笔 "
                f"(成交率={tm.get('touch_fill_rate', 0.0) * 100:.1f}%) | "
                f"胜率={tm.get('touch_win_rate', 0.0) * 100:.1f}% "
                f"({tm.get('touch_wins', 0)}W/{tm.get('touch_losses', 0)}L) | "
                f"PnL={tm.get('touch_pnl_usdc', 0.0):+.3f}u "
                f"(ROI={tm.get('touch_roi', 0.0) * 100:+.2f}%)"
            )
            if tm.get("cancelled", 0) > 0 or tm.get("salvaged", 0) > 0:
                print(
                    f"    补救统计: 撤单={tm.get('cancelled', 0)}笔"
                    f"(避坑={tm.get('cancel_dodged_losses', 0)} / "
                    f"误撤={tm.get('cancel_missed_wins', 0)}) | "
                    f"止损回血={tm.get('salvaged', 0)}笔 | "
                    f"补救后PnL={tm.get('rescued_pnl_usdc', 0.0):+.3f}u "
                    f"(ROI={tm.get('rescued_roi', 0.0) * 100:+.2f}%, "
                    f"净省={tm.get('salvage_saved_usdc', 0.0):+.3f}u)"
                )
        mk_by_sym = mk.get("by_symbol") or {}
        if mk_by_sym:
            print("  分币种 Maker (严格穿透):")
            for sym, tiers_d in mk_by_sym.items():
                parts = []
                for tier, tm in tiers_d.items():
                    parts.append(
                        f"{tier}:挂{tm['placed']}/成{tm['strict_fills']} "
                        f"({tm.get('strict_wins', 0)}W/{tm.get('strict_losses', 0)}L,"
                        f"{tm.get('rescued_pnl_usdc', tm.get('strict_pnl_usdc', 0.0)):+.2f}u,"
                        f"ROI{tm.get('rescued_roi', tm.get('strict_roi', 0.0)) * 100:+.1f}%)"
                    )
                print(f"    {sym:<5}: " + " | ".join(parts))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Read-only live Paper Trader for preopen-alpha-5m (ETH & BTC 5m Up/Down)."
    )
    parser.add_argument(
        "--strategies",
        default=None,
        help="逗号分隔策略 ID 或别名（如 eth-5min,btc-5min）；默认加载注册表中全部启用策略",
    )
    parser.add_argument(
        "--strategy",
        default=None,
        help="单策略预设名/ID (eth-5min/eth/btc-5min/btc)，加载对应优化参数",
    )
    parser.add_argument(
        "--symbols",
        default=None,
        help="逗号分隔标的，默认随 --strategies/--strategy 或全部注册策略",
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="输出数据目录")
    parser.add_argument(
        "--duration-hours",
        type=float,
        default=24.0,
        help="运行时长(小时)，0为持续运行",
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
    parser.add_argument("--min-ev", type=float, default=None, help="最低净期望 EV 门槛")
    parser.add_argument("--min-ask", type=float, default=None, help="最低允许买入 Ask 价格")
    parser.add_argument("--max-ask", type=float, default=None, help="最高允许买入 Ask 价格")
    parser.add_argument("--tick-buffer", type=float, default=None, help="FAK 限价滑点缓冲")
    parser.add_argument("--tilt-weight", type=float, default=None, help="模型对数赔率偏移权重")
    parser.add_argument(
        "--trigger-secs", type=float, default=None, help="开盘前开始扫描秒数(默认15)"
    )
    parser.add_argument(
        "--early-cutoff-secs", type=float, default=None, help="早段置信分界秒数(默认8)"
    )
    parser.add_argument("--min-secs", type=float, default=1.0, help="开盘前最小缓冲秒数(>=1.0)")
    parser.add_argument(
        "--scan-interval",
        type=float,
        default=None,
        help="预热期内扫描间隔(秒，默认1.0)",
    )
    parser.add_argument(
        "--confirm-scans",
        type=int,
        default=None,
        help="防闪断连续确认扫描次数(默认2)",
    )
    parser.add_argument(
        "--instant-ev",
        type=float,
        default=None,
        help="达到该净 EV 时单次扫描直接触发下单",
    )
    parser.add_argument("--use-bayesian", action="store_true", help="开启贝叶斯在线校准熔断")
    parser.add_argument("--use-kelly", action="store_true", help="使用四分之一 Kelly 仓位")
    parser.add_argument(
        "--allow-contrarian",
        action="store_true",
        help="允许逆盘口抄底(contrarian，默认关闭)",
    )
    parser.add_argument(
        "--inplay-shadow",
        action="store_true",
        help="开启盘中最后60秒 LightGBM Shadow 模拟（仅模拟，不碰实盘）",
    )
    parser.add_argument(
        "--inplay-only",
        action="store_true",
        help="仅运行盘中 Shadow（关闭 PreOpen 决策循环）",
    )
    parser.add_argument(
        "--inplay-profile",
        choices=("default", "eth-opt", "universal"),
        default="default",
        help="盘中配置档: default / eth-opt / universal",
    )
    parser.add_argument(
        "--inplay-symbols",
        default=None,
        help="逗号分隔仅运行盘中 Shadow 的标的（如 ETH，同时保留 BTC 作为跨资产特征）",
    )
    parser.add_argument(
        "--inplay-maker-shadow",
        action="store_true",
        help="并行运行 0% 费率被动 Maker 挂单 Shadow（仅模拟）",
    )
    parser.add_argument(
        "--no-inplay-module-a",
        action="store_true",
        help="关闭盘中模块A（PreOpen 逆风跳车+反手）",
    )
    parser.add_argument(
        "--no-inplay-module-b",
        action="store_true",
        help="关闭盘中模块B（空窗独立尾盘捡漏）",
    )
    parser.add_argument(
        "--inplay-stake",
        type=float,
        default=10.0,
        help="盘中尾盘捡漏单笔模拟金额(USDC，默认 10)",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="可选 Telegram 凭证 .env 路径（仅读取 TELEGRAM_BOT_TOKEN/CHAT_ID）",
    )
    parser.add_argument(
        "--telegram",
        action="store_true",
        help="开启 Telegram 异步推送（从环境变量或 .env 读取 TELEGRAM_BOT_TOKEN/CHAT_ID）",
    )
    parser.add_argument(
        "--telegram-include-skips",
        action="store_true",
        help="Telegram 同时推送每个 SKIP 跳过决策（默认只推开仓、影子信号、盘中触发与结算）",
    )
    parser.add_argument(
        "--telegram-card",
        action="store_true",
        help="开启 Telegram 底部实时状态看板卡片（默认关闭，避免与实盘卡片冲突）",
    )
    parser.add_argument("--log-file", type=Path, default=None, help="可选日志文件路径")
    parser.add_argument("--report-only", action="store_true", help="只输出当前模拟盘统计报告")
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
        "sizing_mode": "kelly" if args.use_kelly else args.sizing_mode,
        "stake_usdc": args.stake,
        "min_stake_mult": args.min_stake_mult,
        "max_stake_mult": args.max_stake_mult,
        "max_order_usdc": args.max_order_usdc,
        "max_equity_pct": args.max_equity_pct,
        "min_ev": args.min_ev,
        "min_ask": args.min_ask,
        "max_ask": args.max_ask,
        "tick_buffer": args.tick_buffer,
        "tilt_weight": args.tilt_weight,
        "trigger_secs": args.trigger_secs,
        "early_confirm_cutoff_secs": args.early_cutoff_secs,
        "scan_interval_secs": args.scan_interval,
        "confirm_scans": args.confirm_scans,
        "instant_ev": args.instant_ev,
    }
    profiles = [apply_profile_overrides(p, cli_overrides) for p in base_profiles]
    prof = profiles[0] if profiles else None

    data_dir = (
        args.data_dir
        if args.data_dir is not None
        else (
            DEFAULT_DATA_DIR / prof.name
            if args.strategy and not args.strategies and prof is not None
            else DEFAULT_DATA_DIR
        )
    )
    if args.report_only:
        print_report(data_dir)
        return

    symbols = (
        [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
        if args.symbols
        else [p.symbol for p in profiles]
    )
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
    min_ev = args.min_ev if args.min_ev is not None else (prof.min_ev if prof else 0.02)
    min_ask = args.min_ask if args.min_ask is not None else (prof.min_ask if prof else 0.25)
    max_ask = args.max_ask if args.max_ask is not None else (prof.max_ask if prof else 0.66)
    tick_buffer = (
        args.tick_buffer if args.tick_buffer is not None else (prof.tick_buffer if prof else 0.01)
    )
    tilt_weight = (
        args.tilt_weight if args.tilt_weight is not None else (prof.tilt_weight if prof else 1.0)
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
    lock_path = data_dir / "runner.lock"
    lock_fh = lock_path.open("a+")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"模拟盘已在运行中（锁文件: {lock_path}）", file=sys.stderr)
        sys.exit(1)

    setup_service_logging(args.log_file)

    inplay_syms = (
        [s.strip().upper() for s in args.inplay_symbols.split(",") if s.strip()]
        if args.inplay_symbols
        else None
    )
    runner = PreOpenPaperRunner(
        symbols=symbols,
        data_dir=data_dir,
        duration_hours=args.duration_hours,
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
        trigger_secs=trigger_secs,
        early_confirm_cutoff_secs=early_cutoff_secs,
        min_secs_before_open=args.min_secs,
        scan_interval_secs=scan_interval,
        confirm_scans=confirm_scans,
        instant_ev=instant_ev,
        use_bayesian=args.use_bayesian,
        use_kelly=args.use_kelly,
        allow_contrarian=args.allow_contrarian,
        enable_inplay_shadow=args.inplay_shadow or args.inplay_only,
        enable_inplay_module_a=not args.no_inplay_module_a,
        enable_inplay_module_b=not args.no_inplay_module_b,
        inplay_snipe_usdc=args.inplay_stake,
        inplay_only=args.inplay_only,
        inplay_profile=args.inplay_profile,
        inplay_symbols=inplay_syms,
        enable_inplay_maker_shadow=args.inplay_maker_shadow,
        enable_telegram=args.telegram,
        telegram_include_skips=args.telegram_include_skips,
        telegram_env_file=args.env_file,
        enable_telegram_card=args.telegram_card,
        strategy_profiles=profiles or None,
    )
    LOG.info(
        "启动 preopen-alpha-5m (%s) 只读模拟盘 | strategies=%s | symbols=%s | duration=%.2fh | "
        "sizing=%s(base=%.1fu, [%.2fx,%.2fx], eq<=%.0f%%) | min_ev=%.3f | ask=[%.2f, %.2f] | "
        "tick_buf=%.2f | window=T-%.1fs~T-%.1fs (early=%.0fs, scan=%.1fs, confirm=%d, "
        "instant_ev=%.3f) | allow_contrarian=%s | inplay_shadow=%s(only=%s,profile=%s,"
        "syms=%s,A=%s,B=%s,maker=%s,stake=%.1fu) | telegram=%s(skips=%s)",
        SERVICE_VARIANT,
        ",".join(runner.strategy_ids),
        ",".join(symbols),
        args.duration_hours,
        runner.sizing_mode,
        stake,
        min_stake_mult,
        max_stake_mult,
        max_equity_pct * 100.0,
        min_ev,
        min_ask,
        max_ask,
        tick_buffer,
        trigger_secs,
        args.min_secs,
        early_cutoff_secs,
        scan_interval,
        confirm_scans,
        instant_ev,
        args.allow_contrarian,
        runner.enable_inplay_shadow,
        runner.inplay_only,
        runner.inplay_profile,
        ",".join(runner.inplay_symbols),
        not args.no_inplay_module_a,
        not args.no_inplay_module_b,
        runner.enable_inplay_maker_shadow,
        args.inplay_stake,
        runner.notifier.enabled,
        args.telegram_include_skips,
    )
    for sym, info in runner._models_summary().items():
        LOG.info(
            "模型[%s]: v%s | %d特征 | l2=%s | hl=%sd | cont=%s | 训练=%s~%s (%s行, n_eff=%s)",
            sym,
            info["version"],
            info["n_features"],
            info["l2"],
            info["half_life_days"],
            info["cont_alpha"],
            info["train_start"],
            info["train_end"],
            info["train_rows"],
            info["n_eff"],
        )
    if runner.enable_inplay_shadow:
        for sym, eng in runner.inplay_engines.items():
            im = runner.inplay_models.get(sym)
            if im is not None:
                LOG.info(
                    "盘中模型[%s]: v%s | %d特征 | trees=%s | cal=(%s,%+.4f) | "
                    "val_LL=%.5f->%.5f | df=%.0f basis=%.2fbps",
                    sym,
                    im.get("version"),
                    len(im.get("features", ())),
                    im.get("tree_counts"),
                    im.get("cal_a"),
                    float(im.get("cal_b", 0.0)),
                    float(im.get("val_logloss_base_twap", 0.0)),
                    float(im.get("val_logloss_lgbm", 0.0)),
                    eng.config.tail_df,
                    eng.config.basis_noise_bps,
                )
            else:
                LOG.info(
                    "盘中引擎[%s]: 纯无量纲物理模型(physics_only) | df=%.0f | "
                    "basis=%.2fbps | vol_mult=%.2f | z>=%.2f/%.2f | min_ev=%.3f",
                    sym,
                    eng.config.tail_df,
                    eng.config.basis_noise_bps,
                    eng.config.vol_5m_mult,
                    eng.config.z_v3_60_30_min,
                    eng.config.z_v3_30_5_min,
                    eng.config.min_ev,
                )
    asyncio.run(runner.run())
    print_report(data_dir)

