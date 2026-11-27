"""Typer CLI for Mac mini remote deployment, health checks, cutover, backup, and status."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

from predict.ops import deploy_inplay_shadow, deploy_live

app = typer.Typer(
    help="Mac mini ETH/BTC 合并实盘与隔离盘中影子服务运维、部署与归档。",
    no_args_is_help=True,
)
console = Console()


@app.command("status")
def status_cmd(
    target: Annotated[
        str, typer.Option("--target", "-t", help="目标服务/策略: all / eth-5min / btc-5min")
    ] = "all",
    host: Annotated[str, typer.Option("--host", help="SSH 主机别名")] = deploy_live.HOST,
    logs: Annotated[bool, typer.Option("--logs", help="附加显示最近 10 行日志")] = False,
    raw: Annotated[bool, typer.Option("--raw", help="输出原始 JSON")] = False,
) -> None:
    """查看 Mac mini 多策略合并实盘服务实时状态面板。"""
    data = deploy_live.fetch_status(host=host, target=target)
    if raw:
        console.print_json(json.dumps(data, ensure_ascii=False))
        return

    services = data.get("services") or {}
    _, wanted_symbols = deploy_live._service_profiles(target)
    wanted = set(wanted_symbols)
    any_found = False
    for svc in services.values():
        st = svc.get("status")
        if not isinstance(st, dict):
            console.print(
                f"[yellow]未找到 status.json（{svc.get('label')} 未部署或未启动）[/yellow]"
            )
            continue
        any_found = True
        ls = st.get("live_summary") or {}
        live_by_sym = ls.get("by_symbol") or {}
        feeds = st.get("feeds") or {}
        by_sym = (st.get("summary") or {}).get("by_symbol") or {}
        raw_strategy_cfgs = st.get("strategy_configs")
        if isinstance(raw_strategy_cfgs, dict):
            strategy_cfgs = [v for v in raw_strategy_cfgs.values() if isinstance(v, dict)]
        elif isinstance(raw_strategy_cfgs, list):
            strategy_cfgs = [v for v in raw_strategy_cfgs if isinstance(v, dict)]
        else:
            strategy_cfgs = []
        strategies_list = st.get("strategies") or [
            c.get("strategy_id") for c in strategy_cfgs if c.get("strategy_id")
        ]
        alive_badge = "[green]ALIVE[/green]" if svc.get("alive") else "[red]STOPPED[/red]"
        strat_label = ",".join(strategies_list) or ",".join(st.get("symbols") or [])

        hdr = Table(
            title=(
                f"Mac mini 合并服务 ({st.get('strategy_variant')}) "
                f"· {strat_label} · {svc.get('label')}"
            )
        )
        hdr.add_column("项目", style="cyan")
        hdr.add_column("状态", style="bold")
        hdr.add_row(
            "进程",
            f"{alive_badge} | {st.get('mode')} | PID {st.get('pid')} | {st.get('elapsed_hours')}h",
        )
        hdr.add_row(
            "策略组合",
            f"{', '.join(strategies_list) or '-'} | "
            f"下注模式 {st.get('sizing_mode', 'fixed')} {st.get('base_stake_usdc', 10.0)}u "
            f"(上限 {st.get('max_order_usdc', 10.0)}u)",
        )
        hdr.add_row(
            "余额/风控",
            f"{st.get('collateral_usdc')}u ({st.get('wallet')}) | "
            f"cash_allowed={st.get('cash_allowed')} | accepting={st.get('accepting_new')} | "
            f"risk={st.get('risk_allowed')} | halted={st.get('hard_halted')}",
        )
        hdr.add_row(
            "总实盘战绩",
            f"{ls.get('wins', 0)}W/{ls.get('losses', 0)}L | "
            f"PnL {float(ls.get('realized_pnl_usdc') or 0.0):+.2f}u "
            f"(ROI {float(ls.get('roi') or 0.0) * 100:+.1f}%)",
        )
        console.print(hdr)

        fallback_syms = st.get("symbols") or sorted(wanted)
        entries: list[dict[str, Any]] = (
            list(strategy_cfgs)
            if strategy_cfgs
            else [{"strategy_id": f"{sym.lower()}-5min", "symbol": sym} for sym in fallback_syms]
        )
        strat_tbl = Table(title="子策略实时明细")
        strat_tbl.add_column("策略", style="cyan")
        strat_tbl.add_column("标的")
        strat_tbl.add_column("门槛 (min_ev/instant)")
        strat_tbl.add_column("实盘战绩")
        strat_tbl.add_column("影子信号")
        strat_tbl.add_column("延迟")
        for entry in entries:
            sym = str(entry.get("symbol") or "").upper()
            if wanted and sym not in wanted:
                continue
            sid = str(entry.get("strategy_id") or f"{sym.lower()}-5min")
            sym_live = live_by_sym.get(sym) or (ls if len(entries) == 1 else {})
            sym_sh = by_sym.get(sym) or {}
            sym_f = feeds.get(sym) or {}
            ev_txt = (
                f"{entry.get('min_ev')}/{entry.get('instant_ev')}"
                if entry.get("min_ev") is not None
                else "-"
            )
            delay_txt = (
                f"CLOB {feeds.get('clob_age_ms')}ms | "
                f"perp {sym_f.get('perp_age_ms')}ms / cl {sym_f.get('chainlink_age_ms')}ms"
            )
            strat_tbl.add_row(
                sid,
                sym,
                ev_txt,
                f"{int(sym_live.get('wins') or 0)}W/{int(sym_live.get('losses') or 0)}L "
                f"({float(sym_live.get('realized_pnl_usdc') or 0.0):+.2f}u)",
                f"捕获 {int(sym_sh.get('shadow_total') or 0)} | "
                f"{int(sym_sh.get('shadow_wins') or 0)}W/{int(sym_sh.get('shadow_losses') or 0)}L "
                f"({float(sym_sh.get('shadow_pnl_usdc') or 0.0):+.2f}u)",
                delay_txt,
            )
        console.print(strat_tbl)
        if logs:
            for line in (svc.get("log_tail") or [])[-10:]:
                console.print(str(line), highlight=False)

    if not any_found:
        raise typer.Exit(1)


@app.command("report")
def report_cmd(
    target: Annotated[
        str, typer.Option("--target", "-t", help="目标: all / eth-5min / btc-5min")
    ] = "all",
    host: Annotated[str, typer.Option("--host")] = deploy_live.HOST,
) -> None:
    """查看 Mac mini 实盘 SQLite 账本报告。"""
    deploy_live.show_report(host=host, target=target)


@app.command("sync-tg")
def sync_tg_cmd(
    host: Annotated[str, typer.Option("--host")] = deploy_live.HOST,
    env_file: Annotated[Path | None, typer.Option("--env-file")] = None,
) -> None:
    """仅同步本地 Telegram 凭证到远端 .env。"""
    if not deploy_live.sync_telegram_env(host=host, local_env_file=env_file):
        raise typer.Exit(1)


@app.command("check")
def check_cmd(
    target: Annotated[
        str, typer.Option("--target", "-t", help="目标: all / eth-5min / btc-5min")
    ] = "all",
    host: Annotated[str, typer.Option("--host")] = deploy_live.HOST,
    probe_secs: Annotated[int, typer.Option("--probe-secs")] = 22,
    sync_tg: Annotated[bool, typer.Option("--sync-tg/--no-sync-tg")] = True,
) -> None:
    """同步代码、升级依赖、核验钱包并运行只读探针（不重启实盘）。"""
    deploy_live.sync_bundle(host=host)
    if sync_tg:
        deploy_live.sync_telegram_env(host=host)
    deploy_live.install_env(host=host)
    deploy_live.check_account(host=host)
    deploy_live.run_readonly_probe(host=host, probe_secs=probe_secs, target=target)
    console.print("[green]预检通过（执行 `predict deploy cutover` 完成升级）[/green]")


@app.command("cutover")
def cutover_cmd(
    target: Annotated[
        str, typer.Option("--target", "-t", help="部署策略集: all / eth-5min,btc-5min")
    ] = "all",
    host: Annotated[str, typer.Option("--host")] = deploy_live.HOST,
    probe_secs: Annotated[int, typer.Option("--probe-secs")] = 22,
    telegram: Annotated[bool, typer.Option("--telegram/--no-telegram")] = True,
    telegram_card: Annotated[bool, typer.Option("--telegram-card/--no-telegram-card")] = False,
    include_skips: Annotated[bool, typer.Option("--include-skips/--no-include-skips")] = False,
) -> None:
    """全量校验 + 同步 TG 凭证 + 平滑切换至多策略合并实盘服务。"""
    deploy_live.sync_bundle(host=host)
    if telegram:
        deploy_live.sync_telegram_env(host=host)
    deploy_live.install_env(host=host)
    deploy_live.check_account(host=host)
    deploy_live.run_readonly_probe(host=host, probe_secs=probe_secs, target=target)
    deploy_live.safe_stop_legacy_and_start_live(
        host=host,
        target=target,
        telegram=telegram,
        telegram_include_skips=include_skips,
        telegram_card=telegram_card,
    )
    deploy_live.verify_live_running(host=host, target=target, expect_telegram=telegram)
    console.print(f"[bold green]Mac mini 多策略合并实盘升级核验通过 (target={target})[/bold green]")


@app.command("stop")
def stop_cmd(
    target: Annotated[
        str, typer.Option("--target", "-t", help="停止目标: all / eth-5min / btc-5min")
    ] = "all",
    host: Annotated[str, typer.Option("--host")] = deploy_live.HOST,
) -> None:
    """停止 Mac mini 合并实盘 LaunchAgent 服务。"""
    deploy_live.stop_service(host=host, target=target, include_legacy=(target == "all"))


@app.command("sync")
def sync_cmd(
    target: Annotated[
        str,
        typer.Option("--target", "-t", help="取回目标: all / eth / btc / legacy，支持逗号组合"),
    ] = "all",
    host: Annotated[str, typer.Option("--host", help="SSH 主机别名")] = deploy_live.HOST,
    out_dir: Annotated[
        Path, typer.Option("--out-dir", help="本地实盘归档目录")
    ] = Path("data/live_archive"),
    export: Annotated[
        bool, typer.Option("--export/--no-export", help="同时导出合并 Parquet 数据集与影子信号")
    ] = True,
) -> None:
    """按部署目标安全取回实盘账本、日志、决策与配置，用于本地复盘。"""
    from predict.ops.live_archive import backup_remote_live_data

    res = backup_remote_live_data(
        host=host,
        out_dir=out_dir,
        export_datasets=export,
        target=target,
    )
    exp = res.get("export") or {}
    cal = exp.get("calibration") or {}
    sh = cal.get("shadow_signals") or {}

    tbl = Table(title=f"Mac mini 实盘数据同步 ({res['stamp']})")
    tbl.add_column("项目", style="cyan")
    tbl.add_column("结果", style="bold")
    tbl.add_row("同步目标", ", ".join(res["synced_targets"]) or "远端无数据")
    tbl.add_row("快照目录", str(res["snapshot_dir"]))
    tbl.add_row("压缩包大小", f"{res['bundle_kb']} KB ({len(res['files'])} files)")
    if export:
        tbl.add_row(
            "导出数据集",
            f"windows={exp.get('windows_rows', 0)} 行 | "
            f"orders={exp.get('orders_rows', 0)} 行 | "
            f"shadow={exp.get('shadow_rows', 0)} 行",
        )
        if cal.get("orders_settled"):
            slip = cal.get("avg_fill_slippage_px")
            slip_txt = f"{slip:+.4f}" if isinstance(slip, (int, float)) else "-"
            tbl.add_row(
                "实盘校准",
                f"{cal.get('live_wins', 0)}W/{cal.get('live_losses', 0)}L "
                f"({float(cal.get('live_win_rate') or 0.0) * 100:.1f}%) | "
                f"成交率 {float(cal.get('fill_rate') or 0.0) * 100:.1f}% | 均滑点 {slip_txt}",
            )
        if sh.get("captured"):
            sh_wr = sh.get("win_rate")
            wr_s = f"{sh_wr * 100:.1f}%" if isinstance(sh_wr, (int, float)) else "-"
            tbl.add_row(
                "影子信号",
                f"捕获 {sh['captured']}笔 (已结 {sh['wins']}W/{sh['losses']}L, {wr_s}) | "
                f"模拟PnL {float(sh.get('hypo_pnl_usdc') or 0.0):+.2f}u",
            )
    console.print(tbl)


@app.command("backup")
def backup_cmd(
    target: Annotated[
        str,
        typer.Option("--target", "-t", help="备份目标: all / eth / btc / legacy，支持逗号组合"),
    ] = "all",
    host: Annotated[str, typer.Option("--host", help="SSH 主机别名")] = deploy_live.HOST,
    out_dir: Annotated[
        Path, typer.Option("--out-dir", help="本地实盘归档目录")
    ] = Path("data/live_archive"),
    export: Annotated[
        bool, typer.Option("--export/--no-export", help="同时导出 Parquet 训练数据集与影子信号")
    ] = True,
) -> None:
    """兼容入口：等同于 deploy sync，默认备份全部实盘服务。"""
    sync_cmd(target=target, host=host, out_dir=out_dir, export=export)


@app.command("export")
def export_cmd(
    source_dir: Annotated[
        Path, typer.Option("--source-dir", help="SQLite 备份目录")
    ] = Path("data/live_archive/latest"),
    datasets_dir: Annotated[
        Path, typer.Option("--datasets-dir", help="Parquet 导出目录")
    ] = Path("data/live_archive/datasets"),
) -> None:
    """从本地备份目录重新导出 Parquet 数据集（含影子信号与历史低余额回补）。"""
    from predict.ops.live_archive import export_live_datasets

    res = export_live_datasets(source_dir=source_dir, datasets_dir=datasets_dir)
    console.print(
        f"导出完成: windows={res['windows_rows']} 行 | orders={res['orders_rows']} 行 | "
        f"shadow={res['shadow_rows']} 行 -> {res['datasets_dir']}"
    )


@app.command("inplay-start")
def inplay_start_cmd(
    host: Annotated[str, typer.Option("--host")] = deploy_inplay_shadow.HOST,
    symbols: Annotated[
        str,
        typer.Option(
            "--symbols",
            help="盘中影子标的列表（逗号分隔，默认全币种 5m）",
        ),
    ] = deploy_inplay_shadow.DEFAULT_INPLAY_SYMBOLS,
    profile: Annotated[
        str, typer.Option("--profile", help="盘中配置档: universal / eth-opt / default")
    ] = "universal",
    stake: Annotated[float, typer.Option("--stake", help="模拟单笔金额(USDC)")] = 10.0,
    maker_shadow: Annotated[
        bool, typer.Option("--maker-shadow/--no-maker-shadow", help="并行记录 0% 费率 Maker 影子")
    ] = True,
    telegram: Annotated[
        bool, typer.Option("--telegram/--no-telegram", help="开启 Telegram 影子推送（零私钥）")
    ] = True,
    env_file: Annotated[
        Path | None, typer.Option("--env-file", help="可选本地 Telegram .env 路径")
    ] = None,
) -> None:
    """部署并启动隔离的全币种 5m 盘中捡漏影子服务（零私钥，不触碰线上 preopen-live）。"""
    sym_list = deploy_inplay_shadow.parse_inplay_symbols(symbols)
    sym_csv = ",".join(sym_list)
    deploy_inplay_shadow.sync_bundle(host=host)
    tg_ok = False
    if telegram:
        tg_ok = deploy_inplay_shadow.sync_telegram_only_env(host=host, local_env_file=env_file)
    deploy_inplay_shadow.install_env(host=host)
    deploy_inplay_shadow.start_shadow_service(
        host=host,
        symbols=sym_csv,
        profile=profile,
        stake=stake,
        maker_shadow=maker_shadow,
        telegram=tg_ok,
    )
    deploy_inplay_shadow.verify_shadow_running(
        host=host,
        expected_symbols=sym_list,
        expected_profile=profile,
        expect_maker=maker_shadow,
        expect_telegram=tg_ok,
    )
    console.print(
        f"[bold green]Mac mini 全币种盘中影子服务已上线 ({deploy_inplay_shadow.LABEL}, "
        f"symbols={sym_csv}, profile={profile}, maker={maker_shadow})[/bold green]"
    )


@app.command("inplay-status")
def inplay_status_cmd(
    host: Annotated[str, typer.Option("--host")] = deploy_inplay_shadow.HOST,
    logs: Annotated[bool, typer.Option("--logs", help="附加显示最近 15 行影子日志")] = False,
    raw: Annotated[bool, typer.Option("--raw", help="输出原始 JSON")] = False,
) -> None:
    """查看 Mac mini 隔离盘中影子服务的实时状态、全币种行情延迟与账本汇总。"""
    data = deploy_inplay_shadow.fetch_shadow_status(host=host)
    if raw:
        console.print_json(json.dumps(data, ensure_ascii=False))
        return

    st = data.get("status")
    if not isinstance(st, dict):
        console.print(
            f"[yellow]未找到影子 status.json（{data.get('label')} 未部署或未启动）[/yellow]"
        )
        raise typer.Exit(1)

    ip = st.get("inplay_shadow") or {}
    feeds = st.get("feeds") or {}
    summ = st.get("summary") or {}
    ip_sum = summ.get("inplay_shadow") or {}
    mb = ip_sum.get("module_b") or {}
    ip_by_sym = ip_sum.get("by_symbol") or {}
    mk = summ.get("inplay_maker_shadow") or {}
    mk_by_tier = mk.get("by_tier") or {}
    mk_by_sym = mk.get("by_symbol") or {}
    tg = st.get("telegram") or {}
    active_syms = list(ip.get("symbols") or st.get("symbols") or [])

    alive_badge = "[green]ALIVE[/green]" if data.get("alive") else "[red]STOPPED[/red]"
    live_badge = (
        "[green]ALIVE (untouched)[/green]"
        if data.get("preopen_live_alive")
        else "[yellow]NOT DETECTED[/yellow]"
    )
    tbl = Table(
        title=f"Mac mini 盘中影子服务 · {data.get('label')} ({ip.get('profile', '-')})"
    )
    tbl.add_column("项目", style="cyan")
    tbl.add_column("状态", style="bold")
    tbl.add_row(
        "进程 / 模式",
        f"{alive_badge} | {st.get('mode')} | PID {st.get('pid')} | {st.get('elapsed_hours')}h",
    )
    tbl.add_row(
        "策略配置",
        f"profile={ip.get('profile')} | syms={','.join(active_syms)} ({len(active_syms)}币) | "
        f"Taker(B={ip.get('module_b_enabled')},A={ip.get('module_a_enabled')},"
        f"stake={ip.get('snipe_stake_usdc')}u) | Maker0%={ip.get('maker_shadow_enabled')}",
    )
    tbl.add_row(
        "CLOB 盘口",
        f"CLOB {feeds.get('clob_age_ms')}ms | books_cached={feeds.get('books_cached')}",
    )
    tbl.add_row(
        "Taker 捡漏 (B)",
        f"触发 {mb.get('triggered', 0)} (已结 {mb.get('settled', 0)}) | "
        f"{mb.get('snipe_wins', 0)}W/{mb.get('snipe_losses', 0)}L | "
        f"PnL {float(mb.get('total_pnl', mb.get('snipe_pnl')) or 0.0):+.2f}u "
        f"(ROI {float(mb.get('snipe_roi') or 0.0) * 100:+.1f}%) | "
        f"markouts={data.get('markout_rows', 0)}条",
    )
    if mk_by_tier:
        tier_parts = [
            f"{t}: 挂{v.get('placed', 0)}/严成{v.get('strict_fills', 0)}"
            f"({v.get('strict_wins', 0)}W/{v.get('strict_losses', 0)}L,"
            f"{float(v.get('strict_pnl_usdc') or 0.0):+.2f}u)"
            for t, v in mk_by_tier.items()
        ]
        maker_txt = " | ".join(tier_parts)
    else:
        maker_txt = (
            f"挂单 {mk.get('placed', 0)} (已结 {mk.get('settled', 0)}) | "
            f"严格成交 {mk.get('strict_fills', 0)} "
            f"({mk.get('strict_wins', 0)}W/{mk.get('strict_losses', 0)}L, "
            f"PnL {float(mk.get('strict_pnl_usdc') or 0.0):+.2f}u, "
            f"ROI {float(mk.get('strict_roi') or 0.0) * 100:+.1f}%) | "
            f"触价 {mk.get('touch_fills', 0)}"
        )
    tbl.add_row("0% Maker 影子", maker_txt)
    rg = ip.get("risk_guard") or {}
    glob_cd = float(rg.get("global_cooldown_secs") or 0.0)
    sym_cds = rg.get("symbol_cooldowns") or {}
    blocks = rg.get("guard_blocks") or {}
    canc_tot = sum(int(v.get("cancelled") or 0) for v in mk_by_tier.values())
    dodge_tot = sum(int(v.get("cancel_dodged_losses") or 0) for v in mk_by_tier.values())
    salv_tot = sum(int(v.get("salvaged") or 0) for v in mk_by_tier.values())
    saved_tot = sum(float(v.get("salvage_saved_usdc") or 0.0) for v in mk_by_tier.values())
    cd_txt = (
        f"[red]全币种熔断 {glob_cd:.0f}s[/red]"
        if glob_cd > 0
        else (
            "单币冷却 " + ",".join(f"{k}({v:.0f}s)" for k, v in sym_cds.items())
            if sym_cds
            else "[green]正常[/green]"
        )
    )
    blk_txt = (
        " ".join(f"{k}:{v}" for k, v in sorted(blocks.items()))
        if blocks
        else "0"
    )
    tbl.add_row(
        "风控 / 补救",
        f"{cd_txt} | 拦截({blk_txt}) | 撤单 {canc_tot}(避坑{dodge_tot}) | "
        f"止损回血 {salv_tot}(省{saved_tot:+.2f}u)",
    )
    tbl.add_row(
        "Telegram / 线上实盘",
        f"TG enabled={tg.get('enabled')} sent={tg.get('sent')} fail={tg.get('failed')} | "
        f"preopen-live: {live_badge}",
    )
    console.print(tbl)

    if active_syms:
        sym_tbl = Table(title="各币种实时馈送与影子战绩")
        sym_tbl.add_column("币种", style="cyan")
        sym_tbl.add_column("Spot / Perp / CL / TWAP 延迟")
        sym_tbl.add_column("open_ref")
        sym_tbl.add_column("Taker (B)")
        sym_tbl.add_column("Maker 0% (严格成交)")
        for s in active_syms:
            sf = feeds.get(s) or {}
            st_ip = ip_by_sym.get(s) or {}
            st_mk_tiers = mk_by_sym.get(s) or {}
            sp_ms = (
                sf.get("spot_book_age_ms")
                if sf.get("spot_book_age_ms") is not None
                else sf.get("binance_age_ms")
            )
            pe_ms = (
                sf.get("perp_book_age_ms")
                if sf.get("perp_book_age_ms") is not None
                else sf.get("perp_age_ms")
            )
            delay_s = (
                f"Sp {sp_ms}ms | Pe {pe_ms}ms | "
                f"CL {sf.get('chainlink_age_ms')}ms | TW {sf.get('twap60_age_ms')}ms"
            )
            oref = sf.get("open_ref")
            oref_s = (
                f"{oref}({'✓' if sf.get('open_ref_reliable') else '?'})"
                if oref is not None
                else "-"
            )
            tk_s = (
                f"{st_ip.get('triggered', 0)}笔 "
                f"{st_ip.get('snipe_wins', 0)}W/{st_ip.get('snipe_losses', 0)}L "
                f"({float(st_ip.get('snipe_pnl') or 0.0):+.2f}u)"
            )
            if st_mk_tiers:
                mk_s = " | ".join(
                    f"{t}:{v.get('strict_fills', 0)}/{v.get('placed', 0)}"
                    f"({v.get('strict_wins', 0)}W/{v.get('strict_losses', 0)}L,"
                    f"{float(v.get('rescued_pnl_usdc', v.get('strict_pnl_usdc')) or 0.0):+.2f}u)"
                    for t, v in st_mk_tiers.items()
                )
            else:
                mk_s = "-"
            sym_tbl.add_row(s, delay_s, oref_s, tk_s, mk_s)
        console.print(sym_tbl)

    if logs:
        for line in (data.get("log_tail") or [])[-15:]:
            console.print(str(line), highlight=False)


@app.command("inplay-report")
def inplay_report_cmd(
    host: Annotated[str, typer.Option("--host")] = deploy_inplay_shadow.HOST,
) -> None:
    """查看 Mac mini 全币种盘中影子 SQLite 账本与到达滑点统计报告。"""
    deploy_inplay_shadow.show_shadow_report(host=host)


@app.command("inplay-stop")
def inplay_stop_cmd(
    host: Annotated[str, typer.Option("--host")] = deploy_inplay_shadow.HOST,
) -> None:
    """停止 Mac mini 隔离的盘中影子服务（绝不影响线上 preopen-live）。"""
    deploy_inplay_shadow.stop_shadow_service(host=host)

