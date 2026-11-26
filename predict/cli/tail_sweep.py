"""Typer CLI for Tail Certainty Sweep (尾盘确定性扫盘，资金占比 60%，低手续费客观白名单)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from predict.strategies.tail_sweep import (
    DEFAULT_CATEGORIES,
    DEFAULT_DATA_DIR,
    OrderMode,
    TailSweepConfig,
    TailSweepStore,
    TailSweepTelegramClient,
    UserWhitelist,
    db_path_for,
    execute_ticket,
    run_single_scan_cycle,
    settle_pending_orders,
    watch_loop,
    whitelist_path_for,
)

app = typer.Typer(
    help=(
        "尾盘确定性扫盘（资金占比 60%，低手续费，Gamma v1+v2 双扫，"
        "客观白名单 + 人工确认一键买入）。"
    ),
    no_args_is_help=True,
)
console = Console()


def _build_config(
    *,
    min_hours: float = 6.0,
    max_hours: float = 72.0,
    min_price: float = 0.95,
    max_price: float = 0.985,
    max_fee_rate: float = 0.02,
    min_net: float = 0.010,
    min_depth: float = 25.0,
    min_liquidity: float = 500.0,
    capital_pct: float = 0.60,
    max_order_usdc: float = 100.0,
    order_mode: OrderMode = "fak",
    interval: int = 600,
    include_weather: bool = False,
    max_pages: int = 10,
) -> TailSweepConfig:
    cats = list(DEFAULT_CATEGORIES)
    if include_weather and "weather_official" not in cats:
        cats.append("weather_official")
    return TailSweepConfig(
        capital_allocation_pct=capital_pct,
        max_order_usdc=max_order_usdc,
        scan_interval_secs=interval,
        min_hours_to_expiry=min_hours,
        max_hours_to_expiry=max_hours,
        min_price=min_price,
        max_price=max_price,
        max_fee_rate=max_fee_rate,
        min_net_profit=min_net,
        min_depth_usdc=min_depth,
        min_liquidity_usdc=min_liquidity,
        order_mode=order_mode,
        categories=tuple(cats),
        max_pages_per_version=max_pages,
    )


def _render_candidates_table(rows: list[dict], title: str) -> None:
    if not rows:
        console.print(
            "[yellow]当前没有同时满足时间、95¢~98.5¢ 盘口、"
            "低手续费与客观白名单的候选盘口。[/yellow]"
        )
        return
    tbl = Table(title=title, show_lines=False)
    tbl.add_column("票据ID", style="cyan bold", no_wrap=True)
    tbl.add_column("版本", style="dim", no_wrap=True)
    tbl.add_column("类别", style="magenta", no_wrap=True)
    tbl.add_column("方向", style="bold", no_wrap=True)
    tbl.add_column("剩时", justify="right", no_wrap=True)
    tbl.add_column("买一/卖一", justify="right", no_wrap=True)
    tbl.add_column("费率", justify="right", no_wrap=True)
    tbl.add_column("扣费净利", justify="right", style="green", no_wrap=True)
    tbl.add_column("年化APR", justify="right", style="green bold", no_wrap=True)
    tbl.add_column("深度", justify="right", no_wrap=True)
    tbl.add_column("盘口问题", max_width=46)
    for r in rows:
        tbl.add_row(
            str(r["ticket_id"]),
            str(r.get("protocol_version") or "v1"),
            str(r.get("category_label") or r.get("category")),
            f"{r['side']}",
            f"{float(r['hours_to_expiry']):.1f}h",
            f"{float(r['best_bid']):.3f}/{float(r['best_ask']):.3f}",
            f"{float(r['fee_rate']) * 100:.1f}%",
            f"+{float(r['net_profit_per_share']) * 100:.2f}¢",
            f"{float(r['annualized_apr']) * 100:.0f}%",
            f"${float(r['eligible_depth_usdc']):,.0f}",
            str(r["question"]),
        )
    console.print(tbl)


def _render_candidate_detail(row: dict) -> None:
    ev_slug = str(row.get("event_slug") or row.get("slug") or "")
    url = f"https://polymarket.com/event/{ev_slug}"
    desc = str(row.get("description") or "(无规则原文)")
    fee_type = row.get("fee_type") or "zero"
    uma_txt = row.get("uma_status") or "无争议"
    payload = {}
    if isinstance(row.get("payload_json"), str):
        try:
            payload = json.loads(row["payload_json"])
        except json.JSONDecodeError:
            payload = {}
    extra_lines = ""
    if payload.get("z_safety") is not None and payload.get("model_fair_prob") is not None:
        spot_v = payload.get("spot_price")
        strike_v = payload.get("strike_price")
        sp_txt = f"现货 {spot_v:g} vs 行权 {strike_v:g} | " if spot_v and strike_v else ""
        edge_v = payload.get("model_edge")
        edge_txt = f" | 肥尾Edge {float(edge_v) * 100:+.2f}¢" if edge_v is not None else ""
        extra_lines += (
            f"现货模型: {sp_txt}安全边际 "
            f"[bold cyan]{float(payload['z_safety']):.2f}σ[/bold cyan] | "
            f"P_fair {float(payload['model_fair_prob']) * 100:.2f}%{edge_txt}\n"
        )
    if payload.get("range_6h") is not None and payload.get("dwell_hours") is not None:
        extra_lines += (
            f"盘口稳定: 6h振幅 {float(payload['range_6h']) * 100:.2f}¢ | "
            f"高位驻留 {float(payload['dwell_hours']):.1f}h\n"
        )
    body = (
        f"[bold]{row['question']}[/bold]\n"
        f"事件: {row.get('event_title')}\n"
        f"票据: [cyan]{row['ticket_id']}[/cyan] | 状态: {row.get('status')} | "
        f"协议: {row.get('protocol_version')}\n"
        f"方向: [bold green]买 {row['side']} ({row.get('outcome_label')})[/bold green] | "
        f"剩余: {float(row['hours_to_expiry']):.2f}h (到期 {row.get('end_date_iso')})\n"
        f"盘口: 买一 {float(row['best_bid']):.3f} / 卖一 {float(row['best_ask']):.3f} | "
        f"tick={row.get('tick_size')} | 最小股数={row.get('min_order_size')}\n"
        f"费率: [bold]{float(row['fee_rate']) * 100:.2f}%[/bold] ({fee_type}) | "
        f"扣费净利 +{float(row['net_profit_per_share']) * 100:.2f}¢/份 | "
        f"净回报 {float(row['expected_net_roi']) * 100:.2f}% | "
        f"年化 [bold green]{float(row['annualized_apr']) * 100:.1f}%[/bold green]\n"
        f"深度: 合格卖盘 ${float(row['eligible_depth_usdc']):,.2f} | "
        f"建议下单 ${float(row['suggested_usdc']):.2f} "
        f"({float(row['suggested_shares']):.2f}份 @ 限价≤{row['suggested_limit_price']})\n"
        f"{extra_lines}"
        f"客观源: {row.get('category_label')} | {row.get('resolution_source') or '(无)'}\n"
        f"UMA状态: {uma_txt} | 白名单依据: {row.get('whitelist_reason')}\n"
        f"Polymarket: {url}\n\n"
        f"[bold]结算规则原文:[/bold]\n{desc}"
    )
    console.print(Panel(body, title=f"尾盘扫盘规则核验 · {row['ticket_id']}", expand=False))


@app.command("scan")
def scan_cmd(
    min_hours: Annotated[
        float, typer.Option("--min-hours", help="最短剩余小时数（严格大于）")
    ] = 6.0,
    max_hours: Annotated[
        float, typer.Option("--max-hours", help="最长剩余小时数（严格小于）")
    ] = 72.0,
    min_price: Annotated[float, typer.Option("--min-price", help="买一/卖一下限")] = 0.95,
    max_price: Annotated[float, typer.Option("--max-price", help="买一/卖一上限")] = 0.985,
    max_fee_rate: Annotated[
        float,
        typer.Option("--max-fee-rate", help="最大允许手续费率（默认 2%，过滤 5% BTC/高费市场）"),
    ] = 0.02,
    min_net: Annotated[float, typer.Option("--min-net", help="扣费+缓冲后最低每股净利")] = 0.010,
    min_depth: Annotated[
        float, typer.Option("--min-depth", help="合格卖盘最小深度（USDC）")
    ] = 25.0,
    min_liquidity: Annotated[
        float, typer.Option("--min-liquidity", help="市场最低流动性（USDC）")
    ] = 500.0,
    capital_pct: Annotated[
        float, typer.Option("--capital-pct", help="资金占比（默认 60%）")
    ] = 0.60,
    max_order_usdc: Annotated[
        float, typer.Option("--max-order-usdc", help="单盘口下单硬上限（USDC）")
    ] = 100.0,
    order_mode: Annotated[
        str, typer.Option("--order-mode", help="下单模式: fak / fok / limit_maker")
    ] = "fak",
    include_weather: Annotated[
        bool, typer.Option("--include-weather", help="额外纳入官方气象 METAR 客观数据源")
    ] = False,
    max_pages: Annotated[
        int, typer.Option("--max-pages", help="v1 / v2 各自最多翻页数（每页 100 事件）")
    ] = 10,
    data_dir: Annotated[
        Path, typer.Option("--data-dir", help="账本与白名单目录")
    ] = DEFAULT_DATA_DIR,
    telegram: Annotated[bool, typer.Option("--telegram", help="将新候选推送到 Telegram")] = False,
    interactive: Annotated[
        bool,
        typer.Option(
            "--interactive", help="终端逐条展示规则并提示一键买入（默认干跑，需 --execute 才实盘）"
        ),
    ] = False,
    execute: Annotated[
        bool, typer.Option("--execute", help="配合 --interactive 允许实盘下单")
    ] = False,
    env_file: Annotated[Path | None, typer.Option("--env-file", help="自定义 .env 路径")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="输出 JSON 格式结果")] = False,
) -> None:
    """立即执行一次 Gamma API (v1 + v2) 全市场扫描与 CLOB 实时深度核验。"""
    cfg = _build_config(
        min_hours=min_hours,
        max_hours=max_hours,
        min_price=min_price,
        max_price=max_price,
        max_fee_rate=max_fee_rate,
        min_net=min_net,
        min_depth=min_depth,
        min_liquidity=min_liquidity,
        capital_pct=capital_pct,
        max_order_usdc=max_order_usdc,
        order_mode=order_mode,  # type: ignore[arg-type]
        include_weather=include_weather,
        max_pages=max_pages,
    )
    wl = UserWhitelist.load(whitelist_path_for(data_dir))
    tg = TailSweepTelegramClient(env_path=env_file) if telegram else None
    store = TailSweepStore(db_path_for(data_dir))
    try:
        result, rows, pushed = run_single_scan_cycle(
            config=cfg,
            store=store,
            user_whitelist=wl,
            telegram_client=tg,
        )
        if as_json:
            payload = {
                "scanned_at": result.scanned_at,
                "duration_secs": result.duration_secs,
                "v1_events": result.v1_events,
                "v2_events": result.v2_events,
                "unique_markets": result.unique_markets,
                "clob_books_checked": result.clob_books_checked,
                "funnel": result.funnel,
                "telegram_pushed": pushed,
                "candidates": [
                    {**c.to_summary_dict(), "ticket_id": rows[i]["ticket_id"]}
                    for i, c in enumerate(result.candidates)
                ],
            }
            console.print_json(json.dumps(payload, ensure_ascii=False))
            return

        console.print(
            f"[bold]Gamma v1+v2 扫盘完成[/bold] ({result.duration_secs:.2f}s) | "
            f"v1事件 {result.v1_events} + v2事件 {result.v2_events} "
            f"-> 去重市场 {result.unique_markets} | "
            f"CLOB核验 {result.clob_books_checked} | 命中 [bold green]{len(rows)}[/bold green]"
            + (f" | TG推送 {pushed}" if telegram else "")
        )
        if result.funnel:
            funnel_str = " · ".join(f"{k}={v}" for k, v in sorted(result.funnel.items()))
            console.print(f"[dim]漏斗统计: {funnel_str}[/dim]")

        _render_candidates_table(
            rows, f"尾盘确定性扫盘候选（费率≤{max_fee_rate * 100:.1f}%，60%池）"
        )
        if rows and not interactive:
            first = rows[0]["ticket_id"]
            console.print(
                f"[dim]查看完整规则: uv run predict tail-sweep inspect {first}\n"
                f"确认无歧义一键买入: uv run predict tail-sweep buy {first} --execute --yes[/dim]"
            )

        if interactive and rows:
            for row in rows:
                _render_candidate_detail(row)
                choice = (
                    typer.prompt(
                        f"[{row['ticket_id']}] 操作: "
                        "[b]一键买入 / [i]忽略 / [x]永久拉黑 / [s]跳过 / [q]退出",
                        default="s",
                    )
                    .strip()
                    .lower()
                )
                if choice == "q":
                    break
                if choice == "i":
                    store.set_candidate_status(row["ticket_id"], "ignored")
                    console.print(f"[yellow]已忽略 {row['ticket_id']}[/yellow]")
                elif choice == "x":
                    wl.blocked_slugs.add(str(row["slug"]).lower())
                    wl.save(whitelist_path_for(data_dir))
                    store.set_candidate_status(row["ticket_id"], "ignored")
                    console.print(f"[red]已永久拉黑 {row['slug']}[/red]")
                elif choice == "b":
                    if execute and not typer.confirm(
                        f"二次确认：已核对 {row['ticket_id']} 官方结算规则无歧义，立即实盘下单？",
                        default=False,
                    ):
                        console.print("[yellow]已取消实盘下单[/yellow]")
                        continue
                    res = execute_ticket(
                        ticket_or_slug=row["ticket_id"],
                        store=store,
                        config=cfg,
                        execute=execute,
                        env_file=env_file,
                        telegram_client=tg,
                    )
                    console.print(res)
    finally:
        store.close()


@app.command("watch")
def watch_cmd(
    interval: Annotated[
        int, typer.Option("--interval", min=10, help="扫描周期（秒，默认 600 = 每 10 分钟）")
    ] = 600,
    min_hours: Annotated[float, typer.Option("--min-hours")] = 6.0,
    max_hours: Annotated[float, typer.Option("--max-hours")] = 72.0,
    min_price: Annotated[float, typer.Option("--min-price")] = 0.95,
    max_price: Annotated[float, typer.Option("--max-price")] = 0.985,
    max_fee_rate: Annotated[float, typer.Option("--max-fee-rate")] = 0.02,
    min_net: Annotated[float, typer.Option("--min-net")] = 0.010,
    min_depth: Annotated[float, typer.Option("--min-depth")] = 25.0,
    capital_pct: Annotated[float, typer.Option("--capital-pct")] = 0.60,
    max_order_usdc: Annotated[float, typer.Option("--max-order-usdc")] = 100.0,
    order_mode: Annotated[str, typer.Option("--order-mode")] = "fak",
    include_weather: Annotated[bool, typer.Option("--include-weather")] = False,
    telegram: Annotated[bool, typer.Option("--telegram", help="推送候选卡片至 Telegram")] = False,
    telegram_approve: Annotated[
        bool,
        typer.Option(
            "--telegram-approve", help="附带 TG 二次确认内联按钮（实盘需同时传 --execute --yes）"
        ),
    ] = False,
    execute: Annotated[
        bool, typer.Option("--execute", help="允许通过 TG 二次确认执行实盘买入")
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", help="实盘双确认开关")] = False,
    max_cycles: Annotated[
        int | None, typer.Option("--max-cycles", help="最多扫描轮数（调试用）")
    ] = None,
    data_dir: Annotated[Path, typer.Option("--data-dir")] = DEFAULT_DATA_DIR,
    env_file: Annotated[Path | None, typer.Option("--env-file")] = None,
) -> None:
    """每 10 分钟自动扫描 Gamma v1+v2，将低费客观白名单盘口推送至终端/Telegram。"""
    if execute and not yes:
        raise typer.BadParameter("开启实盘必须同时传入 --execute --yes")
    cfg = _build_config(
        min_hours=min_hours,
        max_hours=max_hours,
        min_price=min_price,
        max_price=max_price,
        max_fee_rate=max_fee_rate,
        min_net=min_net,
        min_depth=min_depth,
        capital_pct=capital_pct,
        max_order_usdc=max_order_usdc,
        order_mode=order_mode,  # type: ignore[arg-type]
        interval=interval,
        include_weather=include_weather,
    )
    console.print(
        f"[bold cyan]启动尾盘确定性扫盘守护进程[/bold cyan] | 周期 {interval}s | "
        f"窗口 ({min_hours}h, {max_hours}h) | 价格 [{min_price:.3f}, {max_price:.3f}] | "
        f"费率≤{max_fee_rate * 100:.1f}% | 资金池 {capital_pct * 100:.0f}% | "
        f"TG={telegram} | TG一键买入={telegram_approve and execute}"
    )

    def _on_cycle(cycle: int, result, rows, pushed: int, settled: list[dict]) -> None:
        console.print(
            f"\n[bold]#{cycle} 扫描完成[/bold] {result.scanned_at} ({result.duration_secs:.1f}s) | "
            f"v1={result.v1_events} v2={result.v2_events} 市场={result.unique_markets} | "
            f"命中={len(rows)} | TG新推={pushed}" + (f" | 结算={len(settled)}" if settled else "")
        )
        if rows:
            _render_candidates_table(rows, f"第 {cycle} 轮候选")

    def _on_event(msg: str) -> None:
        console.print(f"[cyan][TG事件][/cyan] {msg}")

    try:
        watch_loop(
            config=cfg,
            data_dir=data_dir,
            telegram=telegram,
            telegram_approve=telegram_approve,
            execute=execute,
            env_file=env_file,
            max_cycles=max_cycles,
            on_cycle=_on_cycle,
            on_event=_on_event,
        )
    except KeyboardInterrupt:
        console.print("\n[yellow]已停止尾盘扫盘守护进程。[/yellow]")


@app.command("list")
def list_cmd(
    status: Annotated[
        str, typer.Option("--status", help="pending / executed / ignored / all")
    ] = "pending",
    limit: Annotated[int, typer.Option("--limit", "-n")] = 30,
    data_dir: Annotated[Path, typer.Option("--data-dir")] = DEFAULT_DATA_DIR,
) -> None:
    """列出本地已捕获的尾盘扫盘候选票据。"""
    store = TailSweepStore(db_path_for(data_dir))
    try:
        rows = store.list_candidates(status=None if status == "all" else status, limit=limit)
        _render_candidates_table(rows, f"尾盘扫盘候选列表 (status={status})")
    finally:
        store.close()


@app.command("inspect")
def inspect_cmd(
    ticket_or_slug: Annotated[str, typer.Argument(help="候选票据 ID（如 TS-4F8A2C）或市场 slug")],
    data_dir: Annotated[Path, typer.Option("--data-dir")] = DEFAULT_DATA_DIR,
) -> None:
    """查看候选盘口完整结算规则原文、官方数据源与 UMA 状态。"""
    store = TailSweepStore(db_path_for(data_dir))
    try:
        row = store.get_candidate(ticket_or_slug)
        if row is None:
            console.print(f"[red]未找到候选票据: {ticket_or_slug}[/red]")
            raise typer.Exit(code=1)
        _render_candidate_detail(row)
    finally:
        store.close()


@app.command("buy")
def buy_cmd(
    ticket_or_slug: Annotated[str, typer.Argument(help="候选票据 ID（如 TS-4F8A2C）或市场 slug")],
    amount_usdc: Annotated[
        float | None,
        typer.Option("--amount", help="覆盖下单金额（USDC，仍受 60% 池与单笔上限约束）"),
    ] = None,
    order_mode: Annotated[
        str, typer.Option("--order-mode", help="fak / fok / limit_maker")
    ] = "fak",
    max_fee_rate: Annotated[float, typer.Option("--max-fee-rate")] = 0.02,
    capital_pct: Annotated[float, typer.Option("--capital-pct")] = 0.60,
    max_order_usdc: Annotated[float, typer.Option("--max-order-usdc")] = 100.0,
    execute: Annotated[
        bool, typer.Option("--execute", help="真实提交实盘订单（默认只读干跑预览）")
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", help="跳过交互确认直接执行（实盘必需）")] = False,
    telegram: Annotated[
        bool, typer.Option("--telegram", help="下单结果同步推送到 Telegram")
    ] = False,
    data_dir: Annotated[Path, typer.Option("--data-dir")] = DEFAULT_DATA_DIR,
    env_file: Annotated[Path | None, typer.Option("--env-file")] = None,
) -> None:
    """人工核验规则无歧义后一键买入（默认干跑预览；实盘需 --execute --yes）。"""
    if execute and not yes:
        raise typer.BadParameter("实盘买入必须显式同时传入 --execute --yes")
    cfg = _build_config(
        max_fee_rate=max_fee_rate,
        capital_pct=capital_pct,
        max_order_usdc=max_order_usdc,
        order_mode=order_mode,  # type: ignore[arg-type]
    )
    tg = TailSweepTelegramClient(env_path=env_file) if telegram else None
    store = TailSweepStore(db_path_for(data_dir))
    try:
        row = store.get_candidate(ticket_or_slug)
        if row is None:
            console.print(f"[red]未找到候选票据: {ticket_or_slug}[/red]")
            raise typer.Exit(code=1)
        _render_candidate_detail(row)
        res = execute_ticket(
            ticket_or_slug=ticket_or_slug,
            store=store,
            config=cfg,
            execute=execute,
            env_file=env_file,
            override_usdc=amount_usdc,
            telegram_client=tg,
        )
        if not res.get("ok"):
            console.print(f"[red]执行中止 ({res.get('status')}): {res.get('reason')}[/red]")
            raise typer.Exit(code=1)

        plan = res["plan"]
        budget = res.get("budget")
        if budget is not None:
            console.print(
                f"[cyan]60% 资金池状态:[/cyan] 总净值 ${budget.total_equity_usdc:.2f} | "
                f"60%池上限 ${budget.pool_cap_usdc:.2f} | 已占 ${budget.open_exposure_usdc:.2f} | "
                f"剩余额度 ${budget.pool_remaining_usdc:.2f}"
            )
        console.print(
            f"[bold green]{res['status'].upper()}[/bold green] | 模式 {plan.order_mode} | "
            f"金额 ${plan.amount_usdc:.2f} | 份额 {plan.shares:.2f} | 限价≤{plan.limit_price} | "
            f"费率 {plan.fee_rate * 100:.2f}% | 预计净赚 +${plan.expected_net_pnl_usdc:.2f} "
            f"(年化 {plan.annualized_apr * 100:.1f}%)"
        )
        if res.get("reason"):
            console.print(f"[dim]{res['reason']}[/dim]")
    finally:
        store.close()


@app.command("ignore")
def ignore_cmd(
    ticket_or_slug: Annotated[str, typer.Argument(help="候选票据 ID 或 slug")],
    data_dir: Annotated[Path, typer.Option("--data-dir")] = DEFAULT_DATA_DIR,
) -> None:
    """将某候选票据标记为已忽略。"""
    store = TailSweepStore(db_path_for(data_dir))
    try:
        ok = store.set_candidate_status(ticket_or_slug, "ignored")
        if not ok:
            console.print(f"[red]未找到票据: {ticket_or_slug}[/red]")
            raise typer.Exit(code=1)
        console.print(f"[yellow]已忽略 {ticket_or_slug}[/yellow]")
    finally:
        store.close()


@app.command("block")
def block_cmd(
    slug: Annotated[str, typer.Argument(help="要永久拉黑的市场或事件 slug")],
    data_dir: Annotated[Path, typer.Option("--data-dir")] = DEFAULT_DATA_DIR,
) -> None:
    """永久拉黑某盘口或事件 slug，防 UMA 扯皮盘重复推送。"""
    wl_path = whitelist_path_for(data_dir)
    wl = UserWhitelist.load(wl_path)
    wl.blocked_slugs.add(slug.strip().lower())
    wl.save(wl_path)
    store = TailSweepStore(db_path_for(data_dir))
    try:
        store.set_candidate_status(slug, "ignored")
    finally:
        store.close()
    console.print(f"[red]已永久拉黑: {slug}[/red] -> {wl_path}")


@app.command("whitelist")
def whitelist_cmd(
    add_slug: Annotated[str | None, typer.Option("--add-slug", help="添加人工白名单 slug")] = None,
    block_slug: Annotated[str | None, typer.Option("--block-slug", help="添加黑名单 slug")] = None,
    add_domain: Annotated[
        str | None, typer.Option("--add-domain", help="添加可信官方数据源域名")
    ] = None,
    block_keyword: Annotated[
        str | None, typer.Option("--block-keyword", help="添加排除关键词（如某高波动代币）")
    ] = None,
    remove_slug: Annotated[
        str | None, typer.Option("--remove-slug", help="从白名单/黑名单移除 slug")
    ] = None,
    data_dir: Annotated[Path, typer.Option("--data-dir")] = DEFAULT_DATA_DIR,
) -> None:
    """查看或维护人工白名单 / 黑名单配置（whitelist.json）。"""
    wl_path = whitelist_path_for(data_dir)
    wl = UserWhitelist.load(wl_path)
    changed = False
    if add_slug:
        s = add_slug.strip().lower()
        wl.approved_slugs.add(s)
        wl.blocked_slugs.discard(s)
        changed = True
    if block_slug:
        s = block_slug.strip().lower()
        wl.blocked_slugs.add(s)
        wl.approved_slugs.discard(s)
        changed = True
    if add_domain:
        wl.extra_domains.add(add_domain.strip().lower())
        changed = True
    if block_keyword:
        wl.blocked_keywords.add(block_keyword.strip().lower())
        changed = True
    if remove_slug:
        s = remove_slug.strip().lower()
        wl.approved_slugs.discard(s)
        wl.blocked_slugs.discard(s)
        changed = True
    if changed:
        wl.save(wl_path)
    console.print(Panel(json.dumps(wl.to_dict(), indent=2, ensure_ascii=False), title=str(wl_path)))


@app.command("status")
def status_cmd(
    data_dir: Annotated[Path, typer.Option("--data-dir")] = DEFAULT_DATA_DIR,
) -> None:
    """查看尾盘扫盘资金占用、历史订单、已结算盈亏与风控状态。"""
    cfg = TailSweepConfig()
    store = TailSweepStore(db_path_for(data_dir))
    try:
        summary = store.summary()
        paused, reason = store.risk_status(cfg)
        tbl = Table(title="尾盘确定性扫盘账本概览")
        tbl.add_column("指标", style="cyan")
        tbl.add_column("值", style="bold")
        tbl.add_row("风控状态", f"🔴 暂停({reason})" if paused else "🟢 正常")
        tbl.add_row("待审阅候选数", str(summary["pending_candidates"]))
        tbl.add_row("当前持仓占款", f"${summary['open_exposure_usdc']:.2f}")
        tbl.add_row(
            "订单总数 / 有效成交", f"{summary['total_orders']} / {summary['active_or_filled']}"
        )
        tbl.add_row("已结算战绩", f"{summary['wins']}W / {summary['losses']}L")
        tbl.add_row("已实现净盈亏", f"{summary['realized_pnl_usdc']:+.4f} USDC")
        tbl.add_row("异常待核对单", str(summary["uncertain_count"]))
        if summary["last_scan"]:
            ls = summary["last_scan"]
            tbl.add_row(
                "最近扫描",
                f"{ls['scanned_at']} "
                f"(v1={ls['v1_events']}, v2={ls['v2_events']}, 命中={ls['candidates_found']})",
            )
        console.print(tbl)
    finally:
        store.close()


@app.command("settle")
def settle_cmd(
    data_dir: Annotated[Path, typer.Option("--data-dir")] = DEFAULT_DATA_DIR,
) -> None:
    """核验已到期尾盘订单的官方结算结果（严格遵循 Rust official_up 口径）。"""
    store = TailSweepStore(db_path_for(data_dir))
    try:
        settled = settle_pending_orders(store)
        if not settled:
            console.print("[dim]暂无新的官方结算订单。[/dim]")
            return
        for item in settled:
            console.print(
                f"结算 [{item['ticket_id']}] {item['slug']} | 买 {item['side']} | "
                f"YES胜={item['yes_won']} | 盈亏 {item['pnl_usdc']:+.4f} USDC"
            )
    finally:
        store.close()
