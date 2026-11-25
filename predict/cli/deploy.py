"""Typer CLI for Mac mini remote deployment, health checks, cutover, and status."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from predict.ops import deploy_live

app = typer.Typer(
    help="Mac mini 实盘服务（com.elysioneins.preopen-live）运维与部署。",
    no_args_is_help=True,
)
console = Console()


@app.command("status")
def status_cmd(
    host: Annotated[str, typer.Option("--host", help="SSH 主机别名")] = deploy_live.HOST,
    logs: Annotated[bool, typer.Option("--logs", help="附加显示最近 10 行日志")] = False,
    raw: Annotated[bool, typer.Option("--raw", help="输出原始 JSON")] = False,
) -> None:
    """查看 Mac mini 实盘实时状态面板。"""
    data = deploy_live.fetch_status(host=host)
    if raw:
        console.print_json(json.dumps(data, ensure_ascii=False))
        return

    st = data.get("status")
    if not isinstance(st, dict):
        console.print("[red]未找到远端 status.json（服务可能未运行）[/red]")
        raise typer.Exit(1)

    ls = st.get("live_summary") or {}
    tg = st.get("telegram") or {}
    feeds = st.get("feeds") or {}
    eth_f = feeds.get("ETH") or {}
    btc_f = feeds.get("BTC") or {}

    tbl = Table(title=f"Mac mini 实盘 ({st.get('strategy_variant')})")
    tbl.add_column("项目", style="cyan")
    tbl.add_column("状态", style="bold")
    tbl.add_row("进程", f"{st.get('mode')} | PID {st.get('pid')} | {st.get('elapsed_hours')}h")
    tbl.add_row("余额", f"{st.get('collateral_usdc')} u ({st.get('wallet')})")
    tbl.add_row(
        "战绩",
        f"{ls.get('wins', 0)}W/{ls.get('losses', 0)}L | "
        f"PnL {float(ls.get('realized_pnl_usdc') or 0.0):+.2f}u "
        f"(ROI {float(ls.get('roi') or 0.0) * 100:+.1f}%)",
    )
    tbl.add_row(
        "风控",
        f"allowed={st.get('risk_allowed')} | halted={st.get('hard_halted')} | "
        f"err={st.get('consecutive_errors')}",
    )
    tbl.add_row(
        "TG",
        f"on={tg.get('enabled')} skips={tg.get('include_skips')} "
        f"sent={tg.get('sent')} fail={tg.get('failed')}",
    )
    tbl.add_row(
        "延迟",
        f"CLOB {feeds.get('clob_age_ms')}ms | "
        f"ETH perp {eth_f.get('perp_age_ms')}ms / cl {eth_f.get('chainlink_age_ms')}ms | "
        f"BTC perp {btc_f.get('perp_age_ms')}ms / cl {btc_f.get('chainlink_age_ms')}ms",
    )
    console.print(tbl)

    if logs:
        tail = data.get("log_tail") or []
        for line in tail[-10:]:
            console.print(str(line), highlight=False)


@app.command("report")
def report_cmd(
    host: Annotated[str, typer.Option("--host")] = deploy_live.HOST,
) -> None:
    """查看 Mac mini 实盘 SQLite 账本报告。"""
    deploy_live.show_report(host=host)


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
    deploy_live.run_readonly_probe(host=host, probe_secs=probe_secs)
    console.print("[green]预检通过（执行 `predict deploy cutover` 完成升级）[/green]")


@app.command("cutover")
def cutover_cmd(
    host: Annotated[str, typer.Option("--host")] = deploy_live.HOST,
    probe_secs: Annotated[int, typer.Option("--probe-secs")] = 22,
    telegram: Annotated[bool, typer.Option("--telegram/--no-telegram")] = True,
    include_skips: Annotated[bool, typer.Option("--include-skips/--no-include-skips")] = True,
) -> None:
    """全量校验（含永续双流探针）+ 同步 TG 凭证 + 平滑滚动重启实盘。"""
    deploy_live.sync_bundle(host=host)
    if telegram:
        deploy_live.sync_telegram_env(host=host)
    deploy_live.install_env(host=host)
    deploy_live.check_account(host=host)
    deploy_live.run_readonly_probe(host=host, probe_secs=probe_secs)
    deploy_live.safe_stop_legacy_and_start_live(
        host=host,
        telegram=telegram,
        telegram_include_skips=include_skips,
    )
    deploy_live.verify_live_running(host=host, expect_telegram=telegram)
    console.print("[bold green]Mac mini 实盘升级核验通过[/bold green]")


@app.command("stop")
def stop_cmd(
    host: Annotated[str, typer.Option("--host")] = deploy_live.HOST,
) -> None:
    """停止 Mac mini 实盘 LaunchAgent 服务。"""
    deploy_live.stop_service(host=host)
