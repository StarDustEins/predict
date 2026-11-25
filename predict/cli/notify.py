"""Typer CLI for Telegram notification verification and test pushes."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

import httpx
import typer
from rich.console import Console

from predict.core.notify import AsyncTelegramNotifier, fmt_bjt, resolve_telegram_credentials

app = typer.Typer(
    help="Telegram 异步推送凭证检查与发送测试。",
    no_args_is_help=True,
)
console = Console()


@app.command("check")
def check_cmd(
    env_file: Annotated[Path | None, typer.Option("--env-file", help="可选 .env 路径")] = None,
) -> None:
    """检查当前环境或 .env 中的 Telegram 凭证（脱敏显示）。"""
    tok, cid = resolve_telegram_credentials(env_path=env_file)
    if not tok or not cid:
        console.print("[red]未配置完整的 TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID[/red]")
        raise typer.Exit(1)
    masked = f"{tok[:8]}...{tok[-4:]}" if len(tok) > 14 else "***"
    console.print(f"[green]Telegram 凭证已就绪[/green] | token={masked} | chat_id={cid}")


@app.command("test")
def test_cmd(
    message: Annotated[
        str | None, typer.Option("--message", "-m", help="自定义测试消息内容")
    ] = None,
    env_file: Annotated[Path | None, typer.Option("--env-file", help="可选 .env 路径")] = None,
) -> None:
    """立即向 Telegram 发送一条测试消息验证通路。"""
    notifier = AsyncTelegramNotifier(enabled=True, env_path=env_file)
    if not notifier.enabled:
        console.print("[red]缺少 TELEGRAM_BOT_TOKEN 或 TELEGRAM_CHAT_ID，无法发送[/red]")
        raise typer.Exit(1)
    text = message or (
        f"🔔 [Predict CLI 测试推送]\n"
        f"时间：{fmt_bjt()} (+08:00)\n"
        f"标的：SYSTEM\n"
        f"决策：predict notify test\n"
        f"结果：Telegram 推送链路正常"
    )

    async def _send() -> bool:
        async with httpx.AsyncClient(timeout=8.0) as http:
            return await notifier.send_once(http, text)

    ok = asyncio.run(_send())
    if not ok:
        console.print("[red]发送失败，请检查网络或 Token[/red]")
        raise typer.Exit(1)
    console.print("[green]Telegram 测试消息发送成功！[/green]")
