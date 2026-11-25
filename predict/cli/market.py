"""Typer CLI for market discovery, snapshots, account inspection, streams, and session keys."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(
    help="Polymarket 市场发现、行情快照、账户持仓、实时价格流与会话密钥。",
    no_args_is_help=True,
)
console = Console()


@app.command("events")
def events_cmd(
    query: Annotated[str | None, typer.Argument(help="搜索关键词")] = None,
    limit: Annotated[int, typer.Option("--limit", "-n")] = 10,
) -> None:
    """搜索进行中的 Polymarket 预测事件。"""
    from predict import get_public_client, list_live_events

    events = list_live_events(get_public_client(), query=query, limit=limit)
    if not events:
        console.print("[yellow]无匹配事件[/yellow]")
        return
    for ev in events:
        console.print(f"[cyan][{ev.id}][/cyan] {ev.title}")
        for market in ev.markets[:3]:
            console.print(f"  - {market.question} (YES≈{market.outcomes.yes.price})")


@app.command("snapshot")
def snapshot_cmd(
    slug: Annotated[str, typer.Argument(help="市场 slug")],
    outcome: Annotated[str, typer.Option("--outcome")] = "YES",
) -> None:
    """查看指定市场的订单簿快照。"""
    from predict import get_market, get_public_client, take_snapshot

    client = get_public_client()
    snap = take_snapshot(client, market=get_market(client, slug=slug), outcome=outcome)
    tbl = Table(title=f"{snap.question} ({snap.outcome})")
    tbl.add_column("字段", style="cyan")
    tbl.add_column("值", style="bold")
    tbl.add_row("买一 / 卖一", f"{snap.best_bid} / {snap.best_ask}")
    tbl.add_row("中间价 / 价差", f"{snap.midpoint} / {snap.spread}")
    tbl.add_row("最新成交", str(snap.last_trade_price))
    tbl.add_row("深度档位", f"{len(snap.book.bids)} 买 / {len(snap.book.asks)} 卖")
    console.print(tbl)


@app.command("account")
def account_cmd() -> None:
    """查看账户当前持仓与近期成交。"""
    from predict import account, create_secure_client, load_settings

    with create_secure_client(load_settings()) as client:
        positions = account.list_positions(client)
        console.print(f"[bold]持仓 {len(positions)} 项[/bold]")
        for pos in positions[:10]:
            console.print(
                f"  {pos.title} [{pos.outcome}] "
                f"size={pos.current_size} val={pos.current_value} pnl={pos.total_pnl}"
            )
        trades = account.list_trades(client)
        console.print(f"\n[bold]近期成交 {len(trades)} 笔[/bold]")
        for trade in trades[:5]:
            console.print(f"  {trade.side} {trade.size} @ {trade.price} ({trade.title})")


@app.command("stream")
def stream_cmd(
    symbols: Annotated[list[str] | None, typer.Argument(help="订阅标的，如 btcusd ethusd")] = None,
) -> None:
    """订阅 Polymarket RTDS 实时价格流。"""
    from predict.core.streams import crypto_prices, stream_prices

    syms = symbols or ["btcusd"]

    async def _run() -> None:
        async with stream_prices([crypto_prices(*syms)]) as events:
            async for event in events:
                payload = event.payload
                value = getattr(payload, "value", None) or getattr(payload, "data", None)
                console.print(f"{payload.symbol:<10} {payload.source:<12} {value}")

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        pass


@app.command("session-key-generate")
def session_key_generate_cmd(
    path: Annotated[Path, typer.Option("--path")] = Path(".session-key.json"),
) -> None:
    """本机生成 Polymarket CLOB 会话密钥。"""
    from predict.core.session_keys import generate

    payload = generate(path)
    console.print(f"会话公钥: {payload['address']} -> {path}")


@app.command("session-key-authorize")
def session_key_authorize_cmd(
    path: Annotated[Path, typer.Option("--path")] = Path(".session-key.json"),
) -> None:
    """授权 CLOB 会话密钥。"""
    from predict.core.session_keys import authorize

    console.print(f"授权完成: {authorize(path)}")


@app.command("session-key-browser")
def session_key_browser_cmd() -> None:
    """通过浏览器向导授权 CLOB 会话密钥。"""
    from predict.core.session_key_browser import run

    run()
