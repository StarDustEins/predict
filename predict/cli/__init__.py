"""Unified Typer CLI entry point for ``predict``."""

from __future__ import annotations

import typer

from .deploy import app as deploy_app
from .market import app as market_app
from .notify import app as notify_app
from .preopen import app as preopen_app

app = typer.Typer(
    name="predict",
    help="Polymarket PreOpen Alpha 5m 量化交易与运维 CLI。",
    no_args_is_help=True,
    rich_markup_mode="rich",
)

app.add_typer(preopen_app, name="preopen", help="模拟盘 / 实盘 / 探针 / 账本报告 / 回测")
app.add_typer(deploy_app, name="deploy", help="Mac mini 远端部署、探针、安全切换与状态面板")
app.add_typer(notify_app, name="notify", help="Telegram 推送凭证检查与测试")
app.add_typer(market_app, name="market", help="市场发现、行情快照、账户持仓与实时价格流")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
