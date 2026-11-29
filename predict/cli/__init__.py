"""Unified Typer CLI entry point for ``predict``."""

from __future__ import annotations

import typer

from .almach import app as almach_app
from .config import app as config_app
from .deploy import app as deploy_app
from .market import app as market_app
from .notify import app as notify_app
from .preopen import app as preopen_app
from .price_action import app as price_action_app
from .serve import app as serve_app
from .tail_sweep import app as tail_sweep_app
from .train import app as train_app

app = typer.Typer(
    name="predict",
    help="Polymarket 量化交易、尾盘扫盘与运维 CLI。",
    no_args_is_help=True,
    rich_markup_mode="rich",
)

app.add_typer(preopen_app, name="preopen", help="模拟盘 / 实盘 / 探针 / 账本报告 / 回测")
app.add_typer(
    tail_sweep_app,
    name="tail-sweep",
    help="尾盘确定性扫盘（60% 资金池、低手续费、Gamma v1+v2 双扫、人工确认一键买入）",
)
app.add_typer(train_app, name="train", help="行情同步 / 模型训练 / 离线+实盘评估 / 资产盘点")
app.add_typer(config_app, name="config", help="零停机动态参数热更新与审计日志")
app.add_typer(deploy_app, name="deploy", help="Mac mini 远端部署、探针、备份与状态面板")
app.add_typer(notify_app, name="notify", help="Telegram 推送凭证检查与测试")
app.add_typer(market_app, name="market", help="市场发现、行情快照、账户持仓与实时价格流")
app.add_typer(serve_app, name="serve", help="FastAPI 控制面服务（动态参数/单策略开关/独立注额）")
app.add_typer(
    price_action_app,
    name="price-action",
    help="纯K线插针 + 5m/15m/30m/1h 均线顶撞回踩的下一根5m策略",
)
app.add_typer(
    almach_app,
    name="almach",
    help="Almach 复现策略（高概率强侧 Maker + 选择性动量 Taker + Buy-Only 反边 Merge）",
)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
