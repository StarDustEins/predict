"""纯 K 线形态与多周期均线的下一根 5m 研究命令。"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from predict.strategies.price_action import (
    PriceActionConfig,
    PriceActionNext5Strategy,
    backtest_price_action,
)
from predict.training.market_data import DATA_DIR, parquet_path_for

app = typer.Typer(
    help="纯价格行为：5m/15m/30m/1h MA30/99/220 + 插针，预测下一根 5m。",
    no_args_is_help=True,
)
console = Console()


def _load_raw(symbol: str, data_dir: Path) -> pd.DataFrame:
    path = parquet_path_for(symbol.upper(), "spot", data_dir)
    if not path.exists():
        raise typer.BadParameter(f"缺少 {path}，先运行 predict train sync-data")
    return pd.read_parquet(path)


def _pct(value: object) -> str:
    return "—" if value is None else f"{float(value) * 100:.2f}%"


@app.command("signal")
def signal_cmd(
    symbol: Annotated[str, typer.Option("--symbol", help="标的，例如 ETH / BTC")] = "ETH",
    data_dir: Annotated[Path, typer.Option("--data-dir", help="1m Parquet 目录")] = DATA_DIR,
    min_timeframes: Annotated[
        int, typer.Option("--min-timeframes", min=1, max=4, help="至少共振的周期数")
    ] = 1,
) -> None:
    """读取本地已收盘 K 线，展示四条周期均线和当前下一根 5m 判断。"""
    strategy = PriceActionNext5Strategy(PriceActionConfig(min_timeframes=min_timeframes))
    row, signal = strategy.latest(_load_raw(symbol, data_dir))
    console.print(
        f"\n[bold]{symbol.upper()} 纯价格行为[/bold] | 5m 收盘 {row['decision_time']} "
        f"| 预测窗口 {signal.target_start if signal else row['decision_time']}"
    )
    console.print(
        f"O={row['open']:.6g} H={row['high']:.6g} L={row['low']:.6g} "
        f"C={row['close']:.6g} | 实体 {row['body_ratio']:.1%} "
        f"上影 {row['upper_wick_ratio']:.1%} 下影 {row['lower_wick_ratio']:.1%}"
    )

    table = Table("周期", "MA30", "MA99", "MA220", "均线所用K线收盘")
    close = float(row["close"])
    for timeframe, available in (("5m", "available_5m"), ("15m", "available_15m"),
                                 ("30m", "available_30m"), ("1h", "available_1h")):
        cells = []
        for period in (30, 99, 220):
            value = float(row[f"ma{period}_{timeframe}"])
            if pd.isna(value):
                cells.append("—")
            else:
                position = "上" if close > value else "下" if close < value else "平"
                cells.append(f"{value:.6g}（价在{position}）")
        table.add_row(timeframe, *cells, str(row[available]))
    console.print(table)

    if signal is not None:
        direction = "[green]上涨 UP[/green]" if signal.direction == "UP" else "[red]下跌 DOWN[/red]"
        console.print(f"下一根 5m：{direction} | {signal.score} 个周期共振\n{signal.reason}")
    elif bool(row["bullish_pin"]) or bool(row["bearish_pin"]):
        console.print("[yellow]观望：出现插针，但均线顶撞/回踩共振不足。[/yellow]")
    else:
        console.print("[yellow]观望：当前没有合格的单向插针。[/yellow]")


@app.command("backtest")
def backtest_cmd(
    symbol: Annotated[str, typer.Option("--symbol", help="标的，例如 ETH / BTC")] = "ETH",
    days: Annotated[int, typer.Option("--days", min=1, help="最近 N 天")] = 30,
    data_dir: Annotated[Path, typer.Option("--data-dir", help="1m Parquet 目录")] = DATA_DIR,
    min_timeframes: Annotated[
        int, typer.Option("--min-timeframes", min=1, max=4, help="至少共振的周期数")
    ] = 1,
    save_csv: Annotated[
        Path | None, typer.Option("--save-csv", help="可选：保存逐信号明细")
    ] = None,
) -> None:
    """检验插针后的下一根 5m 反向命中率，并与无均线过滤的插针基线比较。"""
    strategy = PriceActionNext5Strategy(PriceActionConfig(min_timeframes=min_timeframes))
    signals, summary = backtest_price_action(
        _load_raw(symbol, data_dir), strategy, days=days
    )
    console.print(
        f"\n[bold]{symbol.upper()} 纯价格行为回测[/bold] | "
        f"{summary['start']} ~ {summary['end']}"
    )
    console.print(
        f"完整窗口 {summary['settled_windows']} | 插针 {summary['pin_bars']} | "
        f"有效信号 {summary['signals']}（覆盖 {_pct(summary['coverage'])}）"
    )
    console.print(
        f"信号反向命中率 [bold]{_pct(summary['hit_rate'])}[/bold] | "
        f"全部插针基线 {_pct(summary['pin_reversal_hit_rate'])} | "
        f"95% Wilson 区间 {summary['hit_rate_wilson_95']}"
    )
    console.print(f"分方向：{summary['by_direction']}")
    console.print(f"分形态：{summary['by_pattern']}")
    console.print(f"分共振数：{summary['by_confluence']}")
    console.print("[dim]仅验证下一根 5m 的方向；未包含盘口、费用与成交，不代表交易收益。[/dim]")
    if save_csv is not None:
        save_csv.parent.mkdir(parents=True, exist_ok=True)
        signals.to_csv(save_csv, index=False)
        console.print(f"明细已保存：{save_csv}")
