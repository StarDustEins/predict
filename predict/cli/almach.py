"""Almach 复现策略 CLI：订单簿回放、多预设对比、只读实时纸盘与参数查看。"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from predict.strategies.almach import AlmachConfig, replay_live_series
from predict.strategies.almach.replay import FillMode, TapeSource
from predict.strategies.almach.runner import AlmachPaperRunner

app = typer.Typer(
    help="Almach 复现策略：高概率强侧 Maker + 选择性动量 Taker + 100% Buy-Only 反边 Merge。",
    no_args_is_help=True,
)
console = Console()

DEFAULT_DB = Path("data/live_series/look-20261128T111220Z.sqlite3")


def _parse_symbols(raw: str | None) -> set[str] | None:
    if not raw:
        return None
    items = {s.strip().upper() for s in raw.split(",") if s.strip()}
    return items or None


def _parse_horizons(raw: str | None) -> set[int] | None:
    if not raw:
        return None
    items = {int(s.strip()) for s in raw.split(",") if s.strip()}
    return items or None


def _build_cfg(
    preset: str,
    maker_clip: float | None,
    max_window_usdc: float | None,
    maker_rebate_bps: float | None,
) -> AlmachConfig:
    try:
        cfg = AlmachConfig.preset(preset)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    overrides: dict[str, float] = {}
    if maker_clip is not None:
        overrides["maker_clip_usd"] = maker_clip
    if max_window_usdc is not None:
        overrides["max_window_usdc"] = max_window_usdc
    if maker_rebate_bps is not None:
        overrides["maker_rebate_bps"] = maker_rebate_bps
    return replace(cfg, **overrides) if overrides else cfg


@app.command("show-config")
def show_config_cmd(
    preset: Annotated[
        str,
        typer.Option("--preset", help="预设名称：enhanced / replica / maker-only / conservative"),
    ] = "enhanced",
) -> None:
    """展示指定预设的完整参数。"""
    cfg = _build_cfg(preset, None, None, None)
    tbl = Table(title=f"Almach 策略配置 [{preset}]")
    tbl.add_column("参数", style="cyan")
    tbl.add_column("默认值", justify="right")
    for k, v in cfg.to_dict().items():
        tbl.add_row(k, str(v))
    console.print(tbl)


@app.command("replay")
def replay_cmd(
    db: Annotated[Path, typer.Option("--db", help="live_series SQLite 盘口录像路径")] = DEFAULT_DB,
    preset: Annotated[
        str,
        typer.Option("--preset", help="预设：enhanced / replica / maker-only / conservative"),
    ] = "enhanced",
    fill_mode: Annotated[
        str,
        typer.Option("--fill-mode", help="Maker 成交判定：strict（穿透）或 touch（触价排队）"),
    ] = "strict",
    source: Annotated[
        str,
        typer.Option("--source", help="数据源：auto / decision_tape / market_ticks"),
    ] = "auto",
    symbols: Annotated[str | None, typer.Option("--symbols", help="标的过滤，如 BTC,ETH")] = None,
    horizons: Annotated[str | None, typer.Option("--horizons", help="周期过滤，如 5,15")] = None,
    maker_clip: Annotated[
        float | None, typer.Option("--maker-clip", help="单笔 Maker 金额")
    ] = None,
    max_window_usdc: Annotated[
        float | None, typer.Option("--max-window-usdc", help="单窗口最大占用资金")
    ] = None,
    maker_rebate_bps: Annotated[
        float | None, typer.Option("--maker-rebate-bps", help="模拟 Maker 返佣（bps，默认 0）")
    ] = None,
    save_json: Annotated[Path | None, typer.Option("--save-json", help="保存汇总 JSON")] = None,
) -> None:
    """在真实记录的 Polymarket 订单簿录像上做严格因果回放。"""
    if fill_mode not in ("strict", "touch"):
        raise typer.BadParameter("fill-mode 只能是 strict 或 touch")
    if source not in ("auto", "decision_tape", "market_ticks"):
        raise typer.BadParameter("source 只能是 auto / decision_tape / market_ticks")
    mode: FillMode = "strict" if fill_mode == "strict" else "touch"
    src: TapeSource = (
        "decision_tape"
        if source == "decision_tape"
        else ("market_ticks" if source == "market_ticks" else "auto")
    )
    cfg = _build_cfg(preset, maker_clip, max_window_usdc, maker_rebate_bps)
    res = replay_live_series(
        db,
        cfg,
        symbols=_parse_symbols(symbols),
        horizons=_parse_horizons(horizons),
        fill_mode=mode,
        source=src,
    )
    s = res.summary
    console.print(
        f"\n[bold]Almach 因果盘口回放[/bold] | preset=[cyan]{preset}[/cyan] "
        f"| fill_mode=[cyan]{fill_mode}[/cyan] | db={db.name}"
    )
    console.print(
        f"窗口覆盖：{s['traded_windows']}/{s['total_windows_seen']} ({s['coverage_pct']}%) "
        f"| 双边占比：{s['dual_sided_pct']}% | 胜率：[bold]{s['win_rate_pct']}%[/bold]"
    )
    console.print(
        f"总成交：{s['total_fills']} 笔（Maker {s['maker_fills']} [{s['maker_fill_pct']}%] / "
        f"Taker {s['taker_fills']}）| Merge：{s['total_merges']} 次"
        f"（回收 ${s['recycled_usdc']:,.2f}）"
    )
    console.print(
        f"投入总额：${s['total_spent_usdc']:,.2f} | "
        f"峰值资金：${s['peak_window_capital_usdc']:,.2f} "
        f"| 手续费：${s['total_fees_usdc']:.2f} ({s['effective_fee_rate_pct']}%) "
        f"| 返佣：${s['total_rebates_usdc']:.2f}"
    )
    pnl_color = "green" if s["net_pnl_usdc"] >= 0 else "red"
    console.print(
        f"净利：[{pnl_color}][bold]${s['net_pnl_usdc']:+,.2f}[/bold][/{pnl_color}] "
        f"（Merge 已实现 ${s['merged_pnl_usdc']:+.2f} + 到期结算 ${s['settlement_pnl_usdc']:+.2f}）"
        f"| ROI：{s['roi_pct']:+.2f}% | 最大回撤：${s['max_drawdown_usdc']:,.2f} "
        f"| 单窗夏普：{s['per_window_sharpe']:.3f}"
    )

    if s["by_market"]:
        mt = Table(title="分市场明细")
        for col in ("市场", "场次", "双边%", "成交数", "Merge", "投入$", "净利$", "ROI%", "胜率%"):
            mt.add_column(col, justify="right" if col != "市场" else "left")
        for mk, row in s["by_market"].items():
            mt.add_row(
                mk,
                str(row["windows"]),
                f"{row['dual_pct']:.1f}%",
                str(row["fills"]),
                str(row["merges"]),
                f"${row['spent_usd']:,.1f}",
                f"${row['net_pnl']:+.2f}",
                f"{row['roi_pct']:+.2f}%",
                f"{row['win_rate_pct']:.1f}%",
            )
        console.print(mt)

    if s["by_tag"]:
        tt = Table(title="分执行引擎/角色无偏归因")
        for col in (
            "角色:引擎",
            "笔数",
            "投入$",
            "VWAP",
            "加权胜率",
            "Edge(pp)",
            "手续费$",
            "净利$",
        ):
            tt.add_column(col, justify="right" if col != "角色:引擎" else "left")
        for key, row in s["by_tag"].items():
            tt.add_row(
                key,
                str(row["fills"]),
                f"${row['usdc']:,.1f}",
                f"{row['vwap_c']:.1f}¢",
                f"{row['w_wr_pct']:.1f}%",
                f"{row['edge_pp']:+.2f}",
                f"${row['fees']:.2f}",
                f"${row['net_pnl']:+.2f}",
            )
        console.print(tt)

    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(
            json.dumps({"config": cfg.to_dict(), "summary": s}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        console.print(f"[dim]已导出结果：{save_json}[/dim]")


@app.command("compare")
def compare_cmd(
    db: Annotated[Path, typer.Option("--db", help="live_series SQLite 盘口录像路径")] = DEFAULT_DB,
    fill_mode: Annotated[str, typer.Option("--fill-mode", help="strict 或 touch")] = "strict",
    source: Annotated[
        str,
        typer.Option("--source", help="数据源：auto / decision_tape / market_ticks"),
    ] = "auto",
    symbols: Annotated[str | None, typer.Option("--symbols", help="标的过滤，如 BTC,ETH")] = None,
    horizons: Annotated[str | None, typer.Option("--horizons", help="周期过滤，如 5,15")] = None,
) -> None:
    """横向对比 replica / enhanced / v3 / v3-maker / maker-only / maker-v2 / conservative 预设。"""
    if fill_mode not in ("strict", "touch"):
        raise typer.BadParameter("fill-mode 只能是 strict 或 touch")
    if source not in ("auto", "decision_tape", "market_ticks"):
        raise typer.BadParameter("source 只能是 auto / decision_tape / market_ticks")
    mode: FillMode = "strict" if fill_mode == "strict" else "touch"
    src: TapeSource = (
        "decision_tape"
        if source == "decision_tape"
        else ("market_ticks" if source == "market_ticks" else "auto")
    )
    tbl = Table(title=f"Almach 多预设对比 ({db.name}, source={source}, fill_mode={fill_mode})")
    for col in (
        "预设",
        "场次",
        "成交(Maker%)",
        "Merge",
        "投入$",
        "费率%",
        "净利$",
        "ROI%",
        "胜率%",
        "最大回撤$",
        "单窗夏普",
    ):
        tbl.add_column(col, justify="right" if col != "预设" else "left")

    for name in (
        "replica",
        "enhanced",
        "v3",
        "v3-maker",
        "v4-maker-knee",
        "v4-hybrid-knee",
        "maker-only",
        "maker-v2",
        "conservative",
    ):
        res = replay_live_series(
            db,
            AlmachConfig.preset(name),
            symbols=_parse_symbols(symbols),
            horizons=_parse_horizons(horizons),
            fill_mode=mode,
            source=src,
        )
        s = res.summary
        tbl.add_row(
            name,
            str(s["traded_windows"]),
            f"{s['total_fills']} ({s['maker_fill_pct']:.0f}%)",
            str(s["total_merges"]),
            f"${s['total_spent_usdc']:,.0f}",
            f"{s['effective_fee_rate_pct']:.3f}%",
            f"${s['net_pnl_usdc']:+.2f}",
            f"{s['roi_pct']:+.2f}%",
            f"{s['win_rate_pct']:.1f}%",
            f"${s['max_drawdown_usdc']:.2f}",
            f"{s['per_window_sharpe']:.3f}",
        )
    console.print(tbl)


@app.command("paper")
def paper_cmd(
    symbols: Annotated[str, typer.Option("--symbols", help="监控标的，逗号分隔")] = "BTC,ETH",
    horizons: Annotated[
        str, typer.Option("--horizons", help="监控周期（分钟），逗号分隔")
    ] = "5,15",
    preset: Annotated[
        str, typer.Option("--preset", help="预设：enhanced / replica / maker-only / conservative")
    ] = "enhanced",
    duration_minutes: Annotated[float, typer.Option("--duration-minutes", min=0.5)] = 15.0,
    db_path: Annotated[Path, typer.Option("--db-path", help="纸盘 SQLite 账本输出路径")] = Path(
        "data/almach_paper/almach_paper.sqlite3"
    ),
    poll_interval: Annotated[float, typer.Option("--poll-interval", min=0.5)] = 1.5,
) -> None:
    """启动只读实时纸盘（仅连接公开行情与订单簿，绝不发送实盘订单）。"""
    cfg = _build_cfg(preset, None, None, None)
    sym_list = sorted(_parse_symbols(symbols) or {"BTC"})
    hor_list = sorted(_parse_horizons(horizons) or {5, 15})
    console.print(
        f"[bold]启动 Almach 只读纸盘[/bold] | preset={preset} | symbols={sym_list} "
        f"| horizons={hor_list} | duration={duration_minutes}m | ledger={db_path}"
    )
    runner = AlmachPaperRunner(
        symbols=sym_list,
        horizons=hor_list,
        config=cfg,
        db_path=db_path,
        poll_interval_sec=poll_interval,
    )
    settled = runner.run(duration_minutes=duration_minutes, on_log=console.print)
    net = sum(s.net_pnl_usdc for s in settled)
    console.print(f"\n纸盘结束：已结算 {len(settled)} 个窗口，累计净利 ${net:+.2f}")
