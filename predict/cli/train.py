"""Typer CLI for Binance 1m data sync, PreOpen/InPlay model training, and asset inspection."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from predict.training.market_data import DATA_DIR, sync_all_market_data
from predict.training.pipeline import (
    inspect_assets,
    train_inplay_models,
    train_preopen_models,
)

app = typer.Typer(
    help="Binance 1m 行情同步、PreOpen/InPlay 模型训练、样本外验证与资产盘点。",
    no_args_is_help=True,
)
console = Console()

DEFAULT_SYMBOLS = "ETH,BTC,SOL,HYPE"


def _parse_symbols(raw: str) -> list[str]:
    return [s.strip().upper() for s in raw.split(",") if s.strip()]


@app.command("sync-data")
def sync_data_cmd(
    symbols: Annotated[str, typer.Option("--symbols", help="逗号分隔标的")] = DEFAULT_SYMBOLS,
    days: Annotated[int, typer.Option("--days", help="若本地无文件时拉取历史天数")] = 365,
    data_dir: Annotated[Path, typer.Option("--data-dir", help="Parquet 输出目录")] = DATA_DIR,
) -> None:
    """增量同步 Binance 现货与 USD-M 永续 1m K 线至 data/*.parquet。"""
    results = sync_all_market_data(_parse_symbols(symbols), data_dir=data_dir, days=days)
    tbl = Table(title="Binance 1m K 线同步结果")
    tbl.add_column("文件", style="cyan")
    tbl.add_column("新增行", justify="right")
    tbl.add_column("总行数", justify="right")
    tbl.add_column("最新时间 (UTC)")
    for r in results:
        tbl.add_row(r.path.name, f"+{r.rows_added}", str(r.rows_after), str(r.max_ts or "-"))
    console.print(tbl)


@app.command("preopen")
def train_preopen_cmd(
    symbols: Annotated[str, typer.Option("--symbols", help="逗号分隔标的")] = DEFAULT_SYMBOLS,
    val_days: Annotated[int, typer.Option("--val-days", help="时间切分样本外验证天数")] = 30,
    train_days: Annotated[
        int | None, typer.Option("--train-days", help="训练回看天数(留空按标的独立配置)")
    ] = None,
    half_life_days: Annotated[
        float | None, typer.Option("--half-life-days", help="指数衰减半衰期(留空按标的独立配置)")
    ] = None,
    l2: Annotated[
        float | None, typer.Option("--l2", help="L2 正则强度(留空按标的独立配置)")
    ] = None,
    cont_alpha: Annotated[
        float | None, typer.Option("--cont-alpha", help="连续漂移融合系数(留空按标的独立配置)")
    ] = None,
    lgbm: Annotated[
        bool | None, typer.Option("--lgbm/--no-lgbm", help="是否启用 LGBM 融合(留空按标的独立配置)")
    ] = None,
    archive_old: Annotated[bool, typer.Option("--archive-old/--no-archive-old")] = True,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="仅跑样本外验证，不覆盖线上模型文件")
    ] = False,
    data_dir: Annotated[Path, typer.Option("--data-dir")] = DATA_DIR,
) -> None:
    """按标的独立规格训练并归档 PreOpen Alpha 5m 模型（含时间切分 OOS 验证）。"""
    manifest = train_preopen_models(
        _parse_symbols(symbols),
        data_dir=data_dir,
        val_days=val_days,
        train_days=train_days,
        half_life_days=half_life_days,
        l2=l2,
        cont_alpha=cont_alpha,
        enable_lgbm=lgbm,
        archive_old=archive_old,
        dry_run=dry_run,
    )
    tbl = Table(title="PreOpen Alpha 5m 分币种独立模型训练与 OOS 验证")
    tbl.add_column("标的", style="cyan")
    tbl.add_column("规格 (特征/架构)")
    tbl.add_column("OOS LogLoss (MM -> Model)")
    tbl.add_column("Edge>=3% 胜率")
    tbl.add_column("训练样本 / n_eff")
    for sym, info in (manifest.get("symbols") or {}).items():
        oos = info.get("oos_holdout") or {}
        if oos:
            gain = float(oos.get("logloss_gain") or 0.0)
            ll_txt = f"{oos.get('logloss_mm')} -> {oos.get('logloss_model')} ({gain:+.5f})"
        else:
            ll_txt = "-"
        wr = oos.get("edge3pct_win_rate")
        wr_txt = f"{wr * 100:.1f}% ({oos.get('edge3pct_count')})" if wr is not None else "-"
        arch_txt = "LGBM" if info.get("enable_lgbm") else "Linear"
        spec_txt = (
            f"{info.get('n_features')}f {arch_txt} "
            f"({info.get('train_days')}d/l2={int(info.get('l2') or 0)})"
        )
        tr_txt = (
            "dry-run"
            if dry_run
            else f"{info.get('train_rows')} / {info.get('n_eff')}"
        )
        tbl.add_row(sym, spec_txt, ll_txt, wr_txt, tr_txt)
    console.print(tbl)
    console.print(f"[dim]训练清单已保存: {manifest.get('manifest_path')}[/dim]")


@app.command("inplay")
def train_inplay_cmd(
    symbols: Annotated[str, typer.Option("--symbols", help="逗号分隔标的")] = DEFAULT_SYMBOLS,
    val_days: Annotated[int, typer.Option("--val-days", help="验证与温度校准窗口天数")] = 30,
    archive_old: Annotated[bool, typer.Option("--archive-old/--no-archive-old")] = True,
    data_dir: Annotated[Path, typer.Option("--data-dir")] = DATA_DIR,
) -> None:
    """训练并归档盘中最后 60s TWAP LightGBM 残差模型。"""
    manifest = train_inplay_models(
        _parse_symbols(symbols),
        data_dir=data_dir,
        val_days=val_days,
        archive_old=archive_old,
    )
    tbl = Table(title="InPlay 尾盘 LightGBM 模型训练结果")
    tbl.add_column("标的", style="cyan")
    tbl.add_column("Val LogLoss (TWAP -> LGBM)")
    tbl.add_column("校准 (a, b)")
    tbl.add_column("训练 / 验证行")
    for sym, info in (manifest.get("symbols") or {}).items():
        tbl.add_row(
            sym,
            f"{info.get('val_logloss_base_twap')} -> {info.get('val_logloss_lgbm')}",
            f"({info.get('cal_a')}, {float(info.get('cal_b') or 0.0):+.4f})",
            f"{info.get('train_rows')} / {info.get('val_rows')}",
        )
    console.print(tbl)
    console.print(f"[dim]训练清单已保存: {manifest.get('manifest_path')}[/dim]")


@app.command("inspect")
def inspect_cmd(
    symbols: Annotated[str, typer.Option("--symbols")] = DEFAULT_SYMBOLS,
    data_dir: Annotated[Path, typer.Option("--data-dir")] = DATA_DIR,
) -> None:
    """盘点本地 Parquet 行情、模型权重、历史归档与实盘备份快照。"""
    info = inspect_assets(_parse_symbols(symbols), data_dir=data_dir)

    p_tbl = Table(title="行情数据 (Parquet)")
    p_tbl.add_column("文件", style="cyan")
    p_tbl.add_column("行数", justify="right")
    p_tbl.add_column("最新时间 (UTC)")
    p_tbl.add_column("滞后(h)", justify="right")
    p_tbl.add_column("缺口(m)", justify="right")
    for row in info["parquet"]:
        p_tbl.add_row(
            str(row["file"]),
            str(row["rows"]),
            str(row["max_ts"] or "-"),
            str(row["stale_hours"] if row["stale_hours"] is not None else "-"),
            str(row["gap_minutes"] if row["gap_minutes"] is not None else "-"),
        )
    console.print(p_tbl)

    m_tbl = Table(title="已训练模型")
    m_tbl.add_column("文件", style="cyan")
    m_tbl.add_column("版本 / 特征")
    m_tbl.add_column("训练截止 (UTC)")
    m_tbl.add_column("样本 / 大小")
    for row in info["models"]:
        if not row.get("exists"):
            m_tbl.add_row(str(row["file"]), "缺失", "-", "-")
            continue
        m_tbl.add_row(
            str(row["file"]),
            f"v{row.get('version')} / {row.get('n_features')}f",
            str(row.get("train_end") or "-"),
            f"{row.get('train_rows')} / {row.get('size_kb')}KB",
        )
    console.print(m_tbl)

    console.print(
        f"模型历史归档: {len(info['model_archives'])} 个 | "
        f"实盘数据快照: {len(info['live_snapshots'])} 个"
    )


@app.command("calibrate")
def calibrate_cmd(
    symbols: Annotated[str, typer.Option("--symbols", help="逗号分隔标的")] = DEFAULT_SYMBOLS,
    days: Annotated[int, typer.Option("--days", help="滚动 OOF 校准回看天数")] = 60,
    folds: Annotated[int, typer.Option("--folds", help="滚动 OOF fold 数")] = 3,
    train_days: Annotated[int | None, typer.Option("--train-days")] = None,
    half_life_days: Annotated[float | None, typer.Option("--half-life-days")] = None,
    l2: Annotated[float | None, typer.Option("--l2")] = None,
    cont_alpha: Annotated[float | None, typer.Option("--cont-alpha")] = None,
    lgbm: Annotated[bool | None, typer.Option("--lgbm/--no-lgbm")] = None,
    data_dir: Annotated[Path, typer.Option("--data-dir")] = DATA_DIR,
) -> None:
    """仅用滚动 OOF 预测训练概率校准工件，不覆盖生产模型。"""
    from predict.training.evaluate import calibrate_preopen_models

    results = calibrate_preopen_models(
        _parse_symbols(symbols),
        days=days,
        folds=folds,
        train_days=train_days,
        half_life_days=half_life_days,
        l2=l2,
        cont_alpha=cont_alpha,
        enable_lgbm=lgbm,
        data_dir=data_dir,
    )
    tbl = Table(title=f"PreOpen 概率校准 (rolling OOF · {days}d · {folds} folds)")
    tbl.add_column("标的", style="cyan")
    tbl.add_column("样本 / folds")
    tbl.add_column("a / b")
    tbl.add_column("OOF LogLoss 原始 -> 校准")
    tbl.add_column("状态")
    for sym, row in results.items():
        if "error" in row:
            tbl.add_row(sym, "-", "-", str(row["error"]), "-")
            continue
        tbl.add_row(
            sym,
            f"{row['n_samples']} / {row['n_folds']}",
            f"{row['a']:.4f} / {row['b']:+.4f}",
            f"{row['oof_logloss_raw']:.6f} -> {row['oof_logloss_calibrated']:.6f}",
            "enabled" if row["enabled"] else f"disabled: {row['reason']}",
        )
    console.print(tbl)


@app.command("evaluate")
def evaluate_cmd(
    symbols: Annotated[str, typer.Option("--symbols", help="逗号分隔标的")] = DEFAULT_SYMBOLS,
    days: Annotated[int, typer.Option("--days", help="离线评估回看天数")] = 30,
    folds: Annotated[int, typer.Option("--folds", help="滚动样本外 fold 数")] = 3,
    train_days: Annotated[int | None, typer.Option("--train-days")] = None,
    half_life_days: Annotated[float | None, typer.Option("--half-life-days")] = None,
    l2: Annotated[float | None, typer.Option("--l2")] = None,
    cont_alpha: Annotated[float | None, typer.Option("--cont-alpha")] = None,
    lgbm: Annotated[bool | None, typer.Option("--lgbm/--no-lgbm")] = None,
    min_ev: Annotated[float, typer.Option("--min-ev", help="离线模拟入场最低 EV")] = 0.02,
    live_dir: Annotated[
        Path, typer.Option("--live-dir", help="实盘导出 Parquet 目录")
    ] = DATA_DIR / "live_archive" / "datasets",
    skip_offline: Annotated[
        bool, typer.Option("--skip-offline", help="仅评估实盘归档数据")
    ] = False,
    json_out: Annotated[
        Path | None, typer.Option("--json-out", help="可选输出 JSON 报告路径")
    ] = None,
    data_dir: Annotated[Path, typer.Option("--data-dir")] = DATA_DIR,
) -> None:
    """运行离线 OOS 回测 + 实盘校准/滑点/成交率闭环评估。"""
    import json

    from predict.training.evaluate import evaluate_live_archive, evaluate_offline_models

    report: dict[str, object] = {}
    if not skip_offline:
        off = evaluate_offline_models(
            _parse_symbols(symbols),
            days=days,
            folds=folds,
            min_ev=min_ev,
            train_days=train_days,
            half_life_days=half_life_days,
            l2=l2,
            cont_alpha=cont_alpha,
            enable_lgbm=lgbm,
            data_dir=data_dir,
        )
        report["offline"] = off
        o_tbl = Table(
            title=f"滚动 OOS 模型评估 (最近 {days} 天 · {folds} folds · min_ev={min_ev})"
        )
        o_tbl.add_column("标的", style="cyan")
        o_tbl.add_column("LogLoss (MM->Mod)")
        o_tbl.add_column("Brier / ECE")
        o_tbl.add_column("模拟笔数 / 胜率")
        o_tbl.add_column("10u 模拟 PnL / ROI / DD")
        for sym, row in off.items():
            if "error" in row:
                o_tbl.add_row(sym, str(row["error"]), "-", "-", "-")
                continue
            wr = row.get("sim_win_rate")
            ci = row.get("sim_win_rate_ci95")
            wr_s = (
                f"{wr * 100:.1f}% [{ci[0] * 100:.1f}, {ci[1] * 100:.1f}]"
                if wr is not None and ci
                else "-"
            )
            pnl_s = (
                f"{row['sim_pnl_10u']:+.1f}u / {row['sim_roi'] * 100:+.1f}% / "
                f"-{row['sim_max_dd_10u']:.1f}u"
            )
            o_tbl.add_row(
                sym,
                f"{row['logloss_mm']} -> {row['logloss_model']} ({row['logloss_gain']:+.5f})",
                f"{row['brier_model']} / {row['ece_model']}",
                f"{row['sim_trades']} / {wr_s}",
                pnl_s,
            )
        console.print(o_tbl)

    live = evaluate_live_archive(datasets_dir=live_dir)
    report["live"] = live
    if live.get("available"):
        l_tbl = Table(title="实盘归档闭环评估 (live_archive)")
        l_tbl.add_column("标的", style="cyan")
        l_tbl.add_column("委托 / 成交 / 拒单")
        l_tbl.add_column("成交率")
        l_tbl.add_column("胜率")
        l_tbl.add_column("实盘 PnL / ROI")
        for sym, row in (live.get("by_symbol") or {}).items():
            wr = row.get("win_rate")
            wr_s = f"{row['wins']}W/{row['losses']}L ({wr * 100:.1f}%)" if wr is not None else "-"
            l_tbl.add_row(
                sym,
                f"{row['orders']} / {row['filled']} / {row['rejected']}",
                f"{row['fill_rate'] * 100:.1f}%",
                wr_s,
                f"{row['pnl_usdc']:+.2f}u ({row['roi'] * 100:+.1f}%)",
            )
        console.print(l_tbl)
        slip = live.get("slippage") or {}
        wc = live.get("window_calibration") or {}
        if slip:
            console.print(
                f"实盘滑点: mean={slip['mean_px']:+.4f} | p95={slip['p95_px']:+.4f} | "
                f"max={slip['max_px']:+.4f} (n={slip['samples']})"
            )
        if wc:
            console.print(
                f"实盘概率校准: Brier prior={wc['brier_prior']} -> model={wc['brier_model']} | "
                f"实测UP={wc['mean_up_rate'] * 100:.1f}% vs 预测={wc['mean_p_model'] * 100:.1f}%"
            )
        rej = live.get("rejection_reasons") or {}
        if rej:
            console.print(f"拒单原因分布: {rej}")
        sh = live.get("shadow_signals") or {}
        if sh.get("captured"):
            s_tbl = Table(title="影子信号闭环评估 (未成交/余额不足/暂停捕获)")
            s_tbl.add_column("维度", style="cyan")
            s_tbl.add_column("捕获 / 已结")
            s_tbl.add_column("胜率")
            s_tbl.add_column("模拟 PnL")
            tot_wr = sh.get("win_rate")
            tot_wr_s = (
                f"{sh['wins']}W/{sh['losses']}L ({tot_wr * 100:.1f}%)"
                if tot_wr is not None
                else "-"
            )
            s_tbl.add_row(
                "合计",
                f"{sh['captured']} / {sh['settled']}",
                tot_wr_s,
                f"{sh['hypo_pnl_usdc']:+.2f}u (ROI {sh['hypo_roi'] * 100:+.1f}%)",
            )
            for sym, row in (sh.get("by_symbol") or {}).items():
                wr = row.get("win_rate")
                wr_s = (
                    f"{row['wins']}W/{row['losses']}L ({wr * 100:.1f}%)"
                    if wr is not None
                    else "-"
                )
                s_tbl.add_row(
                    f"标的:{sym}",
                    f"{row['captured']} / {row['settled']}",
                    wr_s,
                    f"{row['hypo_pnl_usdc']:+.2f}u (ROI {row['hypo_roi'] * 100:+.1f}%)",
                )
            for src, row in (sh.get("by_source") or {}).items():
                wr = row.get("win_rate")
                wr_s = (
                    f"{row['wins']}W/{row['losses']}L ({wr * 100:.1f}%)"
                    if wr is not None
                    else "-"
                )
                s_tbl.add_row(
                    f"来源:{src}",
                    f"{row['captured']} / {row['settled']}",
                    wr_s,
                    f"{row['hypo_pnl_usdc']:+.2f}u",
                )
            console.print(s_tbl)
    else:
        console.print(f"[dim]{live.get('reason')}[/dim]")

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        console.print(f"[dim]评估报告已写入: {json_out}[/dim]")

