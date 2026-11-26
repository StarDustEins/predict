"""Typer CLI for zero-downtime dynamic runtime parameter overrides (local & Mac mini)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from predict.core.runtime_config import (
    PARAM_SPECS,
    coerce_param_value,
    fetch_remote_runtime_config,
    load_runtime_config_file,
    remote_live_dir_for,
    save_runtime_config_file,
    validate_overrides,
    write_remote_runtime_config,
)
from predict.ops.deploy_live import HOST

app = typer.Typer(
    help="零停机动态参数热更新（默认操作统一实盘服务 data/live，兼容按策略名查看与调整）。",
    no_args_is_help=True,
)
console = Console()


def _resolve_config_targets(target: str) -> list[str]:
    key = target.strip().lower()
    if key in ("all", "live", "combined", "default", "legacy"):
        return ["live"]
    if key in ("legacy-eth", "legacy-btc"):
        return [key]
    try:
        remote_live_dir_for(key)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    return ["live"]


def _parse_kv_pairs(pairs: list[str]) -> dict[str, object]:
    out: dict[str, object] = {}
    for item in pairs:
        if "=" not in item:
            raise typer.BadParameter(f"参数格式须为 key=value，收到: {item!r}")
        key, val = item.split("=", 1)
        k = key.strip()
        out[k] = coerce_param_value(k, val.strip())
    return out


@app.command("schema")
def schema_cmd() -> None:
    """列出全部支持热更新的动态参数、类型与硬安全边界。"""
    tbl = Table(title="支持热更新的动态参数清单 (PARAM_SPECS)")
    tbl.add_column("参数名", style="cyan")
    tbl.add_column("类型")
    tbl.add_column("安全范围")
    tbl.add_column("说明")
    for spec in PARAM_SPECS.values():
        rng = (
            f"[{spec.min_val}, {spec.max_val}]"
            if spec.min_val is not None and spec.max_val is not None
            else "-"
        )
        tbl.add_row(spec.name, spec.kind, rng, spec.description)
    console.print(tbl)


def _render_config_table(label: str, info: dict[str, object]) -> None:
    cfg = info.get("config") or {}
    if not isinstance(cfg, dict):
        cfg = {}
    overrides = cfg.get("overrides") or {}
    rt = info.get("runtime_status") or {}
    effective = rt.get("effective") or {} if isinstance(rt, dict) else {}

    tbl = Table(title=f"动态运行参数 ({label} · PID {info.get('pid')})")
    tbl.add_column("参数", style="cyan")
    tbl.add_column("当前生效值", style="bold")
    tbl.add_column("覆盖状态")
    keys = sorted(set(effective.keys()) | set(overrides.keys()))
    if not keys:
        tbl.add_row("(暂无)", "-", "-")
    else:
        for k in keys:
            eff_val = effective.get(k, overrides.get(k))
            tag = "[yellow]override[/yellow]" if k in overrides else "[dim]default[/dim]"
            tbl.add_row(k, str(eff_val), tag)
    console.print(tbl)
    if cfg.get("updated_at"):
        console.print(
            f"[dim]最近修改: {cfg.get('updated_at')} | by={cfg.get('updated_by')} | "
            f"reason={cfg.get('reason') or '-'}[/dim]"
        )


@app.command("show")
def show_cmd(
    target: Annotated[
        str, typer.Option("--target", "-t", help="目标服务: live / all / eth-5min / btc-5min")
    ] = "live",
    host: Annotated[str, typer.Option("--host", help="SSH 主机别名")] = HOST,
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", help="本地数据目录（设置后操作本地而非远端）")
    ] = None,
    raw: Annotated[bool, typer.Option("--raw", help="输出原始 JSON")] = False,
) -> None:
    """查看当前生效的动态参数覆盖与实盘运行参数。"""
    if data_dir is not None:
        cfg = load_runtime_config_file(data_dir / "runtime_config.json")
        st_p = data_dir / "status.json"
        st = json.loads(st_p.read_text(encoding="utf-8")) if st_p.exists() else {}
        info = {
            "config": cfg,
            "runtime_status": st.get("runtime_config"),
            "pid": st.get("pid"),
        }
        if raw:
            console.print_json(json.dumps(info, ensure_ascii=False))
            return
        _render_config_table(str(data_dir), info)
        return

    targets = _resolve_config_targets(target)
    all_info = {t: fetch_remote_runtime_config(host=host, target=t) for t in targets}
    if raw:
        console.print_json(json.dumps(all_info, ensure_ascii=False))
        return
    for t, info in all_info.items():
        _render_config_table(f"{host}:{t}", info)


@app.command("set")
def set_cmd(
    pairs: Annotated[list[str], typer.Argument(help="一个或多个 key=value 参数对")],
    target: Annotated[
        str, typer.Option("--target", "-t", help="目标服务: live / all / eth-5min / btc-5min")
    ] = "live",
    reason: Annotated[
        str, typer.Option("--reason", "-r", help="本次调参原因（写入审计日志）")
    ] = "",
    updated_by: Annotated[str, typer.Option("--by", help="操作者标识，如 agent / cli")] = "agent",
    host: Annotated[str, typer.Option("--host", help="SSH 主机别名")] = HOST,
    data_dir: Annotated[
        Path | None, typer.Option("--data-dir", help="本地数据目录（设置后操作本地而非远端）")
    ] = None,
    wait: Annotated[
        bool, typer.Option("--wait/--no-wait", help="等待实盘心跳确认热加载生效")
    ] = True,
) -> None:
    """零停机修改一个或多个动态参数并热加载到运行中服务。"""
    try:
        updates = _parse_kv_pairs(pairs)
    except ValueError as exc:
        console.print(f"[red]参数校验失败: {exc}[/red]")
        raise typer.Exit(1) from exc

    if data_dir is not None:
        cfg_path = data_dir / "runtime_config.json"
        cur = load_runtime_config_file(cfg_path).get("overrides") or {}
        merged = dict(cur)
        merged.update(updates)
        try:
            payload = save_runtime_config_file(
                cfg_path, merged, reason=reason, updated_by=updated_by
            )
        except ValueError as exc:
            console.print(f"[red]组合校验失败: {exc}[/red]")
            raise typer.Exit(1) from exc
        console.print(f"[green]已写入本地动态配置: {cfg_path}[/green]")
        console.print_json(json.dumps(payload, ensure_ascii=False))
        return

    targets = _resolve_config_targets(target)
    for t in targets:
        cur_info = fetch_remote_runtime_config(host=host, target=t)
        cur_ov = dict((cur_info.get("config") or {}).get("overrides") or {})
        merged = dict(cur_ov)
        merged.update(updates)
        try:
            validate_overrides(merged)
        except ValueError as exc:
            console.print(f"[red][{t}] 组合校验失败: {exc}[/red]")
            raise typer.Exit(1) from exc

        res = write_remote_runtime_config(
            merged, host=host, target=t, reason=reason, updated_by=updated_by
        )
        target_ts = (res.get("payload") or {}).get("updated_at")
        console.print(
            f"[green]已推送动态参数至 {host}:{t}（零停机热更新）[/green] "
            f"{', '.join(f'{k}={v}' for k, v in updates.items())}"
        )

        if wait and cur_info.get("pid"):
            confirmed = False
            for _ in range(14):
                time.sleep(1.0)
                after = fetch_remote_runtime_config(host=host, target=t)
                rt = after.get("runtime_status") or {}
                if rt.get("updated_at") == target_ts:
                    confirmed = True
                    break
            if confirmed:
                console.print(f"[bold green][{t}] 实盘进程已确认热加载生效[/bold green]")
            else:
                console.print(
                    f"[yellow][{t}] 已写入配置文件，将在下一个心跳/扫描周期自动生效[/yellow]"
                )


@app.command("reset")
def reset_cmd(
    keys: Annotated[
        list[str] | None, typer.Argument(help="要重置的参数名（配合 --all 清空全部）")
    ] = None,
    target: Annotated[
        str, typer.Option("--target", "-t", help="目标服务: live / all / eth-5min / btc-5min")
    ] = "live",
    reset_all: Annotated[
        bool, typer.Option("--all", help="重置全部动态覆盖，恢复启动默认值")
    ] = False,
    reason: Annotated[str, typer.Option("--reason", "-r")] = "reset to defaults",
    updated_by: Annotated[str, typer.Option("--by")] = "agent",
    host: Annotated[str, typer.Option("--host")] = HOST,
    data_dir: Annotated[Path | None, typer.Option("--data-dir")] = None,
) -> None:
    """移除动态参数覆盖，零停机恢复启动默认值。"""
    if not reset_all and not keys:
        console.print("[red]请指定要重置的参数名，或传入 --all[/red]")
        raise typer.Exit(1)

    if data_dir is not None:
        cfg_path = data_dir / "runtime_config.json"
        cur = dict(load_runtime_config_file(cfg_path).get("overrides") or {})
        new_ov = {} if reset_all else {k: v for k, v in cur.items() if k not in set(keys or [])}
        save_runtime_config_file(cfg_path, new_ov, reason=reason, updated_by=updated_by)
        console.print(f"[green]已重置本地动态参数 (剩余覆盖: {len(new_ov)})[/green]")
        return

    for t in _resolve_config_targets(target):
        cur_info = fetch_remote_runtime_config(host=host, target=t)
        cur = dict((cur_info.get("config") or {}).get("overrides") or {})
        new_ov = {} if reset_all else {k: v for k, v in cur.items() if k not in set(keys or [])}
        write_remote_runtime_config(
            new_ov, host=host, target=t, reason=reason, updated_by=updated_by
        )
        console.print(
            f"[green]已重置 {host}:{t} 动态参数（零停机生效，剩余覆盖: {len(new_ov)}）[/green]"
        )


@app.command("history")
def history_cmd(
    target: Annotated[
        str, typer.Option("--target", "-t", help="目标服务: live / all / eth-5min / btc-5min")
    ] = "live",
    limit: Annotated[int, typer.Option("--limit", "-n")] = 15,
    host: Annotated[str, typer.Option("--host")] = HOST,
    data_dir: Annotated[Path | None, typer.Option("--data-dir")] = None,
) -> None:
    """查看动态调参审计记录 (runtime_config_history.jsonl)。"""
    if data_dir is not None:
        hp = data_dir / "runtime_config_history.jsonl"
        hist = (
            [
                json.loads(ln)
                for ln in hp.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            if hp.exists()
            else []
        )
        items_by_target = {str(data_dir): hist}
    else:
        items_by_target = {
            f"{host}:{t}": list(
                fetch_remote_runtime_config(host=host, target=t).get("history") or []
            )
            for t in _resolve_config_targets(target)
        }

    for label, hist in items_by_target.items():
        tbl = Table(title=f"动态调参审计日志 ({label})")
        tbl.add_column("时间 (UTC)", style="cyan")
        tbl.add_column("操作者")
        tbl.add_column("变更")
        tbl.add_column("原因")
        for item in hist[-limit:]:
            chg = item.get("changes") or {}
            chg_str = ", ".join(f"{k}: {v.get('old')}->{v.get('new')}" for k, v in chg.items())
            tbl.add_row(
                str(item.get("ts") or "-"),
                str(item.get("updated_by") or "-"),
                chg_str or "-",
                str(item.get("reason") or "-"),
            )
        console.print(tbl)
