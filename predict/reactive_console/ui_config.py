"""Compact strategy selector and selected-strategy editor."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from predict.reactive_console.config import ConfigConflict, ConfigDocument, save_config_document
from predict.reactive_console.stats import summarize_trades

MANAGED_FIELDS = {
    "enabled", "live", "taker", "maker", "stake_usd", "live_clip_usd",
    "min_entry_price", "max_entry_price", "taker_min_ev", "maker_min_ev",
}
IDENTITY_FIELDS = {"name", "symbol", "horizon_min", "kind"}


def _persist(path: Path, document: ConfigDocument, payload: dict[str, Any], reason: str) -> None:
    try:
        result = save_config_document(
            path, payload, expected_fingerprint=document.fingerprint, reason=reason,
        )
    except ConfigConflict as exc:
        st.error(f"{exc}。未写入任何修改。")
        return
    except ValueError as exc:
        st.error(f"保存失败：{exc}")
        return
    if not result.changes:
        st.info("配置没有变化")
        return
    if result.history_error:
        st.warning(f"配置已保存，但审计历史写入失败：{result.history_error}")
    st.session_state["console_flash"] = "配置已保存，交易服务会在下一轮热加载。"
    st.rerun()


def _stats_map(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    if frame.empty:
        return {}
    return summarize_trades(frame).set_index("strategy").to_dict("index")


def render_strategy_list(rows: list[dict[str, Any]], frame: pd.DataFrame) -> str:
    stats = _stats_map(frame)
    names = [str(row["name"]) for row in rows]
    view = pd.DataFrame([
        {
            "策略": str(row["name"]),
            "状态": (
                "停用" if not row.get("enabled", True)
                else "LIVE" if row.get("live", False)
                else "启用"
            ),
            "净 PnL": float(stats.get(str(row["name"]), {}).get("pnl_usd", 0.0)),
        }
        for row in rows
    ])
    previous = st.session_state.get("selected_strategy")
    default_index = names.index(previous) if previous in names else 0
    table_key = "strategy-table"
    table_state = st.session_state.get(table_key, {})
    selected_rows = table_state.get("selection", {}).get("rows", [])
    if not selected_rows or selected_rows[0] >= len(rows):
        st.session_state[table_key] = {
            "selection": {"rows": [default_index], "columns": [], "cells": []}
        }

    with st.container(key="strategy-rail", border=True):
        st.markdown('<div class="section-kicker">Strategies</div>', unsafe_allow_html=True)
        live_count = sum(bool(row.get("live", False)) for row in rows)
        st.caption(f"{len(rows)} 条策略 · {live_count} 条允许实盘")
        event = st.dataframe(
            view,
            hide_index=True,
            width="stretch",
            height=390,
            on_select="rerun",
            selection_mode="single-row",
            key=table_key,
            column_config={
                "策略": st.column_config.TextColumn(width="small"),
                "状态": st.column_config.TextColumn(width="small"),
                "净 PnL": st.column_config.NumberColumn(format="$%+.2f", width="small"),
            },
        )
        st.caption("勾选一行切换 · 点击表头排序")
    selected_rows = event.selection.rows
    selected = names[selected_rows[0]] if selected_rows else names[default_index]
    st.session_state["selected_strategy"] = selected
    return str(selected)


def _selected_metrics(frame: pd.DataFrame, name: str) -> None:
    current = frame[frame["strategy"] == name] if not frame.empty else frame
    stats = _stats_map(current).get(name, {})
    with st.container(key="selected-metrics"):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("区间净 PnL", f"${float(stats.get('pnl_usd', 0.0)):+,.2f}")
        c2.metric("结算", int(stats.get("records", 0)))
        c3.metric("胜率", f"{float(stats.get('win_rate', 0.0)):.1%}" if stats else "—")
        roi = float(stats.get("roi", 0.0))
        c4.metric("ROI", f"{roi:+.2%}" if stats else "—")


def _recent(frame: pd.DataFrame, name: str) -> None:
    if frame.empty:
        return
    recent = frame[frame["strategy"] == name].sort_values("settled_ts", ascending=False).head(6)
    if recent.empty:
        return
    with st.expander("最近结算"):
        view = recent[["settled_at", "channel", "slug", "spent_usd", "pnl_usd"]].copy()
        view["settled_at"] = view["settled_at"].dt.strftime("%m-%d %H:%M")
        view = view.rename(columns={
            "settled_at": "时间 UTC", "channel": "通道", "spent_usd": "投入",
            "pnl_usd": "净 PnL",
        })
        st.dataframe(view, hide_index=True, width="stretch")


def _editor(config_path: Path, document: ConfigDocument, index: int) -> None:
    row = document.strategies[index]
    name = str(row["name"])
    key = f"selected:{name}"
    with st.form(f"selected-form:{name}", border=False):
        with st.container(key="execution-switches", border=True):
            c1, c2, c3, c4 = st.columns(4)
            enabled = c1.toggle(
                "启用策略", value=bool(row.get("enabled", True)), key=f"{key}:enabled"
            )
            live = c2.toggle("允许实盘", value=bool(row.get("live", False)), key=f"{key}:live")
            taker = c3.toggle("Taker", value=bool(row.get("taker", True)), key=f"{key}:taker")
            maker = c4.toggle("Maker", value=bool(row.get("maker", False)), key=f"{key}:maker")
        c1, c2, c3 = st.columns(3)
        stake = c1.number_input(
            "纸面定额 USDC", min_value=1.0, max_value=100.0,
            value=float(row.get("stake_usd", 10.0)), step=1.0, key=f"{key}:stake",
        )
        min_price = c2.number_input(
            "最低入场价", min_value=0.0, max_value=1.0,
            value=float(row.get("min_entry_price", 0.25)), step=0.01, key=f"{key}:min-price",
        )
        max_price = c3.number_input(
            "最高入场价", min_value=0.0, max_value=1.0,
            value=float(row.get("max_entry_price", 0.75)), step=0.01, key=f"{key}:max-price",
        )
        c1, c2, c3 = st.columns(3)
        taker_ev = c1.number_input(
            "Taker 最低 EV", min_value=0.0, max_value=0.2,
            value=float(row.get("taker_min_ev", 0.012)), step=0.001, format="%.3f",
            key=f"{key}:taker-ev",
        )
        maker_ev = c2.number_input(
            "Maker 最低 EV", min_value=0.0, max_value=0.2,
            value=float(row.get("maker_min_ev", 0.035)), step=0.001, format="%.3f",
            key=f"{key}:maker-ev",
        )
        live_clip = None
        if row.get("kind") == "almach" or "live_clip_usd" in row:
            live_clip = c3.number_input(
                "实盘单笔 USDC", min_value=1.0, max_value=100.0,
                value=float(row.get("live_clip_usd", stake)), step=1.0, key=f"{key}:live-clip",
            )
        extras = {k: v for k, v in row.items() if k not in MANAGED_FIELDS | IDENTITY_FIELDS}
        with st.expander("更多参数"):
            extras_raw = st.text_area(
                "其余配置（JSON 对象）",
                value=json.dumps(extras, ensure_ascii=False, indent=2),
                height=160,
                key=f"{key}:extras",
            )
        reason_col, save_col = st.columns([2.5, 1], vertical_alignment="bottom")
        reason = reason_col.text_input(
            "变更原因", key=f"{key}:reason", placeholder="记录这次调整的目的（可选）"
        )
        submitted = save_col.form_submit_button(
            "保存当前策略", type="primary", width="stretch"
        )
    if not submitted:
        return
    try:
        extra = json.loads(extras_raw)
        if not isinstance(extra, dict):
            raise ValueError("更多参数必须是 JSON 对象")
        reserved = (MANAGED_FIELDS | IDENTITY_FIELDS).intersection(extra)
        if reserved:
            raise ValueError(f"更多参数包含表单已维护字段：{', '.join(sorted(reserved))}")
        if min_price > max_price:
            raise ValueError("最低入场价不能高于最高入场价")
    except (json.JSONDecodeError, ValueError) as exc:
        st.error(str(exc))
        return
    updated = copy.deepcopy(row)
    updated.update({
        "enabled": enabled, "live": live, "taker": taker, "maker": maker,
        "stake_usd": float(stake), "min_entry_price": float(min_price),
        "max_entry_price": float(max_price), "taker_min_ev": float(taker_ev),
        "maker_min_ev": float(maker_ev),
    })
    if live_clip is not None:
        updated["live_clip_usd"] = float(live_clip)
    updated.update(extra)
    payload = copy.deepcopy(document.payload)
    payload["strategies"][index] = updated
    _persist(config_path, document, payload, reason)


def render_strategy_detail(
    config_path: Path,
    document: ConfigDocument,
    index: int,
    frame: pd.DataFrame,
) -> None:
    row = document.strategies[index]
    name = str(row["name"])
    with st.container(key="detail-panel", border=True):
        header, metric_area = st.columns([1.35, 3], vertical_alignment="center")
        with header:
            st.markdown(
                '<div class="section-kicker">Selected strategy</div>', unsafe_allow_html=True
            )
            st.subheader(f"{name} · {row['symbol']} {row['horizon_min']}m")
            st.caption(
                f"{row.get('kind', 'v38')} · {row.get('entry_policy', 'first-hold')} · "
                f"{row.get('entry_model', 'rolling')} · 实盘仍需 --execute --yes"
            )
        with metric_area:
            _selected_metrics(frame, name)
        _editor(config_path, document, index)
        _recent(frame, name)
