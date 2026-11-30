"""Compact strategy selector and selected-strategy editor."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from predict.reactive_console.config import ConfigConflict, ConfigDocument, save_config_document
from predict.reactive_console.stats import summarize_trades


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
                "⚪ 停用" if not row.get("enabled", True)
                else "🟢 实盘" if row.get("live", False)
                else "🟡 观察" if not (row.get("taker", True) or row.get("maker", False))
                else "🔵 模拟"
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
        amount_cols = st.columns([1, 1, 1.25], vertical_alignment="bottom")
        stake = amount_cols[0].number_input(
            "纸面额度 USDC", min_value=1.0, max_value=100.0,
            value=float(row.get("stake_usd", 10.0)), step=1.0, key=f"{key}:stake",
        )
        live_clip = None
        if row.get("kind") == "almach" or "live_clip_usd" in row:
            live_clip = amount_cols[1].number_input(
                "实盘额度 USDC", min_value=1.0, max_value=100.0,
                value=float(row.get("live_clip_usd", stake)), step=1.0, key=f"{key}:live-clip",
            )
        submitted = amount_cols[2].form_submit_button(
            "保存策略", type="primary", width="stretch"
        )
    if not submitted:
        return
    updated = copy.deepcopy(row)
    updated.update({
        "enabled": enabled, "live": live, "taker": taker, "maker": maker,
        "stake_usd": float(stake),
    })
    if live_clip is not None:
        updated["live_clip_usd"] = float(live_clip)
    payload = copy.deepcopy(document.payload)
    payload["strategies"][index] = updated
    _persist(config_path, document, payload, "控制台调整开关或额度")


def render_notifications(config_path: Path, document: ConfigDocument) -> None:
    current = document.payload.get("notifications", {})
    with st.container(key="notification-strip", border=True):
        title, enabled_col, digest_col, no_order_col, save_col = st.columns(
            [1.15, 1, 1.05, 1.1, 0.75], vertical_alignment="bottom"
        )
        title.markdown("**🔔 Telegram 推送**")
        enabled = enabled_col.toggle(
            "启用推送", value=bool(current.get("enabled", True)), key="notify:enabled"
        )
        minutes = current.get("digest_minutes", 30)
        digest = digest_col.selectbox(
            "摘要频率", [15, 30, 60],
            index=[15, 30, 60].index(minutes) if minutes in (15, 30, 60) else 1,
            format_func=lambda value: f"{value} 分钟", key="notify:digest",
        )
        no_order = no_order_col.toggle(
            "未下单通知", value=bool(current.get("no_order", True)), key="notify:no-order"
        )
        if save_col.button("保存推送", type="primary", width="stretch"):
            payload = copy.deepcopy(document.payload)
            payload["notifications"] = {
                "enabled": enabled, "digest_minutes": digest, "no_order": no_order,
            }
            _persist(config_path, document, payload, "控制台调整推送配置")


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
