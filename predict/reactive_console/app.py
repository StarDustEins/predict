"""Single-page Streamlit operations console for reactive strategies."""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from predict.reactive_console.config import load_config_document
from predict.reactive_console.stats import filter_trades
from predict.reactive_console.theme import apply_theme
from predict.reactive_console.ui_config import (
    render_notifications,
    render_strategy_detail,
    render_strategy_list,
)
from predict.reactive_console.ui_market import render_market_review
from predict.reactive_console.ui_stats import load_stats, render_top_stats

REPO_ROOT = Path(__file__).resolve().parents[2]

st.set_page_config(page_title="Reactive · 策略运营台", layout="wide")
apply_theme()


def _path(raw: str) -> Path:
    path = Path(raw).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def _process_lock_status(db_path: Path) -> str:
    lock = db_path.with_name(f"{db_path.name}.lock")
    try:
        pid = int(lock.read_text(encoding="utf-8").strip().removeprefix("pid="))
        os.kill(pid, 0)
    except (OSError, ValueError):
        return "交易服务未连接"
    return f"交易服务运行中 · PID {pid}"


def _command_bar() -> tuple[Path, Path, Path, str, int | None]:
    with st.container(key="command-bar"):
        brand, mode_col, period_col, actions = st.columns(
            [2.4, 1.35, 1.1, 1.25], vertical_alignment="bottom"
        )
        brand.markdown(
            '<div class="console-brand">REACTIVE<span>策略运营台</span></div>',
            unsafe_allow_html=True,
        )
        status = brand.empty()
        mode_label = mode_col.segmented_control(
            "账本", ["模拟盘", "实盘"], default="模拟盘", key="stats_mode"
        )
        period = period_col.selectbox(
            "统计范围", ["近 7 天", "近 30 天", "近 90 天", "全部"], index=1
        )
        refresh_col, source_col = actions.columns([0.8, 1.2])
        refresh = refresh_col.button("刷新", width="stretch")
        with source_col.popover("数据源"):
            st.markdown("**本地数据源**")
            config = st.text_input(
                "策略配置",
                value=os.environ.get(
                    "PREDICT_REACTIVE_CONFIG", "config/macmini_multi_strategies.json"
                ),
            )
            paper = st.text_input(
                "模拟盘账本",
                value=os.environ.get(
                    "PREDICT_REACTIVE_DB", "data/reactive_paper/reactive_paper.sqlite3"
                ),
            )
            live = st.text_input(
                "实盘账本",
                value=os.environ.get(
                    "PREDICT_REACTIVE_LIVE_DB", "data/live/reactive/live.sqlite3"
                ),
            )
            st.caption("修改路径后自动生效。远程账本需先同步到本机。")
        paper_path = _path(paper)
        status.markdown(
            f'<div class="console-brand-sub">{_process_lock_status(paper_path)}</div>',
            unsafe_allow_html=True,
        )
    if refresh:
        load_stats.clear()
        st.rerun()
    days = {"近 7 天": 7, "近 30 天": 30, "近 90 天": 90, "全部": None}[period]
    mode = "live" if mode_label == "实盘" else "paper"
    return _path(config), paper_path, _path(live), mode, days


def main() -> None:
    config_path, paper_path, live_path, mode, days = _command_bar()
    flash = st.session_state.pop("console_flash", "")
    if flash:
        st.success(flash)
    try:
        document = load_config_document(config_path)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    db_path = live_path if mode == "live" else paper_path
    all_trades, warnings = load_stats(str(db_path), mode)
    for warning in warnings:
        st.warning(warning)
    trades = filter_trades(all_trades, days=days)
    render_top_stats(trades)
    render_notifications(config_path, document)

    left, right = st.columns([1, 3.35], gap="medium")
    with left:
        selected_name = render_strategy_list(document.strategies, trades)
    selected_index = next(
        index for index, row in enumerate(document.strategies) if row["name"] == selected_name
    )
    selected = document.strategies[selected_index]
    with right:
        render_strategy_detail(config_path, document, selected_index, trades)

    render_market_review(paper_path, live_path, mode, selected)


main()
