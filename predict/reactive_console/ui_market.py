"""Candlestick and strategy-decision visualization."""

from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from predict.reactive_console.market import (
    attach_spot_prices,
    load_decisions,
    load_market_windows,
    load_price_series,
    resample_candles,
)

CANDLE_COLORS = alt.Scale(domain=["上涨", "下跌"], range=["#00a888", "#eb6263"])
EVENT_COLORS = alt.Scale(
    domain=["Taker", "Maker", "跳过", "其他"],
    range=["#338ced", "#00a888", "#e76624", "#9887ef"],
)
SIDE_SHAPES = alt.Scale(
    domain=["UP", "YES", "DOWN", "NO", ""],
    range=["triangle-up", "triangle-up", "triangle-down", "triangle-down", "circle"],
)
TIME_SCALE = alt.Scale(type="utc")


def _window_label(slug: str, windows: pd.DataFrame) -> str:
    row = windows[windows["slug"] == slug].iloc[0]
    start = pd.to_datetime(row["start_ts"], unit="s", utc=True).strftime("%m-%d %H:%M")
    return f"{start} UTC · {slug} · {int(row['ticks'])} ticks"


def _legend(title: str | None = None) -> alt.Legend:
    return alt.Legend(
        orient="bottom",
        direction="horizontal",
        title=title,
        columns=5,
        labelFontSize=11,
        labelLimit=80,
        symbolSize=80,
    )


def _chart(candles: pd.DataFrame, decisions: pd.DataFrame) -> alt.Chart:
    body_size = max(1, min(12, 720 // max(len(candles), 1) - 1))
    base = alt.Chart(candles).encode(
        x=alt.X(
            "time:T", title=None, scale=TIME_SCALE, axis=alt.Axis(format="%H:%M:%S")
        )
    )
    wicks = base.mark_rule().encode(
        y=alt.Y("low:Q", title=None, scale=alt.Scale(zero=False)),
        y2="high:Q",
        color=alt.Color("direction:N", scale=CANDLE_COLORS, legend=_legend("K 线")),
    )
    bodies = base.mark_bar(size=body_size).encode(
        y="open:Q",
        y2="close:Q",
        color=alt.Color("direction:N", scale=CANDLE_COLORS, legend=None),
        tooltip=[
            alt.Tooltip("time:T", title="时间"),
            alt.Tooltip("open:Q", title="开", format=".4f"),
            alt.Tooltip("high:Q", title="高", format=".4f"),
            alt.Tooltip("low:Q", title="低", format=".4f"),
            alt.Tooltip("close:Q", title="收", format=".4f"),
            alt.Tooltip("ticks:Q", title="采样点"),
        ],
    )
    chart = wicks + bodies
    plotted = decisions.dropna(subset=["spot_now"])
    if not plotted.empty:
        markers = (
            alt.Chart(plotted)
            .mark_point(filled=True, size=130, stroke="#111310", strokeWidth=1.5)
            .encode(
                x=alt.X("time:T", scale=TIME_SCALE),
                y="spot_now:Q",
                color=alt.Color("category:N", scale=EVENT_COLORS, legend=_legend("决策")),
                shape=alt.Shape("side:N", scale=SIDE_SHAPES, legend=_legend("方向")),
                tooltip=[
                    alt.Tooltip("time:T", title="时间"),
                    alt.Tooltip("event:N", title="事件"),
                    alt.Tooltip("side:N", title="方向"),
                    alt.Tooltip("detail:N", title="详情"),
                    alt.Tooltip("order_price:Q", title="合约价格", format=".3f"),
                    alt.Tooltip("spot_now:Q", title="现货价格", format=".4f"),
                ],
            )
        )
        chart = chart + markers
    return (
        chart.properties(height=315)
        .interactive()
        .configure_view(stroke=None)
        .configure_axis(
            domain=False,
            gridColor="#2c312a",
            labelColor="#969f93",
            tickColor="#2c312a",
        )
        .configure_legend(labelColor="#969f93", titleColor="#969f93", padding=8)
    )


def _decision_table(decisions: pd.DataFrame) -> None:
    if decisions.empty:
        st.info("此窗口没有已记录的决策事件。")
        return
    view = decisions.sort_values("ts", ascending=False).copy()
    view["time"] = view["time"].dt.strftime("%H:%M:%S")
    view = view[["time", "event", "side", "detail"]].rename(columns={
        "time": "时间", "event": "事件", "side": "方向", "detail": "详情",
    })
    st.dataframe(view, hide_index=True, width="stretch")


def render_market_review(
    paper_path: Path,
    live_path: Path,
    mode: str,
    strategy: dict,
) -> None:
    with st.container(key="market-section"):
        symbol = str(strategy["symbol"])
        horizon = int(strategy["horizon_min"])
        name = str(strategy["name"])
        windows = load_market_windows(paper_path, symbol, horizon)
        st.divider()
        title, window_col, interval_col = st.columns(
            [1.15, 2.6, 0.75], vertical_alignment="bottom"
        )
        title.subheader("市场复盘")
        if windows.empty:
            st.info("当前账本没有该市场的行情磁带。启动 Reactive 服务或选择已有账本后显示 K 线。")
            return
        slug = window_col.selectbox(
            "市场窗口",
            windows["slug"].tolist(),
            format_func=lambda value: _window_label(value, windows),
            key=f"window:{name}",
        )
        interval = interval_col.selectbox(
            "K 线周期",
            ["1s", "5s", "15s", "30s", "1min"],
            index=1,
            format_func=lambda value: "1 分钟" if value == "1min" else value,
            key=f"interval:{name}",
        )
        prices = load_price_series(paper_path, slug)
        candles = resample_candles(prices, interval)
        decisions, warnings = load_decisions(
            live_path if mode == "live" else paper_path,
            mode,  # type: ignore[arg-type]
            name,
            str(strategy.get("kind", "v38")),
            slug,
        )
        for warning in warnings:
            st.warning(warning)
        if candles.empty:
            st.info("该窗口没有可用的现货价格。")
            return
        plotted = attach_spot_prices(decisions, prices)
        latest = prices.iloc[-1]
        chart_col, decision_col = st.columns([2.5, 1], gap="medium")
        with chart_col:
            st.markdown(
                f'<div class="market-quote">{symbol} 现货 '
                f'<strong>{float(latest["spot_now"]):,.4f}</strong> · 模型概率 '
                f'{float(latest["p_model"]):.1%}</div>',
                unsafe_allow_html=True,
            )
            st.altair_chart(_chart(candles, plotted), width="stretch")
            st.caption("拖拽 / 滚轮缩放 · 行情始终来自模拟盘磁带，决策事件随账本切换。")
        with decision_col:
            with st.container(key="decision-panel", border=True):
                st.markdown("**决策流**")
                st.caption(f"{len(decisions)} 条事件 · 最新在前")
                _decision_table(decisions)
