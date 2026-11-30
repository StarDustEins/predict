"""Compact top-level settled-trade statistics."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from predict.reactive_console.stats import load_trades, overall_stats


@st.cache_data(ttl=5, show_spinner=False)
def load_stats(path: str, mode: str) -> tuple[pd.DataFrame, list[str]]:
    return load_trades(Path(path), mode, include_shadow=False)  # type: ignore[arg-type]


def render_top_stats(frame: pd.DataFrame) -> None:
    stats = overall_stats(frame)
    with st.container(key="kpi-strip", border=True):
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("净 PnL", f"${float(stats['pnl_usd']):+,.2f}")
        c2.metric("结算", stats["records"])
        c3.metric("胜率", f"{float(stats['win_rate']):.1%}" if stats["records"] else "—")
        c4.metric("投入", f"${float(stats['spent_usd']):,.2f}")
        c5.metric("ROI", f"{float(stats['roi']):+.2%}" if stats["spent_usd"] else "—")
        c6.metric("最大回撤", f"${float(stats['max_drawdown_usd']):,.2f}")
