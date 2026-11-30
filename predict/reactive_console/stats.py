"""Read-only normalization and aggregation of reactive paper/live SQLite ledgers."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

Mode = Literal["paper", "live"]

TRADE_COLUMNS = [
    "strategy",
    "kind",
    "channel",
    "symbol",
    "horizon_min",
    "slug",
    "side",
    "run_tag",
    "settled_ts",
    "pnl_usd",
    "spent_usd",
    "fills",
]

SUMMARY_COLUMNS = [
    "strategy",
    "records",
    "wins",
    "losses",
    "win_rate",
    "spent_usd",
    "pnl_usd",
    "roi",
    "avg_pnl_usd",
    "max_drawdown_usd",
]


def empty_trades() -> pd.DataFrame:
    return pd.DataFrame(columns=TRADE_COLUMNS)


def _connect_readonly(path: Path) -> sqlite3.Connection:
    uri = f"{path.resolve().as_uri()}?mode=ro"
    con = sqlite3.connect(uri, uri=True, timeout=2.0)
    con.execute("PRAGMA query_only=ON")
    con.execute("PRAGMA busy_timeout=2000")
    return con


def _columns(con: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[1]) for row in con.execute(f"PRAGMA table_info({table})")}


def _optional(cols: set[str], name: str, fallback: str = "NULL") -> str:
    return name if name in cols else fallback


def _query(con: sqlite3.Connection, table: str, select: str, where: str) -> pd.DataFrame:
    if not _columns(con, table):
        return empty_trades()
    frame = pd.read_sql_query(f"SELECT {select} FROM {table} WHERE {where}", con)
    if frame.empty:
        return empty_trades()
    return frame[TRADE_COLUMNS]


def _paper_taker(con: sqlite3.Connection) -> pd.DataFrame:
    table = "taker_trades"
    cols = _columns(con, table)
    if not cols:
        return empty_trades()
    strategy = _optional(cols, "NULLIF(strategy_name, '')")
    run_tag = _optional(cols, "run_tag", "''")
    pnl = "COALESCE(exit_pnl_usd, hold_pnl_usd)"
    return _query(
        con,
        table,
        f"""
        COALESCE({strategy}, LOWER(symbol) || '-' || horizon_min || 'm') AS strategy,
        'reactive-taker' AS kind, 'Taker' AS channel, symbol, horizon_min, slug, side,
        COALESCE({run_tag}, '') AS run_tag,
        COALESCE(fill_ts, trigger_ts) AS settled_ts, {pnl} AS pnl_usd,
        fill_cost_usd AS spent_usd, 1 AS fills
        """,
        f"settled=1 AND fill_cost_usd IS NOT NULL AND {pnl} IS NOT NULL",
    )


def _paper_maker(con: sqlite3.Connection) -> pd.DataFrame:
    table = "maker_orders"
    cols = _columns(con, table)
    if not cols:
        return empty_trades()
    strategy = _optional(cols, "NULLIF(strategy_name, '')")
    run_tag = _optional(cols, "run_tag", "''")
    pnl = (
        "COALESCE(exit_pnl_usd, hold_pnl_usd)"
        if "exit_pnl_usd" in cols
        else "hold_pnl_usd"
    )
    return _query(
        con,
        table,
        f"""
        COALESCE({strategy}, LOWER(symbol) || '-' || horizon_min || 'm') AS strategy,
        'reactive-maker' AS kind, 'Maker' AS channel, symbol, horizon_min, slug, side,
        COALESCE({run_tag}, '') AS run_tag,
        COALESCE(done_ts, post_ts) AS settled_ts, {pnl} AS pnl_usd,
        notional_usd AS spent_usd, 1 AS fills
        """,
        f"settled=1 AND status='FILLED' AND {pnl} IS NOT NULL",
    )


def _paper_shadow(con: sqlite3.Connection) -> pd.DataFrame:
    return _query(
        con,
        "shadow_trades",
        """
        strategy_name AS strategy, kind, 'Shadow' AS channel,
        symbol, horizon_min, slug, side, COALESCE(run_tag, '') AS run_tag,
        COALESCE(fill_ts, trigger_ts) AS settled_ts, hold_pnl_usd AS pnl_usd,
        fill_cost_usd AS spent_usd, 1 AS fills
        """,
        "settled=1 AND fill_cost_usd IS NOT NULL AND hold_pnl_usd IS NOT NULL",
    )


def _portfolio(con: sqlite3.Connection, *, live: bool) -> pd.DataFrame:
    table = "strategy_live_settlements" if live else "strategy_settlements"
    channel = "Portfolio"
    return _query(
        con,
        table,
        f"""
        strategy_name AS strategy, strategy_kind AS kind, '{channel}' AS channel,
        symbol, horizon_min, slug, '' AS side, COALESCE(run_tag, '') AS run_tag,
        settled_ts, net_pnl_usdc AS pnl_usd, total_usdc_spent AS spent_usd,
        fills_count AS fills
        """,
        "fills_count > 0 AND net_pnl_usdc IS NOT NULL",
    )


def _live_taker(con: sqlite3.Connection) -> pd.DataFrame:
    frame = _query(
        con,
        "live_orders",
        """
        LOWER(symbol) || '-' || CAST((end_epoch-start_epoch)/60 AS INTEGER) || 'm' AS strategy,
        'reactive-taker' AS kind, 'Taker' AS channel, symbol,
        CAST((end_epoch-start_epoch)/60 AS INTEGER) AS horizon_min, slug, side,
        '' AS run_tag, 0.0 AS settled_ts, realized_pnl_usdc AS pnl_usd,
        filled_usdc AS spent_usd, 1 AS fills
        """,
        "status IN ('filled','partial') AND settled_at IS NOT NULL "
        "AND realized_pnl_usdc IS NOT NULL",
    )
    # Read ISO timestamps separately so mixed SQLite timestamp formats parse consistently.
    if not frame.empty:
        times = pd.read_sql_query(
            "SELECT slug, settled_at FROM live_orders "
            "WHERE status IN ('filled','partial') AND settled_at IS NOT NULL "
            "AND realized_pnl_usdc IS NOT NULL",
            con,
        )
        parsed = pd.to_datetime(times["settled_at"], utc=True, errors="coerce", format="mixed")
        epoch_seconds = parsed.astype("int64") / 1_000_000_000
        timestamp_by_slug = dict(zip(times["slug"], epoch_seconds, strict=True))
        frame["settled_ts"] = frame["slug"].map(timestamp_by_slug)
    return frame


def load_trades(
    path: Path, mode: Mode, *, include_shadow: bool = False
) -> tuple[pd.DataFrame, list[str]]:
    """Load settled records only. Missing databases/tables produce an empty result."""
    if not path.is_file():
        return empty_trades(), [f"账本不存在：{path}"]
    warnings: list[str] = []
    frames: list[pd.DataFrame] = []
    try:
        con = _connect_readonly(path)
    except sqlite3.Error as exc:
        return empty_trades(), [f"无法打开账本 {path}: {exc}"]
    try:
        if mode == "paper":
            sources = [_paper_taker, _paper_maker, _portfolio]
            if include_shadow:
                sources.insert(2, _paper_shadow)
            for source in sources:
                try:
                    frame = (
                        source(con, live=False) if source is _portfolio else source(con)
                    )
                    if not frame.empty:
                        frames.append(frame)
                except (sqlite3.Error, pd.errors.DatabaseError) as exc:
                    warnings.append(f"读取 {source.__name__} 失败：{exc}")
        else:
            for source in (_live_taker, _portfolio):
                try:
                    frame = source(con, live=True) if source is _portfolio else source(con)
                    if not frame.empty:
                        frames.append(frame)
                except (sqlite3.Error, pd.errors.DatabaseError) as exc:
                    warnings.append(f"读取 {source.__name__} 失败：{exc}")
    finally:
        con.close()
    if not frames:
        return empty_trades(), warnings
    result = pd.concat(frames, ignore_index=True)
    for col in ("settled_ts", "pnl_usd", "spent_usd", "fills"):
        result[col] = pd.to_numeric(result[col], errors="coerce")
    result = result.dropna(subset=["settled_ts", "pnl_usd"])
    result["spent_usd"] = result["spent_usd"].fillna(0.0).clip(lower=0.0)
    result["settled_at"] = pd.to_datetime(result["settled_ts"], unit="s", utc=True)
    result["horizon_min"] = pd.to_numeric(result["horizon_min"], errors="coerce").astype("Int64")
    return result.sort_values("settled_ts").reset_index(drop=True), warnings


def filter_trades(
    frame: pd.DataFrame,
    *,
    days: int | None = None,
    strategies: list[str] | None = None,
    channels: list[str] | None = None,
    now_ts: float | None = None,
) -> pd.DataFrame:
    out = frame
    if days is not None:
        cutoff = (time.time() if now_ts is None else now_ts) - days * 86400
        out = out[out["settled_ts"] >= cutoff]
    if strategies:
        out = out[out["strategy"].isin(strategies)]
    if channels:
        out = out[out["channel"].isin(channels)]
    return out.copy()


def max_drawdown(pnl: pd.Series) -> float:
    equity = np.concatenate(([0.0], pnl.fillna(0.0).cumsum().to_numpy(dtype=float)))
    peaks = np.maximum.accumulate(equity)
    return float(np.max(peaks - equity)) if len(equity) else 0.0


def summarize_trades(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    rows: list[dict[str, float | int | str]] = []
    for strategy, group in frame.groupby("strategy", sort=True):
        group = group.sort_values("settled_ts")
        records = len(group)
        wins = int((group["pnl_usd"] > 0).sum())
        spent = float(group["spent_usd"].sum())
        pnl = float(group["pnl_usd"].sum())
        rows.append(
            {
                "strategy": str(strategy),
                "records": records,
                "wins": wins,
                "losses": records - wins,
                "win_rate": wins / records if records else 0.0,
                "spent_usd": spent,
                "pnl_usd": pnl,
                "roi": pnl / spent if spent > 0 else 0.0,
                "avg_pnl_usd": pnl / records if records else 0.0,
                "max_drawdown_usd": max_drawdown(group["pnl_usd"]),
            }
        )
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def overall_stats(frame: pd.DataFrame) -> dict[str, float | int]:
    """Single KPI calculation shared by the web console and Telegram."""
    records = len(frame)
    wins = int((frame["pnl_usd"] > 0).sum()) if records else 0
    pnl = float(frame["pnl_usd"].sum()) if records else 0.0
    spent = float(frame["spent_usd"].sum()) if records else 0.0
    drawdown = max_drawdown(frame.sort_values("settled_ts")["pnl_usd"]) if records else 0.0
    return {
        "records": records,
        "wins": wins,
        "win_rate": wins / records if records else 0.0,
        "pnl_usd": pnl,
        "spent_usd": spent,
        "roi": pnl / spent if spent else 0.0,
        "max_drawdown_usd": drawdown,
    }


def format_stats_brief(frame: pd.DataFrame, label: str, *, days: int = 30) -> list[str]:
    """Compact two-line KPI text using the same labels and values as the console."""
    stats = overall_stats(frame)
    win_rate = f"{float(stats['win_rate']):.1%}" if stats["records"] else "—"
    roi = f"{float(stats['roi']):+.2%}" if stats["spent_usd"] else "—"
    return [
        f"{label}近{days}天 · 净 PnL ${float(stats['pnl_usd']):+,.2f} · "
        f"结算 {stats['records']}",
        f"胜率 {win_rate} · 投入 ${float(stats['spent_usd']):,.2f} · "
        f"ROI {roi} · 最大回撤 ${float(stats['max_drawdown_usd']):,.2f}",
    ]


def equity_curve(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=["settled_at", "pnl_usd", "cumulative_pnl_usd"])
    curve = (
        frame.groupby("settled_at", as_index=False)["pnl_usd"]
        .sum()
        .sort_values("settled_at")
    )
    curve["cumulative_pnl_usd"] = curve["pnl_usd"].cumsum()
    return curve


def daily_pnl(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=["utc_day", "pnl_usd"])
    daily = frame.assign(utc_day=frame["settled_at"].dt.strftime("%Y-%m-%d"))
    return daily.groupby("utc_day", as_index=False)["pnl_usd"].sum().sort_values("utc_day")
