"""Read-only market candles and strategy decision events for the console."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Literal

import pandas as pd

from predict.reactive_console.stats import _columns, _connect_readonly, _optional

Mode = Literal["paper", "live"]
PRICE_COLUMNS = ["ts", "spot_now", "p_model", "p_mm", "market_mid"]
DECISION_COLUMNS = ["ts", "category", "event", "side", "detail", "order_price"]


def empty_prices() -> pd.DataFrame:
    return pd.DataFrame(columns=PRICE_COLUMNS)


def empty_decisions() -> pd.DataFrame:
    return pd.DataFrame(columns=DECISION_COLUMNS)


def _open(path: Path) -> sqlite3.Connection | None:
    return _connect_readonly(path) if path.is_file() else None


def load_market_windows(
    path: Path, symbol: str, horizon_min: int, *, limit: int = 40
) -> pd.DataFrame:
    """Return recent windows, preferring the high-frequency decision tape."""
    con = _open(path)
    if con is None:
        return pd.DataFrame(columns=["slug", "start_ts", "end_ts", "ticks"])
    try:
        for table in ("decision_tape", "market_ticks"):
            if not _columns(con, table):
                continue
            frame = pd.read_sql_query(
                f"SELECT slug, MIN(ts) AS start_ts, MAX(ts) AS end_ts, COUNT(*) AS ticks "
                f"FROM {table} WHERE symbol=? AND horizon_min=? "
                "GROUP BY slug ORDER BY end_ts DESC LIMIT ?",
                con,
                params=(symbol, int(horizon_min), int(limit)),
            )
            if not frame.empty:
                return frame
    except (sqlite3.Error, pd.errors.DatabaseError):
        return pd.DataFrame(columns=["slug", "start_ts", "end_ts", "ticks"])
    finally:
        con.close()
    return pd.DataFrame(columns=["slug", "start_ts", "end_ts", "ticks"])


def load_price_series(path: Path, slug: str) -> pd.DataFrame:
    con = _open(path)
    if con is None:
        return empty_prices()
    try:
        if _columns(con, "decision_tape"):
            frame = pd.read_sql_query(
                "SELECT ts, spot_now, p_model, p_mm, (yes_bid+yes_ask)/2 AS market_mid "
                "FROM decision_tape WHERE slug=? ORDER BY ts",
                con,
                params=(slug,),
            )
        else:
            frame = empty_prices()
        if frame.empty and _columns(con, "market_ticks"):
            frame = pd.read_sql_query(
                "SELECT ts, spot_now, p_model, p_mm, mid_yes AS market_mid "
                "FROM market_ticks WHERE slug=? ORDER BY ts",
                con,
                params=(slug,),
            )
    except (sqlite3.Error, pd.errors.DatabaseError):
        return empty_prices()
    finally:
        con.close()
    if frame.empty:
        return empty_prices()
    frame["time"] = pd.to_datetime(frame["ts"], unit="s", utc=True)
    return frame.dropna(subset=["ts", "spot_now"]).reset_index(drop=True)


def resample_candles(frame: pd.DataFrame, rule: str) -> pd.DataFrame:
    columns = ["time", "open", "high", "low", "close", "ticks", "direction"]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    candles = (
        frame.set_index("time")["spot_now"]
        .resample(rule, label="left", closed="left")
        .ohlc()
        .dropna()
    )
    counts = frame.set_index("time")["spot_now"].resample(rule).count()
    candles["ticks"] = counts.reindex(candles.index).fillna(0).astype(int)
    candles["direction"] = (candles["close"] >= candles["open"]).map(
        {True: "上涨", False: "下跌"}
    )
    return candles.reset_index()[columns]


def _query(con: sqlite3.Connection, sql: str, params: tuple) -> pd.DataFrame:
    return pd.read_sql_query(sql, con, params=params)


def _paper_decisions(
    con: sqlite3.Connection, strategy: str, slug: str, kind: str
) -> list[pd.DataFrame]:
    frames: list[pd.DataFrame] = []
    identity = "COALESCE(NULLIF(strategy_name, ''), LOWER(symbol) || '-' || horizon_min || 'm')"
    if _columns(con, "taker_trades"):
        cols = _columns(con, "taker_trades")
        strategy_expr = (
            identity
            if "strategy_name" in cols
            else "LOWER(symbol) || '-' || horizon_min || 'm'"
        )
        fields = ("fill_px_1200ms", "ask_t0", "ev_t0", "side", "exit_ts", "exit_reason")
        select = ", ".join(
            ["trigger_ts", *(f"{_optional(cols, field)} AS {field}" for field in fields)]
        )
        raw = _query(
            con,
            f"SELECT {select} FROM taker_trades "
            f"WHERE slug=? AND {strategy_expr}=? ORDER BY trigger_ts",
            (slug, strategy),
        )
        for row in raw.to_dict("records"):
            price = row.get("fill_px_1200ms")
            if not pd.notna(price):
                price = row.get("ask_t0")
            price_text = f"{float(price):.3f}" if pd.notna(price) else "—"
            ev = row.get("ev_t0")
            ev_text = f"{float(ev):+.3f}" if pd.notna(ev) else "—"
            frames.append(pd.DataFrame([{
                "ts": row["trigger_ts"], "category": "Taker", "event": "Taker 信号",
                "side": row["side"], "order_price": price,
                "detail": f"价格 {price_text} · EV {ev_text}",
            }]))
            if pd.notna(row.get("exit_ts")):
                reason = row.get("exit_reason")
                frames.append(pd.DataFrame([{
                    "ts": row["exit_ts"], "category": "其他", "event": "退出",
                    "side": row["side"], "order_price": None,
                    "detail": str(reason) if pd.notna(reason) else "DynExit",
                }]))
    if _columns(con, "maker_orders"):
        cols = _columns(con, "maker_orders")
        strategy_expr = (
            identity
            if "strategy_name" in cols
            else "LOWER(symbol) || '-' || horizon_min || 'm'"
        )
        fields = ("done_ts", "status", "limit_px", "notional_usd", "side")
        select = ", ".join(
            ["post_ts", *(f"{_optional(cols, field)} AS {field}" for field in fields)]
        )
        raw = _query(
            con,
            f"SELECT {select} FROM maker_orders "
            f"WHERE slug=? AND {strategy_expr}=? ORDER BY post_ts",
            (slug, strategy),
        )
        for row in raw.to_dict("records"):
            limit = row.get("limit_px")
            notional = row.get("notional_usd")
            limit_text = f"{float(limit):.3f}" if pd.notna(limit) else "—"
            notional_text = f"${float(notional):.2f}" if pd.notna(notional) else "—"
            frames.append(pd.DataFrame([{
                "ts": row["post_ts"], "category": "Maker", "event": "Maker 挂单",
                "side": row["side"], "order_price": limit,
                "detail": f"限价 {limit_text} · {notional_text}",
            }]))
            if row["status"] == "FILLED" and pd.notna(row.get("done_ts")):
                frames.append(pd.DataFrame([{
                    "ts": row["done_ts"], "category": "Maker", "event": "Maker 成交",
                    "side": row["side"], "order_price": limit,
                    "detail": f"成交价 {limit_text}",
                }]))
    if _columns(con, "strategy_fills"):
        raw = _query(
            con,
            "SELECT ts, role, tag, side, price, shares, usdc_cost FROM strategy_fills "
            "WHERE slug=? AND strategy_name=? ORDER BY ts",
            (slug, strategy),
        )
        for row in raw.to_dict("records"):
            role = str(row["role"]).title()
            frames.append(pd.DataFrame([{
                "ts": row["ts"], "category": role if role in {"Taker", "Maker"} else "其他",
                "event": f"{role} 成交", "side": row["side"], "order_price": row["price"],
                "detail": (
                    f"{row['tag']} · {float(row['shares']):.2f} 份 · "
                    f"${float(row['usdc_cost']):.2f}"
                ),
            }]))
    if _columns(con, "strategy_shadow_events"):
        raw = _query(
            con,
            "SELECT ts, event_type, side, value, detail FROM strategy_shadow_events "
            "WHERE slug=? AND strategy_name=? ORDER BY ts",
            (slug, strategy),
        )
        for row in raw.to_dict("records"):
            frames.append(pd.DataFrame([{
                "ts": row["ts"], "category": "其他", "event": row["event_type"],
                "side": row.get("side") or "", "order_price": row.get("value"),
                "detail": str(row.get("detail") or ""),
            }]))
    if kind != "almach" and _columns(con, "window_forecasts") and not frames:
        raw = _query(
            con,
            "SELECT recorded_ts, pred_side, block_reason, p_model, ev FROM window_forecasts "
            "WHERE slug=? AND traded=0 ORDER BY recorded_ts DESC LIMIT 1",
            (slug,),
        )
        for row in raw.to_dict("records"):
            frames.append(pd.DataFrame([{
                "ts": row["recorded_ts"], "category": "跳过", "event": "未入场",
                "side": row["pred_side"], "order_price": None,
                "detail": str(row.get("block_reason") or "无交易信号"),
            }]))
    return frames


def _live_decisions(con: sqlite3.Connection, strategy: str, slug: str) -> list[pd.DataFrame]:
    frames: list[pd.DataFrame] = []
    if _columns(con, "strategy_live_fills"):
        raw = _query(
            con,
            "SELECT ts, role, tag, side, price, shares, usdc_cost FROM strategy_live_fills "
            "WHERE slug=? AND strategy_name=? ORDER BY ts",
            (slug, strategy),
        )
        for row in raw.to_dict("records"):
            role = str(row["role"]).title()
            frames.append(pd.DataFrame([{
                "ts": row["ts"], "category": role if role in {"Taker", "Maker"} else "其他",
                "event": f"实盘 {role} 成交", "side": row["side"], "order_price": row["price"],
                "detail": (
                    f"{row['tag']} · {float(row['shares']):.2f} 份 · "
                    f"${float(row['usdc_cost']):.2f}"
                ),
            }]))
    if _columns(con, "live_orders"):
        raw = _query(
            con,
            "SELECT created_at, status, side, avg_fill_price, requested_usdc, "
            "start_epoch, end_epoch, symbol FROM live_orders WHERE slug=?",
            (slug,),
        )
        expected = f"{str(strategy).split('-')[0]}-"
        for row in raw.to_dict("records"):
            horizon = int((row["end_epoch"] - row["start_epoch"]) / 60)
            inferred = f"{str(row['symbol']).lower()}-{horizon}m"
            if inferred != strategy and not str(strategy).startswith(expected):
                continue
            parsed = pd.to_datetime(row["created_at"], utc=True, errors="coerce")
            if pd.isna(parsed):
                continue
            frames.append(pd.DataFrame([{
                "ts": parsed.timestamp(), "category": "Taker", "event": "实盘 Taker 订单",
                "side": row["side"], "order_price": row.get("avg_fill_price"),
                "detail": f"{row['status']} · 请求 ${float(row['requested_usdc']):.2f}",
            }]))
    return frames


def load_decisions(
    path: Path, mode: Mode, strategy: str, kind: str, slug: str
) -> tuple[pd.DataFrame, list[str]]:
    con = _open(path)
    if con is None:
        return empty_decisions(), [f"账本不存在：{path}"]
    try:
        frames = (
            _paper_decisions(con, strategy, slug, kind)
            if mode == "paper"
            else _live_decisions(con, strategy, slug)
        )
    except (sqlite3.Error, pd.errors.DatabaseError) as exc:
        return empty_decisions(), [f"读取决策事件失败：{exc}"]
    finally:
        con.close()
    if not frames:
        return empty_decisions(), []
    result = pd.concat(frames, ignore_index=True)
    result["ts"] = pd.to_numeric(result["ts"], errors="coerce")
    result = result.dropna(subset=["ts"]).sort_values("ts")
    result["time"] = pd.to_datetime(result["ts"], unit="s", utc=True)
    return result[DECISION_COLUMNS + ["time"]].reset_index(drop=True), []


def _log_row(
    ts: float, slug: str, category: str, event: str, side: object,
    price: object, detail: str,
) -> dict:
    return {
        "ts": float(ts), "slug": str(slug), "category": category, "event": event,
        "side": str(side) if side is not None and pd.notna(side) else "",
        "price": None if price is None or pd.isna(price) else float(price),
        "detail": detail,
    }


def _paper_log(con: sqlite3.Connection, strategy: str, kind: str, limit: int) -> list[dict]:
    rows: list[dict] = []
    identity = "COALESCE(NULLIF(strategy_name, ''), LOWER(symbol) || '-' || horizon_min || 'm')"
    if _columns(con, "taker_trades"):
        cols = _columns(con, "taker_trades")
        expr = (
            identity
            if "strategy_name" in cols
            else "LOWER(symbol) || '-' || horizon_min || 'm'"
        )
        raw = _query(
            con,
            f"SELECT slug, trigger_ts, {_optional(cols, 'exit_ts')} AS exit_ts, "
            f"{_optional(cols, 'fill_px_1200ms')} AS fill_px, "
            f"{_optional(cols, 'ask_t0')} AS ask, {_optional(cols, 'ev_t0')} AS ev, "
            f"{_optional(cols, 'side')} AS side, "
            f"{_optional(cols, 'exit_reason')} AS exit_reason FROM taker_trades "
            f"WHERE {expr}=? ORDER BY trigger_ts DESC LIMIT ?",
            (strategy, limit),
        )
        for row in raw.to_dict("records"):
            price = row.get("fill_px")
            if not pd.notna(price):
                price = row.get("ask")
            price_text = f"{float(price):.3f}" if pd.notna(price) else "—"
            ev = row.get("ev")
            ev_text = f"{float(ev):+.3f}" if pd.notna(ev) else "—"
            rows.append(_log_row(
                row["trigger_ts"], row["slug"], "Taker", "Taker 信号", row["side"],
                price, f"价格 {price_text} · EV {ev_text}",
            ))
            if pd.notna(row.get("exit_ts")):
                reason = row.get("exit_reason")
                rows.append(_log_row(
                    row["exit_ts"], row["slug"], "其他", "退出", row["side"], None,
                    str(reason) if pd.notna(reason) else "DynExit",
                ))
    if _columns(con, "maker_orders"):
        cols = _columns(con, "maker_orders")
        expr = (
            identity
            if "strategy_name" in cols
            else "LOWER(symbol) || '-' || horizon_min || 'm'"
        )
        raw = _query(
            con,
            f"SELECT slug, post_ts, {_optional(cols, 'done_ts')} AS done_ts, "
            f"{_optional(cols, 'status')} AS status, "
            f"{_optional(cols, 'limit_px')} AS limit_px, "
            f"{_optional(cols, 'notional_usd')} AS notional_usd, "
            f"{_optional(cols, 'side')} AS side FROM maker_orders "
            f"WHERE {expr}=? ORDER BY post_ts DESC LIMIT ?",
            (strategy, limit),
        )
        for row in raw.to_dict("records"):
            limit_px = row.get("limit_px")
            notional = row.get("notional_usd")
            limit_text = f"{float(limit_px):.3f}" if pd.notna(limit_px) else "—"
            notional_text = f"${float(notional):.2f}" if pd.notna(notional) else "—"
            rows.append(_log_row(
                row["post_ts"], row["slug"], "Maker", "Maker 挂单", row["side"],
                limit_px, f"限价 {limit_text} · {notional_text}",
            ))
            if row["status"] == "FILLED" and pd.notna(row.get("done_ts")):
                rows.append(_log_row(
                    row["done_ts"], row["slug"], "Maker", "Maker 成交", row["side"],
                    limit_px, f"成交价 {limit_text}",
                ))
    if _columns(con, "strategy_fills"):
        raw = _query(
            con,
            "SELECT slug, ts, role, tag, side, price, shares, usdc_cost "
            "FROM strategy_fills WHERE strategy_name=? ORDER BY ts DESC LIMIT ?",
            (strategy, limit),
        )
        for row in raw.to_dict("records"):
            role = str(row["role"]).title()
            rows.append(_log_row(
                row["ts"], row["slug"], role if role in {"Taker", "Maker"} else "其他",
                f"{role} 成交", row["side"], row["price"],
                f"{row['tag']} · {float(row['shares']):.2f} 份 · "
                f"${float(row['usdc_cost']):.2f}",
            ))
    if _columns(con, "strategy_shadow_events"):
        raw = _query(
            con,
            "SELECT slug, ts, event_type, side, value, detail FROM strategy_shadow_events "
            "WHERE strategy_name=? ORDER BY ts DESC LIMIT ?",
            (strategy, limit),
        )
        for row in raw.to_dict("records"):
            rows.append(_log_row(
                row["ts"], row["slug"], "其他", str(row["event_type"]), row.get("side"),
                row.get("value"), str(row.get("detail") or ""),
            ))
    if kind != "almach" and _columns(con, "window_forecasts"):
        parts = str(strategy).split("-")
        clauses = "traded=0 AND slug LIKE ?"
        params: list = [f"{parts[0].lower()}-%"]
        if len(parts) > 1 and parts[1].endswith("m"):
            clauses += " AND slug LIKE ?"
            params.append(f"%-{parts[1]}-%")
        raw = _query(
            con,
            f"SELECT slug, recorded_ts, pred_side, block_reason FROM window_forecasts "
            f"WHERE {clauses} ORDER BY recorded_ts DESC LIMIT ?",
            (*params, limit),
        )
        for row in raw.to_dict("records"):
            rows.append(_log_row(
                row["recorded_ts"], row["slug"], "跳过", "未入场", row.get("pred_side"),
                None, str(row.get("block_reason") or "无交易信号"),
            ))
    return rows


def _live_log(con: sqlite3.Connection, strategy: str, limit: int) -> list[dict]:
    rows: list[dict] = []
    if _columns(con, "strategy_live_fills"):
        raw = _query(
            con,
            "SELECT slug, ts, role, tag, side, price, shares, usdc_cost "
            "FROM strategy_live_fills WHERE strategy_name=? ORDER BY ts DESC LIMIT ?",
            (strategy, limit),
        )
        for row in raw.to_dict("records"):
            role = str(row["role"]).title()
            rows.append(_log_row(
                row["ts"], row["slug"], role if role in {"Taker", "Maker"} else "其他",
                f"实盘 {role} 成交", row["side"], row["price"],
                f"{row['tag']} · {float(row['shares']):.2f} 份 · "
                f"${float(row['usdc_cost']):.2f}",
            ))
    if _columns(con, "live_orders"):
        raw = _query(
            con,
            "SELECT slug, created_at, status, side, avg_fill_price, requested_usdc, "
            "start_epoch, end_epoch, symbol FROM live_orders "
            "ORDER BY created_at DESC LIMIT ?",
            (max(limit * 3, 200),),
        )
        expected = f"{str(strategy).split('-')[0]}-"
        for row in raw.to_dict("records"):
            horizon = int((row["end_epoch"] - row["start_epoch"]) / 60)
            inferred = f"{str(row['symbol']).lower()}-{horizon}m"
            if inferred != strategy and not str(strategy).startswith(expected):
                continue
            parsed = pd.to_datetime(row["created_at"], utc=True, errors="coerce")
            if pd.isna(parsed):
                continue
            rows.append(_log_row(
                parsed.timestamp(), row["slug"], "Taker", "实盘 Taker 订单",
                row["side"], row.get("avg_fill_price"),
                f"{row['status']} · 请求 ${float(row['requested_usdc']):.2f}",
            ))
    return rows


def load_strategy_log(
    path: Path, mode: Mode, strategy: str, kind: str, *, limit: int = 100
) -> tuple[list[dict], list[str]]:
    """Return the most recent cross-window decision/trade events for one strategy."""
    con = _open(path)
    if con is None:
        return [], [f"账本不存在：{path}"]
    try:
        rows = (
            _paper_log(con, strategy, kind, limit)
            if mode == "paper"
            else _live_log(con, strategy, limit)
        )
    except (sqlite3.Error, pd.errors.DatabaseError) as exc:
        return [], [f"读取策略日志失败：{exc}"]
    finally:
        con.close()
    rows.sort(key=lambda row: row["ts"], reverse=True)
    return rows[:limit], []


def attach_spot_prices(decisions: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    if decisions.empty or prices.empty:
        return decisions.assign(spot_now=pd.Series(dtype=float))
    left = decisions.sort_values("ts").copy()
    right = prices[["ts", "spot_now"]].sort_values("ts")
    merged = pd.merge_asof(left, right, on="ts", direction="nearest", tolerance=15.0)
    return merged
