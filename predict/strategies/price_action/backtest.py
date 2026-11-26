"""纯价格行为策略的方向回测；只统计预测命中率，不把命中率冒充交易收益。"""

from __future__ import annotations

import math
from dataclasses import asdict

import numpy as np
import pandas as pd

from .strategy import PriceActionNext5Strategy, PriceActionSignal, signal_from_row


def _utc(value: str | pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def _wilson_interval(wins: int, total: int) -> tuple[float, float] | None:
    if total == 0:
        return None
    z = 1.959963984540054
    rate = wins / total
    denominator = 1.0 + z * z / total
    center = (rate + z * z / (2.0 * total)) / denominator
    half = z * math.sqrt(rate * (1.0 - rate) / total + z * z / (4.0 * total**2))
    half /= denominator
    return max(0.0, center - half), min(1.0, center + half)


def _rate(wins: int, total: int) -> float | None:
    return round(wins / total, 6) if total else None


def _signal_record(
    signal: PriceActionSignal,
    row: pd.Series,
) -> dict[str, object]:
    won = signal.direction == row["next_direction"]
    signed_return = float(row["next_return"])
    if signal.direction == "DOWN":
        signed_return = -signed_return
    dominant_ratio = (
        float(row["lower_wick_ratio"])
        if signal.direction == "UP"
        else float(row["upper_wick_ratio"])
    )
    dominant_wick = (
        float(row["lower_wick"]) if signal.direction == "UP" else float(row["upper_wick"])
    )
    body = float(row["body"])
    return {
        "decision_time": signal.decision_time,
        "target_start": signal.target_start,
        "direction": signal.direction,
        "pattern": signal.pattern,
        "confluence_count": signal.score,
        "confluences": ";".join(
            f"{item.timeframe}:MA{item.period}:{item.kind}" for item in signal.confluences
        ),
        "body_ratio": float(row["body_ratio"]),
        "dominant_wick_ratio": dominant_ratio,
        "wick_to_body": dominant_wick / body if body > 0.0 else np.inf,
        "next_open": float(row["next_open"]),
        "next_close": float(row["next_close"]),
        "next_return": float(row["next_return"]),
        "next_direction": row["next_direction"],
        "won": won,
        "signed_return": signed_return,
        "reason": signal.reason,
    }


def backtest_price_action(
    raw_1m: pd.DataFrame,
    strategy: PriceActionNext5Strategy | None = None,
    *,
    days: int = 30,
    since: str | pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """按时间顺序评估下一根 5m 反向预测，不训练参数、不使用未来数据。

    ``pin_*`` 是所有合格插针的无均线过滤基线；正式信号的 ``hit_rate`` 可与其比较，
    从而直接检验“均线顶撞/回踩是否有增量”，而不是先假设它一定有效。
    """
    strategy = strategy or PriceActionNext5Strategy()
    if days <= 0 and since is None:
        raise ValueError("days 必须大于 0，或显式提供 since")
    frame = strategy.frame(raw_1m)
    settled = frame[
        frame["valid"] & frame["next_valid"] & frame["next_direction"].ne("")
    ]
    if settled.empty:
        raise ValueError("没有可用于下一根 5m 结算的连续完整 K 线")
    cutoff = (
        _utc(since)
        if since is not None
        else settled["decision_time"].max() - pd.Timedelta(days=days)
    )
    scope = settled[settled["decision_time"] >= cutoff]
    if scope.empty:
        raise ValueError("指定区间没有可结算样本")

    pin_scope = scope[scope["bullish_pin"] | scope["bearish_pin"]]
    pin_direction = np.where(pin_scope["bullish_pin"], "UP", "DOWN")
    pin_wins = int((pin_direction == pin_scope["next_direction"].to_numpy()).sum())

    records: list[dict[str, object]] = []
    candidates = scope[scope["bullish_pin"] | scope["bearish_pin"]]
    for _, row in candidates.iterrows():
        signal = signal_from_row(row, strategy.config)
        if signal is not None:
            records.append(_signal_record(signal, row))
    columns = [
        "decision_time",
        "target_start",
        "direction",
        "pattern",
        "confluence_count",
        "confluences",
        "body_ratio",
        "dominant_wick_ratio",
        "wick_to_body",
        "next_open",
        "next_close",
        "next_return",
        "next_direction",
        "won",
        "signed_return",
        "reason",
    ]
    signals = pd.DataFrame.from_records(records, columns=columns)
    wins = int(signals["won"].sum()) if not signals.empty else 0
    count = len(signals)
    interval = _wilson_interval(wins, count)

    by_direction: dict[str, object] = {}
    by_pattern: dict[str, object] = {}
    by_confluence: dict[str, object] = {}
    if not signals.empty:
        for direction, group in signals.groupby("direction"):
            group_wins = int(group["won"].sum())
            by_direction[direction] = {
                "signals": len(group),
                "hit_rate": _rate(group_wins, len(group)),
            }
        for pattern, group in signals.groupby("pattern"):
            group_wins = int(group["won"].sum())
            by_pattern[pattern] = {
                "signals": len(group),
                "hit_rate": _rate(group_wins, len(group)),
            }
        for score, group in signals.groupby("confluence_count"):
            group_wins = int(group["won"].sum())
            by_confluence[str(score)] = {
                "signals": len(group),
                "hit_rate": _rate(group_wins, len(group)),
            }

    pin_hit_rate = _rate(pin_wins, len(pin_scope))
    hit_rate = _rate(wins, count)
    summary: dict[str, object] = {
        "strategy": strategy.name,
        "start": scope["decision_time"].min().isoformat(),
        "end": scope["decision_time"].max().isoformat(),
        "settled_windows": len(scope),
        "pin_bars": len(pin_scope),
        "pin_reversal_hit_rate": pin_hit_rate,
        "signals": count,
        "coverage": round(count / len(scope), 6),
        "wins": wins,
        "hit_rate": hit_rate,
        "hit_rate_minus_pin_baseline": (
            round(hit_rate - pin_hit_rate, 6)
            if hit_rate is not None and pin_hit_rate is not None
            else None
        ),
        "hit_rate_wilson_95": list(interval) if interval is not None else None,
        "avg_signed_next_return_bps": (
            round(float(signals["signed_return"].mean()) * 10_000.0, 6)
            if not signals.empty
            else None
        ),
        "by_direction": by_direction,
        "by_pattern": by_pattern,
        "by_confluence": by_confluence,
        "config": asdict(strategy.config),
        "note": "这里只验证下一根5m方向；未计盘口、费用和成交，不代表可交易收益。",
    }
    return signals, summary
