"""只用 OHLC 的价格行为策略：多周期关键均线 + 插针反向预测。

第一性原理约定：
- 均线只是潜在支撑/压力，不单独构成入场信号。
- 长下影线表示低价被拒绝，长上影线表示高价被拒绝；必须同时满足
  小实体、主导影线足够长、反向影线较短和收盘位置确认。
- 看涨插针至少在一个周期的均线上完成支撑回踩才预测下一根 5m 上涨；
  看跌插针至少在一个周期的均线上完成压力顶撞才预测下一根 5m 下跌。
- 所有周期只使用决策时已经收盘的 K 线。高周期未收盘 K 线绝不参与计算。
- 方向是规则判断，不是经过校准的概率；本模块不连接下单或实盘执行。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

TIMEFRAME_MINUTES: dict[str, int] = {"5m": 5, "15m": 15, "30m": 30, "1h": 60}
DEFAULT_MA_PERIODS: tuple[int, ...] = (30, 99, 220)
OHLC_COLUMNS = ("open", "high", "low", "close")
Direction = Literal["UP", "DOWN"]


@dataclass(frozen=True, slots=True)
class PriceActionConfig:
    """少量、可解释的形态参数；比例均相对当根完整振幅。"""

    ma_periods: tuple[int, ...] = DEFAULT_MA_PERIODS
    max_body_ratio: float = 0.30
    min_dominant_wick_ratio: float = 0.50
    min_wick_to_body: float = 2.0
    max_opposite_wick_ratio: float = 0.25
    close_location_threshold: float = 0.60
    touch_tolerance_of_range: float = 0.10
    min_timeframes: int = 1

    def __post_init__(self) -> None:
        if not self.ma_periods or any(int(period) <= 0 for period in self.ma_periods):
            raise ValueError("ma_periods 必须是非空正整数序列")
        if len(set(self.ma_periods)) != len(self.ma_periods):
            raise ValueError("ma_periods 不能重复")
        for name in (
            "max_body_ratio",
            "min_dominant_wick_ratio",
            "max_opposite_wick_ratio",
            "close_location_threshold",
            "touch_tolerance_of_range",
        ):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} 必须在 [0, 1] 内")
        if self.max_body_ratio <= 0.0 or self.min_dominant_wick_ratio <= 0.0:
            raise ValueError("实体和主导影线阈值必须大于 0")
        if self.min_wick_to_body <= 0.0:
            raise ValueError("min_wick_to_body 必须大于 0")
        if not 0.5 <= self.close_location_threshold <= 1.0:
            raise ValueError("close_location_threshold 必须在 [0.5, 1] 内")
        if not 0 <= self.min_timeframes <= len(TIMEFRAME_MINUTES):
            raise ValueError("min_timeframes 必须在 0 到 4 之间")


@dataclass(frozen=True, slots=True)
class MAConfluence:
    timeframe: str
    period: int
    value: float
    kind: Literal["support_retest", "resistance_rejection"]


@dataclass(frozen=True, slots=True)
class PriceActionSignal:
    decision_time: pd.Timestamp
    target_start: pd.Timestamp
    direction: Direction
    pattern: Literal["hammer", "shooting_star"]
    confluences: tuple[MAConfluence, ...]
    reason: str

    @property
    def score(self) -> int:
        """分数只是发生共振的周期数，不代表概率或仓位建议。"""
        return len(self.confluences)


def _normalize_ohlc(raw: pd.DataFrame) -> pd.DataFrame:
    required = {"open_time", *OHLC_COLUMNS}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"缺少 K 线字段: {', '.join(sorted(missing))}")
    frame = raw.loc[:, ["open_time", *OHLC_COLUMNS]].copy()
    frame["open_time"] = pd.to_datetime(frame["open_time"], utc=True)
    for column in OHLC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna().drop_duplicates("open_time", keep="last")
    frame = frame.sort_values("open_time").set_index("open_time")
    if frame.empty:
        return frame
    if (frame <= 0.0).any().any():
        raise ValueError("OHLC 价格必须为正数")
    invalid = (frame["high"] < frame[["open", "close"]].max(axis=1)) | (
        frame["low"] > frame[["open", "close"]].min(axis=1)
    )
    invalid |= frame["high"] < frame["low"]
    if invalid.any():
        raise ValueError("OHLC 存在 high/low 与开收盘不一致的记录")
    return frame


def resample_ohlc(raw_1m: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """将完整 1m K 线聚合为原生周期；缺分钟的周期标为无效，绝不当作完整 K 线。"""
    if timeframe not in TIMEFRAME_MINUTES:
        raise ValueError(f"未知周期 {timeframe!r}，可选: {', '.join(TIMEFRAME_MINUTES)}")
    minutes = TIMEFRAME_MINUTES[timeframe]
    bars = _normalize_ohlc(raw_1m)
    grouped = bars.resample(f"{minutes}min", closed="left", label="left", origin="epoch")
    result = grouped.agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    )
    result["bar_count"] = grouped["close"].count()
    result["valid"] = result["bar_count"].eq(minutes)
    result.loc[~result["valid"], list(OHLC_COLUMNS)] = np.nan
    result["close_time"] = result.index + pd.Timedelta(minutes=minutes)
    result.index.name = "open_time"
    return result


def add_candlestick_features(frame: pd.DataFrame) -> pd.DataFrame:
    """计算实体、上下影线、收盘位置及双向插针标记。"""
    out = frame.copy()
    open_ = out["open"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    close = out["close"].astype(float)
    range_ = high - low
    safe_range = range_.where(range_ > 0.0)
    body = (close - open_).abs()
    upper = high - pd.concat([open_, close], axis=1).max(axis=1)
    lower = pd.concat([open_, close], axis=1).min(axis=1) - low

    out["range"] = range_
    out["body"] = body
    out["upper_wick"] = upper
    out["lower_wick"] = lower
    out["body_ratio"] = (body / safe_range).fillna(0.0)
    out["upper_wick_ratio"] = (upper / safe_range).fillna(0.0)
    out["lower_wick_ratio"] = (lower / safe_range).fillna(0.0)
    out["close_location"] = ((close - low) / safe_range).fillna(0.5)
    return out


def _add_pin_flags(frame: pd.DataFrame, config: PriceActionConfig) -> pd.DataFrame:
    out = frame
    common = (
        out["valid"]
        & out["range"].gt(0.0)
        & out["body_ratio"].le(config.max_body_ratio)
    )
    bullish = (
        common
        & out["lower_wick_ratio"].ge(config.min_dominant_wick_ratio)
        & out["lower_wick"].ge(out["body"] * config.min_wick_to_body)
        & out["upper_wick_ratio"].le(config.max_opposite_wick_ratio)
        & out["close_location"].ge(config.close_location_threshold)
    )
    bearish = (
        common
        & out["upper_wick_ratio"].ge(config.min_dominant_wick_ratio)
        & out["upper_wick"].ge(out["body"] * config.min_wick_to_body)
        & out["lower_wick_ratio"].le(config.max_opposite_wick_ratio)
        & out["close_location"].le(1.0 - config.close_location_threshold)
    )
    out["bullish_pin"] = bullish.fillna(False)
    out["bearish_pin"] = bearish.fillna(False)
    return out


def build_price_action_frame(
    raw_1m: pd.DataFrame,
    config: PriceActionConfig | None = None,
) -> pd.DataFrame:
    """构建每个 5m 收盘时刻可知的形态、12 条均线和下一根 5m 结算字段。

    ``available_15m`` 等列记录该高周期均线实际对应的收盘时刻，便于审计无未来函数。
    下一根方向定义为下一根完整 5m 的 ``close > open`` 为 UP，反之为 DOWN；平盘不结算。
    """
    config = config or PriceActionConfig()
    base = resample_ohlc(raw_1m, "5m")
    for period in config.ma_periods:
        base[f"ma{period}"] = base["close"].rolling(period, min_periods=period).mean()
    base = base.rename(columns={f"ma{p}": f"ma{p}_5m" for p in config.ma_periods})
    base["available_5m"] = base["close_time"]
    base["decision_time"] = base.index + pd.Timedelta(minutes=5)
    base["open_time"] = base.index

    merged = base.reset_index(drop=True).sort_values("decision_time")
    for timeframe in ("15m", "30m", "1h"):
        native = resample_ohlc(raw_1m, timeframe)
        columns = []
        for period in config.ma_periods:
            source = f"ma{period}"
            target = f"{source}_{timeframe}"
            native[target] = native["close"].rolling(period, min_periods=period).mean()
            columns.append(target)
        available = f"available_{timeframe}"
        right = native[["close_time", *columns]].rename(columns={"close_time": available})
        right = right.reset_index(drop=True).sort_values(available)
        merged = pd.merge_asof(
            merged,
            right,
            left_on="decision_time",
            right_on=available,
            direction="backward",
            allow_exact_matches=True,
        )

    merged = merged.set_index("open_time", drop=False).sort_index()
    merged.index = pd.DatetimeIndex(merged.index, name="open_time")
    merged = add_candlestick_features(merged)
    merged = _add_pin_flags(merged, config)

    next_open_time = merged["open_time"].shift(-1)
    merged["next_open"] = merged["open"].shift(-1)
    merged["next_close"] = merged["close"].shift(-1)
    merged["next_valid"] = (
        merged["valid"].shift(-1).eq(True) & next_open_time.eq(merged["decision_time"])
    ).fillna(False)
    merged["next_return"] = merged["next_close"] / merged["next_open"] - 1.0
    merged["next_direction"] = np.select(
        [merged["next_return"].gt(0.0), merged["next_return"].lt(0.0)],
        ["UP", "DOWN"],
        default="",
    )
    merged.loc[~merged["next_valid"], ["next_return"]] = np.nan
    merged.loc[~merged["next_valid"], ["next_direction"]] = ""
    return merged


def signal_from_row(
    row: pd.Series,
    config: PriceActionConfig | None = None,
) -> PriceActionSignal | None:
    """从一根已收盘 5m 及其可见均线产生信号；无共振时返回 None。"""
    config = config or PriceActionConfig()
    if not bool(row.get("valid", False)):
        return None
    bullish = bool(row.get("bullish_pin", False))
    bearish = bool(row.get("bearish_pin", False))
    if bullish == bearish:
        return None

    direction: Direction = "UP" if bullish else "DOWN"
    pattern: Literal["hammer", "shooting_star"] = "hammer" if bullish else "shooting_star"
    tolerance = float(row["range"]) * config.touch_tolerance_of_range
    open_, high, low, close = (float(row[key]) for key in OHLC_COLUMNS)
    confluences: list[MAConfluence] = []

    for timeframe in TIMEFRAME_MINUTES:
        matches: list[MAConfluence] = []
        for period in config.ma_periods:
            value = float(row.get(f"ma{period}_{timeframe}", np.nan))
            if not np.isfinite(value):
                continue
            if bullish:
                # 从均线上方回落，下影触及均线，且收盘重新站回均线上方。
                matched = (
                    open_ >= value - tolerance
                    and low <= value + tolerance
                    and close > value
                )
                kind: Literal["support_retest", "resistance_rejection"] = "support_retest"
            else:
                # 从均线下方反弹，上影触及均线，且收盘重新落到均线下方。
                matched = (
                    open_ <= value + tolerance
                    and high >= value - tolerance
                    and close < value
                )
                kind = "resistance_rejection"
            if matched:
                matches.append(
                    MAConfluence(
                        timeframe=timeframe,
                        period=period,
                        value=value,
                        kind=kind,
                    )
                )
        if matches:
            # 同周期多条均线只算一次共振，保留离插针极值最近的一条。
            extreme = low if bullish else high
            confluences.append(min(matches, key=lambda item: abs(item.value - extreme)))

    if len(confluences) < config.min_timeframes:
        return None
    if direction == "UP":
        details = "、".join(
            f"{item.timeframe} MA{item.period} 支撑回踩" for item in confluences
        )
        reason = f"长下影插针，低价被拒绝；{details}，预测下一根 5m 反向上涨"
    else:
        details = "、".join(
            f"{item.timeframe} MA{item.period} 压力顶撞" for item in confluences
        )
        reason = f"长上影插针，高价被拒绝；{details}，预测下一根 5m 反向下跌"
    decision_time = pd.Timestamp(row["decision_time"])
    return PriceActionSignal(
        decision_time=decision_time,
        target_start=decision_time,
        direction=direction,
        pattern=pattern,
        confluences=tuple(confluences),
        reason=reason,
    )


class PriceActionNext5Strategy:
    """无训练、无盘口、无额外指标的下一根 5m 纯价格行为策略。"""

    name = "price-action-next5"

    def __init__(self, config: PriceActionConfig | None = None) -> None:
        self.config = config or PriceActionConfig()

    def frame(self, raw_1m: pd.DataFrame) -> pd.DataFrame:
        return build_price_action_frame(raw_1m, self.config)

    def latest(self, raw_1m: pd.DataFrame) -> tuple[pd.Series, PriceActionSignal | None]:
        frame = self.frame(raw_1m)
        valid = frame[frame["valid"]]
        if valid.empty:
            raise ValueError("没有完整的 5m K 线")
        row = valid.iloc[-1]
        return row, signal_from_row(row, self.config)

    def signals(self, raw_1m: pd.DataFrame) -> list[PriceActionSignal]:
        frame = self.frame(raw_1m)
        candidates = frame[frame["bullish_pin"] | frame["bearish_pin"]]
        signals = []
        for _, row in candidates.iterrows():
            signal = signal_from_row(row, self.config)
            if signal is not None:
                signals.append(signal)
        return signals
