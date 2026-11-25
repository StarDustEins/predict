"""趋势判断与交易输出之间的统一协议。"""

from __future__ import annotations

from dataclasses import dataclass

from .base import Side, Signal


@dataclass(frozen=True, slots=True)
class TrendDecision:
    """趋势模型的输出，不包含成交价格和仓位执行细节。"""

    side: Side
    probability: float
    confidence: float
    reason: str = ""
    size: float = 1.0


def trend_to_signal(trend: TrendDecision) -> Signal:
    """把趋势判断转换为统一交易信号。"""
    return Signal(
        side=trend.side,
        prob=round(trend.probability, 4),
        size=trend.size,
        confidence=round(trend.confidence, 4),
        reason=trend.reason,
    )
