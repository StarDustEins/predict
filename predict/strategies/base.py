"""策略框架。

新策略：在 ``predict/strategies/<目录>/`` 放一个 :class:`Strategy` 子类
（目录里的 ``__init__.py`` 导出它）。回测 CLI 会自动加载，不用改注册表。

固定入场协议由趋势判断和交易信号两层组成：

- :meth:`Strategy.trend_decide` — 读 :class:`Context`，返回趋势判断或 None
- :meth:`Strategy.decide` — 将趋势判断转换为 :class:`Signal` 或 None
- :meth:`Strategy.reset` — 回测开始前清空状态
- :meth:`Strategy.on_trade_result` — 按时间顺序接收已结算的一笔

需要提前平仓的策略可额外实现 :meth:`Strategy.exit_decide`，不改变入场协议。

类属性 ``name`` / ``decision_offset_min`` / ``entry_mode`` / ``native_horizon`` /
``horizon`` / ``horizons`` 告诉回测引擎何时决策、怎么入场、要不要原生周期特征、
能在哪些窗口上结算。
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

Side = Literal["YES", "NO"]  # YES = 押注窗口内上涨, NO = 押注下跌


def norm_cdf(x: float) -> float:
    """标准正态 CDF（用于公允概率计算）。"""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def remaining_sigma(ctx: Context) -> float:
    """剩余时间的收益噪声估计（1m 波动率 × √剩余分钟数）。"""
    return ctx.vol_1m * math.sqrt(max(ctx.minutes_remaining, 0.5))


def elapsed_fraction(ctx: Context) -> float:
    """窗口已走过的比例。5 分钟窗口上与原先写死的 ``(5 - 剩余) / 5`` 相同。"""
    window = ctx.window_minutes
    if window <= 0:
        return 0.0
    return (window - ctx.minutes_remaining) / window


def fair_up_prob(ctx: Context) -> float:
    """机械公允概率：零漂移假设下窗口收涨的概率。"""
    return norm_cdf(ctx.ret_window / remaining_sigma(ctx))


@dataclass(frozen=True, slots=True)
class Context:
    """决策时点的全部特征（由 features.build_context 构建）。

    所有策略共享同一 Context，保证多版本策略可对比、可回测。
    """

    window_start: datetime      # 观察窗口起点
    decision_time: datetime     # 决策时刻
    minutes_remaining: float    # 距窗口结束的分钟数

    #: 窗口内收益率（窗口开盘价 -> 决策时点最新价）
    ret_window: float
    #: 窗口开始前动量（过去 N 分钟 1m 收益之和）
    pre_momentum_5m: float
    pre_momentum_15m: float
    pre_momentum_30m: float

    #: 1m 收益波动率（近 60 分钟）与过去 24h 中位数的比值（regime 指标）
    vol_1m: float
    vol_median_1m: float
    @property
    def vol_ratio(self) -> float:
        return self.vol_1m / self.vol_median_1m if self.vol_median_1m > 0 else 1.0

    #: 决策时点往前连续同向 1m K 线根数（正=连涨, 负=连跌）
    streak_1m: int
    hour_utc: int
    weekday: int               # 0=周一

    open_price: float           # 窗口开盘价
    last_price: float           # 决策时点最新价

    # ---- 量价特征（predict.indicators 计算，带默认值保持向后兼容）----
    ma_short: float = 0.0        # 短均线值（默认 5 根 1m）
    ma_long: float = 0.0         # 长均线值（默认 20 根 1m）
    ma_trend: int = 0            # 1 多头排列(短>长) / -1 空头 / 0 数据不足
    ma_cross: int = 0            # 最近 3 根内金叉 +1 / 死叉 -1 / 无 0
    px_vs_ma_long: float = 0.0   # 最新价相对长均线的偏离（收益率）
    rel_volume: float = 1.0      # 相对成交量：近 5 根 / 24h 同时长中位数
    taker_buy_ratio: float = 0.5  # 近 5 根主动买入占比（0.5 中性）

    # ---- 原生周期特征（与预测窗口同尺度的K线计算，prepare_features 预计算）----
    nat_mom_3: float = 0.0       # 最近 3 根原生K线动量（15m 窗口=45min，1h=3h）
    nat_mom_8: float = 0.0       # 最近 8 根原生K线动量
    nat_ma_diff: float = 0.0     # 原生K线 MA5 与 MA20 的相对差
    nat_px_vs_ma: float = 0.0    # 价格相对原生 MA20 的偏离
    nat_vol_ratio: float = 1.0   # 原生收益波动率 / 其长期中位数
    nat_rel_volume: float = 1.0  # 原生K线成交量 / 近 20 根中位数
    window_minutes: float = 5.0  # 本次结算窗口长度；默认 5，与旧回测一致

    # ---- 抛物线 SAR（已收盘的原生周期 K 线；未计算时为 0）----
    sar_trend: int = 0           # +1 价格在 SAR 上 / -1 价格在 SAR 下 / 0 还没有
    sar_gap: float = 0.0         # (收盘 - SAR) / 收盘。上涨趋势为正
    sar_af: float = 0.0          # 加速因子，新趋势从 0.02 起，上限 0.20
    sar_age: int = 0             # 当前这段趋势已经走完的 K 线数，翻转当根为 1

    ma_mid: float = 0.0
    ma_mid_deviation: float = 0.0
    ma_mid_slope: float = 0.0

    ema_1h_200: float = 0.0
    rsi_15m: float = 50.0
    stoch_rsi_3m: float = 50.0
    stoch_rsi_3m_prev: float = 50.0


@dataclass(frozen=True, slots=True)
class Signal:
    """策略输出。"""

    side: Side                  # 买入方向
    prob: float                 # 估计的胜率 0..1（用于限价与仓位）
    size: float                 # 仓位。含义由策略的 size_unit 决定（份额或 USDC）
    reason: str = field(default="")
    confidence: float = 0.0     # 置信度。低则策略直接返回 None，不进这里


StrategyInput = Context
StrategyOutput = Signal | None


def validate_signal(signal: StrategyOutput) -> Signal | None:
    """统一校验策略输出，防止无效概率或仓位进入回测。"""
    if signal is None:
        return None
    if signal.side not in ("YES", "NO"):
        raise ValueError(f"策略输出了未知方向: {signal.side!r}")
    if not 0.0 <= signal.prob <= 1.0:
        raise ValueError(f"策略概率必须在 0 到 1 之间: {signal.prob}")
    if signal.size <= 0:
        raise ValueError(f"策略仓位必须大于 0: {signal.size}")
    if not 0.0 <= signal.confidence <= 1.0:
        raise ValueError(f"策略置信度必须在 0 到 1 之间: {signal.confidence}")
    return signal


class Strategy(ABC):
    """策略接口。子类实现 :meth:`trend_decide`；无机会时返回 None。

    有状态策略重写 :meth:`on_trade_result`。回测按时间顺序回调，
    :meth:`reset` 在每次回测开始前调用。
    """

    name: str = "base"
    #: 默认在窗口结束前多少分钟决策。这个数是按 ``horizon`` 定义的。
    decision_offset_min: float = 2.0
    #: ``decision_offset_min`` 所对应的窗口。换周期时按比例平移，保持同样的已走比例。
    horizon: str = "5m"
    #: 允许结算的窗口。模型策略只放它训练时的那个周期。
    horizons: tuple[str, ...] = ("5m",)
    #: 入场模式：late_window=窗口内按公允价成交；pre_window=开盘前按 0.5+成本成交
    entry_mode: str = "late_window"
    #: 需要预计算的原生周期特征（None=不预计算；如 "5m" 窗口也启用 nat_* 特征）
    native_horizon: str | None = None
    #: ``Signal.size`` 的单位。usdc 时回测按 size/成交价换算份额，1 表示投入 1 USDC。
    size_unit: str = "shares"

    @abstractmethod
    def trend_decide(self, ctx: StrategyInput):
        """只判断方向和概率，不处理成交价格。"""

    def decide(self, ctx: StrategyInput) -> StrategyOutput:
        """统一交易入口，将趋势判断转换为最终信号。"""
        from .decision import trend_to_signal

        trend = self.trend_decide(ctx)
        return trend_to_signal(trend) if trend is not None else None

    def reset(self) -> None:  # noqa: B027  # 可选钩子，默认无操作
        """清空内部状态（回测开始前调用）。无状态策略无需实现。"""

    def on_trade_result(self, trade: dict) -> None:  # noqa: B027  # 可选钩子
        """每笔已结算交易的结果回调。

        trade 含 side/prob/entry_price/size/win/pnl/window_start 等字段。
        """

    def exit_decide(self, ctx: Context, trade: dict) -> str | None:  # noqa: B027
        """返回提前退出原因，或 None 继续持有。只在策略显式重写后启用。"""

    def __repr__(self) -> str:  # pragma: no cover
        return f"{type(self).__name__}(name={self.name!r})"
