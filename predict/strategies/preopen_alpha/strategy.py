"""开盘前 2s~1s（至少提前 1s）盘口先验 + 1m MA/BOLL/v3 残差 Alpha 策略。

核心思想：
1. 在下一根 5m 窗口开盘前 ``2.0s ~ 1.0s`` 决策（留足 1s 以上网络与撮合缓冲），
   此时开盘前最后一分钟 ``[T-60s, T)`` 已完成 97%~98%，可获取完整短期量价信息。
2. 信任实时 Polymarket CLOB 盘口中价 ``mid_up`` 作为零漂移先验（``beta0 = 1.0``），
   仅叠加 83 维 1m 聚合 MA/BOLL/KDJ/CCI/微结构 + 插针/量能 + 波动冲击交互特征计算的残差偏移，
   并在突发波动冲击或美国宏观发布窗口（FOMC/CPI/NFP）内执行贝叶斯温度衰减：
   ``p_up = sigmoid(logit(mid_up) + damp(alpha_tilt))``。
3. 复用 Rust v3 的完整执行护栏：
   - 至少提前 1s 下单窗口校验（``min_secs_before_open = 1.0``）
   - 禁用逆盘口抄底（``allow_contrarian = False``）并限制最高买入价（``max_ask = 0.66``）
   - 防逆向选择分歧上限（``p_model - ask <= max_divergence``）
   - Beta-Binomial 在线分桶胜率收缩（不放大、只保守下修）
   - 分数 Kelly 仓位 + 多档吃单深度遍历（要求最差档含官方费率后仍满足 ``ev >= min_ev``）
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import pandas as pd

from ..base import Context, Side, Signal, Strategy
from ..decision import TrendDecision
from ..next5 import cache_key
from .execution import (
    BayesianCalibrationTracker,
    DepthLevel,
    DynamicStakePlan,
    OrderFill,
    all_in_unit_cost,
    dynamic_signal_notional,
    fractional_kelly_notional,
    walk_ask_depth,
)
from .model import (
    DEFAULT_FEE_RATES,
    latest_preopen_features,
    load_model,
    logit,
    predict_tilt_dict,
    probability_map,
    sigmoid,
)

TradeRegime = Literal["contrarian", "neutral", "aligned"]
SizingMode = Literal["dynamic", "fixed", "kelly"]


@dataclass(frozen=True, slots=True)
class PreOpenOrderbookSnapshot:
    """Real-time Polymarket orderbook & feed snapshot taken inside [T-60s, T-1s]."""

    slug: str
    secs_before_open: float
    up_bid: float
    up_ask: float
    down_bid: float
    down_ask: float
    up_depth: tuple[DepthLevel, ...] = ()
    down_depth: tuple[DepthLevel, ...] = ()
    available_cash: float = 100.0
    fee_rate: float = 0.01
    min_shares: float = 5.0
    cl_lag_secs: float = 0.0
    live_px: float | None = None
    est_open_twap: float | None = None
    prior_up_override: float | None = None


@dataclass(frozen=True, slots=True)
class PreOpenDecision:
    """Actionable pre-open order decision ready for FOK/FAK execution."""

    slug: str
    signal: Signal
    side: Side
    p_prior: float
    alpha_tilt: float
    p_model: float
    p_lead: float
    ask: float
    fill: OrderFill
    regime: TradeRegime
    secs_before_open: float
    stake_mult: float = 1.0
    target_usdc: float = 10.0
    stake_plan: DynamicStakePlan | None = None


class PreOpenAlpha5mStrategy(Strategy):
    """开盘前 45s~1s 信号触发 + 10u 基准动态仓位 5 分钟预测策略 (v7.1-Clean)。"""

    name = "preopen-alpha-5m"
    horizon = "5m"
    horizons = ("5m",)
    entry_mode = "pre_window"
    decision_offset_min = 0.0
    size_unit = "usdc"
    schedule_note = (
        "开盘前 45s~1s 内信号触发即下单，"
        "基于去尘微价先验 + v7 双融合残差 Alpha + v7.1-Clean 波动熔断与 10u 动态仓位"
    )

    def __init__(
        self,
        *,
        symbol: str = "ETH",
        fee_rate: float | None = None,
        min_ev: float = 0.02,
        min_ask: float = 0.25,
        max_ask: float = 0.66,
        max_spread: float = 0.05,
        max_divergence: float = 0.20,
        max_vol_shock: float | None = 0.80,
        min_secs_before_open: float = 1.0,
        max_secs_before_open: float = 60.0,
        max_cl_lag_secs: float = 6.0,
        sizing_mode: SizingMode = "fixed",
        use_kelly: bool = False,
        kelly_fraction: float = 0.25,
        fixed_stake_usdc: float = 10.0,
        dynamic_min_mult: float = 1.0,
        dynamic_max_mult: float = 1.0,
        dynamic_ref_roi: float = 0.060,
        dynamic_payoff_exponent: float = 1.00,
        max_order_usdc: float = 10.0,
        max_depth_fraction: float = 0.50,
        tick_buffer: float = 0.01,
        execution_buffer: float = 0.002,
        tilt_weight: float = 1.0,
        use_bayesian: bool = False,
        prior_strength: float = 100.0,
        allow_contrarian: bool = False,
        model: dict | None = None,
        probabilities: dict[str, float] | None = None,
    ) -> None:
        if min_secs_before_open < 1.0:
            raise ValueError("min_secs_before_open 必须 >= 1.0 秒，确保开盘前至少留出 1 秒缓冲")
        if max_secs_before_open < min_secs_before_open:
            raise ValueError("max_secs_before_open 不能小于 min_secs_before_open")
        if not (0.0 < min_ask < max_ask < 1.0):
            raise ValueError("min_ask / max_ask 必须满足 0 < min_ask < max_ask < 1")
        if not (0.0 <= tilt_weight <= 2.0):
            raise ValueError("tilt_weight 必须满足 0.0 <= tilt_weight <= 2.0")
        if sizing_mode not in ("dynamic", "fixed", "kelly"):
            raise ValueError(f"不支持的 sizing_mode: {sizing_mode}")

        self.symbol = symbol.upper()
        self.fee_rate = (
            DEFAULT_FEE_RATES.get(self.symbol, 0.01) if fee_rate is None else float(fee_rate)
        )
        self.min_ev = float(min_ev)
        self.min_ask = float(min_ask)
        self.max_ask = float(max_ask)
        self.max_spread = float(max_spread)
        self.max_divergence = float(max_divergence)
        self.max_vol_shock = None if max_vol_shock is None else float(max_vol_shock)
        self.min_secs_before_open = float(min_secs_before_open)
        self.max_secs_before_open = float(max_secs_before_open)
        self.max_cl_lag_secs = float(max_cl_lag_secs)
        self.use_kelly = bool(use_kelly)
        self.sizing_mode: SizingMode = "kelly" if self.use_kelly else sizing_mode
        self.kelly_fraction = float(kelly_fraction)
        self.fixed_stake_usdc = float(fixed_stake_usdc)
        self.dynamic_min_mult = float(dynamic_min_mult)
        self.dynamic_max_mult = float(dynamic_max_mult)
        self.dynamic_ref_roi = float(dynamic_ref_roi)
        self.dynamic_payoff_exponent = float(dynamic_payoff_exponent)
        self.max_order_usdc = float(max_order_usdc)
        self.max_depth_fraction = float(max_depth_fraction)
        self.tick_buffer = float(tick_buffer)
        self.execution_buffer = float(execution_buffer)
        self.tilt_weight = float(tilt_weight)
        self.use_bayesian = bool(use_bayesian)
        self.allow_contrarian = bool(allow_contrarian)
        self.tracker = BayesianCalibrationTracker(prior_strength=prior_strength)
        self._model: dict | None = model
        self.probabilities: dict[str, float] = probabilities or {}
        self.skip_counts: dict[str, int] = {}
        self.last_shadow_obs: tuple[str, Side, float, float] | None = None

    @property
    def model(self) -> dict:
        if self._model is None:
            self._model = load_model(self.symbol)
        return self._model

    def _skip(self, reason: str) -> None:
        self.skip_counts[reason] = self.skip_counts.get(reason, 0) + 1

    # ------------------------------------------------------------------
    # 1. Live / Realistic CLOB Orderbook Evaluation (Primary Entrypoint)
    # ------------------------------------------------------------------
    def evaluate_orderbook(
        self,
        snap: PreOpenOrderbookSnapshot,
        *,
        alpha_tilt: float,
        vol_shock_1h_7d: float = 0.0,
        shock_15m_7d: float = 0.0,
        extra_stake_mult: float = 1.0,
    ) -> PreOpenDecision | None:
        """Evaluate a live or replayed [T-60s, T-1s] CLOB snapshot with v7.1-Clean guardrails."""
        self.last_shadow_obs = None
        if not (self.min_secs_before_open <= snap.secs_before_open <= self.max_secs_before_open):
            self._skip("不在开盘前缓冲窗口")
            return None
        if not math.isfinite(snap.cl_lag_secs) or snap.cl_lag_secs > self.max_cl_lag_secs:
            self._skip("Chainlink报价过期")
            return None
        if not math.isfinite(alpha_tilt):
            self._skip("alpha_tilt无效")
            return None
        if (
            self.max_vol_shock is not None
            and math.isfinite(vol_shock_1h_7d)
            and vol_shock_1h_7d > self.max_vol_shock
        ):
            self._skip("极端波动熔断")
            return None

        # Validate two-sided CLOB quotes
        if not (
            0.0 < snap.up_bid < snap.up_ask < 1.0
            and 0.0 < snap.down_bid < snap.down_ask < 1.0
        ):
            self._skip("盘口报价无效")
            return None
        up_spread = snap.up_ask - snap.up_bid
        dn_spread = snap.down_ask - snap.down_bid
        if up_spread > self.max_spread or dn_spread > self.max_spread:
            self._skip("盘口点差过宽")
            return None

        # Anchor on dust-filtered microprice prior if supplied, otherwise raw CLOB mid_up
        if (
            snap.prior_up_override is not None
            and math.isfinite(snap.prior_up_override)
            and 0.0 < snap.prior_up_override < 1.0
        ):
            prior_up = float(snap.prior_up_override)
        else:
            prior_up = 0.5 * (snap.up_bid + snap.up_ask)
        eff_tilt = float(alpha_tilt) * self.tilt_weight
        p_up = float(sigmoid(float(logit(prior_up)) + eff_tilt))
        p_up = min(max(p_up, 0.001), 0.999)

        fee_rate = snap.fee_rate if snap.fee_rate >= 0.0 else self.fee_rate
        cost_up = all_in_unit_cost(snap.up_ask, fee_rate, self.execution_buffer)
        cost_dn = all_in_unit_cost(snap.down_ask, fee_rate, self.execution_buffer)
        ev_up_raw = p_up - cost_up
        ev_dn_raw = (1.0 - p_up) - cost_dn

        if ev_up_raw >= ev_dn_raw:
            side: Side = "YES"
            p_model = p_up
            ask = snap.up_ask
            unit_top = cost_up
            levels = snap.up_depth or (DepthLevel(price=snap.up_ask, size=10_000.0),)
        else:
            side = "NO"
            p_model = 1.0 - p_up
            ask = snap.down_ask
            unit_top = cost_dn
            levels = snap.down_depth or (DepthLevel(price=snap.down_ask, size=10_000.0),)

        mm_diff = prior_up - 0.5
        if abs(mm_diff) < 0.03:
            regime: TradeRegime = "neutral"
        elif (mm_diff > 0.0 and side == "YES") or (mm_diff < 0.0 and side == "NO"):
            regime = "aligned"
        else:
            regime = "contrarian"

        prior_opposite = (mm_diff <= -0.01 and side == "YES") or (
            mm_diff >= 0.01 and side == "NO"
        )
        if not self.allow_contrarian and (regime == "contrarian" or prior_opposite):
            self._skip("逆盘口抄底过滤")
            return None

        if ask < self.min_ask or ask > self.max_ask:
            self._skip("卖一价格不在安全区间")
            return None

        # Anti-toxic guardrail borrowed from Rust v3: skip extreme model-vs-book divergence
        if p_model - ask > self.max_divergence:
            self._skip("模型与盘口分歧过大（防逆向选择）")
            return None

        if p_model - unit_top >= self.min_ev:
            self.last_shadow_obs = (snap.slug, side, ask, p_model)

        # Online empirical-Bayes calibration shrinkage (conservative lower pull, never inflates)
        p_lead = self.tracker.shrink(p_model, ask) if self.use_bayesian else p_model
        ev_top = p_lead - unit_top
        if ev_top < self.min_ev:
            self._skip("净期望EV低于门槛")
            return None

        min_notional = max(snap.min_shares * ask, 1.0)
        stake_plan: DynamicStakePlan | None = None
        if self.sizing_mode == "dynamic":
            stake_plan = dynamic_signal_notional(
                p_lead,
                unit_top,
                snap.available_cash,
                base_stake_usdc=self.fixed_stake_usdc,
                vol_shock_1h_7d=vol_shock_1h_7d,
                shock_15m_7d=shock_15m_7d,
                ref_roi=self.dynamic_ref_roi,
                payoff_exponent=self.dynamic_payoff_exponent,
                extra_mult=extra_stake_mult,
                min_mult=self.dynamic_min_mult,
                max_mult=self.dynamic_max_mult,
                min_notional=min_notional,
                max_order_usdc=self.max_order_usdc,
            )
            target_usdc = stake_plan.target_usdc
            stake_mult = stake_plan.multiplier
        elif self.sizing_mode == "kelly":
            target_usdc = fractional_kelly_notional(
                p_lead,
                unit_top,
                snap.available_cash,
                kelly_fraction=self.kelly_fraction,
                min_notional=min_notional,
                max_order_usdc=self.max_order_usdc,
            )
            stake_mult = target_usdc / max(self.fixed_stake_usdc, 1e-6)
        else:
            target_usdc = self.fixed_stake_usdc
            stake_mult = target_usdc / max(self.fixed_stake_usdc, 1e-6)

        fill = walk_ask_depth(
            levels,
            target_usdc=target_usdc,
            min_shares=snap.min_shares,
            available_cash=snap.available_cash,
            p_lead=p_lead,
            fee_rate=fee_rate,
            min_ev=self.min_ev,
            max_ask=self.max_ask,
            max_depth_fraction=self.max_depth_fraction,
            tick_buffer=self.tick_buffer,
            execution_buffer=self.execution_buffer,
        )
        if (
            fill is None
            or (self.sizing_mode == "fixed" and fill.amount_usdc + 0.01 < target_usdc)
        ):
            self._skip("盘口深度不足或滑点后净利不合格")
            return None

        reason = (
            f"t=-{snap.secs_before_open:.1f}s {regime} prior={prior_up:.3f} "
            f"tilt={eff_tilt:+.3f} p={p_lead:.3f} ask={ask:.3f} "
            f"lim={fill.limit_price:.2f} ev={fill.expected_ev:+.3f} "
            f"stake={fill.amount_usdc:.2f}u({stake_mult:.2f}x)"
        )
        sig = Signal(
            side=side,
            prob=round(p_lead, 4),
            size=round(fill.amount_usdc, 4),
            confidence=round(min(max(fill.expected_ev, 0.0), 1.0), 4),
            reason=reason,
        )
        return PreOpenDecision(
            slug=snap.slug,
            signal=sig,
            side=side,
            p_prior=round(prior_up, 4),
            alpha_tilt=round(eff_tilt, 4),
            p_model=round(p_model, 4),
            p_lead=round(p_lead, 4),
            ask=round(ask, 4),
            fill=fill,
            regime=regime,
            secs_before_open=snap.secs_before_open,
            stake_mult=round(stake_mult, 4),
            target_usdc=round(target_usdc, 4),
            stake_plan=stake_plan,
        )

    def evaluate_live_bars(
        self,
        raw_1m: pd.DataFrame,
        snap: PreOpenOrderbookSnapshot,
        *,
        partial_bar: dict | None = None,
    ) -> PreOpenDecision | None:
        """End-to-end live decision inside [T-60s, T-1s] from 1m klines + orderbook snapshot."""
        live_hs = (
            snap.live_px - snap.est_open_twap
            if snap.live_px is not None and snap.est_open_twap is not None
            else None
        )
        elapsed_secs = max(0.0, 60.0 - snap.secs_before_open)
        feats = latest_preopen_features(
            raw_1m,
            partial_bar=partial_bar,
            partial_elapsed_secs=elapsed_secs if partial_bar is not None else None,
            live_headstart_diff=live_hs,
        )
        tilt = predict_tilt_dict(feats, self.model)
        return self.evaluate_orderbook(
            snap,
            alpha_tilt=tilt,
            vol_shock_1h_7d=float(feats.get("vol_shock_1h_7d", 0.0)),
            shock_15m_7d=float(feats.get("shock_15m_7d", 0.0)),
        )

    def record_outcome(self, decision: PreOpenDecision, *, up_won: bool) -> None:
        """Update online Bayesian calibration tracker after official settlement."""
        won = (decision.side == "YES" and up_won) or (decision.side == "NO" and not up_won)
        self.tracker.record(
            decision.ask,
            won,
            p_model=decision.p_model,
            round_id=decision.slug,
        )

    def record_shadow_outcome(
        self,
        slug: str,
        side: Side,
        ask: float,
        p_model: float,
        *,
        up_won: bool,
    ) -> None:
        """Record a non-traded qualifying observation so throttled buckets can recover."""
        won = (side == "YES" and up_won) or (side == "NO" and not up_won)
        self.tracker.record(ask, won, p_model=p_model, round_id=slug)

    # ------------------------------------------------------------------
    # 2. Unified predict.backtest.run_backtest Interface (Spot Fallback)
    # ------------------------------------------------------------------
    def load_probabilities(self, raw: pd.DataFrame) -> None:
        model = load_model(self.symbol, raw=raw)
        self._model = model
        self.probabilities = probability_map(raw, model)

    def trend_decide(self, ctx: Context) -> TrendDecision | None:
        cached = self.probabilities.get(cache_key(ctx.window_start))
        if cached is None:
            return None
        p_up = min(max(float(cached), 1e-4), 1.0 - 1e-4)
        side: Side = "YES" if p_up >= 0.5 else "NO"
        p_side = p_up if side == "YES" else 1.0 - p_up
        # Equivalent EV check assuming neutral 0.505 ask + quadratic fee + buffer
        cost = all_in_unit_cost(0.505, self.fee_rate, self.execution_buffer)
        ev = p_side - cost
        if ev < self.min_ev:
            return None
        return TrendDecision(
            side=side,
            probability=p_side,
            confidence=min(max(ev, 0.0), 1.0),
            size=1.0,
            reason=f"preopen_spot p_up={p_up:.3f} ev={ev:+.3f}",
        )

    def reset(self) -> None:
        self.tracker.reset()
        self.skip_counts.clear()
