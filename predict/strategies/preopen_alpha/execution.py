"""Rust v3-inspired execution, sizing, depth-walking, and Bayesian calibration utilities.

All calculations are pure, deterministic, and shared identically between historical
TWAP60 CLOB backtests and live T-2s ~ T-1s orderbook execution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

TICK = 0.01


def polymarket_fee(price: float, fee_rate: float) -> float:
    """Official Polymarket quadratic taker fee per share: fee_rate * p * (1 - p)."""
    if not math.isfinite(price) or price <= 0.0 or price >= 1.0 or fee_rate <= 0.0:
        return 0.0
    return fee_rate * price * (1.0 - price)


def all_in_unit_cost(price: float, fee_rate: float, extra_buffer: float = 0.0) -> float:
    """All-in unit cost per share including taker fee and execution buffer."""
    return price + polymarket_fee(price, fee_rate) + max(extra_buffer, 0.0)


def ceil_tick(price: float, tick: float = TICK) -> float:
    return min(math.ceil((price - 1e-12) / tick) * tick, 0.99)


def floor_2dp(value: float) -> float:
    return math.floor((value + 1e-12) * 100.0) / 100.0


@dataclass(frozen=True, slots=True)
class DepthLevel:
    """Single ask price level from the Polymarket CLOB orderbook."""

    price: float
    size: float


@dataclass(frozen=True, slots=True)
class OrderFill:
    """Executable FOK order plan produced by multi-level depth walking."""

    limit_price: float
    shares: float
    amount_usdc: float
    avg_price: float
    worst_unit_cost: float
    expected_ev: float


@dataclass(frozen=True, slots=True)
class DynamicStakePlan:
    """Signal-scaled target stake anchored at ``base_stake_usdc``."""

    target_usdc: float
    multiplier: float
    expected_roi: float
    roi_factor: float
    payoff_factor: float
    shock_factor: float
    extra_factor: float = 1.0


def dynamic_signal_notional(
    p_lead: float,
    unit_cost: float,
    available_cash: float,
    *,
    base_stake_usdc: float = 10.0,
    vol_shock_1h_7d: float = 0.0,
    shock_15m_7d: float = 0.0,
    ref_roi: float = 0.060,
    roi_exponent: float = 0.75,
    payoff_exponent: float = 1.00,
    extra_mult: float = 1.0,
    min_mult: float = 0.40,
    max_mult: float = 2.20,
    min_notional: float = 1.0,
    max_order_usdc: float = 25.0,
) -> DynamicStakePlan:
    """Scale order notional dynamically around ``base_stake_usdc`` using edge, odds, and regime.

    Validated on 6-month walk-forward OOS (ETH 1% / BTC 5%) and real Polymarket CLOB (v7.1-Clean):
    - Scales UP concavely with expected return efficiency ``(p_lead - unit_cost) / unit_cost``
    - Rewards near-50% payoff symmetry ``(1 - unit_cost) / unit_cost`` (payoff_exponent=1.00)
      and tapers down on skewed high-ask quotes (e.g. 0.60–0.66) where risk/reward deteriorates
    - Smoothly trims size during elevated 1h/15m volatility shocks
    - Applies optional ``extra_mult`` (cross-asset opposition / early-window confidence) cleanly
      within ``[min_mult, max_mult]``
    """
    if (
        available_cash <= 0.0
        or base_stake_usdc <= 0.0
        or not math.isfinite(p_lead)
        or not math.isfinite(unit_cost)
    ):
        return DynamicStakePlan(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    edge = max(p_lead - unit_cost, 0.0)
    if edge <= 0.0:
        return DynamicStakePlan(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)

    safe_cost = min(max(unit_cost, 0.05), 0.95)
    expected_roi = edge / safe_cost
    roi_factor = (expected_roi / max(ref_roi, 1e-4)) ** roi_exponent

    payoff_ratio = (1.0 - safe_cost) / safe_cost
    payoff_factor = min(max(payoff_ratio**payoff_exponent, 0.45), 1.15)

    vs = float(vol_shock_1h_7d) if math.isfinite(vol_shock_1h_7d) else 0.0
    s15 = float(shock_15m_7d) if math.isfinite(shock_15m_7d) else 0.0
    ex_v = max(vs - 1.0, 0.0)
    ex_j = max(s15 - 2.0, 0.0)
    shock_factor = 1.0 / (1.0 + 0.5 * (ex_v**2) + 0.15 * (ex_j**2))

    raw_mult = roi_factor * payoff_factor * shock_factor
    lo_m = max(min_mult, 0.1)
    hi_m = max(max_mult, lo_m)
    base_mult = min(max(raw_mult, lo_m), hi_m)
    ex_m = float(extra_mult) if math.isfinite(extra_mult) and extra_mult > 0.0 else 1.0
    mult = min(max(base_mult * ex_m, lo_m), hi_m)

    raw_target = base_stake_usdc * mult
    cap = min(available_cash, max(max_order_usdc, min_notional))
    target = floor_2dp(min(max(raw_target, min_notional), cap))
    return DynamicStakePlan(
        target_usdc=target,
        multiplier=round(mult, 4),
        expected_roi=round(expected_roi, 4),
        roi_factor=round(roi_factor, 4),
        payoff_factor=round(payoff_factor, 4),
        shock_factor=round(shock_factor, 4),
        extra_factor=round(ex_m, 4),
    )


def fractional_kelly_notional(
    p_lead: float,
    unit_cost: float,
    available_cash: float,
    *,
    kelly_fraction: float = 0.25,
    min_notional: float = 1.0,
    max_order_usdc: float = 25.0,
) -> float:
    """Compute conservative fractional Kelly stake clamped to [min_notional, max_order_usdc]."""
    if available_cash <= 0.0 or kelly_fraction <= 0.0:
        return 0.0
    edge = max(p_lead - unit_cost, 0.0)
    if edge <= 0.0:
        return 0.0
    f_star = edge / max(1.0 - unit_cost, 0.05)
    raw = available_cash * kelly_fraction * f_star
    cap = min(available_cash, max(max_order_usdc, min_notional))
    return min(max(raw, min_notional), cap)


def walk_ask_depth(
    levels: list[DepthLevel] | tuple[DepthLevel, ...],
    *,
    target_usdc: float,
    min_shares: float,
    available_cash: float,
    p_lead: float,
    fee_rate: float,
    min_ev: float = 0.02,
    max_ask: float = 0.80,
    max_depth_fraction: float = 0.50,
    tick_buffer: float = TICK,
    execution_buffer: float = 0.002,
) -> OrderFill | None:
    """Walk ask levels from best to worst, requiring ``ev >= min_ev`` on the worst consumed level.

    - Evaluates each book level at its actual execution price ``all_in_unit_cost(lv.price, ...)``
      so ``tick_buffer`` (the marketable-limit slippage cap) does not impose a phantom EV tax
      when Level 1 already has ample liquidity.
    - Caps ``limit_price = min(ceil_tick(worst_px + tick_buffer), max_ask, 0.99)`` and steps back
      if needed so ``all_in_unit_cost(limit_price, ...) <= p_lead`` (never chases negative EV).
    - Caps total consumed notional at ``max_depth_fraction`` (default 50%) of eligible book depth
      to avoid FAK/FOK race failures against competing takers.
    """
    if (
        not levels
        or target_usdc <= 0.0
        or available_cash <= 0.0
        or not math.isfinite(p_lead)
        or not (0.0 < p_lead < 1.0)
    ):
        return None

    sorted_levels = sorted(
        (lv for lv in levels if math.isfinite(lv.price) and math.isfinite(lv.size) and lv.size > 0),
        key=lambda lv: lv.price,
    )
    if not sorted_levels:
        return None

    eligible: list[tuple[float, float]] = []
    total_eligible_usdc = 0.0
    for lv in sorted_levels:
        if lv.price <= 0.0 or lv.price > max_ask:
            break
        level_cost = all_in_unit_cost(lv.price, fee_rate, execution_buffer)
        if p_lead - level_cost < min_ev - 1e-12:
            break
        eligible.append((lv.price, lv.size))
        total_eligible_usdc += lv.price * lv.size

    if not eligible or total_eligible_usdc <= 0.0:
        return None

    budget = min(target_usdc, available_cash, total_eligible_usdc * max_depth_fraction)
    budget = floor_2dp(budget)
    if budget <= 0.0:
        return None

    spent = 0.0
    shares = 0.0
    worst_px = eligible[0][0]

    for px, sz in eligible:
        rem_usdc = budget - spent
        if rem_usdc <= 1e-9:
            break
        take_shares = min(sz, rem_usdc / px)
        if take_shares <= 1e-9:
            break
        spent += take_shares * px
        shares += take_shares
        worst_px = px

    if shares < min_shares - 1e-9 or spent <= 0.0:
        return None

    avg_px = spent / shares
    eff_cost = all_in_unit_cost(avg_px, fee_rate, execution_buffer)
    ev = p_lead - eff_cost
    if ev < min_ev - 1e-12 or spent > available_cash + 1e-9:
        return None

    min_limit = ceil_tick(worst_px)
    max_limit = min(ceil_tick(worst_px + max(tick_buffer, 0.0)), ceil_tick(max_ask), 0.99)
    worst_limit = max(min_limit, max_limit)
    while (
        worst_limit > min_limit + 1e-9
        and all_in_unit_cost(worst_limit, fee_rate, execution_buffer) > p_lead + 1e-12
    ):
        worst_limit = round(worst_limit - TICK, 4)
    worst_cost = all_in_unit_cost(worst_limit, fee_rate, execution_buffer)

    return OrderFill(
        limit_price=round(worst_limit, 4),
        shares=round(shares, 4),
        amount_usdc=round(spent, 4),
        avg_price=round(avg_px, 4),
        worst_unit_cost=round(worst_cost, 4),
        expected_ev=round(ev, 4),
    )


class BayesianCalibrationTracker:
    """Empirical Bayesian calibration-bias shrinkage by ask decile (one vote per round).

    Tracks both realized outcomes and predicted probabilities ``(won_i - p_model_i)``
    per ask decile bucket so that:
    - A well-calibrated bucket (``sum(won) ≈ sum(p_model)``) incurs ~0 shrinkage even
      across wide intra-bucket price dispersion (e.g. ask 0.51 vs 0.59).
    - An overconfident bucket (``sum(won) < sum(p_model)``) smoothly pulls ``p_lead``
      downward by ``(sum_wins - sum_p_model) / (prior_strength + n)``.
    - Never inflates ``p_model`` upward.
    """

    def __init__(self, prior_strength: float = 40.0) -> None:
        if prior_strength <= 0.0:
            raise ValueError("prior_strength 必须大于 0")
        self.prior_strength = float(prior_strength)
        self._counts: dict[int, int] = {}
        self._wins: dict[int, float] = {}
        self._expected: dict[int, float] = {}
        self._seen_rounds: set[str] = set()

    @staticmethod
    def _bucket(ask: float) -> int:
        return int(min(max(ask, 0.0), 0.999) * 10)

    def shrink(self, p_model: float, ask: float) -> float:
        key = self._bucket(ask)
        n = self._counts.get(key, 0)
        if n <= 0:
            return p_model
        residual = self._wins.get(key, 0.0) - self._expected.get(key, 0.0)
        if residual >= 0.0:
            return p_model
        bias = residual / (self.prior_strength + n)
        return min(max(p_model + bias, 0.001), 0.999)

    def record(
        self,
        ask: float,
        won: bool,
        *,
        p_model: float | None = None,
        round_id: str | None = None,
    ) -> None:
        if round_id is not None:
            if round_id in self._seen_rounds:
                return
            self._seen_rounds.add(round_id)
        key = self._bucket(ask)
        self._counts[key] = self._counts.get(key, 0) + 1
        self._wins[key] = self._wins.get(key, 0.0) + float(bool(won))
        self._expected[key] = self._expected.get(key, 0.0) + (
            float(ask) if p_model is None else float(p_model)
        )

    def reset(self) -> None:
        self._counts.clear()
        self._wins.clear()
        self._expected.clear()
        self._seen_rounds.clear()
