"""Pure Rust-v3-inspired fee, depth-walking, 60% pool sizing, and CLOB precision math.

Directly carries forward the battle-tested lessons from ``archive/twap-exec``:
1. Exact Polymarket quadratic fee: ``fee(p) = fee_rate * (p * (1 - p)) ** exponent``
2. Multi-level orderbook depth walking with ``max_depth_fraction`` and per-level ``min_net_profit``
3. Exact ``Decimal`` tick-size alignment (handling both ``0.01`` and ``0.001`` ticks on >95c books)
4. CLOB precision guard (2dp USDC ``makerAmount`` / <=4dp share ``takerAmount``)
5. Strict official resolution verification (``closed == True``, 1/0 prices, ``resolved`` status)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal
from typing import Literal

from .config import TailSweepConfig

_D_ZERO = Decimal("0")
_D_ONE = Decimal("1")
_D_CENT = Decimal("0.01")
_D_MAX_CAP = Decimal("0.99")


@dataclass(frozen=True, slots=True)
class AskLevel:
    """Single ask price level from the live Polymarket CLOB orderbook."""

    price: float
    size: float


@dataclass(frozen=True, slots=True)
class PoolBudget:
    """Capital allocation snapshot for the 60% Tail Certainty Sweep pool."""

    total_equity_usdc: float
    available_cash_usdc: float
    open_exposure_usdc: float
    pool_cap_usdc: float
    pool_remaining_usdc: float
    spendable_cash_usdc: float
    single_market_cap_usdc: float
    suggested_target_usdc: float


@dataclass(frozen=True, slots=True)
class SweepFillPlan:
    """Concrete executable order plan verified against live CLOB depth & fee math."""

    order_mode: Literal["fak", "fok", "limit_maker"]
    limit_price: Decimal
    shares: float
    amount_usdc: float
    avg_price: float
    worst_price: float
    fee_rate: float
    fee_usdc: float
    unit_cost: float
    worst_unit_cost: float
    net_profit_per_share: float
    expected_net_pnl_usdc: float
    expected_net_roi: float
    annualized_apr: float
    max_cost_usdc: float
    eligible_depth_usdc: float
    levels_used: int
    order_param_kind: Literal["shares", "usdc"]
    order_param_value: Decimal


def polymarket_fee(price: float, fee_rate: float, exponent: int = 1) -> float:
    """Official Polymarket taker fee per share: ``fee_rate * (p * (1 - p)) ** exponent``."""
    if (
        not math.isfinite(price)
        or not math.isfinite(fee_rate)
        or price <= 0.0
        or price >= 1.0
        or fee_rate <= 0.0
        or exponent <= 0
    ):
        return 0.0
    return fee_rate * ((price * (1.0 - price)) ** exponent)


def all_in_unit_cost(
    price: float,
    fee_rate: float,
    *,
    execution_buffer: float = 0.0,
    exponent: int = 1,
) -> float:
    """All-in unit cost per share including taker fee and execution buffer."""
    return price + polymarket_fee(price, fee_rate, exponent) + max(execution_buffer, 0.0)


def net_profit_per_share(
    price: float,
    fee_rate: float,
    *,
    execution_buffer: float = 0.0,
    exponent: int = 1,
) -> float:
    """Net guaranteed settlement profit per share if outcome resolves to $1.00."""
    return 1.0 - all_in_unit_cost(
        price, fee_rate, execution_buffer=execution_buffer, exponent=exponent
    )


def annualized_apr(net_roi: float, hours_to_expiry: float) -> float:
    """Simple annualized yield (APR) from net return over ``hours_to_expiry``."""
    if not math.isfinite(net_roi) or not math.isfinite(hours_to_expiry) or hours_to_expiry <= 0.0:
        return 0.0
    return net_roi * (8760.0 / hours_to_expiry)


def floor_2dp(value: float) -> float:
    return math.floor((value + 1e-12) * 100.0) / 100.0


def ceil_2dp(value: float) -> float:
    return math.ceil((value - 1e-12) * 100.0) / 100.0


def align_price_to_tick(
    price: float | Decimal,
    tick_size: float | Decimal,
    *,
    rounding: str = ROUND_HALF_UP,
    cap: float | Decimal = _D_MAX_CAP,
) -> Decimal:
    """Snap a probability price strictly onto the market's exact ``tick_size`` grid."""
    tick = Decimal(str(tick_size)).normalize()
    if tick <= _D_ZERO:
        tick = _D_CENT
    p = Decimal(str(price))
    steps = (p / tick).to_integral_value(rounding=rounding)
    snapped = (steps * tick).normalize()
    max_cap = min(Decimal(str(cap)), _D_ONE - tick)
    if snapped > max_cap:
        snapped = (max_cap / tick).to_integral_value(rounding=ROUND_FLOOR) * tick
    if snapped < tick:
        snapped = tick
    return snapped.normalize()


def format_clob_buy_params(
    shares: float,
    min_shares: float,
    limit_price: Decimal,
) -> tuple[Literal["shares", "usdc"], Decimal]:
    """Guarantee Polymarket CLOB 2dp USDC makerAmount precision (from Rust ``execution.rs``).

    When ``tick_size == 0.01``, integer shares * price always has <= 2 decimal places.
    When ``tick_size == 0.001`` (common on 95c~98.5c books!), integer shares * price can
    produce 3dp USDC which CLOB rejects with HTTP 400; in that case fall back to an exact
    2dp USDC notional amount >= ``min_shares * limit_price``.
    """
    if not math.isfinite(shares) or not math.isfinite(min_shares) or shares < min_shares - 1e-9:
        raise ValueError(f"股数 {shares:.4f} 低于市场最小股数 {min_shares}")
    if limit_price <= _D_ZERO or limit_price >= _D_ONE:
        raise ValueError(f"下单限价无效: {limit_price}")

    min_whole = max(math.ceil(min_shares - 1e-9), 1)
    whole_shares = max(math.floor(shares + 1e-9), min_whole)
    whole_dec = Decimal(str(whole_shares))
    maker_amt = (whole_dec * limit_price).normalize()
    if maker_amt.as_tuple().exponent >= -2:
        return ("shares", whole_dec)

    min_dec = Decimal(f"{ceil_2dp(min_shares):.2f}")
    usdc = (Decimal(f"{shares:.4f}") * limit_price).quantize(_D_CENT, rounding=ROUND_FLOOR)
    min_usdc = (min_dec * limit_price).quantize(_D_CENT, rounding=ROUND_CEILING)
    if usdc < min_usdc:
        usdc = min_usdc
    return ("usdc", usdc)


def compute_pool_budget(
    *,
    total_equity_usdc: float,
    available_cash_usdc: float,
    open_exposure_usdc: float,
    config: TailSweepConfig,
) -> PoolBudget:
    """Compute remaining budget inside the 60% Tail Certainty Sweep capital pool."""
    equity = max(float(total_equity_usdc), 0.0)
    cash = max(float(available_cash_usdc), 0.0)
    exposure = max(float(open_exposure_usdc), 0.0)
    pool_cap = floor_2dp(equity * config.capital_allocation_pct)
    pool_remaining = floor_2dp(max(pool_cap - exposure, 0.0))
    spendable_cash = floor_2dp(max(cash - config.min_cash_reserve_usdc, 0.0))
    single_cap = floor_2dp(
        min(pool_cap * config.max_single_market_pct, config.max_order_usdc)
        if pool_cap > 0.0
        else config.max_order_usdc
    )
    target = floor_2dp(min(pool_remaining, spendable_cash, single_cap))
    return PoolBudget(
        total_equity_usdc=round(equity, 2),
        available_cash_usdc=round(cash, 2),
        open_exposure_usdc=round(exposure, 2),
        pool_cap_usdc=pool_cap,
        pool_remaining_usdc=pool_remaining,
        spendable_cash_usdc=spendable_cash,
        single_market_cap_usdc=single_cap,
        suggested_target_usdc=target,
    )


def walk_tail_ask_depth(
    levels: list[AskLevel] | tuple[AskLevel, ...],
    *,
    target_usdc: float,
    available_cash_usdc: float,
    min_shares: float,
    fee_rate: float,
    tick_size: float,
    hours_to_expiry: float,
    config: TailSweepConfig,
    fee_exponent: int = 1,
) -> SweepFillPlan | None:
    """Walk ascending CLOB ask levels and build a fee-aware taker fill plan.

    Inherits Rust ``v3.rs::walk_depth`` discipline:
    - Never consumes any ask level above ``min(config.max_price, best_ask + config.walk_max)``
    - Every consumed level's worst limit cost must leave ``>= config.min_net_profit``
    - Consumes at most ``config.max_depth_fraction`` (50%) of eligible book depth
    - Gracefully sizes down to available depth / cash, skipping only if below ``min_shares``
    """
    if (
        not levels
        or not math.isfinite(target_usdc)
        or target_usdc <= 0.0
        or not math.isfinite(available_cash_usdc)
        or available_cash_usdc <= 0.05
        or not math.isfinite(min_shares)
        or min_shares <= 0.0
    ):
        return None

    sorted_asks = sorted(
        (lv for lv in levels if math.isfinite(lv.price) and math.isfinite(lv.size) and lv.size > 0),
        key=lambda lv: lv.price,
    )
    if not sorted_asks:
        return None

    best_ask = sorted_asks[0].price
    if best_ask < config.min_price - 1e-12 or best_ask > config.max_price + 1e-12:
        return None

    max_walk_price = min(config.max_price, best_ask + config.walk_max)
    min_sh = ceil_2dp(min_shares)
    tick_dec = Decimal(str(tick_size)).normalize()
    if tick_dec <= _D_ZERO:
        tick_dec = _D_CENT

    # Pass 1: gather contiguous eligible levels meeting max_price & min_net_profit
    eligible: list[tuple[float, float, Decimal, float]] = []
    total_eligible_usdc = 0.0
    total_eligible_shares = 0.0
    for lv in sorted_asks:
        if lv.price > max_walk_price + 1e-12:
            break
        bumped = Decimal(str(lv.price)) + tick_dec * Decimal(max(config.price_tick_buffer, 0))
        lv_limit = align_price_to_tick(
            bumped,
            tick_dec,
            rounding=ROUND_CEILING,
            cap=config.max_price,
        )
        if float(lv_limit) + 1e-9 < lv.price:
            break
        lv_worst_cost = all_in_unit_cost(
            float(lv_limit),
            fee_rate,
            execution_buffer=config.execution_buffer,
            exponent=fee_exponent,
        )
        if 1.0 - lv_worst_cost < config.min_net_profit - 1e-12:
            break
        lv_usdc = lv.price * lv.size
        total_eligible_usdc += lv_usdc
        total_eligible_shares += lv.size
        eligible.append((lv.price, lv.size, lv_limit, lv_worst_cost))

    if not eligible or total_eligible_usdc < config.min_depth_usdc - 1e-9:
        return None
    if total_eligible_shares + 1e-9 < min_sh:
        return None

    # Determine target notional bounded by depth fraction and cash
    depth_cap_usdc = max(total_eligible_usdc * config.max_depth_fraction, min_sh * best_ask)
    effective_usdc = min(target_usdc, depth_cap_usdc, total_eligible_usdc)

    acc_usdc = 0.0
    acc_shares = 0.0
    max_worst = eligible[0][3]
    for px, sz, _, worst_c in eligible:
        rem = max(effective_usdc - acc_usdc, 0.0)
        if rem <= 1e-9:
            break
        take_sh = min(sz, rem / px)
        acc_usdc += take_sh * px
        acc_shares += take_sh
        max_worst = worst_c
        if acc_usdc + 1e-9 >= effective_usdc:
            break

    cash_capped_shares = max(available_cash_usdc - 0.05, 0.0) / max_worst
    desired_shares = floor_2dp(min(acc_shares, cash_capped_shares))
    if desired_shares < min_sh:
        # Try minimum shares if cash allows
        if min_sh * max_worst + 0.05 <= available_cash_usdc + 1e-9:
            desired_shares = min_sh
        else:
            return None
    if desired_shares > total_eligible_shares + 1e-9:
        return None

    # Pass 2: compute exact weighted fill cost & fee across consumed levels
    rem_shares = desired_shares
    spent_usdc = 0.0
    total_fee = 0.0
    worst_px = eligible[0][0]
    limit_price = eligible[0][2]
    worst_unit_cost = eligible[0][3]
    levels_used = 0
    for px, sz, lv_lim, lv_worst in eligible:
        if rem_shares <= 1e-9:
            break
        take = min(rem_shares, sz)
        spent_usdc += take * px
        total_fee += take * polymarket_fee(px, fee_rate, fee_exponent)
        rem_shares -= take
        worst_px = px
        limit_price = lv_lim
        worst_unit_cost = lv_worst
        levels_used += 1

    if rem_shares > 1e-9 or spent_usdc <= 0.0:
        return None

    avg_px = spent_usdc / desired_shares
    unit_cost = (spent_usdc + total_fee) / desired_shares + config.execution_buffer
    net_per_share = 1.0 - unit_cost
    if net_per_share < config.min_net_profit - 1e-12:
        return None
    if 1.0 - worst_unit_cost < config.min_net_profit - 1e-12:
        return None

    max_cost_usdc = desired_shares * worst_unit_cost + 0.05
    if max_cost_usdc > available_cash_usdc + 1e-9:
        return None

    # Align order parameter to Polymarket CLOB precision rules
    param_kind, param_val = format_clob_buy_params(desired_shares, min_sh, limit_price)
    if param_kind == "shares":
        final_shares = float(param_val)
    else:
        final_shares = floor_2dp(float(param_val) / float(limit_price))
    if final_shares < min_sh - 1e-9:
        return None

    scale = final_shares / desired_shares
    final_spent = spent_usdc * scale
    final_fee = total_fee * scale
    expected_net_pnl = final_shares - (final_spent + final_fee)
    expected_net_roi = expected_net_pnl / (final_spent + final_fee)
    apr = annualized_apr(expected_net_roi, hours_to_expiry)
    if apr < config.min_annualized_apr - 1e-12:
        return None

    mode: Literal["fak", "fok", "limit_maker"] = "fok" if config.order_mode == "fok" else "fak"
    return SweepFillPlan(
        order_mode=mode,
        limit_price=limit_price,
        shares=round(final_shares, 4),
        amount_usdc=round(final_spent, 2),
        avg_price=round(avg_px, 6),
        worst_price=round(worst_px, 6),
        fee_rate=fee_rate,
        fee_usdc=round(final_fee, 4),
        unit_cost=round(unit_cost, 6),
        worst_unit_cost=round(worst_unit_cost, 6),
        net_profit_per_share=round(net_per_share, 6),
        expected_net_pnl_usdc=round(expected_net_pnl, 4),
        expected_net_roi=round(expected_net_roi, 6),
        annualized_apr=round(apr, 4),
        max_cost_usdc=round(final_shares * worst_unit_cost + 0.05, 4),
        eligible_depth_usdc=round(total_eligible_usdc, 2),
        levels_used=levels_used,
        order_param_kind=param_kind,
        order_param_value=param_val,
    )


def plan_maker_limit_buy(
    *,
    best_bid: float,
    best_ask: float,
    eligible_depth_usdc: float,
    target_usdc: float,
    available_cash_usdc: float,
    min_shares: float,
    tick_size: float,
    hours_to_expiry: float,
    config: TailSweepConfig,
) -> SweepFillPlan | None:
    """Plan a 0%-taker-fee ``post_only=True`` maker limit buy at ``best_bid``."""
    if (
        not math.isfinite(best_bid)
        or not math.isfinite(best_ask)
        or best_bid < config.min_price - 1e-12
        or best_bid > config.max_price + 1e-12
        or target_usdc <= 0.0
        or available_cash_usdc <= 0.05
    ):
        return None

    tick_dec = Decimal(str(tick_size)).normalize()
    if tick_dec <= _D_ZERO:
        tick_dec = _D_CENT
    bid_price = align_price_to_tick(
        best_bid,
        tick_dec,
        rounding=ROUND_FLOOR,
        cap=min(config.max_price, best_ask - float(tick_dec)),
    )
    px = float(bid_price)
    if px < config.min_price - 1e-12 or px >= best_ask - 1e-12:
        return None
    net_per_share = 1.0 - px
    if net_per_share < config.min_net_profit - 1e-12:
        return None

    min_sh = ceil_2dp(min_shares)
    budget = min(target_usdc, max(available_cash_usdc - 0.05, 0.0))
    shares = math.floor((budget / px) + 1e-9)
    if shares < math.ceil(min_sh - 1e-9):
        return None

    amount = round(shares * px, 2)
    if amount > available_cash_usdc + 1e-9:
        return None
    expected_pnl = shares - amount
    roi = expected_pnl / amount
    apr = annualized_apr(roi, hours_to_expiry)
    if apr < config.min_annualized_apr - 1e-12:
        return None

    return SweepFillPlan(
        order_mode="limit_maker",
        limit_price=bid_price,
        shares=float(shares),
        amount_usdc=amount,
        avg_price=px,
        worst_price=px,
        fee_rate=0.0,
        fee_usdc=0.0,
        unit_cost=px,
        worst_unit_cost=px,
        net_profit_per_share=round(net_per_share, 6),
        expected_net_pnl_usdc=round(expected_pnl, 4),
        expected_net_roi=round(roi, 6),
        annualized_apr=round(apr, 4),
        max_cost_usdc=round(amount + 0.05, 4),
        eligible_depth_usdc=round(eligible_depth_usdc, 2),
        levels_used=1,
        order_param_kind="shares",
        order_param_value=Decimal(str(shares)),
    )


def official_resolution_yes(
    *,
    closed: bool,
    yes_price: Decimal | float | None,
    no_price: Decimal | float | None,
    resolution_status: str | None = None,
    uma_status: str | None = None,
) -> bool | None:
    """Strict official resolution check (directly from Rust ``strategy.rs::official_up``).

    Requires ``closed == True``, exact terminal prices ``(1, 0)`` or ``(0, 1)``, AND at least
    one of ``resolution_status`` / ``uma_status`` equal to ``"resolved"``.
    """
    if not closed or yes_price is None or no_price is None:
        return None
    yp = Decimal(str(yes_price))
    np_ = Decimal(str(no_price))
    if yp == _D_ONE and np_ == _D_ZERO:
        yes_won = True
    elif yp == _D_ZERO and np_ == _D_ONE:
        yes_won = False
    else:
        return None
    resolved = any(
        isinstance(st, str) and st.strip().lower() == "resolved"
        for st in (resolution_status, uma_status)
    )
    return yes_won if resolved else None


def status_reserves_budget(status: str) -> bool:
    """Verified non-fills do not reserve budget; filled/uncertain orders do (Rust strategy.rs)."""
    return status not in {"rejected", "build_error", "not_filled_verified", "canceled"}
