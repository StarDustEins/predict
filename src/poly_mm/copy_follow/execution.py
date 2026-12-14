"""Post-only intent plans. Nothing here sends an order."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

try:
    from poly_mm.pricing import round_down_tick, round_up_tick
except ImportError:

    def round_down_tick(price: float, tick: float = 0.01) -> float:
        """Same Decimal floor as ``poly_mm.pricing.round_down_tick``."""
        d_price = Decimal(f"{price:.10f}")
        d_tick = Decimal(f"{tick:.10f}")
        ticks = (d_price / d_tick).to_integral_value(rounding=ROUND_FLOOR)
        return float(ticks * d_tick)

    def round_up_tick(price: float, tick: float = 0.01) -> float:
        """Same Decimal ceiling as ``poly_mm.pricing.round_up_tick``."""
        d_price = Decimal(f"{price:.10f}")
        d_tick = Decimal(f"{tick:.10f}")
        ticks = (d_price / d_tick).to_integral_value(rounding=ROUND_CEILING)
        return float(ticks * d_tick)


_MIN_LIMIT = 0.01


@dataclass(frozen=True, slots=True)
class Intent:
    alias: str
    condition_id: str
    token_id: str
    side: str
    kind: str
    status: str
    limit_price: float
    shares: float
    usdc: float
    ttl_sec: int
    target_price: float
    slippage: float
    best_bid: float
    best_ask: float
    tick_size: float
    tick_source: str


@dataclass(frozen=True, slots=True)
class PlanResult:
    intents: tuple[Intent, ...] = ()
    skip_reason: str | None = None


def _intent(
    *,
    alias: str,
    condition_id: str,
    token_id: str,
    side: str,
    kind: str,
    status: str,
    limit_price: float,
    shares: float,
    usdc: float,
    ttl_sec: int,
    target_price: float,
    slippage: float,
    best_bid: float,
    best_ask: float,
    tick_size: float,
    tick_source: str,
) -> Intent:
    return Intent(
        alias=alias,
        condition_id=condition_id,
        token_id=token_id,
        side=side,
        kind=kind,
        status=status,
        limit_price=limit_price,
        shares=shares,
        usdc=usdc,
        ttl_sec=ttl_sec,
        target_price=target_price,
        slippage=slippage,
        best_bid=best_bid,
        best_ask=best_ask,
        tick_size=tick_size,
        tick_source=tick_source,
    )


def plan_buy(
    *,
    alias: str,
    condition_id: str,
    token_id: str,
    target_price: float,
    shares: float,
    order_usdc: float,
    min_entry_price: float,
    max_entry_price: float,
    max_slippage: float,
    best_bid: float,
    best_ask: float,
    tick: float,
    tick_source: str,
) -> PlanResult:
    """Plan a post-only buy. The limit is never raised toward the ask.

    Tight books (slippage within the cap) rest for 120s. Wide books pull back
    for 300s. Either limit is then clamped to at least one tick below the ask.
    """
    if target_price < min_entry_price or target_price > max_entry_price:
        return PlanResult(skip_reason="price_band")
    if tick <= 0 or best_ask <= 0:
        return PlanResult(skip_reason="book_unavailable")

    slippage = best_ask - target_price
    if slippage <= max_slippage:
        raw_limit = min(best_bid + tick, target_price + max_slippage)
        ttl_sec = 120
        kind = "resting"
    else:
        raw_limit = target_price + 0.5 * max_slippage
        ttl_sec = 300
        kind = "pullback"

    ceiling = round_down_tick(best_ask - tick, tick)
    limit = round_down_tick(min(raw_limit, ceiling), tick)
    if limit < _MIN_LIMIT or limit >= best_ask:
        return PlanResult(skip_reason="post_only_would_cross")
    return PlanResult(
        intents=(
            _intent(
                alias=alias,
                condition_id=condition_id,
                token_id=token_id,
                side="BUY",
                kind=kind,
                status="would_rest",
                limit_price=limit,
                shares=shares,
                usdc=order_usdc,
                ttl_sec=ttl_sec,
                target_price=target_price,
                slippage=slippage,
                best_bid=best_bid,
                best_ask=best_ask,
                tick_size=tick,
                tick_source=tick_source,
            ),
        )
    )


def plan_sell(
    *,
    alias: str,
    condition_id: str,
    token_id: str,
    target_price: float,
    shares: float,
    order_usdc: float,
    best_bid: float,
    best_ask: float,
    tick: float,
    tick_source: str,
    remaining_shares: float | None,
) -> PlanResult:
    """Plan a 60s post-only sell strictly above the bid.

    When the target wallet's remaining size on the token is 0, also record a
    contingent exit at the bid. That second intent is not a fill.
    """
    if tick <= 0 or best_ask <= 0:
        return PlanResult(skip_reason="book_unavailable")
    slippage = best_ask - target_price
    limit = round_down_tick(best_ask - tick, tick)
    floor = round_up_tick(best_bid + tick, tick)
    if limit < floor or limit <= best_bid or limit >= best_ask or limit <= 0:
        return PlanResult(skip_reason="post_only_would_cross")

    intents = [
        _intent(
            alias=alias,
            condition_id=condition_id,
            token_id=token_id,
            side="SELL",
            kind="resting",
            status="would_rest",
            limit_price=limit,
            shares=shares,
            usdc=order_usdc,
            ttl_sec=60,
            target_price=target_price,
            slippage=slippage,
            best_bid=best_bid,
            best_ask=best_ask,
            tick_size=tick,
            tick_source=tick_source,
        )
    ]
    if remaining_shares is not None and remaining_shares <= 0:
        intents.append(
            _intent(
                alias=alias,
                condition_id=condition_id,
                token_id=token_id,
                side="SELL",
                kind="taker_exit",
                status="contingent",
                limit_price=best_bid,
                shares=shares,
                usdc=order_usdc,
                ttl_sec=0,
                target_price=target_price,
                slippage=slippage,
                best_bid=best_bid,
                best_ask=best_ask,
                tick_size=tick,
                tick_source=tick_source,
            )
        )
    return PlanResult(intents=tuple(intents))


def clip_live_order(
    intent: Intent,
    *,
    max_usdc: float,
    min_shares: float,
    min_usdc: float,
) -> Intent | None:
    """Cap a resting post-only intent to the live canary size.

    Contingent taker exits are not sent. Share size is rounded to 0.01.
    A one-cent bump is allowed when the tick would otherwise fall under the
    minimum notional, and the result must stay within five cents of the cap.
    """
    if intent.status != "would_rest" or intent.kind == "taker_exit":
        return None
    price = float(intent.limit_price)
    if price <= 0 or max_usdc <= 0:
        return None
    max_shares = min(float(intent.shares), (max_usdc + 0.05) / price)
    needed = max(min_shares, min_usdc / price)
    if max_shares + 1e-9 < needed:
        return None
    shares = math.floor(max_shares * 100) / 100
    if shares * price > max_usdc + 0.05:
        shares = math.floor((max_usdc / price) * 100) / 100
    if shares * price + 1e-9 < min_usdc:
        bumped = round(shares + 0.01, 2)
        if bumped <= float(intent.shares) + 1e-9 and bumped * price <= max_usdc + 0.05:
            shares = bumped
    usdc = round(shares * price, 4)
    if shares + 1e-9 < min_shares or usdc + 1e-9 < min_usdc or usdc > max_usdc + 0.05:
        return None
    return replace(intent, shares=shares, usdc=usdc, status="live_pending")
