"""Fixed-notional post-only plans and forward paper matching."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

from poly_mm.copy_follow.config import WalletConfig
from poly_mm.copy_follow.execution import PlanResult, plan_buy, plan_sell
from poly_mm.copy_follow.feed import BookQuote
from poly_mm.copy_follow.signals import Signal


def fixed_plan(
    wallet: WalletConfig,
    signal: Signal,
    quote: BookQuote,
    *,
    target: float,
    min_shares: float,
    held: float,
) -> PlanResult:
    """Size at the actual resting limit, rounding down to stay within the cap."""
    if not 0 < signal.vwap < 1:
        return PlanResult(skip_reason="bad_price")
    common = dict(
        alias=wallet.alias,
        condition_id=signal.condition_id,
        token_id=signal.token_id,
        target_price=signal.vwap,
        shares=target / signal.vwap,
        order_usdc=target,
        best_bid=quote.best_bid,
        best_ask=quote.best_ask,
        tick=quote.tick,
        tick_source=quote.tick_source,
    )
    if signal.side == "BUY":
        plan = plan_buy(
            **common,
            min_entry_price=wallet.min_entry_price,
            max_entry_price=wallet.max_entry_price,
            max_slippage=wallet.max_slippage,
        )
    else:
        plan = plan_sell(**common, remaining_shares=held)
    if not plan.intents:
        return plan
    order = plan.intents[0]
    price = order.limit_price
    if price <= 0 or price >= 1:
        return PlanResult(skip_reason="bad_price")
    if order.side == "SELL" and signal.vwap - price > wallet.max_slippage + 1e-9:
        return PlanResult(skip_reason="sell_slippage")
    units = math.floor(target * 100 / price + 1e-9) / 100
    if units < min_shares:
        return PlanResult(skip_reason="min_shares")
    if order.side == "SELL" and units > held + 1e-9:
        return PlanResult(skip_reason="insufficient_local_shares")
    return PlanResult(intents=(replace(order, shares=units, usdc=units * price),))


def crosses_in_full(row: Any, payload: Any) -> bool:
    """Require visible opposing depth at or through the limit on a later poll."""
    if not isinstance(payload, dict):
        return False
    buy = row["side"] == "BUY"
    levels = payload.get("asks" if buy else "bids")
    if not isinstance(levels, list):
        return False
    depth = 0.0
    for level in levels:
        try:
            price, size = float(level["price"]), float(level["size"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (0 < price < 1 and 0 < size < math.inf):
            continue
        crosses = price <= row["limit_price"] if buy else price >= row["limit_price"]
        if crosses:
            depth += size
    return depth >= row["shares"]


def reserved(orders: list[Any], alias: str, condition: str | None = None) -> float:
    return sum(
        (order["shares"] - order["filled_shares"]) * order["limit_price"]
        for order in orders
        if order["alias"] == alias
        and order["side"] == "BUY"
        and (condition is None or order["condition_id"] == condition)
    )
