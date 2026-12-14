"""Order size from a target wallet's baseline and this account's caps."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SizeDecision:
    ok: bool
    reason: str | None
    order_usdc: float
    shares: float
    target_price: float
    baseline: float | None = None


def _reject(reason: str, target_price: float, baseline: float | None = None) -> SizeDecision:
    return SizeDecision(
        ok=False,
        reason=reason,
        order_usdc=0.0,
        shares=0.0,
        target_price=target_price,
        baseline=baseline,
    )


def size_buy(
    *,
    window_buy_usdc: float,
    baseline: float | None,
    total_equity_usdc: float,
    cash_buffer: float,
    weight: float,
    max_market_cap: float,
    local_market_exposure: float,
    capital_in_positions: float,
    target_price: float,
    min_order_usdc: float,
    min_shares: float,
) -> SizeDecision:
    """Size a buy from the target's USDC ratio and the local caps.

    ``baseline`` is ``max(synced_position_value, reference_equity_usdc)``.
    A missing or incomplete sync passes ``baseline=None`` and blocks the order.
    """
    if baseline is None or baseline <= 0:
        return _reject("no_position_baseline", target_price, baseline)
    if target_price <= 0:
        return _reject("bad_price", target_price, baseline)

    target_ratio = window_buy_usdc / baseline
    usable = total_equity_usdc * (1.0 - cash_buffer) - capital_in_positions
    wallet_budget = total_equity_usdc * weight
    market_room = total_equity_usdc * max_market_cap - local_market_exposure
    order_usdc = min(wallet_budget * target_ratio, market_room, usable)
    if order_usdc < 0:
        order_usdc = 0.0
    shares = order_usdc / target_price
    if order_usdc < min_order_usdc:
        return _reject("min_order_usdc", target_price, baseline)
    if shares < min_shares:
        return _reject("min_shares", target_price, baseline)
    return SizeDecision(
        ok=True,
        reason=None,
        order_usdc=order_usdc,
        shares=shares,
        target_price=target_price,
        baseline=baseline,
    )


def size_sell(
    *,
    sell_shares_target: float,
    pre_trade_token_shares: float | None,
    local_shares: float,
    target_price: float,
    min_order_usdc: float,
    min_shares: float,
) -> SizeDecision:
    """Sell the same share ratio of this alias's inventory, capped by what it holds.

    The ratio is ``sell_shares_target / pre_trade_token_shares`` from the position
    snapshot. A missing or non-positive snapshot size is ``no_position_baseline``.
    USDC alone is never used as the ratio.
    """
    if local_shares <= 0:
        return _reject("no_local_position", target_price)
    if pre_trade_token_shares is None or pre_trade_token_shares <= 0:
        return _reject("no_position_baseline", target_price)
    if target_price <= 0:
        return _reject("bad_price", target_price)
    ratio = sell_shares_target / pre_trade_token_shares
    if ratio < 0:
        ratio = 0.0
    shares = min(local_shares, local_shares * ratio)
    order_usdc = shares * target_price
    if order_usdc < min_order_usdc:
        return _reject("min_order_usdc", target_price)
    if shares < min_shares:
        return _reject("min_shares", target_price)
    return SizeDecision(
        ok=True,
        reason=None,
        order_usdc=order_usdc,
        shares=shares,
        target_price=target_price,
        baseline=pre_trade_token_shares,
    )
