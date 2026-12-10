"""BTC 15m Convex reversal with a 49.5-cent trigger ask ceiling."""

from poly_mm.strategies.convex_reversal.strategy import ConvexReversalStrategy


class ConvexAsk495Strategy(ConvexReversalStrategy):
    """Buy a BTC 15m rebound when the trigger ask is at most 0.495."""

    STRATEGY_TYPE = "convex_ask495"
    DEFAULT_LABEL = "Convex-15m-Ask495"
