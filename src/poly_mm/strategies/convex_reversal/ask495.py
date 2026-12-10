"""BTC 15m Convex reversal with a 49.5-cent trigger ask ceiling."""

from collections.abc import Callable
from typing import Any

from poly_mm.config import BuyOnlyMMConfig
from poly_mm.paper import PaperBuyOnlyMMStrategy
from poly_mm.strategies.convex_reversal.strategy import ConvexReversalStrategy


class ConvexAsk495Strategy(ConvexReversalStrategy):
    """Buy a BTC 15m rebound when the trigger ask is at most 0.495."""

    STRATEGY_TYPE = "convex_ask495"
    DEFAULT_LABEL = "Convex-15m-Ask495"
    ENTRY_MAX_PRICE = 0.495

    def __init__(
        self,
        config: BuyOnlyMMConfig,
        *,
        use_binance_feed: bool | None = None,
        state_machine_factory: Callable[..., Any] | None = None,
    ) -> None:
        # 由策略类锁定候选入场上限，避免只靠 JSON 配置决定规则。
        convex_params = dict(config.params.convex_reversal or {})
        convex_params["entry_max_price"] = self.ENTRY_MAX_PRICE
        super().__init__(
            config,
            use_binance_feed=use_binance_feed,
            state_machine_factory=state_machine_factory,
            convex_params=convex_params,
        )


class PaperConvexAsk495Strategy(PaperBuyOnlyMMStrategy, ConvexAsk495Strategy):
    """Native sandbox paper runner using the registered Ask495 state machine."""
