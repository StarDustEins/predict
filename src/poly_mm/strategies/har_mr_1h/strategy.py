"""NautilusTrader 2.0 1-hour HAR realized-volatility + pre-open MR strategy."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

from poly_mm.config import BuyOnlyMMConfig
from poly_mm.har_mr_1h import Btc1hHarMrParams, Btc1hHarMrStateMachine, HarMr1hTracker
from poly_mm.strategies.base import BasePolymarketStrategy


class HarMr1hStrategy(BasePolymarketStrategy):
    """1-hour HAR realized-volatility + pre-open mean-reversion taker strategy."""

    STRATEGY_VERSION: ClassVar[str] = "1.0.0"
    STRATEGY_TYPE: ClassVar[str] = "btc_1h_har_mr"
    DEFAULT_LABEL: ClassVar[str] = "HAR-MR-1h"
    REQUIRES_BINANCE_FEED: ClassVar[bool] = True

    def __init__(
        self,
        config: BuyOnlyMMConfig,
        *,
        use_binance_feed: bool | None = None,
        state_machine_factory: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__(
            config,
            use_binance_feed=use_binance_feed,
            state_machine_factory=state_machine_factory,
        )
        if self._har_mr_tracker is None:
            cfg_tracker = getattr(config, "har_mr_tracker", None)
            self._har_mr_tracker = cfg_tracker if cfg_tracker is not None else HarMr1hTracker()

    def _build_window_state_machine(
        self,
        *,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
    ) -> Btc1hHarMrStateMachine:
        har_overrides: dict[str, Any] = {
            "interval_mins": self.params.interval_mins,
            "order_size": self.params.clip_shares,
            "max_net_shares": self.params.max_net_shares,
            "taker_fee_theta": self.params.taker_fee_theta,
            "entry_min_price": self.params.entry_min_price,
        }
        if self.params.har_mr_1h:
            har_overrides.update(self.params.har_mr_1h)
        har_params = Btc1hHarMrParams(**har_overrides)
        return Btc1hHarMrStateMachine(
            condition_id=condition_id,
            window_start_ns=window_start_ns,
            window_end_ns=window_end_ns,
            params=har_params,
            tracker=self._har_mr_tracker,
        )


__all__ = ["HarMr1hStrategy"]
