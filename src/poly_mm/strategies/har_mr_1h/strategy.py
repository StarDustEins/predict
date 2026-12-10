"""NautilusTrader 2.0 1-hour HAR realized-volatility + pre-open MR strategy."""

from __future__ import annotations

from typing import ClassVar

from poly_mm.har_mr_1h import Btc1hHarMrParams, Btc1hHarMrStateMachine
from poly_mm.strategies.base import BasePolymarketStrategy


class HarMr1hStrategy(BasePolymarketStrategy):
    """1-hour HAR realized-volatility + pre-open mean-reversion taker strategy."""

    STRATEGY_VERSION: ClassVar[str] = "1.0.0"
    STRATEGY_TYPE: ClassVar[str] = "btc_1h_har_mr"
    DEFAULT_LABEL: ClassVar[str] = "HAR-MR-1h"
    REQUIRES_BINANCE_FEED: ClassVar[bool] = True
    PARAM_BLOCK_ATTR: ClassVar[str] = "har_mr_1h"
    REQUIRE_HAR_MR_TRACKER: ClassVar[bool] = True

    def _build_window_state_machine(
        self,
        *,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
    ) -> Btc1hHarMrStateMachine:
        har_params = self._resolve_state_machine_params(
            {
                "interval_mins": self.params.interval_mins,
                "order_size": self.params.clip_shares,
                "max_net_shares": self.params.max_net_shares,
                "taker_fee_theta": self.params.taker_fee_theta,
                "entry_min_price": self.params.entry_min_price,
            },
            params_cls=Btc1hHarMrParams,
        )
        return Btc1hHarMrStateMachine(
            condition_id=condition_id,
            window_start_ns=window_start_ns,
            window_end_ns=window_end_ns,
            params=har_params,
            tracker=self._har_mr_tracker,
        )


__all__ = ["HarMr1hStrategy"]
