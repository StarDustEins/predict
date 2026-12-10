"""NautilusTrader 2.0 Optimized Almach BTC 5m Dual-Mode Buy-Only Strategy."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

from poly_mm.almach_btc5m import (
    AlmachBtc5mParams,
    AlmachBtc5mRegimeTracker,
    AlmachBtc5mStateMachine,
)
from poly_mm.config import BuyOnlyMMConfig
from poly_mm.strategies.base import BasePolymarketStrategy


class AlmachBtc5mStrategy(BasePolymarketStrategy):
    """Optimized Almach BTC 5m dual-mode (Mode A Endgame Maker + Mode B Pair-Arb) strategy."""

    STRATEGY_VERSION: ClassVar[str] = "2.0.0"
    STRATEGY_TYPE: ClassVar[str] = "almach_btc5m"
    DEFAULT_LABEL: ClassVar[str] = "Almach-5m"
    REQUIRES_BINANCE_FEED: ClassVar[bool] = True
    ALLOW_MID_WINDOW_SPOT_ANCHOR_FALLBACK: ClassVar[bool] = False
    PARAM_BLOCK_ATTR: ClassVar[str] = "almach_btc5m"

    def __init__(
        self,
        config: BuyOnlyMMConfig,
        *,
        use_binance_feed: bool | None = None,
        state_machine_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._almach_regime_tracker = AlmachBtc5mRegimeTracker()
        super().__init__(
            config,
            use_binance_feed=use_binance_feed,
            state_machine_factory=state_machine_factory,
        )

    def _build_window_state_machine(
        self,
        *,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
    ) -> AlmachBtc5mStateMachine:
        almach_params = self._resolve_state_machine_params(
            {
                "interval_mins": self.params.interval_mins,
                "order_size": self.params.clip_shares,
                "max_net_shares": self.params.max_net_shares,
                "min_order_shares": max(
                    1.0, self.params.min_order_shares or self.params.clip_shares
                ),
                "taker_fee_theta": self.params.taker_fee_theta,
                "twap_window_sec": self.params.twap_window_sec,
                "min_merge_shares": self.params.min_merge_shares,
            },
            params_cls=AlmachBtc5mParams,
        )
        return AlmachBtc5mStateMachine(
            condition_id=condition_id,
            window_start_ns=window_start_ns,
            window_end_ns=window_end_ns,
            params=almach_params,
            vol_estimator=self._vol_estimator,
            twap_tracker=self._spot_twap,
            regime_tracker=self._almach_regime_tracker,
            har_tracker=self._har_mr_tracker,
        )


__all__ = ["AlmachBtc5mStrategy"]
