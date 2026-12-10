"""NautilusTrader 2.0 100% Polymarket-native Pure-Poly strategy (zero Binance feed)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

from poly_mm.config import BuyOnlyMMConfig
from poly_mm.pure_mm import PurePolyParams, PurePolyStateMachine
from poly_mm.strategies.base import BasePolymarketStrategy


class PurePolyStrategy(BasePolymarketStrategy):
    """100% Polymarket-native orderbook strategy with zero external Binance feed."""

    STRATEGY_VERSION: ClassVar[str] = "1.0.0"
    STRATEGY_TYPE: ClassVar[str] = "pure_poly"
    DEFAULT_LABEL: ClassVar[str] = "Pure-Poly"
    REQUIRES_BINANCE_FEED: ClassVar[bool] = False
    PARAM_BLOCK_ATTR: ClassVar[str] = "pure_poly"

    def __init__(
        self,
        config: BuyOnlyMMConfig,
        *,
        use_binance_feed: bool | None = None,
        state_machine_factory: Callable[..., Any] | None = None,
    ) -> None:
        # PurePoly is strictly zero-Binance regardless of config.spot_instrument_id.
        _ = use_binance_feed
        super().__init__(
            config,
            use_binance_feed=False,
            state_machine_factory=state_machine_factory,
        )

    def _build_window_state_machine(
        self,
        *,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
    ) -> PurePolyStateMachine:
        pure_params = self._resolve_state_machine_params(
            {
                "order_size": self.params.clip_shares,
                "max_net_shares": self.params.max_net_shares,
                "taker_fee_theta": self.params.taker_fee_theta,
            },
            params_cls=PurePolyParams,
            factory=lambda overrides: PurePolyParams.for_interval(
                self.params.interval_mins, **overrides
            ),
        )
        return PurePolyStateMachine(
            condition_id=condition_id,
            window_start_ns=window_start_ns,
            window_end_ns=window_end_ns,
            params=pure_params,
        )


__all__ = ["PurePolyStrategy"]
