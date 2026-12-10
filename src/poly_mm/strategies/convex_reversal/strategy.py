"""NautilusTrader 2.0 Impulse-Confirmed Convex Reversal Taker strategy."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

from poly_mm.config import BuyOnlyMMConfig
from poly_mm.convex_reversal import ConvexReversalParams, ConvexReversalStateMachine
from poly_mm.strategies.base import PolyStrategyBase


class ConvexReversalStrategy(PolyStrategyBase):
    """Strictly causal, 100% Buy-Only Impulse-Confirmed Convex Reversal Taker strategy."""

    STRATEGY_VERSION: ClassVar[str] = "1.0.0"
    STRATEGY_TYPE: ClassVar[str] = "convex_reversal"
    DEFAULT_LABEL: ClassVar[str] = "ConvexRev"
    REQUIRES_BINANCE_FEED: ClassVar[bool] = True
    PARAM_BLOCK_ATTR: ClassVar[str] = "convex_reversal"
    REQUIRE_HAR_MR_TRACKER: ClassVar[bool] = True

    def __init__(
        self,
        config: BuyOnlyMMConfig,
        *,
        use_binance_feed: bool | None = None,
        state_machine_factory: Callable[..., Any] | None = None,
        convex_params: ConvexReversalParams | dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            config,
            use_binance_feed=use_binance_feed,
            state_machine_factory=state_machine_factory,
        )
        self._convex_params_override: ConvexReversalParams | dict[str, Any] | None = convex_params

    def _build_window_state_machine(
        self,
        *,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
    ) -> ConvexReversalStateMachine:
        dur_sec = self._window_duration_sec(self.params.interval_mins)
        conv_params = self._resolve_state_machine_params(
            {
                "interval_mins": self.params.interval_mins,
                "entry_start_sec": round(0.15 * dur_sec, 2),
                "entry_cutoff_sec": round(0.15 * dur_sec, 2),
                "order_size": self.params.clip_shares,
                "max_net_shares": self.params.max_net_shares,
                "min_order_shares": max(
                    1.0, self.params.min_order_shares or self.params.clip_shares
                ),
                "taker_fee_theta": self.params.taker_fee_theta,
                "taker_slip_cap": self.params.taker_slip_cap,
                "min_merge_shares": max(1.0, self.params.min_merge_shares),
            },
            params_cls=ConvexReversalParams,
            explicit=self._convex_params_override,
        )
        return ConvexReversalStateMachine(
            condition_id=condition_id,
            window_start_ns=window_start_ns,
            window_end_ns=window_end_ns,
            params=conv_params,
            har_tracker=self._har_mr_tracker,
        )


__all__ = ["ConvexReversalStrategy"]
