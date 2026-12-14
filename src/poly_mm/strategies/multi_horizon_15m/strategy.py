"""NautilusTrader 2.0 Multi-Horizon BTC 15m strategy (C1 Core & D2 Scale-2)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

from poly_mm.config import BuyOnlyMMConfig
from poly_mm.multi_horizon_15m import MultiHorizon15mParams, MultiHorizon15mStateMachine
from poly_mm.paper import PaperBuyOnlyMMStrategy
from poly_mm.strategies.base import PolyStrategyBase


class MultiHorizon15mStrategy(PolyStrategyBase):
    """100% Buy-Only, Hold-to-Settlement Multi-Horizon BTC 15m strategy."""

    STRATEGY_VERSION: ClassVar[str] = "1.0.0"
    STRATEGY_TYPE: ClassVar[str] = "multi_horizon_15m"
    DEFAULT_LABEL: ClassVar[str] = "MultiHorizon-15m"
    REQUIRES_BINANCE_FEED: ClassVar[bool] = True
    ALLOW_MID_WINDOW_SPOT_ANCHOR_FALLBACK: ClassVar[bool] = False
    PARAM_BLOCK_ATTR: ClassVar[str] = "multi_horizon_15m"
    REQUIRE_HAR_MR_TRACKER: ClassVar[bool] = True

    def __init__(
        self,
        config: BuyOnlyMMConfig,
        *,
        use_binance_feed: bool | None = None,
        state_machine_factory: Callable[..., Any] | None = None,
        multi_horizon_params: MultiHorizon15mParams | dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            config,
            use_binance_feed=use_binance_feed,
            state_machine_factory=state_machine_factory,
        )
        self._mh_params_override: MultiHorizon15mParams | dict[str, Any] | None = (
            multi_horizon_params
        )

    def _build_window_state_machine(
        self,
        *,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
    ) -> MultiHorizon15mStateMachine:
        mh_params = self._resolve_state_machine_params(
            {
                "interval_mins": self.params.interval_mins,
                "taker_fee_theta": self.params.taker_fee_theta,
                "taker_slip_cap": self.params.taker_slip_cap,
                "min_order_shares": max(1.0, self.params.min_order_shares or 5.0),
                "default_equity_usdc": self.params.paper_initial_bankroll_usdc,
                "min_merge_shares": max(1.0, self.params.min_merge_shares),
            },
            params_cls=MultiHorizon15mParams,
            explicit=self._mh_params_override,
        )
        sm = MultiHorizon15mStateMachine(
            condition_id=condition_id,
            window_start_ns=window_start_ns,
            window_end_ns=window_end_ns,
            params=mh_params,
            har_tracker=self._har_mr_tracker,
            cross_asset_monitor=self._cross_asset_monitor,
        )
        bal = self._sizing_balances()
        if bal is not None:
            eq_usdc, free_usdc = bal
            sm.set_bankroll_context(
                eq_usdc,
                free_usdc,
                self._sizing_peak_equity_usdc(eq_usdc),
            )
        return sm


class PaperMultiHorizon15mStrategy(PaperBuyOnlyMMStrategy, MultiHorizon15mStrategy):
    """Native sandbox paper runner using the registered MultiHorizon15m state machine."""


__all__ = ["MultiHorizon15mStrategy", "PaperMultiHorizon15mStrategy"]
