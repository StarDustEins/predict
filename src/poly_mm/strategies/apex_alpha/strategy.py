"""NautilusTrader 2.0 ApexAlpha multi-sleeve flagship strategy."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

from poly_mm.apex_alpha import ApexAlphaParams, ApexAlphaStateMachine
from poly_mm.config import BuyOnlyMMConfig
from poly_mm.paper import PaperBuyOnlyMMStrategy
from poly_mm.strategies.base import PolyStrategyBase


class ApexAlphaStrategy(PolyStrategyBase):
    """Multi-sleeve, 100% Buy-Only, Hold-to-Settlement Calibrated-Kelly flagship strategy."""

    STRATEGY_VERSION: ClassVar[str] = "1.0.0"
    STRATEGY_TYPE: ClassVar[str] = "apex_alpha"
    DEFAULT_LABEL: ClassVar[str] = "ApexAlpha"
    REQUIRES_BINANCE_FEED: ClassVar[bool] = True
    PARAM_BLOCK_ATTR: ClassVar[str] = "apex_alpha"
    REQUIRE_HAR_MR_TRACKER: ClassVar[bool] = True

    def __init__(
        self,
        config: BuyOnlyMMConfig,
        *,
        use_binance_feed: bool | None = None,
        state_machine_factory: Callable[..., Any] | None = None,
        apex_params: ApexAlphaParams | dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            config,
            use_binance_feed=use_binance_feed,
            state_machine_factory=state_machine_factory,
        )
        self._apex_params_override: ApexAlphaParams | dict[str, Any] | None = apex_params

    def _build_window_state_machine(
        self,
        *,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
    ) -> ApexAlphaStateMachine:
        dur_sec = self._window_duration_sec(self.params.interval_mins)
        apex_params = self._resolve_state_machine_params(
            {
                "interval_mins": self.params.interval_mins,
                "entry_start_sec": round(min(45.0, 0.15 * dur_sec), 2),
                "entry_cutoff_sec": round(min(90.0, 0.15 * dur_sec), 2),
                "taker_fee_theta": self.params.taker_fee_theta,
                "taker_slip_cap": self.params.taker_slip_cap,
                "min_order_shares": max(1.0, self.params.min_order_shares or 5.0),
                "default_equity_usdc": self.params.paper_initial_bankroll_usdc,
                "min_merge_shares": max(1.0, self.params.min_merge_shares),
            },
            params_cls=ApexAlphaParams,
            explicit=self._apex_params_override,
        )
        sm = ApexAlphaStateMachine(
            condition_id=condition_id,
            window_start_ns=window_start_ns,
            window_end_ns=window_end_ns,
            params=apex_params,
            har_tracker=self._har_mr_tracker,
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


class PaperApexAlphaStrategy(PaperBuyOnlyMMStrategy, ApexAlphaStrategy):
    """Native sandbox paper runner using the registered ApexAlpha state machine."""


__all__ = ["ApexAlphaStrategy", "PaperApexAlphaStrategy"]
