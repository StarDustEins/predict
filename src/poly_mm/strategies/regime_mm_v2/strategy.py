"""NautilusTrader 2.0 Regime-Adaptive Fair-Value & Pre-Open TWAP v2 strategy."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

from poly_mm.config import BuyOnlyMMConfig
from poly_mm.regime_mm_v2 import RegimeAdaptiveMMV2Params, RegimeAdaptiveMMV2StateMachine
from poly_mm.strategies.base import PolyStrategyBase


class RegimeAdaptiveMMV2Strategy(PolyStrategyBase):
    """Causal 3-state Regime-Adaptive Fair-Value & Pre-Open TWAP v2 strategy (100% Buy-Only)."""

    STRATEGY_VERSION: ClassVar[str] = "2.0.0"
    STRATEGY_TYPE: ClassVar[str] = "regime_mm_v2"
    DEFAULT_LABEL: ClassVar[str] = "Regime-MM-v2"
    REQUIRES_BINANCE_FEED: ClassVar[bool] = True
    PREOPEN_QUOTE_LEAD_SEC: ClassVar[float] = 30.0
    PARAM_BLOCK_ATTR: ClassVar[str] = "regime_mm_v2"
    REQUIRE_HAR_MR_TRACKER: ClassVar[bool] = True

    def __init__(
        self,
        config: BuyOnlyMMConfig,
        *,
        use_binance_feed: bool | None = None,
        state_machine_factory: Callable[..., Any] | None = None,
        regime_params: RegimeAdaptiveMMV2Params | dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            config,
            use_binance_feed=use_binance_feed,
            state_machine_factory=state_machine_factory,
        )
        self._explicit_regime_params: RegimeAdaptiveMMV2Params | dict[str, Any] | None = (
            regime_params
        )

    def _resolve_regime_params(self) -> RegimeAdaptiveMMV2Params:
        """Build ``RegimeAdaptiveMMV2Params`` from ``params.regime_mm_v2`` or defaults."""
        base_overrides: dict[str, Any] = {
            "symbol": self.params.symbol,
            "interval_mins": self.params.interval_mins,
            "twap_window_sec": self.params.twap_window_sec,
            "order_size": self.params.clip_shares,
            "max_net_shares": self.params.max_net_shares,
            "taker_fee_theta": self.params.taker_fee_theta,
            "entry_min_price": self.params.entry_min_price,
            "entry_max_price": self.params.entry_max_price,
        }
        if "entry_cutoff_sec" in self.params.model_fields_set:
            base_overrides["entry_cutoff_sec"] = self.params.entry_cutoff_sec
        if self.params.min_order_shares > 0.0:
            base_overrides["min_order_shares"] = min(
                self.params.min_order_shares,
                self.params.max_net_shares,
            )
        return self._resolve_state_machine_params(
            base_overrides,
            params_cls=RegimeAdaptiveMMV2Params,
            explicit=self._explicit_regime_params,
            use_model_validate=True,
        )

    def _build_window_state_machine(
        self,
        *,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
    ) -> RegimeAdaptiveMMV2StateMachine:
        regime_params = self._resolve_regime_params()
        return RegimeAdaptiveMMV2StateMachine(
            condition_id=condition_id,
            window_start_ns=window_start_ns,
            window_end_ns=window_end_ns,
            params=regime_params,
            tracker=self._har_mr_tracker,
            twap_tracker=self._spot_twap,
        )


__all__ = ["RegimeAdaptiveMMV2Strategy"]
