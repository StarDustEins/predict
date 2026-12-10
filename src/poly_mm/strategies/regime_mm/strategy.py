"""NautilusTrader 2.0 Regime-Adaptive Fair-Value & Pre-Open TWAP strategy."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

from poly_mm.config import BuyOnlyMMConfig
from poly_mm.regime_mm import RegimeAdaptiveMMParams, RegimeAdaptiveMMStateMachine
from poly_mm.strategies.base import PolyStrategyBase


class RegimeAdaptiveMMStrategy(PolyStrategyBase):
    """Causal 3-state Regime-Adaptive Fair-Value & Pre-Open TWAP strategy (100% Buy-Only)."""

    STRATEGY_VERSION: ClassVar[str] = "1.0.0"
    STRATEGY_TYPE: ClassVar[str] = "regime_mm"
    DEFAULT_LABEL: ClassVar[str] = "Regime-MM"
    REQUIRES_BINANCE_FEED: ClassVar[bool] = True
    PREOPEN_QUOTE_LEAD_SEC: ClassVar[float] = 30.0
    PARAM_BLOCK_ATTR: ClassVar[str] = "regime_mm"
    REQUIRE_HAR_MR_TRACKER: ClassVar[bool] = True

    def __init__(
        self,
        config: BuyOnlyMMConfig,
        *,
        use_binance_feed: bool | None = None,
        state_machine_factory: Callable[..., Any] | None = None,
        regime_params: RegimeAdaptiveMMParams | dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            config,
            use_binance_feed=use_binance_feed,
            state_machine_factory=state_machine_factory,
        )
        self._explicit_regime_params: RegimeAdaptiveMMParams | dict[str, Any] | None = regime_params

    def _resolve_regime_params(self) -> RegimeAdaptiveMMParams:
        """Build ``RegimeAdaptiveMMParams`` from ``params.regime_mm`` or defaults."""
        base_overrides: dict[str, Any] = {
            "symbol": self.params.symbol,
            "interval_mins": self.params.interval_mins,
            "twap_window_sec": self.params.twap_window_sec,
            "order_size": self.params.clip_shares,
            "max_net_shares": self.params.max_net_shares,
            "taker_fee_theta": self.params.taker_fee_theta,
            "entry_min_price": self.params.entry_min_price,
            "entry_max_price": self.params.entry_max_price,
            "entry_cutoff_sec": self.params.entry_cutoff_sec,
        }
        if self.params.min_order_shares > 0.0:
            base_overrides["min_order_shares"] = min(
                self.params.min_order_shares,
                self.params.max_net_shares,
            )
        return self._resolve_state_machine_params(
            base_overrides,
            params_cls=RegimeAdaptiveMMParams,
            explicit=self._explicit_regime_params,
            use_model_validate=True,
        )

    def _build_window_state_machine(
        self,
        *,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
    ) -> RegimeAdaptiveMMStateMachine:
        regime_params = self._resolve_regime_params()
        return RegimeAdaptiveMMStateMachine(
            condition_id=condition_id,
            window_start_ns=window_start_ns,
            window_end_ns=window_end_ns,
            params=regime_params,
            tracker=self._har_mr_tracker,
            twap_tracker=self._spot_twap,
        )


__all__ = ["RegimeAdaptiveMMStrategy"]
