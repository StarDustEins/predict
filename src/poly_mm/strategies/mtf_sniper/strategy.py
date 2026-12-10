"""NautilusTrader 2.0 Multi-Timeframe Trend + Settlement-Countdown Sniper strategy."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any, ClassVar

from poly_mm.config import BuyOnlyMMConfig
from poly_mm.ma_regime import MultiTimeframeMAEngine
from poly_mm.sniper_state_machine import SniperWindowStateMachine
from poly_mm.strategies.base import BasePolymarketStrategy


class MtfSniperStrategy(BasePolymarketStrategy):
    """Multi-timeframe trend & settlement-countdown directional sniper strategy."""

    STRATEGY_VERSION: ClassVar[str] = "2.0.0"
    STRATEGY_TYPE: ClassVar[str] = "mtf_sniper"
    DEFAULT_LABEL: ClassVar[str] = "Sniper"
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
        if self._use_binance_feed and self._ma_engine is None:
            self._ma_engine = (
                config.ma_engine
                if config.ma_engine is not None
                else MultiTimeframeMAEngine.from_params(self.params)
            )

    def _build_window_state_machine(
        self,
        *,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
    ) -> SniperWindowStateMachine:
        sniper_kwargs: dict[str, Any] = {
            "condition_id": condition_id,
            "window_start_ns": window_start_ns,
            "window_end_ns": window_end_ns,
            "params": self.params,
            "vol_estimator": self._vol_estimator,
            "twap_tracker": self._spot_twap,
            "ma_engine": self._ma_engine,
        }
        sniper_sig = inspect.signature(SniperWindowStateMachine.__init__).parameters
        if "cross_asset_monitor" in sniper_sig:
            sniper_kwargs["cross_asset_monitor"] = self._cross_asset_monitor
        if "chop_monitor" in sniper_sig:
            sniper_kwargs["chop_monitor"] = self._chop_monitor
        return SniperWindowStateMachine(**sniper_kwargs)


__all__ = ["MtfSniperStrategy"]
