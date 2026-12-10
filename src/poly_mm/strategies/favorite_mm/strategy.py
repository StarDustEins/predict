"""NautilusTrader 2.0 Buy-Only Favorite-Side Market Making strategy."""

from __future__ import annotations

from typing import ClassVar

from poly_mm.state_machine import WindowStateMachine
from poly_mm.strategies.base import BasePolymarketStrategy


class FavoriteMMStrategy(BasePolymarketStrategy):
    """Buy-only favorite-side market maker using Binance spot fair-value pricing."""

    STRATEGY_VERSION: ClassVar[str] = "1.0.0"
    STRATEGY_TYPE: ClassVar[str] = "favorite_mm"
    DEFAULT_LABEL: ClassVar[str] = "Favorite-MM"
    REQUIRES_BINANCE_FEED: ClassVar[bool] = True

    def _build_window_state_machine(
        self,
        *,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
    ) -> WindowStateMachine:
        return WindowStateMachine(
            condition_id=condition_id,
            window_start_ns=window_start_ns,
            window_end_ns=window_end_ns,
            params=self.params,
            vol_estimator=self._vol_estimator,
            twap_tracker=self._spot_twap,
            ma_engine=self._ma_engine,
            cross_asset_monitor=self._cross_asset_monitor,
            chop_monitor=self._chop_monitor,
        )


__all__ = ["FavoriteMMStrategy"]
