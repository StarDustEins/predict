"""NautilusTrader 2.0 5-minute Pre-Open Mean-Reversion strategy."""

from __future__ import annotations

from typing import ClassVar

from poly_mm.preopen_mr_5m import PreOpenMr5mParams, PreOpenMr5mStateMachine
from poly_mm.strategies.base import BasePolymarketStrategy


class PreOpenMr5mStrategy(BasePolymarketStrategy):
    """5-minute pre-open (-65s to -5s) mean-reversion taker strategy."""

    STRATEGY_VERSION: ClassVar[str] = "1.0.0"
    STRATEGY_TYPE: ClassVar[str] = "btc_5m_preopen_mr"
    DEFAULT_LABEL: ClassVar[str] = "PreOpen-MR-5m"
    REQUIRES_BINANCE_FEED: ClassVar[bool] = True
    PREOPEN_QUOTE_LEAD_SEC: ClassVar[float] = 120.0
    PARAM_BLOCK_ATTR: ClassVar[str] = "preopen_mr_5m"
    REQUIRE_HAR_MR_TRACKER: ClassVar[bool] = True

    def _build_window_state_machine(
        self,
        *,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
    ) -> PreOpenMr5mStateMachine:
        po_params = self._resolve_state_machine_params(
            {
                "symbol": self.params.symbol,
                "interval_mins": self.params.interval_mins,
                "order_size": self.params.clip_shares,
                "max_net_shares": self.params.max_net_shares,
                "taker_fee_theta": self.params.taker_fee_theta,
            },
            params_cls=PreOpenMr5mParams,
        )
        return PreOpenMr5mStateMachine(
            condition_id=condition_id,
            window_start_ns=window_start_ns,
            window_end_ns=window_end_ns,
            params=po_params,
            tracker=self._har_mr_tracker,
            intel_hub=self._intel_hub,
        )


__all__ = ["PreOpenMr5mStrategy"]
