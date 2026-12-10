"""NautilusTrader 2.0 5-minute Pre-Open Mean-Reversion strategy."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

from poly_mm.config import BuyOnlyMMConfig
from poly_mm.har_mr_1h import HarMr1hTracker
from poly_mm.preopen_mr_5m import PreOpenMr5mParams, PreOpenMr5mStateMachine
from poly_mm.strategies.base import BasePolymarketStrategy


class PreOpenMr5mStrategy(BasePolymarketStrategy):
    """5-minute pre-open (-65s to -5s) mean-reversion taker strategy."""

    STRATEGY_VERSION: ClassVar[str] = "1.0.0"
    STRATEGY_TYPE: ClassVar[str] = "btc_5m_preopen_mr"
    DEFAULT_LABEL: ClassVar[str] = "PreOpen-MR-5m"
    REQUIRES_BINANCE_FEED: ClassVar[bool] = True
    PREOPEN_QUOTE_LEAD_SEC: ClassVar[float] = 120.0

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
        if self._har_mr_tracker is None:
            cfg_tracker = getattr(config, "har_mr_tracker", None)
            self._har_mr_tracker = cfg_tracker if cfg_tracker is not None else HarMr1hTracker()

    def _build_window_state_machine(
        self,
        *,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
    ) -> PreOpenMr5mStateMachine:
        po_overrides: dict[str, Any] = {
            "symbol": self.params.symbol,
            "interval_mins": self.params.interval_mins,
            "order_size": self.params.clip_shares,
            "max_net_shares": self.params.max_net_shares,
            "taker_fee_theta": self.params.taker_fee_theta,
        }
        if self.params.preopen_mr_5m:
            po_overrides.update(self.params.preopen_mr_5m)
        po_params = PreOpenMr5mParams(**po_overrides)
        return PreOpenMr5mStateMachine(
            condition_id=condition_id,
            window_start_ns=window_start_ns,
            window_end_ns=window_end_ns,
            params=po_params,
            tracker=self._har_mr_tracker,
            intel_hub=self._intel_hub,
        )


__all__ = ["PreOpenMr5mStrategy"]
