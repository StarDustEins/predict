"""Base NautilusTrader 2.0 Strategy class for modular Polymarket strategies."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

from nautilus_trader.model import InstrumentId

from poly_mm.config import BuyOnlyMMConfig
from poly_mm.strategy import BuyOnlyFavoriteMMStrategy, _WindowContext
from poly_mm.telegram import resolve_strategy_label


class BasePolymarketStrategy(BuyOnlyFavoriteMMStrategy):
    """Reusable NautilusTrader ``Strategy`` base class for Polymarket strategies.

    Inherits the full Polymarket order-lifecycle, cancel-on-move, fill accounting,
    merge/redeem, circuit-breaker, and telemetry machinery from
    :class:`BuyOnlyFavoriteMMStrategy` while replacing the monolithic
    ``if strategy_type == ...`` dispatch with a clean template-method hook
    (:meth:`_build_window_state_machine`) and explicit class-level metadata.
    """

    _is_registered_live_strategy: bool = True
    STRATEGY_TYPE: ClassVar[str] = "base"
    DEFAULT_LABEL: ClassVar[str] = "Polymarket"
    REQUIRES_BINANCE_FEED: ClassVar[bool] = False
    PREOPEN_QUOTE_LEAD_SEC: ClassVar[float] = 0.0
    ALLOW_MID_WINDOW_SPOT_ANCHOR_FALLBACK: ClassVar[bool] = True

    def __init__(
        self,
        config: BuyOnlyMMConfig,
        *,
        use_binance_feed: bool | None = None,
        state_machine_factory: Callable[..., Any] | None = None,
    ) -> None:
        effective_use_binance: bool | None = use_binance_feed
        if not self.REQUIRES_BINANCE_FEED and effective_use_binance is None:
            effective_use_binance = False
        super().__init__(
            config,
            use_binance_feed=effective_use_binance,
            state_machine_factory=state_machine_factory,
        )

    def _build_window_state_machine(
        self,
        *,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
    ) -> Any:
        """Template hook overridden by every concrete Polymarket strategy subclass."""
        msg = (
            f"{type(self).__name__} must implement _build_window_state_machine("
            "condition_id=..., window_start_ns=..., window_end_ns=...)"
        )
        raise NotImplementedError(msg)

    def _create_state_machine(
        self,
        *,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
    ) -> Any:
        """Construct per-window state machine, honoring injected test factories first."""
        if self._state_machine_factory is not None:
            return self._state_machine_factory(
                condition_id=condition_id,
                window_start_ns=window_start_ns,
                window_end_ns=window_end_ns,
                params=self.params,
            )
        return self._build_window_state_machine(
            condition_id=condition_id,
            window_start_ns=window_start_ns,
            window_end_ns=window_end_ns,
        )

    def _register_window(
        self,
        condition_id: str,
        up_instrument_id: InstrumentId,
        down_instrument_id: InstrumentId,
        window_start_ns: int,
        window_end_ns: int,
    ) -> _WindowContext:
        """Register window while honoring ``ALLOW_MID_WINDOW_SPOT_ANCHOR_FALLBACK``."""
        if self.ALLOW_MID_WINDOW_SPOT_ANCHOR_FALLBACK:
            return super()._register_window(
                condition_id=condition_id,
                up_instrument_id=up_instrument_id,
                down_instrument_id=down_instrument_id,
                window_start_ns=window_start_ns,
                window_end_ns=window_end_ns,
            )
        saved_spot_mid = self._last_spot_mid
        self._last_spot_mid = None
        try:
            return super()._register_window(
                condition_id=condition_id,
                up_instrument_id=up_instrument_id,
                down_instrument_id=down_instrument_id,
                window_start_ns=window_start_ns,
                window_end_ns=window_end_ns,
            )
        finally:
            self._last_spot_mid = saved_spot_mid

    def resolved_label(self) -> str:
        """Return the effective display label for this strategy instance."""
        custom = (self.config.strategy_label or "").strip() or (
            self.params.strategy_label or ""
        ).strip()
        return custom or self.DEFAULT_LABEL

    def _tg_strategy_label(self) -> str | None:
        custom = (self.config.strategy_label or "").strip() or (
            self.params.strategy_label or ""
        ).strip()
        return resolve_strategy_label(
            strategy_type=self.STRATEGY_TYPE,
            custom_label=custom or self.DEFAULT_LABEL,
        )

    def describe(self) -> dict[str, Any]:
        """Return structured metadata describing this NautilusTrader strategy instance."""
        return {
            "strategy_id": str(self.strategy_id),
            "strategy_type": self.STRATEGY_TYPE,
            "class_name": type(self).__name__,
            "symbol": self.params.symbol,
            "interval_mins": self.params.interval_mins,
            "use_binance_feed": self.use_binance_feed,
            "label": self.resolved_label(),
            "requires_binance_feed": self.REQUIRES_BINANCE_FEED,
            "preopen_quote_lead_sec": self.PREOPEN_QUOTE_LEAD_SEC,
            "allow_mid_window_spot_anchor_fallback": self.ALLOW_MID_WINDOW_SPOT_ANCHOR_FALLBACK,
        }
