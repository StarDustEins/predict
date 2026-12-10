"""NautilusTrader 2.0 TWAP Variance-Collapse Endgame Harvester strategy."""

from __future__ import annotations

from typing import ClassVar

from poly_mm.strategies.base import BasePolymarketStrategy
from poly_mm.twap_endgame import TwapEndgameParams, TwapEndgameStateMachine


class TwapEndgameStrategy(BasePolymarketStrategy):
    """Final-60s TWAP variance-collapse endgame harvester strategy."""

    STRATEGY_VERSION: ClassVar[str] = "2.0.0"
    STRATEGY_TYPE: ClassVar[str] = "twap_endgame"
    DEFAULT_LABEL: ClassVar[str] = "TWAP-Endgame"
    REQUIRES_BINANCE_FEED: ClassVar[bool] = True
    ALLOW_MID_WINDOW_SPOT_ANCHOR_FALLBACK: ClassVar[bool] = False
    PARAM_BLOCK_ATTR: ClassVar[str] = "twap_endgame"

    def _build_window_state_machine(
        self,
        *,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
    ) -> TwapEndgameStateMachine:
        te_params = self._resolve_state_machine_params(
            {
                "interval_mins": self.params.interval_mins,
                "order_size": self.params.clip_shares,
                "max_net_shares": self.params.max_net_shares,
                "taker_fee_theta": self.params.taker_fee_theta,
                "twap_window_sec": self.params.twap_window_sec,
            },
            params_cls=TwapEndgameParams,
        )
        return TwapEndgameStateMachine(
            condition_id=condition_id,
            window_start_ns=window_start_ns,
            window_end_ns=window_end_ns,
            params=te_params,
            vol_estimator=self._vol_estimator,
            twap_tracker=self._spot_twap,
        )


__all__ = ["TwapEndgameStrategy"]
