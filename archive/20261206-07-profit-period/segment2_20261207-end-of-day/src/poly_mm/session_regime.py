"""Deterministic UTC session regime scheduler for intraday volatility & fakeout control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from poly_mm.config import StrategyParams

SessionName = Literal["day", "night", "late_night", "paused"]


@dataclass(frozen=True, slots=True)
class SessionProfile:
    """Resolved regime profile at a causal nanosecond timestamp."""

    name: SessionName
    utc_hour: int
    bj_hour: int
    pause_build: bool = False
    risk_mult: float = 1.0
    min_sigma_1m_bps: float = 0.0
    min_eth_rel_bps: float | None = None
    block_eth_opposite: bool = False
    max_fair_overpay_adjust: float = 0.0


def evaluate_session_regime(ts_ns: int, params: StrategyParams) -> SessionProfile:
    """Evaluate intraday regime profile from strict UTC timestamp (DST-free)."""
    utc_sec = max(0, int(ts_ns // 1_000_000_000))
    mod_day_min = (utc_sec % 86_400) // 60
    utc_hour = mod_day_min // 60
    bj_hour = (utc_hour + 8) % 24

    if not params.session_regime_enabled:
        return SessionProfile(
            name="day",
            utc_hour=utc_hour,
            bj_hour=bj_hour,
            pause_build=False,
            risk_mult=1.0,
            min_sigma_1m_bps=0.0,
            min_eth_rel_bps=params.cross_asset_min_rel_bps,
            block_eth_opposite=params.cross_asset_block_opposite,
            max_fair_overpay_adjust=0.0,
        )

    for start_min, end_min in params.session_pause_utc_ranges:
        if start_min <= mod_day_min < end_min:
            return SessionProfile(
                name="paused",
                utc_hour=utc_hour,
                bj_hour=bj_hour,
                pause_build=True,
                risk_mult=0.0,
                min_sigma_1m_bps=params.session_night_min_sigma_1m_bps,
                min_eth_rel_bps=params.session_night_min_eth_rel_bps,
                block_eth_opposite=params.cross_asset_block_opposite,
                max_fair_overpay_adjust=params.session_night_overpay_adjust,
            )

    if utc_hour in params.session_night_utc_hours:
        eff_min_rel = (
            params.session_night_min_eth_rel_bps
            if params.session_night_min_eth_rel_bps is not None
            else params.cross_asset_min_rel_bps
        )
        return SessionProfile(
            name="night",
            utc_hour=utc_hour,
            bj_hour=bj_hour,
            pause_build=False,
            risk_mult=params.session_night_risk_mult,
            min_sigma_1m_bps=params.session_night_min_sigma_1m_bps,
            min_eth_rel_bps=eff_min_rel,
            block_eth_opposite=params.cross_asset_block_opposite,
            max_fair_overpay_adjust=params.session_night_overpay_adjust,
        )

    if utc_hour < 13:
        return SessionProfile(
            name="day",
            utc_hour=utc_hour,
            bj_hour=bj_hour,
            pause_build=False,
            risk_mult=1.0,
            min_sigma_1m_bps=0.0,
            min_eth_rel_bps=params.cross_asset_min_rel_bps,
            block_eth_opposite=params.cross_asset_block_opposite,
            max_fair_overpay_adjust=0.0,
        )

    return SessionProfile(
        name="late_night",
        utc_hour=utc_hour,
        bj_hour=bj_hour,
        pause_build=False,
        risk_mult=params.session_late_night_risk_mult,
        min_sigma_1m_bps=0.0,
        min_eth_rel_bps=params.cross_asset_min_rel_bps,
        block_eth_opposite=params.cross_asset_block_opposite,
        max_fair_overpay_adjust=0.0,
    )


__all__ = [
    "SessionName",
    "SessionProfile",
    "evaluate_session_regime",
]
