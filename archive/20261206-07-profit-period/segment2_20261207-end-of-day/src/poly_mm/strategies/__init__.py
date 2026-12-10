"""Modular NautilusTrader 2.0 per-strategy class hierarchy and central registry."""

from __future__ import annotations

from poly_mm.strategies.base import BasePolymarketStrategy
from poly_mm.strategies.favorite_mm import FavoriteMMStrategy
from poly_mm.strategies.har_mr_1h import HarMr1hStrategy
from poly_mm.strategies.mtf_sniper import MtfSniperStrategy
from poly_mm.strategies.preopen_mr_5m import PreOpenMr5mStrategy
from poly_mm.strategies.pure_poly import PurePolyStrategy
from poly_mm.strategies.registry import (
    StrategyRegistry,
    StrategySpec,
    default_registry,
    register_strategy,
)
from poly_mm.strategies.shadow import build_shadow_strategy, make_shadow_strategy_class
from poly_mm.strategies.twap_endgame import TwapEndgameStrategy

__all__ = [
    "BasePolymarketStrategy",
    "FavoriteMMStrategy",
    "HarMr1hStrategy",
    "MtfSniperStrategy",
    "PreOpenMr5mStrategy",
    "PurePolyStrategy",
    "StrategyRegistry",
    "StrategySpec",
    "TwapEndgameStrategy",
    "build_shadow_strategy",
    "default_registry",
    "make_shadow_strategy_class",
    "register_strategy",
]
