"""Modular NautilusTrader 2.0 per-strategy class hierarchy, protocols, and central registry."""

from __future__ import annotations

from poly_mm.strategies.almach_btc5m import AlmachBtc5mStrategy
from poly_mm.strategies.apex_alpha import ApexAlphaStrategy, PaperApexAlphaStrategy
from poly_mm.strategies.base import BasePolymarketStrategy, PolyStrategyBase
from poly_mm.strategies.convex_reversal import ConvexAsk495Strategy, ConvexReversalStrategy
from poly_mm.strategies.favorite_mm import FavoriteMMStrategy
from poly_mm.strategies.har_mr_1h import HarMr1hStrategy
from poly_mm.strategies.mtf_sniper import MtfSniperStrategy
from poly_mm.strategies.multi_horizon_15m import (
    MultiHorizon15mStrategy,
    PaperMultiHorizon15mStrategy,
)
from poly_mm.strategies.preopen_mr_5m import PreOpenMr5mStrategy
from poly_mm.strategies.protocols import (
    STRATEGY_PROTOCOLS,
    BacktestableProtocol,
    LifecycleTransitionProtocol,
    LifecycleTransitionResult,
    PolyStrategyProtocol,
    RiskManagedProtocol,
    StorageProtocol,
    StrategyRiskSnapshot,
    StrategyVersionInfo,
    TelegramPushProtocol,
    VersionedStrategyProtocol,
)
from poly_mm.strategies.pure_poly import PurePolyStrategy
from poly_mm.strategies.regime_mm import RegimeAdaptiveMMStrategy
from poly_mm.strategies.regime_mm_v2 import RegimeAdaptiveMMV2Strategy
from poly_mm.strategies.registry import (
    ProtocolComplianceReport,
    StrategyRegistry,
    StrategySpec,
    default_registry,
    register_strategy,
)
from poly_mm.strategies.shadow import build_shadow_strategy, make_shadow_strategy_class
from poly_mm.strategies.twap_endgame import TwapEndgameStrategy

__all__ = [
    "AlmachBtc5mStrategy",
    "ApexAlphaStrategy",
    "BacktestableProtocol",
    "BasePolymarketStrategy",
    "ConvexAsk495Strategy",
    "ConvexReversalStrategy",
    "FavoriteMMStrategy",
    "HarMr1hStrategy",
    "LifecycleTransitionProtocol",
    "LifecycleTransitionResult",
    "MtfSniperStrategy",
    "MultiHorizon15mStrategy",
    "PaperApexAlphaStrategy",
    "PaperMultiHorizon15mStrategy",
    "PolyStrategyBase",
    "PolyStrategyProtocol",
    "PreOpenMr5mStrategy",
    "ProtocolComplianceReport",
    "PurePolyStrategy",
    "RegimeAdaptiveMMStrategy",
    "RegimeAdaptiveMMV2Strategy",
    "RiskManagedProtocol",
    "STRATEGY_PROTOCOLS",
    "StorageProtocol",
    "StrategyRegistry",
    "StrategyRiskSnapshot",
    "StrategySpec",
    "StrategyVersionInfo",
    "TelegramPushProtocol",
    "TwapEndgameStrategy",
    "VersionedStrategyProtocol",
    "build_shadow_strategy",
    "default_registry",
    "make_shadow_strategy_class",
    "register_strategy",
]
