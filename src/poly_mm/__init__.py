"""poly_mm: Polymarket Buy-Only Favorite-Side Market Making on NautilusTrader 2.0."""

from __future__ import annotations

from poly_mm.backtest import run_ablation_suite, run_backtest
from poly_mm.config import BuyOnlyMMConfig, StrategyParams
from poly_mm.merge_worker import BatchMergeRedeemWorker
from poly_mm.node import build_live_node
from poly_mm.strategy import BuyOnlyFavoriteMMStrategy

__version__ = "0.1.0"

__all__ = [
    "BatchMergeRedeemWorker",
    "BuyOnlyFavoriteMMStrategy",
    "BuyOnlyMMConfig",
    "StrategyParams",
    "__version__",
    "build_live_node",
    "run_ablation_suite",
    "run_backtest",
]
