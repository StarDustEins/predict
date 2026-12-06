"""poly_mm: Polymarket Buy-Only Favorite-Side Market Making on NautilusTrader 2.0."""

from __future__ import annotations

from poly_mm.backtest import run_ablation_suite, run_backtest
from poly_mm.config import BuyOnlyMMConfig, StrategyParams
from poly_mm.merge_worker import BatchMergeRedeemWorker
from poly_mm.node import build_live_node
from poly_mm.sizing import BankrollTracker, SizingDecision, compute_dynamic_sizing
from poly_mm.strategy import BuyOnlyFavoriteMMStrategy

__version__ = "0.1.0"

__all__ = [
    "BankrollTracker",
    "BatchMergeRedeemWorker",
    "BuyOnlyFavoriteMMStrategy",
    "BuyOnlyMMConfig",
    "SizingDecision",
    "StrategyParams",
    "__version__",
    "build_live_node",
    "compute_dynamic_sizing",
    "run_ablation_suite",
    "run_backtest",
]
