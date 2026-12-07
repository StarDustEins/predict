"""poly_mm: Polymarket Buy-Only Favorite-Side Market Making on NautilusTrader 2.0."""

from __future__ import annotations

import importlib
from typing import Any

from poly_mm import core, data, live, strategies
from poly_mm.backtest import run_ablation_suite, run_backtest
from poly_mm.chop_regime import ChopRegimeMonitor, ChopRegimeName, ChopRegimeSnapshot
from poly_mm.config import BuyOnlyMMConfig, StrategyParams
from poly_mm.cross_asset import CrossAssetConfirmMonitor, CrossAssetSnapshot
from poly_mm.merge_worker import BatchMergeRedeemWorker
from poly_mm.node import build_live_node
from poly_mm.service import (
    MergeRedeemRouter,
    MultiStrategyRuntime,
    PaperMonitorSpec,
    ServiceManifest,
    SharedWarmupCoordinator,
    StrategySlotSpec,
    build_multi_strategy_runtime,
    load_service_manifest,
)
from poly_mm.session_regime import SessionProfile, evaluate_session_regime
from poly_mm.sizing import BankrollTracker, SizingDecision, compute_dynamic_sizing
from poly_mm.strategy import BuyOnlyFavoriteMMStrategy

__version__ = "0.1.0"

__all__ = [
    "BankrollTracker",
    "BatchMergeRedeemWorker",
    "BuyOnlyFavoriteMMStrategy",
    "BuyOnlyMMConfig",
    "ChopRegimeMonitor",
    "ChopRegimeName",
    "ChopRegimeSnapshot",
    "CrossAssetConfirmMonitor",
    "CrossAssetSnapshot",
    "MergeRedeemRouter",
    "MultiStrategyRuntime",
    "PaperMonitorSpec",
    "ServiceManifest",
    "SessionProfile",
    "SharedWarmupCoordinator",
    "SizingDecision",
    "StrategyParams",
    "StrategySlotSpec",
    "__version__",
    "analytics",
    "build_live_node",
    "build_multi_strategy_runtime",
    "compute_dynamic_sizing",
    "core",
    "data",
    "evaluate_session_regime",
    "live",
    "load_service_manifest",
    "run_ablation_suite",
    "run_backtest",
    "strategies",
]


def __getattr__(name: str) -> Any:
    if name == "analytics":
        return importlib.import_module("poly_mm.analytics")
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
