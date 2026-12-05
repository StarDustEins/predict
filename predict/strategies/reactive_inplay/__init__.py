"""Reactive high-frequency in-play 15m/5m cross-asset strategy & paper telemetry."""

from __future__ import annotations

from .features import (
    ALPHA_FEATURE_NAMES,
    MM_FEATURE_NAMES,
    VOL_FEATURE_NAMES,
    compute_asset_feature_frame,
    compute_single_point_features,
    polymarket_fee,
)
from .ma_system import (
    DEFAULT_5M_BOUNCE_ANCHORS,
    DEFAULT_15M_BOUNCE_ANCHORS,
    DEFAULT_HTF_MA_SPECS,
    MASnapshot,
    MASystemConfig,
    check_ma_exit_signal,
    compute_invalidation_breach_atr,
    compute_ma_series,
    compute_ma_snapshot,
    evaluate_ma_swing_exit,
)
from .model import (
    ReactiveBundle,
    fit_reactive_bundle,
    load_reactive_bundle,
    save_reactive_bundle,
)

__all__ = [
    "ALPHA_FEATURE_NAMES",
    "DEFAULT_5M_BOUNCE_ANCHORS",
    "DEFAULT_15M_BOUNCE_ANCHORS",
    "DEFAULT_HTF_MA_SPECS",
    "MASnapshot",
    "MASystemConfig",
    "MM_FEATURE_NAMES",
    "ReactiveBundle",
    "VOL_FEATURE_NAMES",
    "check_ma_exit_signal",
    "compute_asset_feature_frame",
    "compute_invalidation_breach_atr",
    "compute_ma_series",
    "compute_ma_snapshot",
    "compute_single_point_features",
    "evaluate_ma_swing_exit",
    "fit_reactive_bundle",
    "load_reactive_bundle",
    "polymarket_fee",
    "save_reactive_bundle",
]
