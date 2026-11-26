"""In-play model constants and feature lists."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import lightgbm as lgb

INPLAY_MODEL_VERSION = 1
DATA_DIR = Path(__file__).resolve().parents[4] / "data"

INPLAY_CORE_FEATURES: tuple[str, ...] = (
    "z_30m",
    "z_5m",
    "z_15m",
    "z_60m",
    "z_hl5",
    "z_hl30",
    "z_twap",
    "z_conservative",
    "move_bps",
    "ret_last1m_z",
    "ret_last2m_z",
    "accel_1m_z",
    "mono_frac",
    "path_eff",
    "pullback_from_ext",
    "pullback_ratio",
    "worst_adv_z",
    "last_bar_close_ext",
    "headstart_lead",
    "pre5m_ret_lead",
    "pre1m_ret_lead",
    "sig_30m_bps",
    "vol_ratio_5_30",
    "vol_ratio_5_60",
    "hl_ratio_5_30",
    "last_bar_vol_shock",
    "ofi_spot_1m",
    "ofi_spot_4m",
    "ofi_perp_1m",
    "ofi_perp_4m",
    "ofi_dual_1m",
    "vol_surge_4m",
    "vol_surge_1m",
    "last1m_vol_share",
    "trade_surge_1m",
    "perp_basis_chg_lead",
    "perp_basis_level_lead",
    "perp_lead_1m",
    "perp_spot_vol_ratio",
    "cross_z_30m",
    "cross_ret_1m",
    "cross_ofi_spot_1m",
    "cross_ofi_perp_1m",
    "cross_basis_chg",
    "rel_z_diff",
    "lead_is_up",
    "hour_sin",
    "hour_cos",
)

INPLAY_LGBM_SEEDS: tuple[int, ...] = (42, 137, 2026)
INPLAY_LGBM_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "learning_rate": 0.03,
    "num_leaves": 31,
    "max_depth": 5,
    "min_child_samples": 120,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.75,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "n_jobs": 4,
    "verbose": -1,
}

_INPLAY_BOOSTER_CACHE: dict[str, list[lgb.Booster]] = {}
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_4LN2 = 1.0 / math.sqrt(4.0 * math.log(2.0))
_SQRT_3 = math.sqrt(3.0)


