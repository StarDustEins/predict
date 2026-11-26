"""Compatibility re-exports for the split ``inplay`` package."""

from .cli import (
    main,
    train_and_save_cli,
)
from .constants import (
    _INPLAY_BOOSTER_CACHE,
    _INV_SQRT_2,
    _INV_SQRT_4LN2,
    _SQRT_3,
    DATA_DIR,
    INPLAY_CORE_FEATURES,
    INPLAY_LGBM_PARAMS,
    INPLAY_LGBM_SEEDS,
    INPLAY_MODEL_VERSION,
)
from .dataset import (
    _prep_perp_1m,
    _prep_spot_1m,
    build_inplay_training_frame,
)
from .engine import (
    InPlayDecision,
    InPlayPreOpenPosition,
    InPlayTailConfig,
    InPlayTailEngine,
    SalvageSellPlan,
    compute_causal_twap_state,
    walk_orderbook_sell,
)
from .features import (
    BarWindowArrays,
    PerpWindowArrays,
    _clip,
    extract_inplay_features_fast,
)
from .mathops import (
    brownian_twap_variance_factor,
    default_inplay_model_path,
    logit,
    logit_arr,
    norm_cdf,
    norm_cdf_arr,
    sigmoid,
    sigmoid_arr,
)
from .model import (
    _binary_logloss,
    _get_inplay_boosters,
    fit_inplay_model,
    load_inplay_model,
    predict_inplay_prob,
    save_inplay_model,
)

__all__ = [
    "BarWindowArrays",
    "DATA_DIR",
    "INPLAY_CORE_FEATURES",
    "INPLAY_LGBM_PARAMS",
    "INPLAY_LGBM_SEEDS",
    "INPLAY_MODEL_VERSION",
    "InPlayDecision",
    "InPlayPreOpenPosition",
    "InPlayTailConfig",
    "InPlayTailEngine",
    "PerpWindowArrays",
    "SalvageSellPlan",
    "_INPLAY_BOOSTER_CACHE",
    "_INV_SQRT_2",
    "_INV_SQRT_4LN2",
    "_SQRT_3",
    "_binary_logloss",
    "_clip",
    "_get_inplay_boosters",
    "_prep_perp_1m",
    "_prep_spot_1m",
    "brownian_twap_variance_factor",
    "build_inplay_training_frame",
    "compute_causal_twap_state",
    "default_inplay_model_path",
    "extract_inplay_features_fast",
    "fit_inplay_model",
    "load_inplay_model",
    "logit",
    "logit_arr",
    "main",
    "norm_cdf",
    "norm_cdf_arr",
    "predict_inplay_prob",
    "save_inplay_model",
    "sigmoid",
    "sigmoid_arr",
    "train_and_save_cli",
    "walk_orderbook_sell",
]
