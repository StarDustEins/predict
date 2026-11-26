"""Model constants, feature lists, and shared booster cache."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import lightgbm as lgb

DATA_DIR = Path(__file__).resolve().parents[4] / "data"
MODEL_VERSION = 7
DEFAULT_TRAIN_DAYS = 180
DEFAULT_HALF_LIFE_DAYS = 60.0
DEFAULT_L2 = 500.0
DEFAULT_CONT_ALPHA = 0.25
DEFAULT_CONT_L2 = 1200.0
PROBIT_TO_LOGIT_SCALE = 1.702

# v7 Dual-Fusion (F5) defaults: 5-anchor winner with cascade-safe residual gating
DEFAULT_FUSION_LIN_WEIGHT = 0.85
DEFAULT_FUSION_IND_WEIGHT = 0.15
DEFAULT_FUSION_RES_WEIGHT = 0.70
DEFAULT_RES_CLIP_ABS = 0.18
DEFAULT_RES_VOL_GATE_TAU = 1.4
DEFAULT_RES_VOL_GATE_SCALE = 0.8
DEFAULT_LGBM_SEEDS: tuple[int, ...] = (42, 137, 2026)
DEFAULT_LGBM_IND_ROUNDS = 100
DEFAULT_LGBM_RES_ROUNDS = 50
DEFAULT_OOF_BLOCKS = 5
DEFAULT_OOF_PURGE = 12

DEFAULT_LGBM_IND_PARAMS: dict[str, Any] = {
    "max_depth": 3,
    "num_leaves": 7,
    "learning_rate": 0.025,
    "min_child_samples": 500,
    "reg_lambda": 120.0,
    "reg_alpha": 5.0,
    "colsample_bytree": 0.45,
    "subsample": 0.70,
    "subsample_freq": 1,
}

DEFAULT_LGBM_RES_PARAMS: dict[str, Any] = {
    "max_depth": 3,
    "num_leaves": 6,
    "learning_rate": 0.02,
    "min_child_samples": 1000,
    "reg_lambda": 400.0,
    "reg_alpha": 15.0,
    "colsample_bytree": 0.40,
    "subsample": 0.70,
    "subsample_freq": 1,
}

_BOOSTER_CACHE: dict[str, tuple[list[lgb.Booster], list[lgb.Booster]]] = {}

DEFAULT_FEE_RATES: dict[str, float] = {
    "ETH": 0.01,
    "BTC": 0.05,
}

# Full 91 validated linear features:
# 12 Base + 14 MA-Ribbon + 24 BOLL/KC/MACD/KDJ/CCI/VWAP + 18 1m-Micro
# + 8 Rust v3 + 5 v3 Pin/Vol + 2 v4 Vol-Shock + 3 v5 Perp-Spot Basis
# + 5 v6 Top-of-Hour / NTM Final-Minute / Order-Flow Absorption
FEATURES: tuple[str, ...] = (
    # 1. Base Regime / Centered RSI / Multi-horizon Taker Flow (12)
    "tz_1m",
    "crsi_14",
    "crsi_60",
    "ema_dev_240",
    "clv_180",
    "tbi_5",
    "tbi_15",
    "tbi_60",
    "mfi_60",
    "qh_x_crsi60",
    "hvol_x_crsi60",
    "crsi60_cube",
    # 2. Multi-scale 5m MA Ribbon & Volume-MA climax (14)
    "ma_dev_5",
    "ma_dev_10",
    "ma_dev_20",
    "ma_dev_30",
    "ma_dev_60",
    "ma_dev_99",
    "ma_dev_220",
    "spread_30_99",
    "spread_99_220",
    "slope_ma30_30m",
    "slope_ma99_60m",
    "vol_spike_x_dev30",
    "vol_spike_x_dev99",
    "cross_ma30_15m",
    # 3. BOLL / Keltner / TTM / MACD / KDJ / CCI / VWAP (24)
    "boll_b_1m_20",
    "boll_b_1m_60",
    "boll_b_5m_20",
    "boll_pierce_1m_20",
    "boll_pierce_5m_20",
    "boll_reentry_1m_20",
    "boll_sqz_x_b_1m_20",
    "boll_wide_x_b_1m_20",
    "kc_z_1m_20",
    "kc_z_5m_20",
    "ttm_sqz_x_boll",
    "macd_hist_1m",
    "macd_hist_5m",
    "macd_hist_chg_1m",
    "kdj_k_1m_14",
    "kdj_j_1m_14",
    "kdj_k_5m_9",
    "kdj_j_5m_9",
    "kdj_kd_diff_1m_14",
    "cci_1m_20",
    "cci_5m_20",
    "vwap_dev_15m",
    "vwap_dev_60m",
    "vwap_dev_240m",
    # 4. 1-Minute Intra-5m Microstructure & CVD (18)
    "m1_ret_1m_z",
    "m1_ret_2m_z",
    "m1_ret_3m_z",
    "m1_ret_5m_z",
    "m1_late_vs_early",
    "m1_accel_1m",
    "m1_intra5_signed_er",
    "m1_clv_1m",
    "m1_wick_asym_1m",
    "m1_clv_5m",
    "m1_tbi_1m",
    "m1_tbi_2m",
    "m1_tbi_3m",
    "m1_tbi_accel",
    "m1_whale_x_ret1m",
    "m1_volsurge_x_ret1m",
    "m1_cvd_15m",
    "m1_cvd_60m",
    # 5. Rust v3 conservative max(10m,30m,60m) vol & T-1s head-start interactions (8)
    "v3_ret1m_maxvol",
    "v3_ret2m_maxvol",
    "v3_ret5m_maxvol",
    "v3_ma30_dev_maxvol",
    "v3_vol_regime_ratio",
    "v3_hs_x_boll20",
    "v3_hs_x_clv1m",
    "v3_hs_x_volsurge",
    # 6. v3 Asymmetric 3m Volatility-Scaled Pin-Bars & 1m Volume Trend Dynamics (5)
    "pin_uw_3m",
    "pin_lw_3m",
    "signed_vol_5m",
    "signed_vol_15m",
    "vol_ramp5_x_ret5",
    # 7. v4 1h-vs-7d Volatility-Shock Regime Interactions (2)
    "vs7d_x_ret5",
    "vs7d_x_crsi60",
    # 8. v5 Binance Perp-Spot Basis Impulse (3)
    "perp_basis_chg_1m_v",
    "perp_basis_chg_5m_v",
    "perp_basis_chg_15m_v",
    # 9. v6 Top-of-Hour Clock-Phase, NTM Final-Minute Push & Order-Flow Absorption (5)
    "toh_x_ret5",
    "toh_x_crsi60",
    "ntm_x_ret1",
    "ntm_x_tbi1",
    "tbi_ret_div_5m",
)

# 6 raw regime/clock context columns passed only to tree splitters (91 + 6 = 97)
TREE_CONTEXT_FEATURES: tuple[str, ...] = (
    "vol_shock_1h_7d",
    "shock_15m_7d",
    "perp_basis_bps",
    "z_hs",
    "ctx_hour_utc",
    "ctx_min_in_hour",
)

TREE_FEATURES: tuple[str, ...] = FEATURES + TREE_CONTEXT_FEATURES

# Warmup covers MA(220) on 5m (1100m) + full 24h rolling median (1440m)
MIN_WARMUP_1M_BARS = 1450


