"""Model constants, feature lists, per-symbol training specs, and shared booster cache."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb

DATA_DIR = Path(__file__).resolve().parents[4] / "data"
MODEL_VERSION = 8
DEFAULT_TRAIN_DAYS = 730
DEFAULT_HALF_LIFE_DAYS = 180.0
DEFAULT_L2 = 4500.0
DEFAULT_CONT_ALPHA = 0.25
DEFAULT_CONT_L2 = 1200.0
PROBIT_TO_LOGIT_SCALE = 1.702
CROSS_SYMBOL_MAP: dict[str, str] = {
    "ETH": "BTC",
    "BTC": "ETH",
}

# v7 Dual-Fusion (F5) defaults (optional when enable_lgbm=True)
DEFAULT_FUSION_LIN_WEIGHT = 0.85
DEFAULT_FUSION_IND_WEIGHT = 0.15
DEFAULT_FUSION_RES_WEIGHT = 0.0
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
    # 10. v7 Perp Orderflow & Basis-Level Mean-Reversion (8)
    "perp_basis_chg_3m_v",
    "perp_basis_z_60m",
    "perp_basis_z_360m",
    "perp_tbi_1m",
    "perp_tbi_5m",
    "perp_tbi_15m",
    "perp_spot_tbi_diff_1m",
    "perp_spot_tbi_diff_5m",
    # 11. v7 Cross-Asset (ETH<->BTC) Perp Basis Impulse & Level (6)
    "x_perp_basis_z_60m",
    "x_basis_chg_1m_v",
    "x_basis_chg_5m_v",
    "x_basis_chg_15m_v",
    "rel_basis_chg_1m_v",
    "rel_basis_chg_5m_v",
    # 12. v8 Wave/Swing Return & Consecutive 5m Streak Probability Distribution (18)
    "streak_emp_logit",
    "streak_5m_lin",
    "streak_5m_ge2",
    "streak_5m_ge3",
    "streak_5m_sq",
    "streak_wave_z",
    "wave_ret_15m_z",
    "wave_ret_30m_z",
    "wave_ret_1h_z",
    "wave_ret_2h_z",
    "wave_ret_4h_z",
    "wave_pos_x_amp_1h",
    "wave_pos_x_amp_4h",
    "wave_excursion_1h",
    "wave_excursion_4h",
    "up_density_30m",
    "up_density_1h",
    "streak_x_wave30m",
)

WAVE_STREAK_FEATURES: tuple[str, ...] = (
    "streak_emp_logit",
    "streak_5m_lin",
    "streak_5m_ge2",
    "streak_5m_ge3",
    "streak_5m_sq",
    "streak_wave_z",
    "wave_ret_15m_z",
    "wave_ret_30m_z",
    "wave_ret_1h_z",
    "wave_ret_2h_z",
    "wave_ret_4h_z",
    "wave_pos_x_amp_1h",
    "wave_pos_x_amp_4h",
    "wave_excursion_1h",
    "wave_excursion_4h",
    "up_density_30m",
    "up_density_1h",
    "streak_x_wave30m",
)

# 6 raw regime/clock context columns passed only to tree splitters (123 + 6 = 129)
TREE_CONTEXT_FEATURES: tuple[str, ...] = (
    "vol_shock_1h_7d",
    "shock_15m_7d",
    "perp_basis_bps",
    "z_hs",
    "ctx_hour_utc",
    "ctx_min_in_hour",
)

TREE_FEATURES: tuple[str, ...] = FEATURES + TREE_CONTEXT_FEATURES


def _feature_family(name: str) -> str:
    if name.startswith(("streak_", "wave_", "up_density_")):
        return "wave_streak"
    if name.startswith(("x_", "rel_")):
        return "cross_basis"
    if name.startswith("perp_"):
        return "perp_basis"
    if name.startswith(("toh_", "ntm_", "tbi_ret_div")):
        return "toh_ntm"
    if name.startswith("vs7d_x_"):
        return "vol_shock_inter"
    if any(
        tok in name
        for tok in ("pin_", "wick_", "tbi_", "signed_vol", "cvd", "vol_surge", "trade_intensity")
    ):
        return "orderflow_wick_pin"
    if name.startswith("v3_"):
        return "v3_headstart_inter"
    if name.startswith(("kdj_", "cci_", "crsi_", "macd_", "rsi_")):
        return "oscillators"
    if name.startswith(("boll_", "kc_", "ma_", "cross_", "vwap_", "dist_")):
        return "ma_boll_vwap"
    return "price_returns_bar"


_V8_OSCILLATORS: tuple[str, ...] = (
    "crsi_14",
    "crsi_60",
    "ema_dev_240",
    "clv_180",
    "mfi_60",
    "qh_x_crsi60",
    "hvol_x_crsi60",
    "crsi60_cube",
)

_V8_MA_BOLL: tuple[str, ...] = (
    "ma_dev_5",
    "ma_dev_10",
    "ma_dev_20",
    "ma_dev_30",
    "ma_dev_60",
    "boll_b_1m_20",
    "boll_b_5m_20",
    "kc_z_5m_20",
    "vwap_dev_15m",
    "vwap_dev_60m",
)

_V8_CLOCK_SHOCK: tuple[str, ...] = (
    "toh_x_ret5",
    "toh_x_crsi60",
    "vs7d_x_ret5",
    "vs7d_x_crsi60",
    "tbi_ret_div_5m",
)

# v8.0 Pure-Future per-coin feature sets (180d sharp-CLOB OOS + 613 real CLOB zero-leakage audit):
# - Eliminates ALL headstart-collinear last-1m features (m1_clv_1m, m1_ret_1m_z, ntm_x_ret1, tz_1m)
#   and Perp-Spot latency-illusion features (perp_basis_chg_*) already priced by CLOB MMs.
# - Anchors on Wave/Swing returns & empirical consecutive-5m streak probability distribution (18f).
# - ETH (41f): Wave & Streak (18) + Oscillators (8) + MA/BOLL/KC/VWAP (10) + Clock/VolShock (5).
# - BTC (31f): Wave & Streak (18) + Oscillators (8) + Clock/VolShock (5).
ETH_FEATURES: tuple[str, ...] = (
    WAVE_STREAK_FEATURES + _V8_OSCILLATORS + _V8_MA_BOLL + _V8_CLOCK_SHOCK
)

BTC_FEATURES: tuple[str, ...] = (
    WAVE_STREAK_FEATURES + _V8_OSCILLATORS + _V8_CLOCK_SHOCK
)

DEFAULT_PRUNED_FEATURES: tuple[str, ...] = ETH_FEATURES


@dataclass(frozen=True, slots=True)
class SymbolModelSpec:
    """Independent per-symbol training recipe (feature set, decay, regularization, fusion)."""

    symbol: str
    features: tuple[str, ...]
    train_days: int = DEFAULT_TRAIN_DAYS
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS
    l2: float = DEFAULT_L2
    cont_alpha: float = DEFAULT_CONT_ALPHA
    cont_l2: float = DEFAULT_CONT_L2
    enable_lgbm: bool = False
    pure_future_target: bool = True
    lin_weight: float = DEFAULT_FUSION_LIN_WEIGHT
    ind_weight: float = DEFAULT_FUSION_IND_WEIGHT
    res_weight: float = DEFAULT_FUSION_RES_WEIGHT
    notes: str = ""


ETH_MODEL_SPEC = SymbolModelSpec(
    symbol="ETH",
    features=ETH_FEATURES,
    train_days=730,
    half_life_days=180.0,
    l2=5000.0,
    cont_alpha=0.25,
    cont_l2=1200.0,
    enable_lgbm=False,
    pure_future_target=True,
    notes=(
        "ETH v8 专属 41 维纯未来均值回归模型"
        "（零 headstart 偏移泄漏 + 波段涨幅与 5m 连跌连涨概率分布 + 震荡/均线/时点）"
    ),
)

BTC_MODEL_SPEC = SymbolModelSpec(
    symbol="BTC",
    features=BTC_FEATURES,
    train_days=730,
    half_life_days=240.0,
    l2=4000.0,
    cont_alpha=0.25,
    cont_l2=1200.0,
    enable_lgbm=False,
    pure_future_target=True,
    notes=(
        "BTC v8 专属 31 维纯未来均值回归模型"
        "（零 headstart 偏移泄漏 + 波段涨幅与 5m 连跌连涨概率分布 + 震荡/时点）"
    ),
)

DEFAULT_MODEL_SPEC = SymbolModelSpec(
    symbol="DEFAULT",
    features=DEFAULT_PRUNED_FEATURES,
    train_days=730,
    half_life_days=180.0,
    l2=4500.0,
    cont_alpha=0.25,
    cont_l2=1200.0,
    enable_lgbm=False,
    pure_future_target=True,
    notes="通用 v8 41 维纯未来均值回归模型（波段涨幅 + 连跌连涨概率分布）",
)

SYMBOL_MODEL_SPECS: dict[str, SymbolModelSpec] = {
    "ETH": ETH_MODEL_SPEC,
    "BTC": BTC_MODEL_SPEC,
}


def model_spec_for(symbol: str) -> SymbolModelSpec:
    """Return the tailored training specification for ``symbol`` (with safe fallback)."""
    sym = symbol.strip().upper()
    return SYMBOL_MODEL_SPECS.get(sym, DEFAULT_MODEL_SPEC)


# Warmup covers MA(220) on 5m (1100m) + full 24h rolling median (1440m)
MIN_WARMUP_1M_BARS = 1450


