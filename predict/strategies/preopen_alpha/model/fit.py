"""Model fitting, purged-OOF fusion, persistence, and loading."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..events import (
    DEFAULT_JUMP_15M_GAMMA,
    DEFAULT_JUMP_15M_TAU,
    DEFAULT_MACRO_SHOCK_MULT,
    DEFAULT_VOL_SHOCK_GAMMA,
    DEFAULT_VOL_SHOCK_TAU,
)
from .constants import (
    _BOOSTER_CACHE,
    DATA_DIR,
    DEFAULT_CONT_ALPHA,
    DEFAULT_CONT_L2,
    DEFAULT_FEE_RATES,
    DEFAULT_FUSION_IND_WEIGHT,
    DEFAULT_FUSION_LIN_WEIGHT,
    DEFAULT_FUSION_RES_WEIGHT,
    DEFAULT_HALF_LIFE_DAYS,
    DEFAULT_L2,
    DEFAULT_LGBM_IND_PARAMS,
    DEFAULT_LGBM_IND_ROUNDS,
    DEFAULT_LGBM_RES_PARAMS,
    DEFAULT_LGBM_RES_ROUNDS,
    DEFAULT_LGBM_SEEDS,
    DEFAULT_OOF_BLOCKS,
    DEFAULT_OOF_PURGE,
    DEFAULT_RES_CLIP_ABS,
    DEFAULT_RES_VOL_GATE_SCALE,
    DEFAULT_RES_VOL_GATE_TAU,
    DEFAULT_TRAIN_DAYS,
    FEATURES,
    MODEL_VERSION,
    PROBIT_TO_LOGIT_SCALE,
    TREE_FEATURES,
)
from .features import training_frame
from .mathops import sigmoid


def fit_fixed_offset_logistic(
    x: np.ndarray,
    y: np.ndarray,
    offset: np.ndarray,
    *,
    l2: float = DEFAULT_L2,
    sample_weight: np.ndarray | None = None,
    z_fut: np.ndarray | None = None,
    cont_alpha: float = 0.0,
    cont_l2: float = DEFAULT_CONT_L2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Zero-intercept weighted Newton-IRLS L2 logistic + optional continuous-drift Ridge blend.

    Returns ``(coef, scale, mean, n_eff)`` where ``coef`` is a single unified standardized logit
    coefficient vector ready for ``((x - mean) / scale) @ coef``.
    """
    n = len(y)
    if sample_weight is None:
        sw = np.ones(n, dtype=float)
    else:
        sw = np.asarray(sample_weight, dtype=float)
    sw_sum = float(np.sum(sw))
    sw_sq_sum = float(np.sum(sw**2))
    n_eff = (sw_sum * sw_sum) / max(sw_sq_sum, 1e-12)
    sw_n = sw * (n / max(sw_sum, 1e-12))

    mean = np.average(x, axis=0, weights=sw_n)
    var = np.average((x - mean) ** 2, axis=0, weights=sw_n)
    scale = np.sqrt(np.maximum(var, 1e-16))
    xs = (x - mean) / scale
    d = xs.shape[1]

    # Scale regularization inversely with effective sample ratio so L2 strength stays invariant
    ratio = n / max(n_eff, 1.0)
    eff_l2 = float(l2) * ratio
    w_bin = np.zeros(d, dtype=float)
    eye = eff_l2 * np.eye(d, dtype=float)
    for _ in range(30):
        p = np.asarray(sigmoid(offset + xs @ w_bin), dtype=float)
        wt = sw_n * np.clip(p * (1.0 - p), 1e-6, 0.25)
        grad = xs.T @ (sw_n * (p - y)) + eff_l2 * w_bin
        hess = (xs.T * wt) @ xs + eye
        step = np.linalg.solve(hess, grad)
        w_bin -= step
        if float(np.max(np.abs(step))) < 1e-8:
            break

    if cont_alpha <= 0.0 or z_fut is None:
        return w_bin, scale, mean, float(n_eff)

    eff_cont_l2 = float(cont_l2) * ratio
    w_z = np.linalg.solve(
        (xs.T * sw_n) @ xs + eff_cont_l2 * np.eye(d, dtype=float),
        xs.T @ (sw_n * np.asarray(z_fut, dtype=float)),
    )
    w_cont = PROBIT_TO_LOGIT_SCALE * w_z
    w_comb = (1.0 - float(cont_alpha)) * w_bin + float(cont_alpha) * w_cont
    return w_comb, scale, mean, float(n_eff)


def _normalize_weights(sw: np.ndarray) -> np.ndarray:
    arr = np.asarray(sw, dtype=float)
    total = float(np.sum(arr))
    return arr * (len(arr) / max(total, 1e-12))


def _fit_lgbm_bagged_strings(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    sw_n: np.ndarray,
    init_tr: np.ndarray,
    cols: list[str],
    *,
    params: dict[str, Any],
    num_boost_round: int,
    seeds: tuple[int, ...] = DEFAULT_LGBM_SEEDS,
) -> list[str]:
    x32 = np.asarray(x_tr, dtype=np.float32)
    y32 = np.asarray(y_tr, dtype=np.float32)
    init64 = np.asarray(init_tr, dtype=np.float64)
    model_strings: list[str] = []
    for sd in seeds:
        dtrain = lgb.Dataset(
            x32,
            label=y32,
            weight=sw_n,
            init_score=init64,
            feature_name=cols,
            free_raw_data=True,
        )
        full_params = {
            "objective": "binary",
            "boosting_type": "gbdt",
            "boost_from_average": False,
            "verbosity": -1,
            "n_jobs": -1,
            "seed": sd,
            "bagging_seed": sd + 11,
            "feature_fraction_seed": sd + 23,
            **params,
        }
        bst = lgb.train(full_params, dtrain, num_boost_round=num_boost_round)
        model_strings.append(bst.model_to_string())
    return model_strings


def _compute_purged_oof_linear(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    off_tr: np.ndarray,
    z_tr: np.ndarray,
    sw: np.ndarray,
    *,
    l2: float,
    cont_alpha: float,
    cont_l2: float,
    n_blocks: int = DEFAULT_OOF_BLOCKS,
    purge: int = DEFAULT_OOF_PURGE,
) -> np.ndarray:
    """Chronological block-OOF linear tilts with purge gap for leak-free residual boosting."""
    n = len(y_tr)
    oof = np.zeros(n, dtype=float)
    edges = np.linspace(0, n, n_blocks + 1, dtype=int)
    for k in range(n_blocks):
        a, b = int(edges[k]), int(edges[k + 1])
        mask_fit = np.ones(n, dtype=bool)
        mask_fit[max(0, a - purge) : min(n, b + purge)] = False
        coef, scale, mean, _ = fit_fixed_offset_logistic(
            x_tr[mask_fit],
            y_tr[mask_fit],
            off_tr[mask_fit],
            l2=l2,
            sample_weight=sw[mask_fit],
            z_fut=z_tr[mask_fit],
            cont_alpha=cont_alpha,
            cont_l2=cont_l2,
        )
        oof[a:b] = np.clip(((x_tr[a:b] - mean) / scale) @ coef, -4.0, 4.0)
    return oof


def _get_fusion_boosters(model: dict) -> tuple[list[lgb.Booster], list[lgb.Booster]] | None:
    fusion = model.get("lgbm_fusion")
    if not fusion:
        return None
    ind_strs: list[str] = list(fusion.get("ind_models", ()))
    res_strs: list[str] = list(fusion.get("res_models", ()))
    if not ind_strs and not res_strs:
        return None
    h = hashlib.sha256()
    for s in ind_strs:
        h.update(b"I:")
        h.update(s.encode("utf-8"))
    for s in res_strs:
        h.update(b"R:")
        h.update(s.encode("utf-8"))
    key = h.hexdigest()
    cached = _BOOSTER_CACHE.get(key)
    if cached is not None:
        return cached
    ind_boosters = [lgb.Booster(model_str=s) for s in ind_strs]
    res_boosters = [lgb.Booster(model_str=s) for s in res_strs]
    if len(_BOOSTER_CACHE) > 16:
        _BOOSTER_CACHE.clear()
    _BOOSTER_CACHE[key] = (ind_boosters, res_boosters)
    return ind_boosters, res_boosters


def _gate_residual_scalar(
    res: float,
    vol_shock_1h_7d: float,
    shock_15m_7d: float,
    *,
    clip_abs: float = DEFAULT_RES_CLIP_ABS,
    vol_gate_tau: float = DEFAULT_RES_VOL_GATE_TAU,
    vol_gate_scale: float = DEFAULT_RES_VOL_GATE_SCALE,
) -> float:
    r = min(max(float(res), -clip_abs), clip_abs)
    shock = max(float(vol_shock_1h_7d), float(shock_15m_7d))
    excess = max(shock - vol_gate_tau, 0.0)
    mult = 1.0 / (1.0 + (excess / vol_gate_scale) ** 2)
    return r * mult


def _gate_residual_vec(
    res: np.ndarray,
    vol_shock_1h_7d: np.ndarray,
    shock_15m_7d: np.ndarray,
    *,
    clip_abs: float = DEFAULT_RES_CLIP_ABS,
    vol_gate_tau: float = DEFAULT_RES_VOL_GATE_TAU,
    vol_gate_scale: float = DEFAULT_RES_VOL_GATE_SCALE,
) -> np.ndarray:
    r = np.clip(np.asarray(res, dtype=float), -clip_abs, clip_abs)
    shock = np.maximum(
        np.asarray(vol_shock_1h_7d, dtype=float),
        np.asarray(shock_15m_7d, dtype=float),
    )
    excess = np.maximum(shock - vol_gate_tau, 0.0)
    mult = 1.0 / (1.0 + (excess / vol_gate_scale) ** 2)
    return r * mult


def model_path_for(symbol: str) -> Path:
    return DATA_DIR / f"preopen_alpha_{symbol.lower()}_model.json"


def load_perp_1m(symbol: str) -> pd.DataFrame | None:
    """Load local Binance USD-M Perpetual Futures 1m parquet if present."""
    parquet = DATA_DIR / f"{symbol.lower()}_perp_1m.parquet"
    if not parquet.exists():
        return None
    return pd.read_parquet(parquet)


def fit_model(
    raw: pd.DataFrame,
    *,
    symbol: str = "ETH",
    raw_perp: pd.DataFrame | None = None,
    train_end: str | None = None,
    train_days: int | None = DEFAULT_TRAIN_DAYS,
    half_life_days: float | None = DEFAULT_HALF_LIFE_DAYS,
    l2: float = DEFAULT_L2,
    cont_alpha: float = DEFAULT_CONT_ALPHA,
    cont_l2: float = DEFAULT_CONT_L2,
    enable_lgbm: bool = True,
) -> dict:
    """Train a strictly causal v7 Dual-Fusion (F5) fixed-offset residual-alpha model.

    Combines the 91-feature Ridge-Logit + Continuous-Drift linear backbone with
    3-seed bagged independent shallow LightGBM (``IndBag``) and 3-seed bagged
    two-stage residual LightGBM (``ResHeavy``) over 97 features, protected by
    symmetric residual clipping and smooth high-vol cascade gating.
    """
    perp_df = load_perp_1m(symbol) if raw_perp is None else raw_perp
    frame = training_frame(raw, raw_perp=perp_df)
    if frame.empty:
        raise ValueError(f"preopen-alpha-5m ({symbol}) 无可用训练样本")

    end_ts = frame.index.max() if train_end is None else pd.Timestamp(train_end)
    if train_end is not None:
        train = frame[frame.index < end_ts]
    else:
        train = frame

    if train_days is not None and train_days > 0:
        start_ts = end_ts - pd.Timedelta(days=int(train_days))
        train = train[train.index >= start_ts]

    if len(train) < 2000:
        raise ValueError(f"preopen-alpha-5m ({symbol}) 训练样本不足: {len(train)}")

    if half_life_days is not None and half_life_days > 0.0:
        age_days = np.maximum(
            (end_ts - train.index).total_seconds().to_numpy(dtype=float) / 86400.0,
            0.0,
        )
        sw = np.power(0.5, age_days / float(half_life_days))
    else:
        sw = np.ones(len(train), dtype=float)

    x_tr = train.loc[:, list(FEATURES)].to_numpy(dtype=float)
    y_tr = train["up_twap"].to_numpy(dtype=float)
    z_tr = train["fut_z"].to_numpy(dtype=float)
    off_tr = train["logit_mm"].to_numpy(dtype=float)
    coef, scale, mean, n_eff = fit_fixed_offset_logistic(
        x_tr,
        y_tr,
        off_tr,
        l2=l2,
        sample_weight=sw,
        z_fut=z_tr,
        cont_alpha=cont_alpha,
        cont_l2=cont_l2,
    )

    lgbm_fusion: dict[str, Any] | None = None
    if enable_lgbm:
        sw_n = _normalize_weights(sw)
        tree_cols = list(TREE_FEATURES)
        x_tree = train.loc[:, tree_cols].to_numpy(dtype=np.float32)
        ind_models = _fit_lgbm_bagged_strings(
            x_tree,
            y_tr,
            sw_n,
            off_tr,
            tree_cols,
            params=DEFAULT_LGBM_IND_PARAMS,
            num_boost_round=DEFAULT_LGBM_IND_ROUNDS,
            seeds=DEFAULT_LGBM_SEEDS,
        )
        oof_lin = _compute_purged_oof_linear(
            x_tr,
            y_tr,
            off_tr,
            z_tr,
            sw,
            l2=l2,
            cont_alpha=cont_alpha,
            cont_l2=cont_l2,
        )
        res_models = _fit_lgbm_bagged_strings(
            x_tree,
            y_tr,
            sw_n,
            off_tr + oof_lin,
            tree_cols,
            params=DEFAULT_LGBM_RES_PARAMS,
            num_boost_round=DEFAULT_LGBM_RES_ROUNDS,
            seeds=DEFAULT_LGBM_SEEDS,
        )
        ind_bst = [lgb.Booster(model_str=s) for s in ind_models]
        res_bst = [lgb.Booster(model_str=s) for s in res_models]
        ind_tr_raw = sum(
            np.asarray(b.predict(x_tree, raw_score=True), dtype=float) for b in ind_bst
        ) / max(len(ind_bst), 1)
        res_tr_raw = sum(
            np.asarray(b.predict(x_tree, raw_score=True), dtype=float) for b in res_bst
        ) / max(len(res_bst), 1)
        ind_mean = float(np.average(ind_tr_raw, weights=sw_n))
        res_mean = float(np.average(res_tr_raw, weights=sw_n))
        lgbm_fusion = {
            "arch": "F5_dual_fusion_v7",
            "tree_centered": True,
            "ind_mean": round(ind_mean, 8),
            "res_mean": round(res_mean, 8),
            "tree_features": tree_cols,
            "lin_weight": DEFAULT_FUSION_LIN_WEIGHT,
            "ind_weight": DEFAULT_FUSION_IND_WEIGHT,
            "res_weight": DEFAULT_FUSION_RES_WEIGHT,
            "res_clip_abs": DEFAULT_RES_CLIP_ABS,
            "res_vol_gate_tau": DEFAULT_RES_VOL_GATE_TAU,
            "res_vol_gate_scale": DEFAULT_RES_VOL_GATE_SCALE,
            "seeds": list(DEFAULT_LGBM_SEEDS),
            "ind_rounds": DEFAULT_LGBM_IND_ROUNDS,
            "res_rounds": DEFAULT_LGBM_RES_ROUNDS,
            "ind_models": ind_models,
            "res_models": res_models,
        }

    sym = symbol.upper()
    return {
        "version": MODEL_VERSION,
        "symbol": sym,
        "target": "up_twap_ohlc4_plus_fut_z_lgbm_f5",
        "decision_timing": "T-2s_to_T-1s",
        "beta0": 1.0,
        "zero_intercept": True,
        "feature_centered": True,
        "tree_centered": bool(enable_lgbm),
        "perp_enabled": perp_df is not None and len(perp_df) > 0,
        "train_start": train.index.min().isoformat(),
        "train_end": (
            train.index.max().isoformat() if train_end is None else str(train_end)
        ),
        "train_days": int(train_days) if train_days is not None else None,
        "half_life_days": float(half_life_days) if half_life_days is not None else None,
        "train_rows": int(len(train)),
        "train_cutoff": end_ts.isoformat(),
        "train_last_observed_at": train.index.max().isoformat(),
        "n_eff": round(n_eff, 1),
        "train_up_rate": round(float(train["up_twap"].mean()), 5),
        "l2": float(l2),
        "cont_alpha": float(cont_alpha),
        "cont_l2": float(cont_l2),
        "vol_shock_tau": DEFAULT_VOL_SHOCK_TAU,
        "vol_shock_gamma": DEFAULT_VOL_SHOCK_GAMMA,
        "jump_15m_tau": DEFAULT_JUMP_15M_TAU,
        "jump_15m_gamma": DEFAULT_JUMP_15M_GAMMA,
        "macro_shock_mult": DEFAULT_MACRO_SHOCK_MULT,
        "default_fee_rate": DEFAULT_FEE_RATES.get(sym, 0.01),
        "features": list(FEATURES),
        "mean": {name: float(val) for name, val in zip(FEATURES, mean, strict=True)},
        "scale": {name: float(val) for name, val in zip(FEATURES, scale, strict=True)},
        "coef": {name: float(val) for name, val in zip(FEATURES, coef, strict=True)},
        "lgbm_fusion": lgbm_fusion,
    }


def save_model(model: dict, path: Path | None = None) -> Path:
    target = model_path_for(str(model.get("symbol", "ETH"))) if path is None else path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(model, indent=2, sort_keys=True), encoding="utf-8")
    return target


def load_model(
    symbol: str = "ETH",
    raw: pd.DataFrame | None = None,
    path: Path | None = None,
    *,
    raw_perp: pd.DataFrame | None = None,
    train_end: str | None = None,
    train_days: int | None = DEFAULT_TRAIN_DAYS,
    half_life_days: float | None = DEFAULT_HALF_LIFE_DAYS,
    cont_alpha: float = DEFAULT_CONT_ALPHA,
) -> dict:
    """Load cached v7 preopen-alpha model or fit and persist it from local 1m parquet."""
    sym = symbol.upper()
    target = model_path_for(sym) if path is None else path
    if target.exists():
        model = json.loads(target.read_text(encoding="utf-8"))
        end_ok = train_end is None or model.get("train_end") == train_end
        fusion = model.get("lgbm_fusion")
        fusion_ok = (
            isinstance(fusion, dict)
            and tuple(fusion.get("tree_features", ())) == TREE_FEATURES
            and bool(fusion.get("ind_models"))
            and bool(fusion.get("res_models"))
        )
        if (
            model.get("version") == MODEL_VERSION
            and model.get("symbol") == sym
            and end_ok
            and tuple(model.get("features", ())) == FEATURES
            and fusion_ok
        ):
            cal_path = target.with_name(f"{target.stem}_calibration.json")
            if cal_path.exists():
                try:
                    cal = json.loads(cal_path.read_text(encoding="utf-8"))
                    if (
                        cal.get("symbol") == sym
                        and cal.get("model_train_end") == model.get("train_end")
                    ):
                        model["probability_calibrator"] = cal
                except (OSError, ValueError, TypeError):
                    pass
            # Pre-warm booster cache on load so live inference is sub-millisecond
            _get_fusion_boosters(model)
            return model
    if raw is None:
        parquet = DATA_DIR / f"{sym.lower()}_1m.parquet"
        if not parquet.exists():
            raise FileNotFoundError(f"缺少 {parquet}，请先下载 {sym} 1m 数据")
        raw = pd.read_parquet(parquet)
    model = fit_model(
        raw,
        symbol=sym,
        raw_perp=raw_perp,
        train_end=train_end,
        train_days=train_days,
        half_life_days=half_life_days,
        cont_alpha=cont_alpha,
    )
    save_model(model, target)
    _get_fusion_boosters(model)
    return model


