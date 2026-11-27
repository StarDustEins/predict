"""Model fitting, purged-OOF fusion, persistence, and loading."""

from __future__ import annotations

import hashlib
import json
import math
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
    CROSS_SYMBOL_MAP,
    DATA_DIR,
    DEFAULT_CONT_L2,
    DEFAULT_FEE_RATES,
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
    FEATURES,
    MODEL_VERSION,
    PROBIT_TO_LOGIT_SCALE,
    TREE_CONTEXT_FEATURES,
    TREE_FEATURES,
    model_spec_for,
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


def load_perp_1m(symbol: str, *, data_dir: Path = DATA_DIR) -> pd.DataFrame | None:
    """Load local Binance USD-M Perpetual Futures 1m parquet if present."""
    parquet = data_dir / f"{symbol.lower()}_perp_1m.parquet"
    if not parquet.exists():
        return None
    return pd.read_parquet(parquet)


def load_cross_1m(
    symbol: str,
    *,
    data_dir: Path = DATA_DIR,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Load paired cross-asset Spot & Perp 1m parquets (ETH<->BTC) if both exist."""
    cross_sym = CROSS_SYMBOL_MAP.get(symbol.strip().upper())
    if not cross_sym:
        return None, None
    spot_p = data_dir / f"{cross_sym.lower()}_1m.parquet"
    perp_p = data_dir / f"{cross_sym.lower()}_perp_1m.parquet"
    if not spot_p.exists() or not perp_p.exists():
        return None, None
    return pd.read_parquet(spot_p), pd.read_parquet(perp_p)


def fit_streak_prob_table(
    streak_raw: np.ndarray,
    y: np.ndarray,
    sw: np.ndarray,
    *,
    prior_n: float = 200.0,
) -> dict[str, dict[str, float]]:
    """Causally estimate empirical P(next 5m Up | 5m consecutive streak = k) with Beta prior.

    Keys are integer streak strings ``"-7"`` .. ``"7"``. Exponential sample weights are
    rescaled to effective-sample units (``n_eff``) so the Beta(prior_n/2, prior_n/2)
    shrinkage toward 0.50 stays invariant across half-lives.
    """
    s_arr = np.clip(np.rint(np.asarray(streak_raw, dtype=float)), -7, 7).astype(int)
    y_arr = np.asarray(y, dtype=float)
    w_arr = np.asarray(sw, dtype=float)
    sw_sum = float(np.sum(w_arr))
    sw_sq_sum = float(np.sum(w_arr * w_arr))
    n_eff = (sw_sum * sw_sum) / max(sw_sq_sum, 1e-12)
    w_eff = w_arr * (n_eff / max(sw_sum, 1e-12))

    table: dict[str, dict[str, float]] = {}
    for k in range(-7, 8):
        mask = s_arr == k
        w_k = float(np.sum(w_eff[mask]))
        y_k = float(np.sum(w_eff[mask] * y_arr[mask]))
        p_up = float(np.clip((y_k + 0.5 * prior_n) / (w_k + prior_n), 0.05, 0.95))
        lg = float(math.log(p_up / (1.0 - p_up)))
        table[str(k)] = {
            "p_up": round(p_up, 6),
            "logit": round(lg, 6),
            "w_eff": round(w_k, 1),
        }
    return table


def fit_model(
    raw: pd.DataFrame,
    *,
    symbol: str = "ETH",
    raw_perp: pd.DataFrame | None = None,
    raw_cross: pd.DataFrame | None = None,
    raw_cross_perp: pd.DataFrame | None = None,
    train_end: str | None = None,
    train_days: int | None = None,
    half_life_days: float | None = None,
    l2: float | None = None,
    cont_alpha: float | None = None,
    cont_l2: float | None = None,
    enable_lgbm: bool | None = None,
    pure_future_target: bool | None = None,
    features: tuple[str, ...] | list[str] | None = None,
    lin_weight: float | None = None,
    ind_weight: float | None = None,
    res_weight: float | None = None,
) -> dict:
    """Train a strictly causal per-symbol preopen pure-future alpha model.

    Defaults for feature subset, lookback, exponential half-life, L2 regularization,
    pure-future target mode, and optional LightGBM fusion are resolved independently
    per symbol via ``model_spec_for(symbol)``.
    """
    sym = symbol.upper()
    spec = model_spec_for(sym)
    eff_features = tuple(spec.features if features is None else features)
    if not eff_features or any(f not in FEATURES for f in eff_features):
        unknown = [f for f in eff_features if f not in FEATURES]
        raise ValueError(f"preopen-alpha-5m ({sym}) 存在未知特征: {unknown}")
    eff_train_days = spec.train_days if train_days is None else int(train_days)
    eff_half_life = spec.half_life_days if half_life_days is None else float(half_life_days)
    eff_l2 = spec.l2 if l2 is None else float(l2)
    eff_cont_alpha = spec.cont_alpha if cont_alpha is None else float(cont_alpha)
    eff_cont_l2 = spec.cont_l2 if cont_l2 is None else float(cont_l2)
    eff_enable_lgbm = spec.enable_lgbm if enable_lgbm is None else bool(enable_lgbm)
    eff_pure_future = (
        spec.pure_future_target if pure_future_target is None else bool(pure_future_target)
    )
    eff_lin_w = spec.lin_weight if lin_weight is None else float(lin_weight)
    eff_ind_w = spec.ind_weight if ind_weight is None else float(ind_weight)
    eff_res_w = spec.res_weight if res_weight is None else float(res_weight)

    perp_df = load_perp_1m(sym) if raw_perp is None else raw_perp
    if raw_cross is None and raw_cross_perp is None:
        cross_df, cross_perp_df = load_cross_1m(sym)
    else:
        cross_df, cross_perp_df = raw_cross, raw_cross_perp
    frame = training_frame(
        raw,
        raw_perp=perp_df,
        raw_cross=cross_df,
        raw_cross_perp=cross_perp_df,
    )
    if frame.empty:
        raise ValueError(f"preopen-alpha-5m ({sym}) 无可用训练样本")

    end_ts = frame.index.max() if train_end is None else pd.Timestamp(train_end)
    if train_end is not None:
        train = frame[frame.index < end_ts]
    else:
        train = frame

    if eff_train_days > 0:
        start_ts = end_ts - pd.Timedelta(days=int(eff_train_days))
        train = train[train.index >= start_ts]

    if len(train) < 2000:
        raise ValueError(f"preopen-alpha-5m ({sym}) 训练样本不足: {len(train)}")

    if eff_half_life > 0.0:
        age_days = np.maximum(
            (end_ts - train.index).total_seconds().to_numpy(dtype=float) / 86400.0,
            0.0,
        )
        sw = np.power(0.5, age_days / float(eff_half_life))
    else:
        sw = np.ones(len(train), dtype=float)

    feat_list = list(eff_features)
    x_tr = train.loc[:, feat_list].to_numpy(dtype=float).copy()
    if eff_pure_future:
        y_tr = train["up_fut_twap"].to_numpy(dtype=float)
        off_tr = np.zeros(len(train), dtype=float)
    else:
        y_tr = train["up_twap"].to_numpy(dtype=float)
        off_tr = train["logit_mm"].to_numpy(dtype=float)
    z_tr = train["fut_z"].to_numpy(dtype=float)

    streak_raw_tr = (
        train["streak_5m_raw"].to_numpy(dtype=float)
        if "streak_5m_raw" in train.columns
        else np.zeros(len(train), dtype=float)
    )
    streak_prob_table = fit_streak_prob_table(streak_raw_tr, y_tr, sw)
    if "streak_emp_logit" in feat_list:
        s_idx = feat_list.index("streak_emp_logit")
        s_ints = np.clip(np.rint(streak_raw_tr), -7, 7).astype(int)
        x_tr[:, s_idx] = np.array(
            [streak_prob_table[str(int(k))]["logit"] for k in s_ints], dtype=float
        )

    coef, scale, mean, n_eff = fit_fixed_offset_logistic(
        x_tr,
        y_tr,
        off_tr,
        l2=eff_l2,
        sample_weight=sw,
        z_fut=z_tr,
        cont_alpha=eff_cont_alpha,
        cont_l2=eff_cont_l2,
    )

    lgbm_fusion: dict[str, Any] | None = None
    if eff_enable_lgbm:
        sw_n = _normalize_weights(sw)
        tree_cols = feat_list + list(TREE_CONTEXT_FEATURES)
        x_tree = train.loc[:, tree_cols].to_numpy(dtype=np.float32).copy()
        if "streak_emp_logit" in tree_cols:
            ts_idx = tree_cols.index("streak_emp_logit")
            s_ints = np.clip(np.rint(streak_raw_tr), -7, 7).astype(int)
            x_tree[:, ts_idx] = np.array(
                [streak_prob_table[str(int(k))]["logit"] for k in s_ints], dtype=np.float32
            )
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
        ind_bst = [lgb.Booster(model_str=s) for s in ind_models]
        ind_tr_raw = sum(
            np.asarray(b.predict(x_tree, raw_score=True), dtype=float) for b in ind_bst
        ) / max(len(ind_bst), 1)
        ind_mean = float(np.average(ind_tr_raw, weights=sw_n))

        res_models: list[str] = []
        res_mean = 0.0
        if eff_res_w > 0.0:
            oof_lin = _compute_purged_oof_linear(
                x_tr,
                y_tr,
                off_tr,
                z_tr,
                sw,
                l2=eff_l2,
                cont_alpha=eff_cont_alpha,
                cont_l2=eff_cont_l2,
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
            res_bst = [lgb.Booster(model_str=s) for s in res_models]
            res_tr_raw = sum(
                np.asarray(b.predict(x_tree, raw_score=True), dtype=float) for b in res_bst
            ) / max(len(res_bst), 1)
            res_mean = float(np.average(res_tr_raw, weights=sw_n))

        lgbm_fusion = {
            "arch": "F5_dual_fusion_v7" if res_models else "F5_ind_fusion_v7",
            "tree_centered": True,
            "ind_mean": round(ind_mean, 8),
            "res_mean": round(res_mean, 8),
            "tree_features": tree_cols,
            "lin_weight": eff_lin_w,
            "ind_weight": eff_ind_w,
            "res_weight": eff_res_w,
            "res_clip_abs": DEFAULT_RES_CLIP_ABS,
            "res_vol_gate_tau": DEFAULT_RES_VOL_GATE_TAU,
            "res_vol_gate_scale": DEFAULT_RES_VOL_GATE_SCALE,
            "seeds": list(DEFAULT_LGBM_SEEDS),
            "ind_rounds": DEFAULT_LGBM_IND_ROUNDS,
            "res_rounds": DEFAULT_LGBM_RES_ROUNDS if res_models else 0,
            "ind_models": ind_models,
            "res_models": res_models,
        }

    if eff_pure_future:
        target_name = (
            "pure_future_twap_plus_fut_z_lgbm_v8"
            if eff_enable_lgbm
            else "pure_future_twap_plus_fut_z_v8"
        )
    else:
        target_name = (
            "up_twap_ohlc4_plus_fut_z_lgbm_f5"
            if eff_enable_lgbm
            else "up_twap_ohlc4_plus_fut_z_linear_symbol_spec"
        )

    return {
        "version": MODEL_VERSION,
        "symbol": sym,
        "target": target_name,
        "pure_future_target": eff_pure_future,
        "streak_prob_table": streak_prob_table,
        "model_spec": {
            "spec_symbol": spec.symbol,
            "n_features": len(feat_list),
            "enable_lgbm": eff_enable_lgbm,
            "pure_future_target": eff_pure_future,
            "notes": spec.notes,
        },
        "decision_timing": "T-5s_to_T-1.5s",
        "beta0": 1.0,
        "zero_intercept": True,
        "feature_centered": True,
        "tree_centered": bool(eff_enable_lgbm),
        "perp_enabled": perp_df is not None and len(perp_df) > 0,
        "cross_enabled": (
            cross_df is not None
            and len(cross_df) > 0
            and cross_perp_df is not None
            and len(cross_perp_df) > 0
        ),
        "train_start": train.index.min().isoformat(),
        "train_end": (
            train.index.max().isoformat() if train_end is None else str(train_end)
        ),
        "train_days": int(eff_train_days) if eff_train_days > 0 else None,
        "half_life_days": float(eff_half_life) if eff_half_life > 0.0 else None,
        "train_rows": int(len(train)),
        "train_cutoff": end_ts.isoformat(),
        "train_last_observed_at": train.index.max().isoformat(),
        "n_eff": round(n_eff, 1),
        "train_up_rate": round(float(train["up_twap"].mean()), 5),
        "train_fut_up_rate": round(float(train["up_fut_twap"].mean()), 5),
        "l2": float(eff_l2),
        "cont_alpha": float(eff_cont_alpha),
        "cont_l2": float(eff_cont_l2),
        "vol_shock_tau": DEFAULT_VOL_SHOCK_TAU,
        "vol_shock_gamma": DEFAULT_VOL_SHOCK_GAMMA,
        "jump_15m_tau": DEFAULT_JUMP_15M_TAU,
        "jump_15m_gamma": DEFAULT_JUMP_15M_GAMMA,
        "macro_shock_mult": DEFAULT_MACRO_SHOCK_MULT,
        "default_fee_rate": DEFAULT_FEE_RATES.get(sym, 0.01),
        "features": feat_list,
        "mean": {name: float(val) for name, val in zip(feat_list, mean, strict=True)},
        "scale": {name: float(val) for name, val in zip(feat_list, scale, strict=True)},
        "coef": {name: float(val) for name, val in zip(feat_list, coef, strict=True)},
        "lgbm_fusion": lgbm_fusion,
    }


def save_model(model: dict, path: Path | None = None) -> Path:
    target = model_path_for(str(model.get("symbol", "ETH"))) if path is None else path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(model, indent=2, sort_keys=True), encoding="utf-8")
    return target


def _cached_model_matches_spec(model: dict, *, sym: str, explicit_path: bool) -> bool:
    spec = model_spec_for(sym)
    model_feats = tuple(model.get("features", ()))
    if not model_feats or any(f not in FEATURES for f in model_feats):
        return False
    fusion = model.get("lgbm_fusion")
    if explicit_path:
        if fusion is None:
            return True
        return isinstance(fusion, dict) and bool(fusion.get("ind_models"))
    if model_feats != spec.features:
        return False
    if bool(model.get("pure_future_target", False)) != spec.pure_future_target:
        return False
    if not spec.enable_lgbm:
        return fusion is None
    expected_tree = spec.features + TREE_CONTEXT_FEATURES
    return (
        isinstance(fusion, dict)
        and tuple(fusion.get("tree_features", ())) in (expected_tree, TREE_FEATURES)
        and bool(fusion.get("ind_models"))
    )


def load_model(
    symbol: str = "ETH",
    raw: pd.DataFrame | None = None,
    path: Path | None = None,
    *,
    raw_perp: pd.DataFrame | None = None,
    raw_cross: pd.DataFrame | None = None,
    raw_cross_perp: pd.DataFrame | None = None,
    train_end: str | None = None,
    train_days: int | None = None,
    half_life_days: float | None = None,
    cont_alpha: float | None = None,
) -> dict:
    """Load cached per-symbol preopen-alpha model or fit and persist from local 1m parquet."""
    sym = symbol.upper()
    target = model_path_for(sym) if path is None else path
    if target.exists():
        model = json.loads(target.read_text(encoding="utf-8"))
        end_ok = train_end is None or model.get("train_end") == train_end
        if (
            model.get("version") == MODEL_VERSION
            and model.get("symbol") == sym
            and end_ok
            and _cached_model_matches_spec(model, sym=sym, explicit_path=(path is not None))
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
        raw_cross=raw_cross,
        raw_cross_perp=raw_cross_perp,
        train_end=train_end,
        train_days=train_days,
        half_life_days=half_life_days,
        cont_alpha=cont_alpha,
    )
    save_model(model, target)
    _get_fusion_boosters(model)
    return model


