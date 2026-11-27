"""Inference helpers: tilt/probability prediction from a fitted model dict."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ...next5 import cache_key
from ..events import (
    DEFAULT_JUMP_15M_GAMMA,
    DEFAULT_JUMP_15M_TAU,
    DEFAULT_MACRO_SHOCK_MULT,
    DEFAULT_VOL_SHOCK_GAMMA,
    DEFAULT_VOL_SHOCK_TAU,
    damp_alpha_tilt,
    damp_alpha_tilt_vec,
    is_macro_shock_window_vec,
    macro_event_status,
)
from .constants import (
    DEFAULT_FUSION_IND_WEIGHT,
    DEFAULT_FUSION_LIN_WEIGHT,
    DEFAULT_FUSION_RES_WEIGHT,
    DEFAULT_RES_CLIP_ABS,
    DEFAULT_RES_VOL_GATE_SCALE,
    DEFAULT_RES_VOL_GATE_TAU,
)
from .features import preopen_features
from .fit import (
    _gate_residual_scalar,
    _gate_residual_vec,
    _get_fusion_boosters,
    load_cross_1m,
    load_perp_1m,
)
from .mathops import apply_probability_calibrator, logit, sigmoid


def _lookup_streak_logit_scalar(feature_dict: dict[str, float], model: dict) -> float:
    table = model.get("streak_prob_table")
    if isinstance(table, dict) and "streak_5m_raw" in feature_dict:
        k = int(min(max(round(float(feature_dict["streak_5m_raw"])), -7), 7))
        entry = table.get(str(k))
        if isinstance(entry, dict) and "logit" in entry:
            return float(entry["logit"])
    return float(feature_dict.get("streak_emp_logit", 0.0))


def _lookup_streak_logit_vec(frame: pd.DataFrame, model: dict) -> np.ndarray | None:
    table = model.get("streak_prob_table")
    if not isinstance(table, dict) or "streak_5m_raw" not in frame.columns:
        return None
    s_ints = np.clip(np.rint(frame["streak_5m_raw"].to_numpy(dtype=float)), -7, 7).astype(int)
    return np.array(
        [float((table.get(str(int(k))) or {}).get("logit", 0.0)) for k in s_ints],
        dtype=float,
    )


def predict_tilt_dict(
    feature_dict: dict[str, float],
    model: dict,
    *,
    ts_sec: int | None = None,
    apply_damping: bool = True,
) -> float:
    """Compute scalar logit alpha tilt (linear/fusion + causal Bayesian shock damping)."""
    total = 0.0
    mean = model.get("mean") or {}
    scale = model["scale"]
    coef = model["coef"]
    streak_logit_override = (
        _lookup_streak_logit_scalar(feature_dict, model)
        if "streak_emp_logit" in model["features"]
        else None
    )
    for name in model["features"]:
        mu = float(mean.get(name, 0.0))
        val = (
            streak_logit_override
            if name == "streak_emp_logit" and streak_logit_override is not None
            else float(feature_dict[name])
        )
        total += ((val - mu) / float(scale[name])) * float(coef[name])
    lin_tilt = float(min(max(total, -4.0), 4.0))

    vs = float(feature_dict.get("vol_shock_1h_7d", 0.0))
    s15 = float(feature_dict.get("shock_15m_7d", 0.0))

    boosters = _get_fusion_boosters(model)
    if boosters is not None:
        ind_boosters, res_boosters = boosters
        fusion = model["lgbm_fusion"]
        t_cols: list[str] = list(fusion["tree_features"])
        x_row = np.array(
            [
                [
                    (
                        streak_logit_override
                        if c == "streak_emp_logit" and streak_logit_override is not None
                        else float(feature_dict[c])
                    )
                    for c in t_cols
                ]
            ],
            dtype=np.float32,
        )

        ind_mean = float(fusion.get("ind_mean", 0.0))
        res_mean = float(fusion.get("res_mean", 0.0))

        ind_tilt = 0.0
        if ind_boosters:
            ind_tilt = (
                float(
                    sum(
                        float(b.predict(x_row, raw_score=True, num_threads=1)[0])
                        for b in ind_boosters
                    )
                    / len(ind_boosters)
                )
                - ind_mean
            )
            ind_tilt = float(min(max(ind_tilt, -4.0), 4.0))

        res_tilt = 0.0
        if res_boosters:
            res_raw = (
                float(
                    sum(
                        float(b.predict(x_row, raw_score=True, num_threads=1)[0])
                        for b in res_boosters
                    )
                    / len(res_boosters)
                )
                - res_mean
            )
            res_raw = float(min(max(res_raw, -4.0), 4.0))
            res_tilt = _gate_residual_scalar(
                res_raw,
                vs,
                s15,
                clip_abs=float(fusion.get("res_clip_abs", DEFAULT_RES_CLIP_ABS)),
                vol_gate_tau=float(fusion.get("res_vol_gate_tau", DEFAULT_RES_VOL_GATE_TAU)),
                vol_gate_scale=float(
                    fusion.get("res_vol_gate_scale", DEFAULT_RES_VOL_GATE_SCALE)
                ),
            )

        w_lin = float(fusion.get("lin_weight", DEFAULT_FUSION_LIN_WEIGHT))
        w_ind = float(fusion.get("ind_weight", DEFAULT_FUSION_IND_WEIGHT))
        w_res = float(fusion.get("res_weight", DEFAULT_FUSION_RES_WEIGHT))
        fused = w_lin * lin_tilt + w_ind * ind_tilt + w_res * res_tilt
        raw_tilt = float(min(max(fused, -4.0), 4.0))
    else:
        raw_tilt = lin_tilt

    if not apply_damping:
        return raw_tilt
    in_macro = macro_event_status(ts_sec).in_shock_window if ts_sec is not None else False
    return damp_alpha_tilt(
        raw_tilt,
        vs,
        shock_15m_7d=s15,
        in_macro_window=in_macro,
        tau=float(model.get("vol_shock_tau", DEFAULT_VOL_SHOCK_TAU)),
        gamma=float(model.get("vol_shock_gamma", DEFAULT_VOL_SHOCK_GAMMA)),
        jump_tau=float(model.get("jump_15m_tau", DEFAULT_JUMP_15M_TAU)),
        jump_gamma=float(model.get("jump_15m_gamma", DEFAULT_JUMP_15M_GAMMA)),
        macro_mult=float(model.get("macro_shock_mult", DEFAULT_MACRO_SHOCK_MULT)),
    )


def predict_tilt(
    frame: pd.DataFrame,
    model: dict,
    *,
    apply_damping: bool = True,
) -> pd.Series:
    """Vectorized logit alpha tilt (linear/fusion + causal Bayesian shock damping)."""
    cols = list(model["features"])
    mean_map = model.get("mean") or {}
    mean = np.array([float(mean_map.get(name, 0.0)) for name in cols], dtype=float)
    scale = np.array([float(model["scale"][name]) for name in cols], dtype=float)
    coef = np.array([float(model["coef"][name]) for name in cols], dtype=float)
    raw_x = frame.loc[:, cols].to_numpy(dtype=float).copy()
    streak_vec = (
        _lookup_streak_logit_vec(frame, model) if "streak_emp_logit" in cols else None
    )
    if streak_vec is not None:
        raw_x[:, cols.index("streak_emp_logit")] = streak_vec
    x = (raw_x - mean) / scale
    lin_tilt = np.clip(x @ coef, -4.0, 4.0)

    vs = (
        frame["vol_shock_1h_7d"].to_numpy(dtype=float)
        if "vol_shock_1h_7d" in frame.columns
        else np.zeros(len(frame), dtype=float)
    )
    s15 = (
        frame["shock_15m_7d"].to_numpy(dtype=float)
        if "shock_15m_7d" in frame.columns
        else np.zeros(len(frame), dtype=float)
    )

    boosters = _get_fusion_boosters(model)
    if boosters is not None:
        ind_boosters, res_boosters = boosters
        fusion = model["lgbm_fusion"]
        t_cols = list(fusion["tree_features"])
        x_tree = frame.loc[:, t_cols].to_numpy(dtype=np.float32).copy()
        if "streak_emp_logit" in t_cols:
            t_svec = (
                streak_vec
                if streak_vec is not None
                else _lookup_streak_logit_vec(frame, model)
            )
            if t_svec is not None:
                x_tree[:, t_cols.index("streak_emp_logit")] = t_svec.astype(np.float32)
        ind_mean = float(fusion.get("ind_mean", 0.0))
        res_mean = float(fusion.get("res_mean", 0.0))

        ind_tilt = np.zeros(len(frame), dtype=float)
        if ind_boosters:
            for b in ind_boosters:
                ind_tilt += np.asarray(b.predict(x_tree, raw_score=True), dtype=float)
            ind_tilt = np.clip(ind_tilt / float(len(ind_boosters)) - ind_mean, -4.0, 4.0)

        res_tilt = np.zeros(len(frame), dtype=float)
        if res_boosters:
            res_raw = np.zeros(len(frame), dtype=float)
            for b in res_boosters:
                res_raw += np.asarray(b.predict(x_tree, raw_score=True), dtype=float)
            res_raw = np.clip(res_raw / float(len(res_boosters)) - res_mean, -4.0, 4.0)
            res_tilt = _gate_residual_vec(
                res_raw,
                vs,
                s15,
                clip_abs=float(fusion.get("res_clip_abs", DEFAULT_RES_CLIP_ABS)),
                vol_gate_tau=float(fusion.get("res_vol_gate_tau", DEFAULT_RES_VOL_GATE_TAU)),
                vol_gate_scale=float(
                    fusion.get("res_vol_gate_scale", DEFAULT_RES_VOL_GATE_SCALE)
                ),
            )

        w_lin = float(fusion.get("lin_weight", DEFAULT_FUSION_LIN_WEIGHT))
        w_ind = float(fusion.get("ind_weight", DEFAULT_FUSION_IND_WEIGHT))
        w_res = float(fusion.get("res_weight", DEFAULT_FUSION_RES_WEIGHT))
        tilt = np.clip(w_lin * lin_tilt + w_ind * ind_tilt + w_res * res_tilt, -4.0, 4.0)
    else:
        tilt = lin_tilt

    if apply_damping and "vol_shock_1h_7d" in frame.columns:
        s15_opt = (
            frame["shock_15m_7d"].to_numpy(dtype=float)
            if "shock_15m_7d" in frame.columns
            else None
        )
        in_macro = None
        if isinstance(frame.index, pd.DatetimeIndex):
            ts_sec = (frame.index.asi8 // 10**9).astype(np.int64)
            in_macro = is_macro_shock_window_vec(ts_sec)
        tilt = damp_alpha_tilt_vec(
            tilt,
            vs,
            shock_15m_7d=s15_opt,
            in_macro_window=in_macro,
            tau=float(model.get("vol_shock_tau", DEFAULT_VOL_SHOCK_TAU)),
            gamma=float(model.get("vol_shock_gamma", DEFAULT_VOL_SHOCK_GAMMA)),
            jump_tau=float(model.get("jump_15m_tau", DEFAULT_JUMP_15M_TAU)),
            jump_gamma=float(model.get("jump_15m_gamma", DEFAULT_JUMP_15M_GAMMA)),
            macro_mult=float(model.get("macro_shock_mult", DEFAULT_MACRO_SHOCK_MULT)),
        )
    return pd.Series(tilt, index=frame.index, name="alpha_tilt")


def predict_up_prob(
    frame: pd.DataFrame,
    model: dict,
    *,
    prior_up: np.ndarray | pd.Series | float | None = None,
) -> pd.Series:
    """Combine prior Up probability with calibrated alpha tilt."""
    tilt = predict_tilt(frame, model).to_numpy(dtype=float)
    if prior_up is None:
        prior = frame["p_mm"].to_numpy(dtype=float) if "p_mm" in frame.columns else 0.5
    else:
        prior = prior_up
    off = np.asarray(logit(prior), dtype=float)
    beta0 = float(model.get("beta0", 1.0))
    cal = model.get("probability_calibrator")
    if isinstance(cal, dict) and cal.get("enabled") and cal.get("mode") == "tilt_only":
        a = float(cal.get("a", 1.0))
        b = float(cal.get("b", 0.0))
        probs = np.asarray(sigmoid(beta0 * off + (a * tilt + b)), dtype=float)
    else:
        probs = np.asarray(sigmoid(beta0 * off + tilt), dtype=float)
        probs = np.asarray(apply_probability_calibrator(probs, model), dtype=float)
    return pd.Series(probs, index=frame.index, name="p_up")


def tilt_map(
    raw: pd.DataFrame,
    model: dict,
    *,
    raw_perp: pd.DataFrame | None = None,
    raw_cross: pd.DataFrame | None = None,
    raw_cross_perp: pd.DataFrame | None = None,
) -> dict[str, float]:
    """Return ``{iso_window_start: alpha_tilt}`` for fast backtest lookup."""
    sym = str(model.get("symbol", "ETH"))
    perp_df = load_perp_1m(sym) if raw_perp is None else raw_perp
    if raw_cross is None and raw_cross_perp is None:
        cross_df, cross_perp_df = load_cross_1m(sym)
    else:
        cross_df, cross_perp_df = raw_cross, raw_cross_perp
    feats = preopen_features(
        raw,
        raw_perp=perp_df,
        raw_cross=cross_df,
        raw_cross_perp=cross_perp_df,
    )
    tilts = predict_tilt(feats, model)
    return {
        cache_key(ts): float(val)
        for ts, val in zip(tilts.index, tilts.to_numpy(), strict=True)
    }


def probability_map(
    raw: pd.DataFrame,
    model: dict,
    *,
    raw_perp: pd.DataFrame | None = None,
    raw_cross: pd.DataFrame | None = None,
    raw_cross_perp: pd.DataFrame | None = None,
) -> dict[str, float]:
    """Return ``{iso_window_start: p_up_neutral}`` (prior = 0.50) for unified spot backtest."""
    sym = str(model.get("symbol", "ETH"))
    perp_df = load_perp_1m(sym) if raw_perp is None else raw_perp
    if raw_cross is None and raw_cross_perp is None:
        cross_df, cross_perp_df = load_cross_1m(sym)
    else:
        cross_df, cross_perp_df = raw_cross, raw_cross_perp
    feats = preopen_features(
        raw,
        raw_perp=perp_df,
        raw_cross=cross_df,
        raw_cross_perp=cross_perp_df,
    )
    probs = predict_up_prob(feats, model, prior_up=0.5)
    return {
        cache_key(ts): float(val)
        for ts, val in zip(probs.index, probs.to_numpy(), strict=True)
    }
