"""LightGBM Smart-Vol MM + User-Alpha Residual bundle for reactive 15m/5m inference."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import ndtr

from .features import (
    ALPHA_FEATURE_NAMES,
    BAR_ALPHA_COLS,
    MM_FEATURE_NAMES,
    compute_asset_feature_frame,
    compute_single_point_features,
    logit,
    sigmoid,
)


def _logloss(y: np.ndarray, p: np.ndarray) -> float:
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(p_c) + (1.0 - y) * np.log(1.0 - p_c)))


@dataclass
class ReactiveBundle:
    strategy_id: str
    symbol: str
    horizon_min: int
    mm_booster: lgb.Booster
    alpha_booster: lgb.Booster
    meta: dict[str, Any]

    def predict_point(
        self,
        v_row: np.ndarray,
        a_row: np.ndarray,
        *,
        spot_now: float,
        spot_open: float,
        secs_to_end: float,
    ) -> tuple[float, float, float]:
        """Return ``(p_bs_rt, p_mm_rt, p_model)`` for a single live snapshot."""
        period_secs = float(self.horizon_min * 60)
        x_mm, p_bs_rt, alpha_bar = compute_single_point_features(
            v_row,
            a_row,
            spot_now=spot_now,
            spot_open=spot_open,
            secs_to_end=secs_to_end,
            period_secs=period_secs,
        )
        raw_mm = float(self.mm_booster.predict(x_mm, raw_score=True)[0]) + float(logit(p_bs_rt))
        p_mm_rt = float(sigmoid(raw_mm))

        t_left_frac = min(max(float(secs_to_end) / period_secs, 0.0), 1.0)
        x_alpha = np.concatenate(
            [np.array([p_mm_rt, t_left_frac], dtype=np.float64), alpha_bar]
        ).reshape(1, -1)
        raw_alpha = float(self.alpha_booster.predict(x_alpha, raw_score=True)[0]) + float(
            logit(p_mm_rt)
        )
        p_model = float(sigmoid(raw_alpha))
        return p_bs_rt, p_mm_rt, p_model


def _build_panel_mm_X(
    V_mat: np.ndarray,
    pos_wk: np.ndarray,
    ret_inbar: np.ndarray,
    t_left: np.ndarray,
    H: int,
) -> tuple[np.ndarray, np.ndarray]:
    Nw, K = pos_wk.shape
    vfeat = np.maximum(V_mat[pos_wk], 1e-6)
    v15 = np.maximum(vfeat[:, :, 2], 1e-5)
    v60 = np.maximum(vfeat[:, :, 3], 1e-5)
    vew = np.maximum(vfeat[:, :, 4], 1e-5)
    pk5 = np.maximum(vfeat[:, :, 5], 1e-5)
    sq_t = np.sqrt(t_left)

    z_rt = np.clip(ret_inbar / (v15 * sq_t), -6.0, 6.0)
    z_pk5 = np.clip(ret_inbar / (pk5 * sq_t), -6.0, 6.0)
    z_ew = np.clip(ret_inbar / (vew * sq_t), -6.0, 6.0)
    z_60 = np.clip(ret_inbar / (v60 * sq_t), -6.0, 6.0)
    p_bs_rt = np.clip(ndtr(z_rt), 0.005, 0.995)

    tl_frac = np.broadcast_to((t_left / float(H)), (Nw, K))
    X = np.concatenate(
        [
            z_rt[..., None],
            z_pk5[..., None],
            z_ew[..., None],
            z_60[..., None],
            np.abs(z_rt)[..., None],
            tl_frac[..., None],
            np.log(vfeat),
        ],
        axis=-1,
    ).reshape(Nw * K, -1)
    return X, p_bs_rt


def fit_reactive_bundle(
    df: pd.DataFrame,
    other_df: pd.DataFrame,
    *,
    symbol: str,
    horizon_min: int,
    train_days: int = 540,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> ReactiveBundle:
    """Train Smart-Vol MM + User-Alpha Residual models on recent ``train_days``."""
    if not df.index.equals(other_df.index):
        idx = df.index.intersection(other_df.index)
        df = df.loc[idx]
        other_df = other_df.loc[idx]

    if train_days > 0:
        cutoff = df.index.max() - pd.Timedelta(days=train_days)
        df = df.loc[df.index >= cutoff]
        other_df = other_df.loc[other_df.index >= cutoff]

    V_mat, A_mat = compute_asset_feature_frame(df, other_df)
    c_arr = df["close"].to_numpy(dtype=np.float64)
    t_close = df.index + pd.Timedelta(minutes=1)

    H = int(horizon_min)
    start_pos = np.where((t_close.minute % H) == 0)[0]
    start_pos = start_pos[(start_pos >= 400) & (start_pos + H < len(c_arr))]
    s_open = c_arr[start_pos]
    s_end = c_arr[start_pos + H]
    valid = s_end != s_open
    start_pos, s_open, s_end = start_pos[valid], s_open[valid], s_end[valid]
    y_w = (s_end > s_open).astype(np.float64)
    t_starts = t_close[start_pos]

    W = len(start_pos)
    ks = np.arange(1, H)
    K = len(ks)
    pos_wk = start_pos[:, None] + ks[None, :]
    ret_inbar = np.log(c_arr[pos_wk] / s_open[:, None])
    t_left = (H - ks)[None, :].astype(np.float64)

    X_mm_all, p_bs_all = _build_panel_mm_X(V_mat, pos_wk, ret_inbar, t_left, H)
    X_mm_all = X_mm_all.reshape(W, K, -1)

    n_tr = int(W * (1.0 - val_ratio))
    # 1-day embargo between train and val
    emb = min(int(24 * 60 / H), max(1, n_tr // 20))
    tr_idx = np.arange(0, max(1, n_tr - emb))
    va_idx = np.arange(n_tr, W)

    y_tr = np.broadcast_to(y_w[tr_idx, None], (len(tr_idx), K)).ravel()
    y_va = np.broadcast_to(y_w[va_idx, None], (len(va_idx), K)).ravel()

    dtr_mm = lgb.Dataset(
        X_mm_all[tr_idx].reshape(-1, len(MM_FEATURE_NAMES)),
        label=y_tr,
        init_score=logit(p_bs_all[tr_idx].ravel()),
        feature_name=list(MM_FEATURE_NAMES),
    )
    dva_mm = lgb.Dataset(
        X_mm_all[va_idx].reshape(-1, len(MM_FEATURE_NAMES)),
        label=y_va,
        init_score=logit(p_bs_all[va_idx].ravel()),
        reference=dtr_mm,
        feature_name=list(MM_FEATURE_NAMES),
    )
    mm_booster = lgb.train(
        {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_data_in_leaf": 400,
            "lambda_l2": 30.0,
            "seed": seed,
            "verbose": -1,
        },
        dtr_mm,
        num_boost_round=400,
        valid_sets=[dva_mm],
        callbacks=[lgb.early_stopping(25, verbose=False)],
    )

    p_mm_tr = sigmoid(
        mm_booster.predict(X_mm_all[tr_idx].reshape(-1, len(MM_FEATURE_NAMES)), raw_score=True)
        + logit(p_bs_all[tr_idx].ravel())
    ).reshape(len(tr_idx), K)
    p_mm_va = sigmoid(
        mm_booster.predict(X_mm_all[va_idx].reshape(-1, len(MM_FEATURE_NAMES)), raw_score=True)
        + logit(p_bs_all[va_idx].ravel())
    ).reshape(len(va_idx), K)

    def _build_alpha(w_idx: np.ndarray, p_mm_arr: np.ndarray) -> np.ndarray:
        Nw = len(w_idx)
        pwk = pos_wk[w_idx]
        tl = np.broadcast_to((H - ks)[None, :, None] / float(H), (Nw, K, 1))
        return np.concatenate([p_mm_arr[..., None], tl, A_mat[pwk]], axis=-1).reshape(
            Nw * K, len(ALPHA_FEATURE_NAMES)
        )

    X_a_tr = _build_alpha(tr_idx, p_mm_tr)
    X_a_va = _build_alpha(va_idx, p_mm_va)
    dtr_a = lgb.Dataset(
        X_a_tr,
        label=y_tr,
        init_score=logit(p_mm_tr.ravel()),
        feature_name=list(ALPHA_FEATURE_NAMES),
    )
    dva_a = lgb.Dataset(
        X_a_va,
        label=y_va,
        init_score=logit(p_mm_va.ravel()),
        reference=dtr_a,
        feature_name=list(ALPHA_FEATURE_NAMES),
    )
    alpha_booster = lgb.train(
        {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": 0.02,
            "num_leaves": 15,
            "min_data_in_leaf": 500,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l1": 5.0,
            "lambda_l2": 40.0,
            "seed": seed,
            "verbose": -1,
        },
        dtr_a,
        num_boost_round=400,
        valid_sets=[dva_a],
        callbacks=[lgb.early_stopping(25, verbose=False)],
    )

    p_mod_va = sigmoid(alpha_booster.predict(X_a_va, raw_score=True) + logit(p_mm_va.ravel()))
    ll_bs_va = _logloss(y_va, p_bs_all[va_idx].ravel())
    ll_mm_va = _logloss(y_va, p_mm_va.ravel())
    ll_mod_va = _logloss(y_va, p_mod_va)

    sym_u = symbol.upper()
    sid = f"{symbol.lower()}-{H}m-reactive"
    meta = {
        "strategy_id": sid,
        "symbol": sym_u,
        "horizon_min": H,
        "n_windows_total": int(W),
        "n_windows_train": int(len(tr_idx)),
        "n_windows_val": int(len(va_idx)),
        "train_start": str(t_starts[tr_idx[0]]),
        "train_end": str(t_starts[tr_idx[-1]]),
        "val_start": str(t_starts[va_idx[0]]),
        "val_end": str(t_starts[va_idx[-1]]),
        "mm_best_iter": int(mm_booster.best_iteration),
        "alpha_best_iter": int(alpha_booster.best_iteration),
        "val_ll_bs": round(ll_bs_va, 6),
        "val_ll_mm": round(ll_mm_va, 6),
        "val_ll_alpha": round(ll_mod_va, 6),
        "val_dll_alpha": round(ll_mm_va - ll_mod_va, 6),
        "mm_features": list(MM_FEATURE_NAMES),
        "alpha_features": list(ALPHA_FEATURE_NAMES),
        "bar_alpha_cols": list(BAR_ALPHA_COLS),
        "math_sqrt_2": math.sqrt(2.0),
    }
    return ReactiveBundle(
        strategy_id=sid,
        symbol=sym_u,
        horizon_min=H,
        mm_booster=mm_booster,
        alpha_booster=alpha_booster,
        meta=meta,
    )


def save_reactive_bundle(bundle: ReactiveBundle, out_dir: Path) -> Path:
    import os

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{bundle.symbol.lower()}_{bundle.horizon_min}m"
    mm_path = out_dir / f"{stem}_mm.txt"
    alpha_path = out_dir / f"{stem}_alpha.txt"
    meta_path = out_dir / f"{stem}_meta.json"
    mm_tmp = out_dir / f".{stem}_mm.txt.tmp"
    alpha_tmp = out_dir / f".{stem}_alpha.txt.tmp"
    meta_tmp = out_dir / f".{stem}_meta.json.tmp"
    bundle.mm_booster.save_model(str(mm_tmp))
    bundle.alpha_booster.save_model(str(alpha_tmp))
    meta_tmp.write_text(json.dumps(bundle.meta, indent=2), encoding="utf-8")
    # Atomically replace boosters before meta.json so live hot-reload sees consistent files.
    os.replace(mm_tmp, mm_path)
    os.replace(alpha_tmp, alpha_path)
    os.replace(meta_tmp, meta_path)
    return meta_path


def load_reactive_bundle(model_dir: Path, symbol: str, horizon_min: int) -> ReactiveBundle:
    stem = f"{symbol.lower()}_{int(horizon_min)}m"
    mm_path = model_dir / f"{stem}_mm.txt"
    alpha_path = model_dir / f"{stem}_alpha.txt"
    meta_path = model_dir / f"{stem}_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    mm_bst = lgb.Booster(model_file=str(mm_path))
    alpha_bst = lgb.Booster(model_file=str(alpha_path))
    return ReactiveBundle(
        strategy_id=str(meta["strategy_id"]),
        symbol=str(meta["symbol"]).upper(),
        horizon_min=int(meta["horizon_min"]),
        mm_booster=mm_bst,
        alpha_booster=alpha_bst,
        meta=meta,
    )
