"""In-play LightGBM residual model: fit, persist, load, predict."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from .constants import (
    _INPLAY_BOOSTER_CACHE,
    INPLAY_CORE_FEATURES,
    INPLAY_LGBM_PARAMS,
    INPLAY_LGBM_SEEDS,
    INPLAY_MODEL_VERSION,
)
from .dataset import build_inplay_training_frame
from .mathops import (
    default_inplay_model_path,
    logit,
    logit_arr,
    norm_cdf,
    norm_cdf_arr,
    sigmoid,
    sigmoid_arr,
)


def _binary_logloss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def fit_inplay_model(
    spot_1m: pd.DataFrame,
    perp_1m: pd.DataFrame,
    cross_spot_1m: pd.DataFrame,
    cross_perp_1m: pd.DataFrame,
    *,
    symbol: str,
    val_days: int = 30,
    end_ts: int | None = None,
) -> dict[str, Any]:
    """Train 3-bagged residual LightGBM + validation Platt calibration for a symbol."""
    df = build_inplay_training_frame(spot_1m, perp_1m, cross_spot_1m, cross_perp_1m)
    if end_ts is not None:
        df = df[df["window_ts"] < int(end_ts)].reset_index(drop=True)
    if len(df) < 5000:
        raise ValueError(f"{symbol} in-play 训练样本不足: {len(df)}")

    max_ts = int(df["window_ts"].max())
    val_start = max_ts - int(val_days) * 86400
    tr = df[df["window_ts"] < val_start]
    va = df[df["window_ts"] >= val_start]

    feat_cols = list(INPLAY_CORE_FEATURES)
    w_tr = np.where((tr["z_30m"] >= 0.5) & (tr["z_30m"] <= 2.2), 2.0, 1.0)
    w_va = np.where((va["z_30m"] >= 0.5) & (va["z_30m"] <= 2.2), 2.0, 1.0)
    init_tr = logit_arr(norm_cdf_arr(tr["z_30m"].to_numpy()))
    init_va = logit_arr(norm_cdf_arr(va["z_30m"].to_numpy()))

    x_tr = tr[feat_cols].to_numpy(dtype=np.float32)
    y_tr = tr["y"].to_numpy(dtype=np.float32)
    x_va = va[feat_cols].to_numpy(dtype=np.float32)
    y_va = va["y"].to_numpy(dtype=np.float32)

    model_strings: list[str] = []
    tree_counts: list[int] = []
    va_logits = np.zeros(len(va), dtype=np.float64)

    for seed in INPLAY_LGBM_SEEDS:
        dtrain = lgb.Dataset(
            x_tr, label=y_tr, weight=w_tr, init_score=init_tr, feature_name=feat_cols
        )
        dval = lgb.Dataset(x_va, label=y_va, weight=w_va, init_score=init_va, reference=dtrain)
        params = {**INPLAY_LGBM_PARAMS, "seed": seed}
        bst = lgb.train(
            params,
            dtrain,
            num_boost_round=500,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        model_strings.append(bst.model_to_string())
        tree_counts.append(bst.num_trees())
        va_logits += (init_va + bst.predict(x_va, raw_score=True, num_threads=1)) / len(
            INPLAY_LGBM_SEEDS
        )

    best_a, best_b, best_ll = 1.0, 0.0, 1e9
    for a in np.linspace(0.75, 1.25, 21):
        for b in np.linspace(-0.25, 0.25, 21):
            ll = _binary_logloss(y_va, sigmoid_arr(a * va_logits + b))
            if ll < best_ll:
                best_ll, best_a, best_b = ll, float(a), float(b)

    p_va_base = norm_cdf_arr(va["z_twap"].to_numpy())
    p_va_lgb = sigmoid_arr(best_a * va_logits + best_b)
    return {
        "version": INPLAY_MODEL_VERSION,
        "symbol": symbol.upper(),
        "features": feat_cols,
        "seeds": list(INPLAY_LGBM_SEEDS),
        "tree_counts": tree_counts,
        "cal_a": round(best_a, 4),
        "cal_b": round(best_b, 4),
        "train_rows": int(len(tr)),
        "val_rows": int(len(va)),
        "train_start": str(pd.to_datetime(int(tr["window_ts"].min()), unit="s", utc=True)),
        "train_end": str(pd.to_datetime(int(tr["window_ts"].max()), unit="s", utc=True)),
        "val_start": str(pd.to_datetime(int(va["window_ts"].min()), unit="s", utc=True)),
        "val_end": str(pd.to_datetime(int(va["window_ts"].max()), unit="s", utc=True)),
        "val_logloss_base_twap": round(_binary_logloss(y_va, p_va_base), 5),
        "val_logloss_lgbm": round(_binary_logloss(y_va, p_va_lgb), 5),
        "models": model_strings,
    }


def save_inplay_model(model: dict[str, Any], path: Path | None = None) -> Path:
    dest = path or default_inplay_model_path(str(model["symbol"]))
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(model), encoding="utf-8")
    return dest


def load_inplay_model(symbol: str, path: Path | None = None) -> dict[str, Any]:
    src = path or default_inplay_model_path(symbol)
    if not src.exists():
        raise FileNotFoundError(f"未找到盘中尾盘模型: {src}")
    data = json.loads(src.read_text(encoding="utf-8"))
    if tuple(data.get("features", ())) != INPLAY_CORE_FEATURES:
        raise ValueError(f"盘中模型特征列表不匹配: {src}")
    return data


def _get_inplay_boosters(model: dict[str, Any]) -> list[lgb.Booster]:
    model_strs = model.get("models")
    if not isinstance(model_strs, list) or not model_strs:
        raise ValueError("盘中模型缺少 LightGBM models 字段")
    key = hashlib.sha1(
        f"{model.get('symbol')}:{model.get('train_end')}:{len(model_strs)}:{len(model_strs[0])}".encode()
    ).hexdigest()
    cached = _INPLAY_BOOSTER_CACHE.get(key)
    if cached is not None:
        return cached
    boosters = [lgb.Booster(model_str=s) for s in model_strs]
    _INPLAY_BOOSTER_CACHE[key] = boosters
    return boosters


def predict_inplay_prob(model: dict[str, Any], feat_row: np.ndarray) -> tuple[float, float]:
    """Score a single ``(1, 48)`` float32 feature row; returns ``(prob, infer_us)``."""
    boosters = _get_inplay_boosters(model)
    z_30m = float(feat_row[0, 0])
    init_score = logit(norm_cdf(z_30m))
    t0 = time.perf_counter_ns()
    raw_sum = 0.0
    for bst in boosters:
        raw_sum += float(bst.predict(feat_row, raw_score=True, num_threads=1)[0])
    infer_us = (time.perf_counter_ns() - t0) / 1000.0
    mean_logit = init_score + raw_sum / len(boosters)
    cal_a = float(model.get("cal_a", 1.0))
    cal_b = float(model.get("cal_b", 0.0))
    prob = max(0.001, min(0.999, sigmoid(cal_a * mean_logit + cal_b)))
    return prob, infer_us


# ---------------------------------------------------------------------------
# Fast O(1) NumPy real-time ring-buffer feature extractor (zero pandas!)
# ---------------------------------------------------------------------------


