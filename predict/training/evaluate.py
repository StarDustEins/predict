"""Closed-loop offline OOS & live-archive model evaluation diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..ops.live_archive import normalize_window_up_probabilities
from ..strategies.preopen_alpha.model import (
    DEFAULT_FEE_RATES,
    fit_model,
    load_cross_1m,
    logit,
    predict_tilt,
    predict_up_prob,
    sigmoid,
    training_frame,
)
from .market_data import DATA_DIR, parquet_path_for


def _binary_logloss(y: np.ndarray, p: np.ndarray) -> float:
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(p_c) + (1.0 - y) * np.log(1.0 - p_c)))


def _brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.square(y - p)))


def _ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    if n == 0:
        return 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        mask = (p >= lo) & (p <= hi if hi == 1.0 else p < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        ece += (cnt / n) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(ece)


def evaluate_offline_models(
    symbols: list[str] | tuple[str, ...] = ("ETH", "BTC"),
    *,
    days: int = 30,
    folds: int = 3,
    min_ev: float = 0.025,
    assumed_ask_spread: float = 0.01,
    train_days: int | None = None,
    half_life_days: float | None = None,
    l2: float | None = None,
    cont_alpha: float | None = None,
    enable_lgbm: bool | None = None,
    data_dir: Path = DATA_DIR,
) -> dict[str, Any]:
    """Evaluate rolling out-of-sample folds with a fresh causal model per fold."""
    if days <= 0 or folds <= 0:
        raise ValueError("days 和 folds 必须为正整数")

    results: dict[str, Any] = {}
    for sym in [s.upper() for s in symbols]:
        spot_p = parquet_path_for(sym, "spot", data_dir)
        perp_p = parquet_path_for(sym, "perp", data_dir)
        if not spot_p.exists():
            results[sym] = {"error": f"缺少行情文件: {spot_p}"}
            continue
        spot = pd.read_parquet(spot_p)
        perp = pd.read_parquet(perp_p) if perp_p.exists() else pd.DataFrame()
        cross_spot, cross_perp = load_cross_1m(sym, data_dir=data_dir)
        if cross_spot is None or cross_perp is None:
            cross_spot, cross_perp = pd.DataFrame(), pd.DataFrame()
        frame = training_frame(
            spot,
            raw_perp=perp,
            raw_cross=cross_spot,
            raw_cross_perp=cross_perp,
        )
        if frame.empty:
            results[sym] = {"error": "无有效特征帧"}
            continue

        max_ts = frame.index.max()
        eval_start = max_ts - pd.Timedelta(days=int(days))
        span = max_ts - eval_start
        boundaries = [eval_start + span * (i / folds) for i in range(folds + 1)]
        fold_results: list[dict[str, Any]] = []
        y_parts: list[np.ndarray] = []
        y_fut_parts: list[np.ndarray] = []
        mm_parts: list[np.ndarray] = []
        mod_parts: list[np.ndarray] = []
        fut_mod_parts: list[np.ndarray] = []
        fee_parts: list[np.ndarray] = []

        for fold_idx in range(folds):
            fold_start = boundaries[fold_idx]
            fold_end = boundaries[fold_idx + 1]
            mask = frame.index >= fold_start
            mask &= (
                frame.index <= fold_end if fold_idx == folds - 1 else frame.index < fold_end
            )
            sub = frame.loc[mask]
            if sub.empty:
                continue

            model = fit_model(
                spot,
                symbol=sym,
                raw_perp=perp,
                raw_cross=cross_spot,
                raw_cross_perp=cross_perp,
                train_end=fold_start.isoformat(),
                train_days=train_days,
                half_life_days=half_life_days,
                l2=l2,
                cont_alpha=cont_alpha,
                enable_lgbm=enable_lgbm,
            )
            observed_end = pd.Timestamp(
                model.get("train_last_observed_at") or model["train_end"]
            )
            if observed_end >= fold_start:
                raise ValueError(
                    f"{sym} fold {fold_idx + 1} 训练数据泄漏: "
                    f"observed_end={observed_end.isoformat()} >= "
                    f"eval_start={fold_start.isoformat()}"
                )

            y = sub["up_twap"].to_numpy(dtype=float)
            y_fut = (
                sub["up_fut_twap"].to_numpy(dtype=float)
                if "up_fut_twap" in sub.columns
                else y
            )
            p_mm = sub["p_mm"].to_numpy(dtype=float)
            p_mod = predict_up_prob(sub, model).to_numpy(dtype=float)
            p_fut = (
                np.asarray(
                    sigmoid(predict_tilt(sub, model).to_numpy(dtype=float)), dtype=float
                )
                if "features" in model
                else p_mod
            )
            fee_rate = float(
                model.get("default_fee_rate", DEFAULT_FEE_RATES.get(sym, 0.01))
            )
            y_parts.append(y)
            y_fut_parts.append(y_fut)
            mm_parts.append(p_mm)
            mod_parts.append(p_mod)
            fut_mod_parts.append(p_fut)
            fee_parts.append(np.full(len(sub), fee_rate, dtype=float))
            fold_results.append(
                {
                    "fold": fold_idx + 1,
                    "model_version": model.get("version"),
                    "train_cutoff": fold_start.isoformat(),
                    "train_last_observed_at": observed_end.isoformat(),
                    "train_rows": int(model.get("train_rows") or 0),
                    "eval_start": sub.index.min().isoformat(),
                    "eval_end": sub.index.max().isoformat(),
                    "eval_rows": int(len(sub)),
                    "logloss_mm": round(_binary_logloss(y, p_mm), 6),
                    "logloss_model": round(_binary_logloss(y, p_mod), 6),
                    "fut_logloss_model": round(_binary_logloss(y_fut, p_fut), 6),
                    "brier_mm": round(_brier(y, p_mm), 6),
                    "brier_model": round(_brier(y, p_mod), 6),
                }
            )

        if not y_parts:
            results[sym] = {"error": "评估区间无样本"}
            continue
        y = np.concatenate(y_parts)
        y_fut = np.concatenate(y_fut_parts)
        p_mm = np.concatenate(mm_parts)
        p_mod = np.concatenate(mod_parts)
        p_fut = np.concatenate(fut_mod_parts)
        fees = np.concatenate(fee_parts)

        # Constant-spread execution is a relative baseline, not a historical CLOB replay.
        buy_up = p_mod >= p_mm
        p_side = np.where(buy_up, p_mod, 1.0 - p_mod)
        prior_side = np.where(buy_up, p_mm, 1.0 - p_mm)
        ask_sim = np.clip(prior_side + assumed_ask_spread * 0.5, 0.05, 0.95)
        fee_px = fees * ask_sim * (1.0 - ask_sim)
        unit_cost = ask_sim + fee_px
        ev_sim = p_side - unit_cost
        trade_mask = (ev_sim >= min_ev) & (ask_sim >= 0.35) & (ask_sim <= 0.66)

        n_trades = int(trade_mask.sum())
        sim_wr_ci = None
        if n_trades > 0:
            won = np.where(buy_up[trade_mask], y[trade_mask] >= 0.5, y[trade_mask] < 0.5)
            pnl_per_10u = np.where(
                won,
                10.0 * (1.0 / unit_cost[trade_mask] - 1.0),
                -10.0,
            )
            cum = np.cumsum(pnl_per_10u)
            peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
            max_dd = float(np.max(peak - cum)) if len(cum) else 0.0
            wins = int(won.sum())
            raw_wr = wins / n_trades
            sim_wr = round(raw_wr, 4)
            z = 1.959963984540054
            denom = 1.0 + z * z / n_trades
            center = (raw_wr + z * z / (2 * n_trades)) / denom
            half = z * np.sqrt(
                raw_wr * (1.0 - raw_wr) / n_trades + z * z / (4 * n_trades * n_trades)
            ) / denom
            sim_wr_ci = [round(center - half, 4), round(center + half, 4)]
            sim_pnl = round(float(pnl_per_10u.sum()), 2)
            sim_roi = round(float(pnl_per_10u.sum() / (10.0 * n_trades)), 4)
        else:
            sim_wr, sim_pnl, sim_roi, max_dd = None, 0.0, 0.0, 0.0

        buckets: list[dict[str, Any]] = []
        edge = np.abs(p_mod - p_mm)
        for lo, hi in ((0.0, 0.02), (0.02, 0.04), (0.04, 0.08), (0.08, 1.0)):
            bm = (edge >= lo) & (edge < hi)
            cnt = int(bm.sum())
            if cnt == 0:
                continue
            acc = float(np.mean((p_mod[bm] >= 0.5) == (y[bm] >= 0.5)))
            buckets.append(
                {
                    "edge_band": f"{lo * 100:.0f}%-{hi * 100:.0f}%",
                    "count": cnt,
                    "directional_acc": round(acc, 4),
                }
            )

        fut_ll_base = float(np.log(2.0))
        fut_ll_mod = _binary_logloss(y_fut, p_fut)
        results[sym] = {
            "model_version": fold_results[-1]["model_version"],
            "evaluation_mode": "rolling_oos",
            "is_out_of_sample": True,
            "n_folds": len(fold_results),
            "folds": fold_results,
            "train_end": fold_results[-1]["train_cutoff"],
            "eval_start": fold_results[0]["eval_start"],
            "eval_end": fold_results[-1]["eval_end"],
            "windows": int(len(y)),
            "logloss_mm": round(_binary_logloss(y, p_mm), 6),
            "logloss_model": round(_binary_logloss(y, p_mod), 6),
            "logloss_gain": round(_binary_logloss(y, p_mm) - _binary_logloss(y, p_mod), 6),
            "fut_logloss_base": round(fut_ll_base, 6),
            "fut_logloss_model": round(fut_ll_mod, 6),
            "fut_logloss_gain": round(fut_ll_base - fut_ll_mod, 6),
            "brier_mm": round(_brier(y, p_mm), 6),
            "brier_model": round(_brier(y, p_mod), 6),
            "ece_model": round(_ece(y, p_mod), 5),
            "sim_trades": n_trades,
            "sim_win_rate": sim_wr,
            "sim_win_rate_ci95": sim_wr_ci,
            "sim_pnl_10u": sim_pnl,
            "sim_roi": sim_roi,
            "sim_max_dd_10u": round(max_dd, 2),
            "edge_buckets": buckets,
        }

    return results


def fit_probability_calibrator(
    p_raw: np.ndarray,
    y: np.ndarray,
    *,
    min_samples: int = 500,
    l2: float = 25.0,
    zero_intercept: bool = False,
) -> dict[str, Any]:
    """Fit regularized Platt scaling around the identity map on OOF predictions.

    When ``zero_intercept=True`` (used by ``tilt_only`` calibration for pure-future models),
    only the temperature/amplitude slope ``a`` is fitted around 1.0 with ``b = 0.0`` fixed,
    preventing short-horizon bull/bear drift from injecting directional bias.
    """
    p = np.clip(np.asarray(p_raw, dtype=float), 1e-6, 1.0 - 1e-6)
    target = np.asarray(y, dtype=float)
    n = len(target)
    raw_ll = _binary_logloss(target, p)
    raw_brier = _brier(target, p)
    if n < min_samples:
        return {
            "version": 1,
            "method": (
                "platt_zero_intercept_regularized"
                if zero_intercept
                else "platt_identity_regularized"
            ),
            "enabled": False,
            "reason": f"OOF校准样本不足: {n} < {min_samples}",
            "n_samples": n,
            "a": 1.0,
            "b": 0.0,
            "oof_logloss_raw": round(raw_ll, 6),
            "oof_logloss_calibrated": round(raw_ll, 6),
            "oof_brier_raw": round(raw_brier, 6),
            "oof_brier_calibrated": round(raw_brier, 6),
        }

    x = np.asarray(logit(p), dtype=float)
    reg = float(l2) / n
    if zero_intercept:
        a = 1.0
        for _ in range(50):
            fitted = np.asarray(sigmoid(a * x), dtype=float)
            wt = np.clip(fitted * (1.0 - fitted), 1e-6, 0.25) / n
            grad = float(np.dot(x, (fitted - target) / n)) + reg * (a - 1.0)
            hess = float(np.dot(x * x, wt)) + reg
            step = grad / max(hess, 1e-12)
            a = float(np.clip(a - step, 0.25, 2.0))
            if abs(step) < 1e-9:
                break
        theta = np.array([a, 0.0], dtype=float)
        calibrated = np.asarray(sigmoid(a * x), dtype=float)
    else:
        design = np.column_stack([x, np.ones(n, dtype=float)])
        theta = np.array([1.0, 0.0], dtype=float)
        prior = np.array([1.0, 0.0])
        for _ in range(50):
            fitted = np.asarray(sigmoid(design @ theta), dtype=float)
            wt = np.clip(fitted * (1.0 - fitted), 1e-6, 0.25) / n
            grad = design.T @ ((fitted - target) / n) + reg * (theta - prior)
            hess = (design.T * wt) @ design + reg * np.eye(2)
            step = np.linalg.solve(hess, grad)
            theta -= step
            theta[0] = np.clip(theta[0], 0.25, 2.0)
            theta[1] = np.clip(theta[1], -1.0, 1.0)
            if float(np.max(np.abs(step))) < 1e-9:
                break
        calibrated = np.asarray(sigmoid(design @ theta), dtype=float)
    cal_ll = _binary_logloss(target, calibrated)
    cal_brier = _brier(target, calibrated)
    enabled = cal_ll <= raw_ll
    return {
        "version": 1,
        "method": (
            "platt_zero_intercept_regularized"
            if zero_intercept
            else "platt_identity_regularized"
        ),
        "enabled": enabled,
        "reason": None if enabled else "OOF校准LogLoss未改善，保持恒等映射",
        "n_samples": n,
        "a": round(float(theta[0]) if enabled else 1.0, 8),
        "b": round(float(theta[1]) if enabled else 0.0, 8),
        "l2": float(l2),
        "oof_logloss_raw": round(raw_ll, 6),
        "oof_logloss_calibrated": round(cal_ll if enabled else raw_ll, 6),
        "oof_brier_raw": round(raw_brier, 6),
        "oof_brier_calibrated": round(cal_brier if enabled else raw_brier, 6),
    }


def calibrate_preopen_models(
    symbols: list[str] | tuple[str, ...] = ("ETH", "BTC"),
    *,
    days: int = 60,
    folds: int = 3,
    train_days: int | None = None,
    half_life_days: float | None = None,
    l2: float | None = None,
    cont_alpha: float | None = None,
    enable_lgbm: bool | None = None,
    data_dir: Path = DATA_DIR,
) -> dict[str, Any]:
    """Train versioned calibration sidecars from rolling OOF predictions only."""
    if days <= 0 or folds <= 0:
        raise ValueError("days 和 folds 必须为正整数")
    results: dict[str, Any] = {}
    for sym in [s.upper() for s in symbols]:
        model_path = data_dir / f"preopen_alpha_{sym.lower()}_model.json"
        if not model_path.exists():
            results[sym] = {"error": f"缺少生产模型: {model_path}"}
            continue
        production = json.loads(model_path.read_text(encoding="utf-8"))
        is_pure_future = bool(production.get("pure_future_target", False))
        spot = pd.read_parquet(parquet_path_for(sym, "spot", data_dir))
        perp_path = parquet_path_for(sym, "perp", data_dir)
        perp = pd.read_parquet(perp_path) if perp_path.exists() else pd.DataFrame()
        cross_spot, cross_perp = load_cross_1m(sym, data_dir=data_dir)
        if cross_spot is None or cross_perp is None:
            cross_spot, cross_perp = pd.DataFrame(), pd.DataFrame()
        frame = training_frame(
            spot,
            raw_perp=perp,
            raw_cross=cross_spot,
            raw_cross_perp=cross_perp,
        )
        max_ts = frame.index.max()
        eval_start = max_ts - pd.Timedelta(days=int(days))
        span = max_ts - eval_start
        boundaries = [eval_start + span * (i / folds) for i in range(folds + 1)]
        p_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []
        fold_rows: list[dict[str, Any]] = []
        for fold_idx in range(folds):
            fold_start = boundaries[fold_idx]
            fold_end = boundaries[fold_idx + 1]
            mask = frame.index >= fold_start
            mask &= (
                frame.index <= fold_end if fold_idx == folds - 1 else frame.index < fold_end
            )
            sub = frame.loc[mask]
            if sub.empty:
                continue
            model = fit_model(
                spot,
                symbol=sym,
                raw_perp=perp,
                raw_cross=cross_spot,
                raw_cross_perp=cross_perp,
                train_end=fold_start.isoformat(),
                train_days=train_days,
                half_life_days=half_life_days,
                l2=l2,
                cont_alpha=cont_alpha,
                enable_lgbm=enable_lgbm,
                pure_future_target=is_pure_future,
            )
            observed_end = pd.Timestamp(
                model.get("train_last_observed_at") or model["train_end"]
            )
            if observed_end >= fold_start:
                raise ValueError(f"{sym} 校准 fold 训练数据泄漏")
            if is_pure_future:
                p_parts.append(
                    np.asarray(
                        sigmoid(predict_tilt(sub, model).to_numpy(dtype=float)), dtype=float
                    )
                )
                y_parts.append(sub["up_fut_twap"].to_numpy(dtype=float))
            else:
                p_parts.append(predict_up_prob(sub, model).to_numpy(dtype=float))
                y_parts.append(sub["up_twap"].to_numpy(dtype=float))
            fold_rows.append(
                {
                    "fold": fold_idx + 1,
                    "train_cutoff": fold_start.isoformat(),
                    "eval_rows": len(sub),
                }
            )
        if not p_parts:
            results[sym] = {"error": "无可用 OOF 校准样本"}
            continue
        cal = fit_probability_calibrator(
            np.concatenate(p_parts),
            np.concatenate(y_parts),
            zero_intercept=is_pure_future,
        )
        cal.update(
            {
                "mode": "tilt_only" if is_pure_future else "full_prob",
                "symbol": sym,
                "model_train_end": production.get("train_end"),
                "model_version": production.get("version"),
                "n_features": len(production.get("features") or ()),
                "model_spec": production.get("model_spec"),
                "eval_start": eval_start.isoformat(),
                "eval_end": max_ts.isoformat(),
                "n_folds": len(fold_rows),
                "folds": fold_rows,
            }
        )
        cal_path = model_path.with_name(f"{model_path.stem}_calibration.json")
        tmp = cal_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(cal, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(cal_path)
        results[sym] = {**cal, "calibration_path": str(cal_path)}
    return results


def evaluate_live_archive(
    datasets_dir: Path = DATA_DIR / "live_archive" / "datasets",
) -> dict[str, Any]:
    """Evaluate real live performance, fill rate, slippage, and calibration from backup datasets."""
    win_p = datasets_dir / "live_windows.parquet"
    ord_p = datasets_dir / "live_orders.parquet"
    sh_p = datasets_dir / "live_shadow_signals.parquet"
    if not win_p.exists() and not ord_p.exists() and not sh_p.exists():
        return {"available": False, "reason": f"未找到实盘导出数据集: {datasets_dir}"}

    out: dict[str, Any] = {"available": True, "datasets_dir": str(datasets_dir)}
    windows = pd.read_parquet(win_p) if win_p.exists() else pd.DataFrame()
    windows = normalize_window_up_probabilities(windows)
    orders = pd.read_parquet(ord_p) if ord_p.exists() else pd.DataFrame()
    shadows = pd.read_parquet(sh_p) if sh_p.exists() else pd.DataFrame()

    if not windows.empty:
        settled = windows[windows["up_won"].notna()].copy()
        out["windows_total"] = int(len(windows))
        out["windows_settled"] = int(len(settled))
        skip_counts = (
            windows[windows["action"] == "SKIP"]["skip_reason"]
            .fillna("unknown")
            .value_counts()
            .head(8)
            .to_dict()
        )
        out["top_skip_reasons"] = {str(k): int(v) for k, v in skip_counts.items()}
        if not settled.empty:
            y = settled["up_won"].to_numpy(dtype=float)
            p_m = settled["p_model"].to_numpy(dtype=float)
            p_p = settled["p_prior"].to_numpy(dtype=float)
            out["window_calibration"] = {
                "logloss_prior": round(_binary_logloss(y, p_p), 5),
                "logloss_model": round(_binary_logloss(y, p_m), 5),
                "brier_prior": round(_brier(y, p_p), 5),
                "brier_model": round(_brier(y, p_m), 5),
                "mean_up_rate": round(float(y.mean()), 4),
                "mean_p_model": round(float(p_m.mean()), 4),
            }

    if not orders.empty:
        by_sym: dict[str, Any] = {}
        for sym, grp in orders.groupby("symbol"):
            filled = grp[grp["status"].isin(["filled", "partial"])]
            settled_o = filled[filled["won"].notna()]
            wins = int(settled_o["won"].sum()) if not settled_o.empty else 0
            n_set = int(len(settled_o))
            spent = float(settled_o["filled_usdc"].fillna(0.0).sum()) if n_set else 0.0
            pnl = float(settled_o["realized_pnl_usdc"].fillna(0.0).sum()) if n_set else 0.0
            by_sym[str(sym)] = {
                "orders": int(len(grp)),
                "filled": int(len(filled)),
                "rejected": int((grp["status"] == "rejected").sum()),
                "fill_rate": round(len(filled) / max(len(grp), 1), 4),
                "settled": n_set,
                "wins": wins,
                "losses": max(n_set - wins, 0),
                "win_rate": round(wins / n_set, 4) if n_set else None,
                "pnl_usdc": round(pnl, 4),
                "roi": round(pnl / spent, 4) if spent > 0 else 0.0,
            }
        out["by_symbol"] = by_sym

        # Execution slippage & rejection breakdown
        filled_all = orders[orders["status"].isin(["filled", "partial"])]
        if not filled_all.empty and not windows.empty:
            joined = filled_all.merge(
                windows[["slug", "ask_price", "expected_ev", "secs_before_open"]],
                on="slug",
                how="left",
            )
            valid = joined[joined["ask_price"].notna() & joined["avg_fill_price"].notna()]
            if not valid.empty:
                slip = (
                    valid["avg_fill_price"].astype(float) - valid["ask_price"].astype(float)
                ).to_numpy()
                out["slippage"] = {
                    "samples": int(len(slip)),
                    "mean_px": round(float(np.mean(slip)), 5),
                    "p95_px": round(float(np.percentile(slip, 95)), 5),
                    "max_px": round(float(np.max(slip)), 5),
                }

        rej = orders[orders["status"] == "rejected"]
        if not rej.empty and "response_json" in rej.columns:
            reasons: dict[str, int] = {}
            for raw in rej["response_json"].fillna(""):
                tag = "unknown"
                try:
                    obj = json.loads(str(raw))
                    tag = str(obj.get("error") or obj.get("message") or obj.get("status") or tag)[
                        :80
                    ]
                except Exception:
                    if str(raw).strip():
                        tag = str(raw).strip()[:80]
                reasons[tag] = reasons.get(tag, 0) + 1
            out["rejection_reasons"] = reasons

    if not shadows.empty:
        sh_set = shadows[shadows["won"].notna()]
        sh_wins = int(sh_set["won"].sum()) if not sh_set.empty else 0
        sh_n = int(len(sh_set))
        sh_stake = float(sh_set["stake_usdc"].fillna(0.0).sum()) if sh_n else 0.0
        sh_pnl = float(sh_set["hypo_pnl_usdc"].fillna(0.0).sum()) if sh_n else 0.0
        by_sh_sym: dict[str, Any] = {}
        for sym, grp in shadows.groupby("symbol"):
            gs = grp[grp["won"].notna()]
            gw = int(gs["won"].sum()) if not gs.empty else 0
            gn = int(len(gs))
            gp = float(gs["hypo_pnl_usdc"].fillna(0.0).sum()) if gn else 0.0
            gst = float(gs["stake_usdc"].fillna(0.0).sum()) if gn else 0.0
            by_sh_sym[str(sym)] = {
                "captured": int(len(grp)),
                "settled": gn,
                "wins": gw,
                "losses": max(gn - gw, 0),
                "win_rate": round(gw / gn, 4) if gn else None,
                "hypo_pnl_usdc": round(gp, 4),
                "hypo_roi": round(gp / gst, 4) if gst > 0 else 0.0,
            }
        by_sh_src: dict[str, Any] = {}
        for src, grp in shadows.groupby("shadow_source"):
            gs = grp[grp["won"].notna()]
            gw = int(gs["won"].sum()) if not gs.empty else 0
            gn = int(len(gs))
            gp = float(gs["hypo_pnl_usdc"].fillna(0.0).sum()) if gn else 0.0
            by_sh_src[str(src)] = {
                "captured": int(len(grp)),
                "settled": gn,
                "wins": gw,
                "losses": max(gn - gw, 0),
                "win_rate": round(gw / gn, 4) if gn else None,
                "hypo_pnl_usdc": round(gp, 4),
            }
        top_reasons = (
            shadows["shadow_reason"].fillna("unknown").value_counts().head(6).to_dict()
        )
        out["shadow_signals"] = {
            "captured": int(len(shadows)),
            "settled": sh_n,
            "wins": sh_wins,
            "losses": max(sh_n - sh_wins, 0),
            "win_rate": round(sh_wins / sh_n, 4) if sh_n else None,
            "hypo_stake_usdc": round(sh_stake, 4),
            "hypo_pnl_usdc": round(sh_pnl, 4),
            "hypo_roi": round(sh_pnl / sh_stake, 4) if sh_stake > 0 else 0.0,
            "by_symbol": by_sh_sym,
            "by_source": by_sh_src,
            "top_reasons": {str(k): int(v) for k, v in top_reasons.items()},
        }

    return out
