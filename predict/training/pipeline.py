"""Reproducible training, OOS evaluation, and version archival for PreOpen & InPlay models."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..strategies.preopen_alpha.inplay import (
    default_inplay_model_path,
    fit_inplay_model,
    save_inplay_model,
)
from ..strategies.preopen_alpha.model import (
    fit_model,
    load_cross_1m,
    model_path_for,
    model_spec_for,
    predict_tilt,
    predict_up_prob,
    save_model,
    sigmoid,
    training_frame,
)
from .market_data import DATA_DIR, inspect_parquet_coverage, parquet_path_for


def _utc_stamp() -> str:
    return datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")


def _binary_logloss(y: np.ndarray, p: np.ndarray) -> float:
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(p_c) + (1.0 - y) * np.log(1.0 - p_c)))


def _brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.square(y - p)))


def archive_existing_model(path: Path, *, archive_dir: Path) -> Path | None:
    """Copy an existing model artifact into ``archive_dir`` before overwriting."""
    if not path.exists():
        return None
    archive_dir.mkdir(parents=True, exist_ok=True)
    dest = archive_dir / path.name
    shutil.copy2(path, dest)
    return dest


def evaluate_preopen_holdout(
    spot: pd.DataFrame,
    perp: pd.DataFrame | None,
    *,
    symbol: str,
    cross_spot: pd.DataFrame | None = None,
    cross_perp: pd.DataFrame | None = None,
    val_days: int = 30,
    train_days: int | None = None,
    half_life_days: float | None = None,
    l2: float | None = None,
    cont_alpha: float | None = None,
    enable_lgbm: bool | None = None,
) -> dict[str, Any]:
    """Chronological out-of-sample evaluation on the last ``val_days`` of 5m windows."""
    frame = training_frame(
        spot,
        raw_perp=perp,
        raw_cross=cross_spot,
        raw_cross_perp=cross_perp,
    )
    if frame.empty:
        raise ValueError(f"{symbol} 无可用训练特征帧")
    max_ts = frame.index.max()
    split_ts = max_ts - pd.Timedelta(days=int(val_days))
    val_frame = frame[frame.index >= split_ts]
    if len(val_frame) < 200:
        raise ValueError(f"{symbol} 验证集样本不足: {len(val_frame)}")

    val_model = fit_model(
        spot,
        symbol=symbol,
        raw_perp=perp,
        raw_cross=cross_spot,
        raw_cross_perp=cross_perp,
        train_end=split_ts.isoformat(),
        train_days=train_days,
        half_life_days=half_life_days,
        l2=l2,
        cont_alpha=cont_alpha,
        enable_lgbm=enable_lgbm,
    )
    y_val = val_frame["up_twap"].to_numpy(dtype=float)
    y_fut = (
        val_frame["up_fut_twap"].to_numpy(dtype=float)
        if "up_fut_twap" in val_frame.columns
        else y_val
    )
    p_mm = val_frame["p_mm"].to_numpy(dtype=float)
    p_mod = predict_up_prob(val_frame, val_model).to_numpy(dtype=float)
    p_fut = np.asarray(
        sigmoid(predict_tilt(val_frame, val_model).to_numpy(dtype=float)), dtype=float
    )

    ll_mm = _binary_logloss(y_val, p_mm)
    ll_mod = _binary_logloss(y_val, p_mod)
    fut_ll_base = float(np.log(2.0))
    fut_ll_mod = _binary_logloss(y_fut, p_fut)
    brier_mm = _brier(y_val, p_mm)
    brier_mod = _brier(y_val, p_mod)

    # Edge-filtered directional accuracy (|p_mod - 0.5| >= 0.03)
    edge_mask = np.abs(p_mod - 0.5) >= 0.03
    edge_n = int(edge_mask.sum())
    edge_acc = (
        float(np.mean((p_mod[edge_mask] >= 0.5) == (y_val[edge_mask] >= 0.5)))
        if edge_n > 0
        else None
    )

    return {
        "symbol": symbol.upper(),
        "val_days": int(val_days),
        "val_start": val_frame.index.min().isoformat(),
        "val_end": val_frame.index.max().isoformat(),
        "val_rows": int(len(val_frame)),
        "train_rows_holdout": int(val_model["train_rows"]),
        "n_features": len(val_model.get("features") or ()),
        "enable_lgbm": bool(val_model.get("lgbm_fusion") is not None),
        "pure_future_target": bool(val_model.get("pure_future_target", False)),
        "logloss_mm": round(ll_mm, 6),
        "logloss_model": round(ll_mod, 6),
        "logloss_gain": round(ll_mm - ll_mod, 6),
        "fut_logloss_base": round(fut_ll_base, 6),
        "fut_logloss_model": round(fut_ll_mod, 6),
        "fut_logloss_gain": round(fut_ll_base - fut_ll_mod, 6),
        "brier_mm": round(brier_mm, 6),
        "brier_model": round(brier_mod, 6),
        "edge3pct_count": edge_n,
        "edge3pct_win_rate": round(edge_acc, 4) if edge_acc is not None else None,
    }


def train_preopen_models(
    symbols: list[str] | tuple[str, ...] = ("ETH", "BTC"),
    *,
    data_dir: Path = DATA_DIR,
    val_days: int = 30,
    train_days: int | None = None,
    half_life_days: float | None = None,
    l2: float | None = None,
    cont_alpha: float | None = None,
    enable_lgbm: bool | None = None,
    archive_old: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Evaluate OOS holdout, archive previous models, train full production PreOpen models."""
    stamp = _utc_stamp()
    archive_dir = data_dir / "models_archive" / f"preopen_{stamp}"
    manifest: dict[str, Any] = {
        "pipeline": "preopen-alpha-5m",
        "created_at_utc": stamp,
        "dry_run": bool(dry_run),
        "params": {
            "val_days": int(val_days),
            "train_days": int(train_days) if train_days is not None else "per_symbol_spec",
            "half_life_days": (
                float(half_life_days) if half_life_days is not None else "per_symbol_spec"
            ),
            "l2": float(l2) if l2 is not None else "per_symbol_spec",
            "cont_alpha": float(cont_alpha) if cont_alpha is not None else "per_symbol_spec",
            "enable_lgbm": bool(enable_lgbm) if enable_lgbm is not None else "per_symbol_spec",
        },
        "symbols": {},
    }

    for sym in [s.upper() for s in symbols]:
        spot_path = parquet_path_for(sym, "spot", data_dir)
        perp_path = parquet_path_for(sym, "perp", data_dir)
        if not spot_path.exists():
            raise FileNotFoundError(f"缺少现货 1m Parquet: {spot_path}")
        spot = pd.read_parquet(spot_path)
        perp = pd.read_parquet(perp_path) if perp_path.exists() else pd.DataFrame()
        cross_spot, cross_perp = load_cross_1m(sym, data_dir=data_dir)
        if cross_spot is None or cross_perp is None:
            cross_spot, cross_perp = pd.DataFrame(), pd.DataFrame()
        spec = model_spec_for(sym)

        oos = (
            evaluate_preopen_holdout(
                spot,
                perp,
                symbol=sym,
                cross_spot=cross_spot,
                cross_perp=cross_perp,
                val_days=val_days,
                train_days=train_days,
                half_life_days=half_life_days,
                l2=l2,
                cont_alpha=cont_alpha,
                enable_lgbm=enable_lgbm,
            )
            if val_days > 0
            else None
        )

        entry: dict[str, Any] = {
            "oos_holdout": oos,
            "n_features": len(spec.features),
            "enable_lgbm": spec.enable_lgbm if enable_lgbm is None else bool(enable_lgbm),
            "train_days": spec.train_days if train_days is None else int(train_days),
            "half_life_days": (
                spec.half_life_days if half_life_days is None else float(half_life_days)
            ),
            "l2": spec.l2 if l2 is None else float(l2),
        }
        if not dry_run:
            target = (
                data_dir / f"preopen_alpha_{sym.lower()}_model.json"
                if data_dir != DATA_DIR
                else model_path_for(sym)
            )
            archived_prev = (
                archive_existing_model(target, archive_dir=archive_dir) if archive_old else None
            )
            prod_model = fit_model(
                spot,
                symbol=sym,
                raw_perp=perp,
                raw_cross=cross_spot,
                raw_cross_perp=cross_perp,
                train_days=train_days,
                half_life_days=half_life_days,
                l2=l2,
                cont_alpha=cont_alpha,
                enable_lgbm=enable_lgbm,
            )
            if oos is not None:
                prod_model["oos_validation"] = oos
            tmp = target.with_suffix(".json.tmp")
            save_model(prod_model, path=tmp)
            tmp.replace(target)
            entry.update(
                {
                    "model_path": str(target),
                    "archived_previous": str(archived_prev) if archived_prev else None,
                    "version": prod_model.get("version"),
                    "model_spec": prod_model.get("model_spec"),
                    "train_start": prod_model.get("train_start"),
                    "train_end": prod_model.get("train_end"),
                    "train_rows": prod_model.get("train_rows"),
                    "n_eff": prod_model.get("n_eff"),
                    "n_features": len(prod_model.get("features") or ()),
                    "enable_lgbm": bool(prod_model.get("lgbm_fusion") is not None),
                    "cross_enabled": bool(prod_model.get("cross_enabled")),
                }
            )
        manifest["symbols"][sym] = entry

    archive_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = archive_dir / "preopen_train_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def train_inplay_models(
    symbols: list[str] | tuple[str, ...] = ("ETH", "BTC"),
    *,
    data_dir: Path = DATA_DIR,
    val_days: int = 30,
    archive_old: bool = True,
) -> dict[str, Any]:
    """Archive existing InPlay tail models and train fresh LightGBM residual models."""
    stamp = _utc_stamp()
    archive_dir = data_dir / "models_archive" / f"inplay_{stamp}"
    cross_map = {"ETH": "BTC", "BTC": "ETH"}
    manifest: dict[str, Any] = {
        "pipeline": "inplay-tail-60s",
        "created_at_utc": stamp,
        "params": {"val_days": int(val_days)},
        "symbols": {},
    }

    for sym in [s.upper() for s in symbols]:
        cross = cross_map[sym]
        spot = pd.read_parquet(parquet_path_for(sym, "spot", data_dir))
        perp = pd.read_parquet(parquet_path_for(sym, "perp", data_dir))
        cspot = pd.read_parquet(parquet_path_for(cross, "spot", data_dir))
        cperp = pd.read_parquet(parquet_path_for(cross, "perp", data_dir))

        target = (
            data_dir / f"inplay_tail_{sym.lower()}_model.json"
            if data_dir != DATA_DIR
            else default_inplay_model_path(sym)
        )
        archived_prev = (
            archive_existing_model(target, archive_dir=archive_dir) if archive_old else None
        )
        model = fit_inplay_model(spot, perp, cspot, cperp, symbol=sym, val_days=val_days)
        tmp = target.with_suffix(".json.tmp")
        save_inplay_model(model, path=tmp)
        tmp.replace(target)

        manifest["symbols"][sym] = {
            "model_path": str(target),
            "archived_previous": str(archived_prev) if archived_prev else None,
            "version": model.get("version"),
            "train_rows": model.get("train_rows"),
            "val_rows": model.get("val_rows"),
            "tree_counts": model.get("tree_counts"),
            "cal_a": model.get("cal_a"),
            "cal_b": model.get("cal_b"),
            "val_logloss_base_twap": model.get("val_logloss_base_twap"),
            "val_logloss_lgbm": model.get("val_logloss_lgbm"),
        }

    archive_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = archive_dir / "inplay_train_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def inspect_assets(
    symbols: list[str] | tuple[str, ...] = ("ETH", "BTC"),
    *,
    data_dir: Path = DATA_DIR,
) -> dict[str, Any]:
    """Inspect Parquet data coverage, trained models, model archives, and live data backups."""
    parquet = inspect_parquet_coverage(symbols, data_dir=data_dir)
    models: list[dict[str, Any]] = []
    for sym in [s.upper() for s in symbols]:
        for kind, path in (
            ("preopen", data_dir / f"preopen_alpha_{sym.lower()}_model.json"),
            ("inplay", data_dir / f"inplay_tail_{sym.lower()}_model.json"),
        ):
            if not path.exists():
                models.append({"kind": kind, "symbol": sym, "exists": False, "file": path.name})
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            models.append(
                {
                    "kind": kind,
                    "symbol": sym,
                    "exists": True,
                    "file": path.name,
                    "size_kb": round(path.stat().st_size / 1024.0, 1),
                    "version": data.get("version"),
                    "n_features": len(data.get("features") or ()),
                    "train_start": data.get("train_start"),
                    "train_end": data.get("train_end"),
                    "train_rows": data.get("train_rows"),
                    "n_eff": data.get("n_eff"),
                    "val_logloss_base": data.get("val_logloss_base_twap"),
                    "val_logloss_lgbm": data.get("val_logloss_lgbm"),
                }
            )

    arch_root = data_dir / "models_archive"
    model_archives = (
        sorted([p.name for p in arch_root.iterdir() if p.is_dir()]) if arch_root.exists() else []
    )
    live_root = data_dir / "live_archive" / "snapshots"
    live_snapshots = (
        sorted([p.name for p in live_root.iterdir() if p.is_dir()]) if live_root.exists() else []
    )
    return {
        "parquet": parquet,
        "models": models,
        "model_archives": model_archives,
        "live_snapshots": live_snapshots,
    }
