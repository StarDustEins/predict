#!/usr/bin/env python3
"""Cross-timeframe MA gravity audit for the 5m PreOpen strategy.

Primary baseline is steady-state production V3: the latest 1500 closed 1m
bars, frozen score cutoffs +/-1.15, and the 1m climax gate. A full-history
variant is reported separately to measure what a longer warm-up could change.
Neither variant is mixed with V2 or presented as real Chainlink settlement.

Pre-registered structural gates (no score-cutoff re-estimation):
  - fast_struct_agree: fast and structural gravity both support the trade;
  - ma_consensus: at least two thirds of available MAs support the trade;
  - slope_align: multi-TF EMA20/50 slopes point in the trade direction;
  - fan_align: multi-TF EMA20-vs-EMA50 ordering points in the trade direction;
  - compressed: mean abs(EMA20-EMA50)/ATR is below its Train median.

Also reports zero-weight component ablations with unchanged cutoffs. Holdout
has been reused by earlier research and is therefore batch post-hoc evidence.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent


def import_script(name: str):
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MICRO = import_script("preopen_micro_alpha_lab")
LIT = import_script("preopen_literature_alpha_lab")


def bounded_ema_at(
    positions: np.ndarray,
    values: np.ndarray,
    ref: np.ndarray,
    period: int,
    timeframe_minutes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact rolling 1500-1m-bar production EMA at ref and prior TF close."""
    length = 1500 // timeframe_minutes
    end = np.searchsorted(positions, ref, side="right") - 1
    out = np.full(len(ref), np.nan)
    previous = np.full(len(ref), np.nan)
    if length < period:
        return out, previous

    alpha = 2.0 / (period + 1.0)
    decay = 1.0 - alpha
    tail_steps = length - period
    weights = np.empty(length, dtype=np.float64)
    weights[:period] = decay**tail_steps / period
    exponents = np.arange(length - period - 1, -1, -1)
    weights[period:] = alpha * decay**exponents
    assert abs(weights.sum() - 1.0) < 1e-12

    filtered = np.convolve(values, weights[::-1], mode="valid")
    indices = end - length + 1
    valid = (indices >= 0) & (end < len(positions))
    out[valid] = filtered[indices[valid]]
    previous_valid = valid & (indices >= 1)
    previous[previous_valid] = filtered[indices[previous_valid] - 1]
    return out, previous


def full_ema_at(
    positions: np.ndarray, values: np.ndarray, ref: np.ndarray, period: int
) -> tuple[np.ndarray, np.ndarray]:
    ema = MICRO._ema_series(values, period)
    end = np.searchsorted(positions, ref, side="right") - 1
    out = np.full(len(ref), np.nan)
    previous = np.full(len(ref), np.nan)
    valid = end >= 0
    out[valid] = ema[end[valid]]
    previous_valid = end >= 1
    previous[previous_valid] = ema[end[previous_valid] - 1]
    return out, previous


def ma_components(
    df: pd.DataFrame, ref: np.ndarray, *, bounded: bool
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    close = df["close"].to_numpy(np.float64)
    high = df["high"].to_numpy(np.float64)
    low = df["low"].to_numpy(np.float64)
    volume = df["volume"].to_numpy(np.float64)
    quote = df["quote_volume"].to_numpy(np.float64)
    open_ms = (df["open_time"].astype("int64") // 1_000_000).to_numpy()

    previous_close = np.concatenate([[close[0]], close[:-1]])
    true_range = np.maximum(
        high - low,
        np.maximum(np.abs(high - previous_close), np.abs(low - previous_close)),
    )
    atr_all = MICRO.wilder_atr14_local(true_range)
    atr_all = np.where(np.isfinite(atr_all), np.maximum(atr_all, close * 1.5e-4), np.nan)
    atr = atr_all[ref]
    spot = close[ref]

    ema: dict[tuple[int, int], np.ndarray] = {}
    ema_previous: dict[tuple[int, int], np.ndarray] = {}
    periods = {1: (20, 50), 5: (7, 20, 50), 15: (20, 50), 60: (20, 50)}
    for timeframe, period_values in periods.items():
        if timeframe == 1:
            positions = np.arange(len(close))
            values = close
        else:
            positions = MICRO._tf_close_positions(open_ms, timeframe)
            values = close[positions]
        for period in period_values:
            if bounded:
                current, previous = bounded_ema_at(positions, values, ref, period, timeframe)
            else:
                current, previous = full_ema_at(positions, values, ref, period)
            ema[(timeframe, period)] = current
            ema_previous[(timeframe, period)] = previous

    fast_values = np.column_stack([ema[(1, 20)], ema[(1, 50)], ema[(5, 7)]])
    fast_differences = np.clip((fast_values - spot[:, None]) / atr[:, None], -6.0, 6.0)
    fast_differences[~np.isfinite(fast_values)] = np.nan
    with np.errstate(invalid="ignore"):
        fast = np.clip(np.nanmean(fast_differences, axis=1) / 2.5, -3.0, 3.0)

    structural_keys = ((5, 20), (5, 50), (15, 20), (15, 50), (60, 20), (60, 50))
    structural_values = np.column_stack([ema[key] for key in structural_keys])
    structural_differences = np.clip((structural_values - spot[:, None]) / atr[:, None], -8.0, 8.0)
    structural_differences[~np.isfinite(structural_values)] = np.nan
    with np.errstate(invalid="ignore"):
        structural_mean = np.nanmean(structural_differences, axis=1)
    structural = np.clip(structural_mean / 3.0, -3.0, 3.0)
    structural = np.where(np.isnan(structural), fast, structural)

    stretch = np.clip(-(spot - close[ref - 5]) / atr / 2.5, -3.0, 3.0)
    volume_series = pd.Series(volume)
    quote_series = pd.Series(quote)
    close_series = pd.Series(close)
    volume60 = volume_series.rolling(60, min_periods=60).sum().to_numpy()[ref]
    quote60 = quote_series.rolling(60, min_periods=60).sum().to_numpy()[ref]
    close60 = close_series.rolling(60, min_periods=60).mean().to_numpy()[ref]
    vwap60 = np.where(
        volume60 > 1e-12, quote60 / np.where(volume60 > 1e-12, volume60, 1.0), close60
    )
    vwap = np.clip((vwap60 - spot) / atr / 3.0, -3.0, 3.0)

    score = 0.35 * fast + 0.30 * structural + 0.20 * stretch + 0.15 * vwap
    score = np.where(np.isfinite(score) & np.isfinite(atr) & (atr > 0.0), score, np.nan)

    fan_parts = []
    slope_parts = []
    compression_parts = []
    for timeframe in (1, 5, 15, 60):
        fast_ema = ema[(timeframe, 20)]
        slow_ema = ema[(timeframe, 50)]
        fan_parts.append(np.sign(fast_ema - slow_ema))
        compression_parts.append(np.abs(fast_ema - slow_ema) / atr)
        for period in (20, 50):
            slope_parts.append(
                np.sign(ema[(timeframe, period)] - ema_previous[(timeframe, period)])
            )
    with np.errstate(invalid="ignore"):
        fan = np.nanmean(np.column_stack(fan_parts), axis=1)
        slope = np.nanmean(np.column_stack(slope_parts), axis=1)
        compression = np.nanmean(np.column_stack(compression_parts), axis=1)

    all_ma = np.column_stack([fast_values, structural_values])
    with np.errstate(invalid="ignore"):
        gravity_sign = np.sign(all_ma - spot[:, None])
        gravity_sign[~np.isfinite(all_ma)] = np.nan

    components = {
        "score": score,
        "fast": fast,
        "structural": structural,
        "stretch": stretch,
        "vwap": vwap,
        "ret_1m_atr": (spot - close[ref - 1]) / atr,
        "fan": fan,
        "slope": slope,
        "compression": compression,
        "gravity_sign": gravity_sign,
    }
    diagnostics = {"ema": ema, "spot": spot, "atr": atr}
    return components, diagnostics


def production_masks(components: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    score = components["score"]
    up = score >= 1.15
    down = score <= -1.15
    direction = np.where(up, 1.0, np.where(down, -1.0, 0.0))
    climax = direction * components["ret_1m_atr"] <= -0.15 + 1e-9
    return up & climax, down & climax


def metrics_for_mask(mask: tuple[np.ndarray, np.ndarray], label, splits, days, months, cost):
    return {
        split: MICRO.eval_trades(mask[0][m], mask[1][m], label[m], days[m], months[m])
        for split, m in splits.items()
    }


def evaluate_variant(
    symbol: str,
    variant: str,
    components: dict[str, np.ndarray],
    labels: dict[str, np.ndarray],
    splits: dict[str, np.ndarray],
    days: np.ndarray,
    months: np.ndarray,
) -> dict[str, Any]:
    baseline = production_masks(components)
    score = components["score"]
    direction = np.where(baseline[0], 1.0, np.where(baseline[1], -1.0, 0.0))
    with np.errstate(invalid="ignore"):
        consensus_score = np.nanmean(direction[:, None] * components["gravity_sign"], axis=1)
    compression_cutoff = float(
        np.nanmedian(np.where(splits["train"], components["compression"], np.nan))
    )

    gates = {
        "fast_struct_agree": (direction * components["fast"] > 0.0)
        & (direction * components["structural"] > 0.0),
        "ma_consensus": consensus_score >= 2.0 / 3.0 - 1e-12,
        "slope_align": direction * components["slope"] > 0.0,
        "fan_align": direction * components["fan"] > 0.0,
        "compressed": components["compression"] <= compression_cutoff,
    }
    gate_masks = {name: (baseline[0] & gate, baseline[1] & gate) for name, gate in gates.items()}

    ablation_scores = {
        "no_fast": score - 0.35 * components["fast"],
        "no_structural": score - 0.30 * components["structural"],
        "no_stretch": score - 0.20 * components["stretch"],
        "no_vwap": score - 0.15 * components["vwap"],
    }
    ablation_masks = {}
    for name, ablated_score in ablation_scores.items():
        local = dict(components)
        local["score"] = ablated_score
        ablation_masks[name] = production_masks(local)

    result: dict[str, Any] = {
        "compression_train_median": compression_cutoff,
        "labels": {},
    }
    for label_name, label in labels.items():
        label_result: dict[str, Any] = {
            "V3_production": metrics_for_mask(baseline, label, splits, days, months, MICRO.COST)
        }
        for name, mask in {**gate_masks, **ablation_masks}.items():
            kind = "gate" if name in gate_masks else "ablation"
            entry: dict[str, Any] = {
                "kind": kind,
                "splits": metrics_for_mask(mask, label, splits, days, months, MICRO.COST),
            }
            holdout = splits["holdout"]
            entry["holdout_paired"] = LIT.paired_bootstrap(
                (baseline[0][holdout], baseline[1][holdout]),
                (mask[0][holdout], mask[1][holdout]),
                label[holdout],
                days[holdout],
                MICRO.COST,
            )
            label_result[name] = entry
        result["labels"][label_name] = label_result
    result["variant"] = variant
    result["symbol"] = symbol
    return result


def verify_bounded_parity(
    df: pd.DataFrame, ref: np.ndarray, components: dict[str, np.ndarray], production: Any
) -> dict[str, float]:
    open_ms = (df["open_time"].astype("int64") // 1_000_000).to_numpy()
    arrays = {
        name: df[name].to_numpy(np.float64)
        for name in ("open", "high", "low", "close", "volume", "taker_buy_base", "quote_volume")
    }
    rng = np.random.default_rng(19)
    choices = rng.choice(np.arange(len(ref)), size=24, replace=False)
    maximum = 0.0
    for row in choices:
        end = int(ref[row])
        bars = [
            MICRO._bar_ns(
                open_ms,
                *(
                    arrays[name]
                    for name in (
                        "open",
                        "high",
                        "low",
                        "close",
                        "volume",
                        "taker_buy_base",
                        "quote_volume",
                    )
                ),
                k,
            )
            for k in range(end - 1499, end + 1)
        ]
        actual = production.compute_preopen_v3_ma_score(bars)
        maximum = max(maximum, abs(actual.score - float(components["score"][row])))
    return {"n": len(choices), "max_abs_score_error": maximum}


def evaluate_symbol(symbol: str, output_dir: Path) -> dict[str, Any]:
    production = MICRO.load_production_preopen()
    df = MICRO.load_symbol_frame(symbol, MICRO.DATA_DIR)
    ts_sec = (df["open_time"].astype("int64") // 10**9).to_numpy()
    differences = np.diff(ts_sec, prepend=ts_sec[0] - 60)
    bad = np.concatenate([[0], np.cumsum((differences != 60).astype(np.int64))])
    idx = np.where(ts_sec % 300 == 0)[0]
    idx = idx[(idx >= MICRO.MIN_REF + MICRO.REF_LAG) & (idx + 4 < len(df))]
    idx = idx[(bad[idx + 5] - bad[idx - (MICRO.MIN_REF + MICRO.REF_LAG)]) == 0]
    ref = idx - MICRO.REF_LAG
    start = ts_sec[idx]
    times = df["open_time"].iloc[idx]
    days = times.dt.strftime("%Y-%m-%d").to_numpy()
    months = times.dt.strftime("%Y-%m").to_numpy()
    splits = {
        "train": start < MICRO.TRAIN_END,
        "val": (start >= MICRO.TRAIN_END) & (start < MICRO.VAL_END),
        "holdout": start >= MICRO.VAL_END,
    }
    open_ = df["open"].to_numpy(np.float64)
    high = df["high"].to_numpy(np.float64)
    low = df["low"].to_numpy(np.float64)
    close = df["close"].to_numpy(np.float64)
    twap4 = (open_ + high + low + close) / 4.0
    labels = {
        "twap4": (twap4[idx + 4] >= twap4[idx - 1]).astype(np.float64),
        "close": (close[idx + 4] >= close[idx - 1]).astype(np.float64),
    }

    bounded, _ = ma_components(df, ref, bounded=True)
    full, _ = ma_components(df, ref, bounded=False)
    full_reference = MICRO.vectorized_v3_scores(df, ref)
    full_error = float(np.nanmax(np.abs(full["score"] - full_reference)))
    bounded_parity = verify_bounded_parity(df, ref, bounded, production)

    result = {
        "protocol": {
            "ref": "idx-3",
            "cutoffs": "+/-1.15, fixed for every variant and ablation",
            "climax_gate": "dir * ret_1m_atr <= -0.15",
            "cost_c": MICRO.COST_C,
            "bounded": "rolling last 1500 1m bars, matching steady-state production tracker",
            "holdout_status": "batch post-hoc; not pristine",
        },
        "verification": {
            "full_history_vs_existing_vectorization_max_error": full_error,
            "bounded_vs_production": bounded_parity,
        },
        "variants": {
            "production_1500": evaluate_variant(
                symbol, "production_1500", bounded, labels, splits, days, months
            ),
            "full_history": evaluate_variant(
                symbol, "full_history", full, labels, splits, days, months
            ),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{symbol.lower()}_mtf_ma.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", choices=["BTC", "ETH", "ALL"], default="ALL")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    for symbol in ("BTC", "ETH") if args.symbol == "ALL" else (args.symbol,):
        result = evaluate_symbol(symbol, args.out_dir)
        print(f"{symbol}: parity={result['verification']}")
        for variant, variant_result in result["variants"].items():
            base = variant_result["labels"]["twap4"]["V3_production"]["holdout"]
            print(f"  {variant} V3 holdout: WR={base['wr_pct']:.2f}% n={base['n']}")
            for name in (
                "fast_struct_agree",
                "ma_consensus",
                "slope_align",
                "fan_align",
                "compressed",
            ):
                row = variant_result["labels"]["twap4"][name]
                current = row["splits"]["holdout"]
                delta = row["holdout_paired"]["d_wr_ci95_pp"]
                print(
                    f"    {name}: WR={current.get('wr_pct', 0.0):.2f}% n={current['n']} "
                    f"dWR={current.get('wr_pct', 0.0) - base['wr_pct']:+.2f}pp CI={delta}"
                )


if __name__ == "__main__":
    main()
