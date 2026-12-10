#!/usr/bin/env python3
"""Literature-motivated PreOpen 5m signals, with production-frozen V2 cutoffs.

Candidates are fixed before looking at results:
  - sign_path_N: -sum(tanh(150 * bar_return_lag) / lag), N in {1, 3, 12};
  - flow_reversal: fade the last bar only when return and taker imbalance agree;
  - tempered_drift_20m: causal, left-exponential, self-normalized tempered drift.

The augmentation is exactly z(V2) + z(candidate), with no fitted weight. Its
row-wise cutoffs are the existing production V2 cutoffs expressed in Train-z
units, so the zero-candidate control is identical to production V2. A second
exploratory comparison keeps a V2 trade only when the candidate direction
confirms it. Neither variant re-estimates a cutoff inside a gate or subset.
The reversed tempered-drift candidate and all confirmation gates were added
only after the initial continuation results, and are explicitly post-hoc.

Labels are the Binance 1m OHLC4 TWAP proxy and close-to-close spot proxy; both
are proxies, not historical Chainlink settlement. The holdout has been reused
by earlier research, so its batch evaluation here is post-hoc, not pristine.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
MICRO_PATH = REPO / "scripts" / "preopen_micro_alpha_lab.py"


def load_micro():
    spec = importlib.util.spec_from_file_location("preopen_micro_alpha_lab", MICRO_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_candidates(df: pd.DataFrame, ref: np.ndarray) -> dict[str, np.ndarray]:
    close = df["close"].to_numpy(np.float64)
    open_ = df["open"].to_numpy(np.float64)
    quote = df["quote_volume"].to_numpy(np.float64)
    taker = df["taker_buy_quote"].to_numpy(np.float64)
    bar_return = (close - open_) / open_

    out: dict[str, np.ndarray] = {}
    for n_lags in (1, 3, 12):
        path = np.zeros(len(ref), dtype=np.float64)
        for lag in range(1, n_lags + 1):
            path += np.tanh(150.0 * bar_return[ref - lag + 1]) / lag
        out[f"sign_path_{n_lags}"] = -path

    imbalance = 2.0 * taker[ref] / quote[ref] - 1.0
    last_return = bar_return[ref]
    flow_driven = np.sign(last_return) == np.sign(imbalance)
    out["flow_reversal"] = np.where(
        flow_driven,
        -np.sign(last_return) * np.abs(imbalance),
        0.0,
    )

    log_return = np.zeros(len(close), dtype=np.float64)
    log_return[1:] = np.log(close[1:] / close[:-1])
    drift = np.full(len(ref), np.nan, dtype=np.float64)
    weights = np.exp(-np.arange(19, -1, -1) / 20.0)
    erf = np.vectorize(math.erf, otypes=[np.float64])
    for row, end in enumerate(ref):
        increments = log_return[end - 19 : end + 1]
        theta = np.mean(np.abs(increments)) / 0.2
        if not np.isfinite(theta) or theta <= 1e-15:
            continue
        tempered = 0.5 * erf(increments / (math.sqrt(2.0) * theta))
        numerator = np.sum(weights * tempered)
        denominator = math.sqrt(float(np.sum(weights * tempered * tempered)))
        drift[row] = numerator / max(denominator, 1e-15)
    out["tempered_drift_20m"] = drift
    out["tempered_reversal_20m_posthoc"] = -drift
    return out


def paired_bootstrap(
    baseline: tuple[np.ndarray, np.ndarray],
    augmented: tuple[np.ndarray, np.ndarray],
    y: np.ndarray,
    days: np.ndarray,
    cost: float,
    reps: int = 2000,
) -> dict[str, list[float]]:
    all_days = np.array(sorted(set(days)))
    day_index = {day: i for i, day in enumerate(all_days)}
    indices = np.array([day_index[day] for day in days])
    stats = []
    for up, down in (baseline, augmented):
        wins = np.where(up, y, np.where(down, 1.0 - y, 0.0))
        counts = (up | down).astype(np.float64)
        day_wins = np.bincount(indices, weights=wins, minlength=len(all_days))
        day_counts = np.bincount(indices, weights=counts, minlength=len(all_days))
        stats.append((day_wins, day_counts))

    rng = np.random.default_rng(42)
    wr_delta = np.empty(reps)
    ev_delta = np.empty(reps)
    daily_pnl_delta = np.empty(reps)
    for rep in range(reps):
        sampled = rng.integers(0, len(all_days), len(all_days))
        rates = []
        for day_wins, day_counts in stats:
            n = day_counts[sampled].sum()
            w = day_wins[sampled].sum()
            rates.append((w / n if n > 0 else np.nan, (w - cost * n) / n if n > 0 else np.nan))
        wr_delta[rep] = rates[1][0] - rates[0][0]
        ev_delta[rep] = rates[1][1] - rates[0][1]
        daily_pnl_delta[rep] = np.mean(
            (stats[1][0][sampled] - cost * stats[1][1][sampled])
            - (stats[0][0][sampled] - cost * stats[0][1][sampled])
        )

    def interval(values: np.ndarray, scale: float = 100.0) -> list[float | None]:
        finite = values[np.isfinite(values)]
        if len(finite) == 0:
            return [None, None]
        return [float(x * scale) for x in np.percentile(finite, [2.5, 97.5])]

    return {
        "d_wr_ci95_pp": interval(wr_delta),
        "d_ev_ci95_c": interval(ev_delta),
        "d_daily_pnl_ci95_shares": interval(daily_pnl_delta, 1.0),
    }


def evaluate_symbol(symbol: str, output_dir: Path) -> dict[str, Any]:
    micro = load_micro()
    production = micro.load_production_preopen()
    df = micro.load_symbol_frame(symbol, micro.DATA_DIR)
    ts_sec = (df["open_time"].astype("int64") // 10**9).to_numpy()
    differences = np.diff(ts_sec, prepend=ts_sec[0] - 60)
    bad = np.concatenate([[0], np.cumsum((differences != 60).astype(np.int64))])
    idx = np.where(ts_sec % 300 == 0)[0]
    idx = idx[(idx >= micro.MIN_REF + micro.REF_LAG) & (idx + 4 < len(df))]
    idx = idx[(bad[idx + 5] - bad[idx - (micro.MIN_REF + micro.REF_LAG)]) == 0]
    ref = idx - micro.REF_LAG
    times = df["open_time"].iloc[idx]
    days = times.dt.strftime("%Y-%m-%d").to_numpy()
    months = times.dt.strftime("%Y-%m").to_numpy()
    start = ts_sec[idx]
    splits = {
        "train": start < micro.TRAIN_END,
        "val": (start >= micro.TRAIN_END) & (start < micro.VAL_END),
        "holdout": start >= micro.VAL_END,
    }
    train = splits["train"]

    open_ = df["open"].to_numpy(np.float64)
    high = df["high"].to_numpy(np.float64)
    low = df["low"].to_numpy(np.float64)
    close = df["close"].to_numpy(np.float64)
    twap4 = (open_ + high + low + close) / 4.0
    labels = {
        "twap4": (twap4[idx + 4] >= twap4[idx - 1]).astype(np.float64),
        "close": (close[idx + 4] >= close[idx - 1]).astype(np.float64),
    }

    v2, modes = micro.vectorized_v2_scores(df, ref, symbol, production)
    full = production._V2_FROZEN_CUTOFFS[(symbol, "v2_5m", "full")]
    spot = production._V2_FROZEN_CUTOFFS[(symbol, "v2_5m", "spot")]
    is_full = modes == "full"
    production_lo = np.where(is_full, full[0], spot[0])
    production_hi = np.where(is_full, full[1], spot[1])
    v2_mean = float(np.mean(v2[train]))
    v2_sd = float(np.std(v2[train]))
    z_v2 = (v2 - v2_mean) / v2_sd
    z_lo = (production_lo - v2_mean) / v2_sd
    z_hi = (production_hi - v2_mean) / v2_sd
    baseline = (z_v2 >= z_hi, z_v2 <= z_lo)

    results: dict[str, Any] = {
        "symbol": symbol,
        "protocol": {
            "ref": "idx-3",
            "augmentation": "zV2 + zCandidate; coefficient fixed at 1",
            "cutoffs": "production V2 cutoffs transformed to Train-z units; never re-estimated",
            "candidate_signs": (
                "sign paths fade; flow fades flow-driven last bar; tempered drift continues"
            ),
            "holdout_status": "batch post-hoc; reused by earlier research",
            "cost_c": micro.COST_C,
        },
        "labels": {},
    }

    for name, candidate in build_candidates(df, ref).items():
        mean = float(np.nanmean(candidate[train]))
        sd = float(np.nanstd(candidate[train]))
        z_candidate = np.clip((candidate - mean) / max(sd, 1e-12), -5.0, 5.0)
        z_candidate = np.nan_to_num(z_candidate, nan=0.0)
        augmented_score = z_v2 + z_candidate
        augmented = (augmented_score >= z_hi, augmented_score <= z_lo)
        confirmed = (baseline[0] & (candidate > 0.0), baseline[1] & (candidate < 0.0))
        standalone_lo, standalone_hi = np.nanquantile(candidate[train], [0.05, 0.95])
        standalone = (candidate >= standalone_hi, candidate <= standalone_lo)

        for label_name, y in labels.items():
            label_result = results["labels"].setdefault(label_name, {})
            baseline_result = label_result.setdefault("V2_production", {})
            for split, mask in splits.items():
                baseline_result[split] = micro.eval_trades(
                    baseline[0][mask], baseline[1][mask], y[mask], days[mask], months[mask]
                )
            entry = label_result.setdefault(name, {})
            for split, mask in splits.items():
                entry[split] = {
                    "augmented": micro.eval_trades(
                        augmented[0][mask], augmented[1][mask], y[mask], days[mask], months[mask]
                    ),
                    "standalone": micro.eval_trades(
                        standalone[0][mask], standalone[1][mask], y[mask], days[mask], months[mask]
                    ),
                    "confirmed": micro.eval_trades(
                        confirmed[0][mask], confirmed[1][mask], y[mask], days[mask], months[mask]
                    ),
                }
            holdout = splits["holdout"]
            entry["holdout_paired_vs_V2"] = paired_bootstrap(
                (baseline[0][holdout], baseline[1][holdout]),
                (augmented[0][holdout], augmented[1][holdout]),
                y[holdout],
                days[holdout],
                micro.COST,
            )
            entry["holdout_confirmation_paired_vs_V2"] = paired_bootstrap(
                (baseline[0][holdout], baseline[1][holdout]),
                (confirmed[0][holdout], confirmed[1][holdout]),
                y[holdout],
                days[holdout],
                micro.COST,
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{symbol.lower()}_literature_alpha.json"
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", choices=["BTC", "ETH", "ALL"], default="ALL")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    symbols = ("BTC", "ETH") if args.symbol == "ALL" else (args.symbol,)
    for symbol in symbols:
        result = evaluate_symbol(symbol, args.out_dir)
        print(f"{symbol}: wrote {args.out_dir / (symbol.lower() + '_literature_alpha.json')}")
        for label, rows in result["labels"].items():
            base = rows["V2_production"]["holdout"]
            print(f"  {label} V2 holdout: WR={base['wr_pct']:.2f}% n={base['n']}")
            for name, row in rows.items():
                if name == "V2_production":
                    continue
                augmented = row["holdout"]["augmented"]
                confirmed = row["holdout"]["confirmed"]
                ci = row["holdout_paired_vs_V2"]["d_wr_ci95_pp"]
                confirm_ci = row["holdout_confirmation_paired_vs_V2"]["d_wr_ci95_pp"]
                print(
                    f"    {name}: augmented WR={augmented['wr_pct']:.2f}% n={augmented['n']} "
                    f"dWR={augmented['wr_pct'] - base['wr_pct']:+.2f}pp CI={ci}; "
                    f"confirmed WR={confirmed.get('wr_pct', 0.0):.2f}% n={confirmed['n']} "
                    f"dWR={confirmed.get('wr_pct', 0.0) - base['wr_pct']:+.2f}pp CI={confirm_ci}"
                )


if __name__ == "__main__":
    main()
