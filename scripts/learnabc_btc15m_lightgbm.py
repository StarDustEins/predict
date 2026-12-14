#!/usr/bin/env python3
"""Offline two-stage LightGBM filter for the BTC 15m 44-cent maker baseline.

Features use only prints strictly before order arrival. A fill model estimates
whether each independent resting bid would execute; a second model estimates the
settlement win rate for filled bids. Thresholds are selected on validation only.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

LEAD_SEC = 300
QUEUE_AHEAD = 100.0
LIMIT = 0.44
SHARES = 10.0
LOOKBACKS_SEC = (30, 120, 600)
MIN_FILL_GRID = (0.0, 0.2, 0.4, 0.6)
MIN_WIN_GRID = (0.44, 0.46, 0.48, 0.50, 0.52, 0.54)


def load_replication() -> ModuleType:
    path = Path(__file__).resolve().with_name("learnabc_btc15m_replicate.py")
    spec = importlib.util.spec_from_file_location("learnabc_btc15m_replicate", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@dataclass(slots=True)
class Candidate:
    ws: int
    condition_id: str
    side: str
    fill: int
    win: int
    pnl: float
    features: dict[str, float]


@dataclass(slots=True)
class ScoredCandidate:
    candidate: Candidate
    split: str
    p_fill: float
    p_win: float

    @property
    def expected_pnl(self) -> float:
        return SHARES * self.p_fill * (self.p_win - LIMIT)


def causal_features(
    market: Any,
    side: str,
    prints: list[Any],
    *,
    lead_sec: int = LEAD_SEC,
) -> dict[str, float]:
    """Build features from the 600 seconds strictly before order arrival."""
    arrival_ms = (market.ws - lead_sec) * 1000
    token = market.up_token if side == "Up" else market.down_token
    opposite = market.down_token if side == "Up" else market.up_token
    rows = [row for row in prints if arrival_ms - 600_000 <= row.ts_ms < arrival_ms]
    features: dict[str, float] = {"side_up": float(side == "Up")}
    for lookback in LOOKBACKS_SEC:
        cutoff = arrival_ms - lookback * 1000
        selected = [row for row in rows if row.ts_ms >= cutoff]
        gross = net = value = 0.0
        for row in selected:
            if row.asset == token:
                equivalent_price = row.price
                direction = 1.0 if row.side == "BUY" else -1.0
            elif row.asset == opposite:
                equivalent_price = 1.0 - row.price
                direction = 1.0 if row.side == "SELL" else -1.0
            else:
                continue
            gross += row.size
            net += direction * row.size
            value += equivalent_price * row.size
        features[f"gross_{lookback}"] = gross
        features[f"imbalance_{lookback}"] = net / gross if gross else 0.0
        features[f"vwap_{lookback}"] = value / gross if gross else 0.5
    features["vwap_change_30_600"] = features["vwap_30"] - features["vwap_600"]
    latest = rows[-1] if rows else None
    features["last_age_sec"] = (arrival_ms - latest.ts_ms) / 1000 if latest else 600.0
    if latest is None:
        features["last_equivalent_price"] = 0.5
    else:
        features["last_equivalent_price"] = (
            latest.price if latest.asset == token else 1.0 - latest.price
        )
    angle = 2 * math.pi * (market.ws % 86400) / 86400
    features["hour_sin"] = math.sin(angle)
    features["hour_cos"] = math.cos(angle)
    return features


def build_candidates(
    replication: ModuleType,
    markets: list[Any],
    prints: dict[str, list[Any]],
    *,
    lead_sec: int = LEAD_SEC,
    queue_ahead: float = QUEUE_AHEAD,
) -> list[Candidate]:
    candidates = []
    for market in markets:
        market_prints = prints.get(market.condition_id, [])
        arrival_ms = (market.ws - lead_sec) * 1000
        for side in ("Up", "Down"):
            eligible_size = 0.0
            for row in market_prints:
                if row.ts_ms < arrival_ms or row.ts_ms >= market.ws * 1000:
                    continue
                if replication.eligible_bid_side(market, row) == side:
                    eligible_size += row.size
            fill = int(eligible_size + 1e-9 >= queue_ahead + SHARES)
            win = int(side == market.winner)
            candidates.append(
                Candidate(
                    ws=market.ws,
                    condition_id=market.condition_id,
                    side=side,
                    fill=fill,
                    win=win,
                    pnl=SHARES * (win - LIMIT) if fill else 0.0,
                    features=causal_features(market, side, market_prints, lead_sec=lead_sec),
                )
            )
    return candidates


def split_for_ws(ws: int, boundaries: dict[str, int]) -> str:
    if ws < boundaries["validation"]:
        return "train"
    if ws < boundaries["test"]:
        return "validation"
    return "test"


def train_models(
    candidates: list[Candidate], boundaries: dict[str, int], feature_names: list[str]
) -> tuple[Any, Any]:
    from lightgbm import LGBMClassifier

    train = [row for row in candidates if split_for_ws(row.ws, boundaries) == "train"]
    filled = [row for row in train if row.fill]
    params = {
        "n_estimators": 100,
        "learning_rate": 0.03,
        "num_leaves": 7,
        "max_depth": 3,
        "min_child_samples": 50,
        "reg_lambda": 1.0,
        "random_state": 20261214,
        "n_jobs": 1,
        "verbosity": -1,
    }
    fill_model = LGBMClassifier(**params)
    win_model = LGBMClassifier(**params)
    fill_model.fit([[_features(row, name) for name in feature_names] for row in train],
                   [row.fill for row in train])
    win_model.fit([[_features(row, name) for name in feature_names] for row in filled],
                  [row.win for row in filled])
    return fill_model, win_model


def _features(row: Candidate, name: str) -> float:
    return row.features[name]


def _positive_probability(model: Any, rows: list[Candidate], names: list[str]) -> list[float]:
    if not rows:
        return []
    probabilities = model.predict_proba([[_features(row, name) for name in names] for row in rows])
    positive = list(model.classes_).index(1)
    return [float(row[positive]) for row in probabilities]


def score_candidates(
    candidates: list[Candidate],
    boundaries: dict[str, int],
    names: list[str],
    fill_model: Any,
    win_model: Any,
) -> list[ScoredCandidate]:
    p_fills = _positive_probability(fill_model, candidates, names)
    p_wins = _positive_probability(win_model, candidates, names)
    return [
        ScoredCandidate(row, split_for_ws(row.ws, boundaries), p_fill, p_win)
        for row, p_fill, p_win in zip(candidates, p_fills, p_wins, strict=True)
    ]


def select_signals(
    rows: list[ScoredCandidate], *, min_fill: float, min_win: float
) -> list[ScoredCandidate]:
    eligible = [
        row
        for row in rows
        if row.p_fill >= min_fill and row.p_win >= min_win and row.expected_pnl > 0
    ]
    by_market: dict[tuple[int, str], ScoredCandidate] = {}
    for row in eligible:
        key = (row.candidate.ws, row.candidate.condition_id)
        if key not in by_market or row.expected_pnl > by_market[key].expected_pnl:
            by_market[key] = row
    return sorted(by_market.values(), key=lambda row: (row.candidate.ws, row.candidate.side))


def metrics(selected: list[ScoredCandidate]) -> dict[str, Any]:
    filled = [row for row in selected if row.candidate.fill]
    daily: dict[int, float] = defaultdict(float)
    for row in filled:
        daily[row.candidate.ws // 86400] += row.candidate.pnl
    pnl = math.fsum(row.candidate.pnl for row in filled)
    cost = SHARES * LIMIT * len(filled)
    return {
        "signals": len(selected),
        "fills": len(filled),
        "fill_rate_pct": round(100 * len(filled) / len(selected), 3) if selected else 0.0,
        "win_rate_pct": round(100 * sum(row.candidate.win for row in filled) / len(filled), 3)
        if filled
        else 0.0,
        "cost_usdc": round(cost, 6),
        "pnl_usdc": round(pnl, 6),
        "roi_pct": round(100 * pnl / cost, 4) if cost else 0.0,
        "pnl_ex_best_day_usdc": round(pnl - max(daily.values(), default=0.0), 6),
        "active_days": len(daily),
    }


def choose_thresholds(validation: list[ScoredCandidate]) -> tuple[dict[str, float], list[dict]]:
    leaderboard = []
    for min_fill in MIN_FILL_GRID:
        for min_win in MIN_WIN_GRID:
            selected = select_signals(validation, min_fill=min_fill, min_win=min_win)
            result = metrics(selected)
            leaderboard.append({"min_fill": min_fill, "min_win": min_win, **result})
    eligible = [
        row
        for row in leaderboard
        if row["fills"] >= 30 and row["active_days"] >= 5 and row["pnl_usdc"] > 0
    ]
    if not eligible:
        raise RuntimeError("no validation threshold has >=30 fills, >=5 days, and positive PnL")
    best = max(
        eligible,
        key=lambda row: (row["pnl_ex_best_day_usdc"], row["pnl_usdc"], row["fills"]),
    )
    return {"min_fill": best["min_fill"], "min_win": best["min_win"]}, leaderboard


def run(replication_dir: Path, out_dir: Path) -> dict[str, Any]:
    replication = load_replication()
    source = json.loads((replication_dir / "summary.json").read_text())
    markets = replication._read_markets(replication_dir / "markets.csv")
    prints = replication._read_prints(replication_dir)
    boundaries = source["method"]["split_boundaries"]
    candidates = build_candidates(replication, markets, prints)
    names = list(candidates[0].features)
    fill_model, win_model = train_models(candidates, boundaries, names)
    scored = score_candidates(candidates, boundaries, names, fill_model, win_model)
    validation = [row for row in scored if row.split == "validation"]
    thresholds, leaderboard = choose_thresholds(validation)
    selected = {
        split: select_signals([row for row in scored if row.split == split], **thresholds)
        for split in ("train", "validation", "test")
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    fill_model.booster_.save_model(str(out_dir / "fill_model.txt"))
    win_model.booster_.save_model(str(out_dir / "win_model.txt"))
    prediction_fields = ["ws", "condition_id", "side", "split", "fill", "win", "p_fill", "p_win"]
    with (out_dir / "predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=prediction_fields)
        writer.writeheader()
        for row in scored:
            writer.writerow(
                {
                    "ws": row.candidate.ws,
                    "condition_id": row.candidate.condition_id,
                    "side": row.candidate.side,
                    "split": row.split,
                    "fill": row.candidate.fill,
                    "win": row.candidate.win,
                    "p_fill": row.p_fill,
                    "p_win": row.p_win,
                }
            )
    with (out_dir / "validation_grid.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(leaderboard[0]))
        writer.writeheader()
        writer.writerows(leaderboard)
    report = {
        "method": {
            "lead_sec": LEAD_SEC,
            "queue_ahead": QUEUE_AHEAD,
            "limit": LIMIT,
            "shares": SHARES,
            "features": names,
            "feature_cutoff": "600 seconds of prints strictly before ws - 300 seconds",
            "threshold_selection": (
                "validation only; >=30 fills, >=5 active days, positive PnL; "
                "maximize PnL excluding best day"
            ),
        },
        "thresholds": thresholds,
        "results": {split: metrics(rows) for split, rows in selected.items()},
        "feature_importance": {
            "fill": dict(zip(names, fill_model.feature_importances_.tolist(), strict=True)),
            "win": dict(zip(names, win_model.feature_importances_.tolist(), strict=True)),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replication-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.replication_dir, args.out_dir), indent=2))


if __name__ == "__main__":
    main()
