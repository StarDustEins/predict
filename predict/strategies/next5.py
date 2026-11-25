"""下一根 5 分钟概率策略的共享协议、缓存和时钟。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .base import Context, Strategy
from .decision import TrendDecision

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
NEXT_RAW_CACHE_PATH = DATA_DIR / "jev_5m_next_v5_cache.json"
JEV_CALIBRATION_PATH = DATA_DIR / "jev_5m_jev_calibration.json"
QUANTUM_CALIBRATION_PATH = DATA_DIR / "jev_5m_quantum_calibration.json"
NEXT_MIN_P = 0.51
NEXT_STAKE = 1.0


def _utc(ts) -> pd.Timestamp:
    out = pd.Timestamp(ts)
    if out.tzinfo is None:
        return out.tz_localize("UTC")
    return out.tz_convert("UTC")


def cache_key(window_start: object) -> str:
    return _utc(window_start).isoformat()


def clock_for(
    horizon: str,
    window_start,
    *,
    offset_min: float,
    window_minutes: float,
) -> tuple[pd.Timestamp, pd.Timestamp, str]:
    start = _utc(window_start)
    if horizon == "5m":
        return start - pd.Timedelta(minutes=5), start - pd.Timedelta(minutes=1), "next"
    window = pd.Timedelta(minutes=window_minutes)
    decision = start + window - pd.Timedelta(minutes=offset_min)
    return start, decision, "late"


def _has_open(builder, ts: pd.Timestamp) -> bool:
    needle = _utc(ts).value
    times = builder._times
    idx = int(np.searchsorted(times, needle, side="left"))
    return idx < len(times) and int(times[idx]) == needle


def next5_inputs_ready(builder, target_start) -> bool:
    start = _utc(target_start)
    needed = [start - pd.Timedelta(minutes=m) for m in (5, 4, 3, 2)]
    return all(_has_open(builder, ts) for ts in needed)


def load_raw_cache(path: Path | None = None) -> dict[str, dict]:
    path = NEXT_RAW_CACHE_PATH if path is None else path
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def save_raw_cache(cache: dict[str, dict], path: Path | None = None) -> None:
    path = NEXT_RAW_CACHE_PATH if path is None else path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")


def calibrated_probability(p_stat, p_raw, model: dict):
    weight = float(model["jev_weight"])
    mixed = (1.0 - weight) * np.asarray(p_stat, dtype=float) + weight * np.asarray(p_raw)
    clipped = np.clip(mixed, 1e-6, 1.0 - 1e-6)
    logit = np.log(clipped / (1.0 - clipped)) + float(model["offset"])
    return 1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0)))


def load_strategy_probabilities(
    strategy_name: str, raw: pd.DataFrame | None = None,
) -> dict[str, float]:
    if strategy_name == "jev":
        path = JEV_CALIBRATION_PATH
        expected_weight = 1.0
    elif strategy_name == "quantum":
        path = QUANTUM_CALIBRATION_PATH
        expected_weight = 0.0
    else:
        raise ValueError(f"未知概率策略: {strategy_name}")
    model = json.loads(path.read_text(encoding="utf-8"))
    if float(model["jev_weight"]) != expected_weight:
        raise ValueError(f"{strategy_name} 校准文件的 JEV 权重不正确")
    if strategy_name == "quantum" and raw is not None:
        from .jev.prior import prior_series

        prior = prior_series(raw)
        calibrated = calibrated_probability(prior.to_numpy(), prior.to_numpy(), model)
        return {
            cache_key(ts): float(probability)
            for ts, probability in zip(prior.index, calibrated, strict=True)
        }
    return {
        key: float(calibrated_probability(value["p_stat"], value["p_raw"], model))
        for key, value in load_raw_cache().items()
    }


class Next5ProbabilityStrategy(Strategy):
    name = "base"
    decision_offset_min = 1.0
    horizon = "5m"
    horizons = ("5m",)
    entry_mode = "late_window"
    size_unit = "usdc"
    schedule_note = "5m 在下一根开盘前 1 分钟，固定 1 USDC"

    def __init__(self, probabilities: dict[str, float], min_p: float = NEXT_MIN_P) -> None:
        self.probabilities = probabilities
        self.min_p = float(min_p)
        self.cache_hits = 0
        self.decision_kind = "next"

    def clock(self, horizon: str, window_start, *, offset_min: float, window_minutes: float):
        return clock_for(
            horizon, window_start, offset_min=offset_min, window_minutes=window_minutes,
        )

    def trend_decide(self, ctx: Context) -> TrendDecision | None:
        if abs(ctx.window_minutes - 5.0) > 1e-6 or abs(ctx.minutes_remaining - 1.0) > 0.05:
            raise ValueError("下一根 5 分钟策略必须在当前窗口还剩 1 分钟时决策")
        target = _utc(ctx.window_start) + pd.Timedelta(minutes=5)
        cached = self.probabilities.get(cache_key(target))
        if cached is None:
            return None
        self.cache_hits += 1
        p_up = float(cached) + self.probability_adjustment(ctx, float(cached))
        p_up = float(np.clip(p_up, 1e-4, 1.0 - 1e-4))
        p_side = p_up if p_up >= 0.5 else 1.0 - p_up
        if p_side <= self.min_p:
            return None
        return TrendDecision(
            side="YES" if p_up >= 0.5 else "NO",
            probability=p_side,
            confidence=abs(p_up - 0.5),
            size=NEXT_STAKE,
            reason=f"p_up={p_up:.3f} conf={abs(p_up - 0.5):.3f} units={NEXT_STAKE:.0f}",
        )

    def probability_adjustment(self, ctx: Context, p_up: float) -> float:
        """策略可用已知趋势特征微调概率，默认不改变原始模型。"""
        return 0.0

    def reset(self) -> None:
        self.cache_hits = 0
