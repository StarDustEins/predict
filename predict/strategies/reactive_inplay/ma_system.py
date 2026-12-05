"""Strictly causal multi-scale Moving Average (MA) regime, bounce, and swing-exit core.

Designed for 5m and 15m Polymarket BTC/ETH reactive strategies:
- Computes strictly causal 1m EMAs and completed-bar higher-timeframe (5m/15m) SMAs/EMAs.
- Detects MA-hugging chop / whipsaw regimes so strategies skip low-edge oscillation.
- Detects genuine support pullbacks ("回踩支撑") and resistance touches ("触顶阻力")
  separated from glued chop via prior excursion, ATR-scaled touch band, and rejection cues.
- Guarantees bit-for-bit numerical parity between real-time ``compute_ma_snapshot`` and
  vectorized historical ``compute_ma_series``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any, Literal

import numpy as np
import pandas as pd

TrendRegime = Literal["up", "down", "neutral"]
BounceSide = Literal["UP", "DOWN"]
BounceKind = Literal["support_pullback", "resistance_touch"]
MAType = Literal["sma", "ema"]

DEFAULT_HTF_MA_SPECS: tuple[tuple[int, int, MAType], ...] = (
    (5, 7, "ema"),
    (5, 20, "ema"),
    (5, 50, "ema"),
    (15, 7, "ema"),
    (15, 20, "ema"),
)

DEFAULT_5M_BOUNCE_ANCHORS: tuple[str, ...] = (
    "ema20_5m",
    "ema50_5m",
    "ema7_15m",
    "ema20_15m",
)

DEFAULT_15M_BOUNCE_ANCHORS: tuple[str, ...] = (
    "ema50_5m",
    "ema20_15m",
)


def _clean_float(val: float, default: float = 0.0) -> float:
    fval = float(val)
    return fval if math.isfinite(fval) else default


def _htf_ma_name(tf_min: int, period: int, kind: MAType) -> str:
    prefix = "ma" if kind == "sma" else "ema"
    return f"{prefix}{period}_{tf_min}m"


@dataclass(frozen=True, slots=True)
class MASystemConfig:
    """Configuration for causal multi-scale MA regime, bounce, and exit detection."""

    horizon_min: int = 15

    # 1m EMA stack
    ema_fast: int = 7
    ema_mid: int = 21
    ema_slow: int = 60
    ema_anchor: int | None = 120

    # Higher-timeframe closed-bar MAs: (timeframe_min, period, "sma"|"ema")
    htf_ma_specs: tuple[tuple[int, int, MAType], ...] = DEFAULT_HTF_MA_SPECS

    # Optional explicit subset of MAs eligible for bounce triggers (excludes noisy 1m fast MAs)
    bounce_anchors: tuple[str, ...] | None = None

    # Causal volatility unit (1m Wilder ATR)
    atr_window: int = 14
    min_atr_rel: float = 1e-4

    # Trend regime thresholds
    trend_slope_lookback: int = 8
    trend_min_slope_atr: float = 0.15
    trend_min_spread_atr: float = 0.45

    # MA-hugging chop / whipsaw detection thresholds
    cross_lookback: int = 20
    swing_range_lookback: int = 20
    chop_deadzone_atr: float = 0.60
    chop_deadzone_frac: float = 0.50
    chop_ribbon_spread_atr: float = 0.85
    chop_max_crosses: int = 3
    chop_min_swing_range_ratio: float = 1.00
    chop_score_threshold: float = 0.55

    # Pullback / top-touch bounce detection thresholds
    excursion_lookback: int = 20
    min_prior_excursion_atr: float = 1.20
    min_prior_side_frac: float = 0.50
    touch_lookback_bars: int = 2
    touch_tolerance_atr: float = 0.50
    max_pierce_atr: float = 1.10
    reclaim_tolerance_atr: float = 0.15
    max_rebound_dist_atr: float = 1.60
    min_rejection_score: float = 0.45
    block_counter_trend: bool = True

    # Swing exit & MA-break invalidation thresholds
    invalidation_break_atr: float | None = 0.75
    exit_tp_min_hold_s: float = 15.0
    exit_tp_target_gain: float = 0.10
    exit_trailing_arm_gain: float = 0.08
    exit_trailing_drawdown: float = 0.035
    exit_trailing_min_profit: float = 0.03
    exit_opposing_ma_min_gain: float = 0.05
    exit_opposing_ma_dist_atr: float = 0.30
    exit_stall_slope_5s: float = -0.25
    exit_sl_min_hold_s: float = 40.0
    exit_sl_min_secs_left: float = 90.0
    exit_sl_min_bid: float = 0.25

    def __post_init__(self) -> None:
        if self.horizon_min <= 0:
            raise ValueError("horizon_min must be positive")
        if not (0 < self.ema_fast < self.ema_mid < self.ema_slow):
            raise ValueError("require 0 < ema_fast < ema_mid < ema_slow")
        if self.ema_anchor is not None and self.ema_anchor <= self.ema_slow:
            raise ValueError("ema_anchor must be greater than ema_slow when set")
        seen: set[str] = set()
        for tf_min, period, kind in self.htf_ma_specs:
            if tf_min <= 1 or period <= 0:
                raise ValueError(f"invalid htf_ma_spec: {(tf_min, period, kind)!r}")
            if kind not in ("sma", "ema"):
                raise ValueError(f"unsupported MA kind: {kind!r}")
            name = _htf_ma_name(tf_min, period, kind)
            if name in seen:
                raise ValueError(f"duplicate htf_ma_spec: {name}")
            seen.add(name)
        if self.atr_window <= 0 or self.min_atr_rel <= 0.0:
            raise ValueError("atr_window and min_atr_rel must be positive")
        if self.trend_slope_lookback <= 0:
            raise ValueError("trend_slope_lookback must be positive")
        if self.cross_lookback <= 0 or self.swing_range_lookback <= 0:
            raise ValueError("cross_lookback and swing_range_lookback must be positive")
        if self.excursion_lookback <= 0 or self.touch_lookback_bars not in (1, 2):
            raise ValueError("excursion_lookback must be > 0 and touch_lookback_bars in (1, 2)")
        if not 0.0 <= self.chop_score_threshold <= 1.0:
            raise ValueError("chop_score_threshold must be in [0, 1]")
        if not 0.0 <= self.min_rejection_score <= 1.0:
            raise ValueError("min_rejection_score must be in [0, 1]")
        if self.invalidation_break_atr is not None and self.invalidation_break_atr <= 0.0:
            raise ValueError("invalidation_break_atr must be positive or None")
        if self.bounce_anchors is not None:
            valid = set(self.all_ma_names())
            unknown = [name for name in self.bounce_anchors if name not in valid]
            if unknown:
                raise ValueError(f"unknown bounce_anchors: {unknown!r}; valid={sorted(valid)!r}")

    @classmethod
    def for_horizon(cls, horizon_min: int = 15) -> MASystemConfig:
        """Return horizon-aware defaults aligned with empirical OOS findings."""
        if horizon_min <= 5:
            return cls(
                horizon_min=horizon_min,
                bounce_anchors=DEFAULT_5M_BOUNCE_ANCHORS,
                trend_slope_lookback=5,
                cross_lookback=12,
                swing_range_lookback=12,
                excursion_lookback=12,
                chop_max_crosses=3,
                chop_min_swing_range_ratio=0.95,
                min_prior_excursion_atr=1.10,
                invalidation_break_atr=None,
                exit_tp_min_hold_s=10.0,
                exit_tp_target_gain=0.08,
                exit_trailing_arm_gain=0.06,
                exit_trailing_drawdown=0.030,
                exit_opposing_ma_min_gain=0.04,
                exit_sl_min_hold_s=20.0,
                exit_sl_min_secs_left=45.0,
            )
        return cls(
            horizon_min=horizon_min,
            bounce_anchors=DEFAULT_15M_BOUNCE_ANCHORS,
            invalidation_break_atr=0.75,
            exit_tp_min_hold_s=15.0,
            exit_tp_target_gain=0.10,
        )

    @classmethod
    def from_extra(
        cls,
        horizon_min: int,
        extra: Mapping[str, Any] | None = None,
        *,
        symbol: str | None = None,
    ) -> MASystemConfig:
        """Build a horizon config with optional overrides parsed from StrategySpec.extra."""
        base = cls.for_horizon(horizon_min)
        if not extra and symbol is None:
            return base
        src: Mapping[str, Any] = extra or {}
        kwargs: dict[str, Any] = {f.name: getattr(base, f.name) for f in fields(cls)}

        # Symbol-aware fee-adjusted default TP (ETH 1% -> +8c, BTC 5% -> +10c)
        sym_upper = symbol.upper() if isinstance(symbol, str) else ""
        if "tp_net_cents" in src and src["tp_net_cents"] is not None:
            kwargs["exit_tp_target_gain"] = float(src["tp_net_cents"]) / 100.0
        elif sym_upper == "ETH":
            tp_c = src.get("tp_net_cents_eth", 8.0)
            if tp_c is not None:
                kwargs["exit_tp_target_gain"] = float(tp_c) / 100.0
        elif sym_upper == "BTC":
            tp_c = src.get("tp_net_cents_btc", 10.0)
            if tp_c is not None:
                kwargs["exit_tp_target_gain"] = float(tp_c) / 100.0

        # Friendly strategy-config aliases
        if "trailing_arm_cents" in src and src["trailing_arm_cents"] is not None:
            kwargs["exit_trailing_arm_gain"] = float(src["trailing_arm_cents"]) / 100.0
        if "trailing_drawdown_cents" in src and src["trailing_drawdown_cents"] is not None:
            kwargs["exit_trailing_drawdown"] = float(src["trailing_drawdown_cents"]) / 100.0
        if "trailing_min_profit_cents" in src and src["trailing_min_profit_cents"] is not None:
            kwargs["exit_trailing_min_profit"] = float(src["trailing_min_profit_cents"]) / 100.0
        if "min_hold_s" in src and src["min_hold_s"] is not None:
            kwargs["exit_tp_min_hold_s"] = float(src["min_hold_s"])
        if "ma_break_atr" in src:
            raw_break = src["ma_break_atr"]
            kwargs["invalidation_break_atr"] = None if raw_break is None else float(raw_break)

        # Bounce anchor overrides ("bounce_anchors" or "anchors")
        raw_anchors = src.get("bounce_anchors", src.get("anchors"))
        if raw_anchors is not None:
            if isinstance(raw_anchors, (list, tuple)):
                kwargs["bounce_anchors"] = tuple(str(a) for a in raw_anchors)
            else:
                raise ValueError("bounce_anchors must be a list or tuple of MA names")

        # Direct MASystemConfig field overrides (ignore unrelated strategy keys)
        int_fields = {
            "ema_fast",
            "ema_mid",
            "ema_slow",
            "atr_window",
            "trend_slope_lookback",
            "cross_lookback",
            "swing_range_lookback",
            "chop_max_crosses",
            "excursion_lookback",
            "touch_lookback_bars",
        }
        bool_fields = {"block_counter_trend"}
        opt_int_fields = {"ema_anchor"}
        opt_float_fields = {"invalidation_break_atr"}
        skip_fields = {"horizon_min", "htf_ma_specs", "bounce_anchors"}

        valid_field_names = {f.name for f in fields(cls)}
        for key, val in src.items():
            if key not in valid_field_names or key in skip_fields:
                continue
            if key in bool_fields:
                kwargs[key] = bool(val)
            elif key in opt_int_fields:
                kwargs[key] = None if val is None else int(val)
            elif key in opt_float_fields:
                kwargs[key] = None if val is None else float(val)
            elif key in int_fields:
                kwargs[key] = int(val)
            else:
                kwargs[key] = float(val)

        return cls(**kwargs)

    def all_ma_names(self) -> tuple[str, ...]:
        names: list[str] = [
            f"ema{self.ema_fast}_1m",
            f"ema{self.ema_mid}_1m",
            f"ema{self.ema_slow}_1m",
        ]
        if self.ema_anchor is not None:
            names.append(f"ema{self.ema_anchor}_1m")
        for tf_min, period, kind in self.htf_ma_specs:
            names.append(_htf_ma_name(tf_min, period, kind))
        return tuple(names)

    def candidate_ma_names(self) -> tuple[str, ...]:
        """Key MAs eligible as structural support/resistance bounce levels."""
        if self.bounce_anchors is not None:
            return self.bounce_anchors
        fast_name = f"ema{self.ema_fast}_1m"
        mid_name = f"ema{self.ema_mid}_1m"
        return tuple(name for name in self.all_ma_names() if name not in (fast_name, mid_name))


@dataclass(frozen=True, slots=True)
class MASnapshot:
    """Strictly causal MA regime, chop-filter, and bounce snapshot at one timestamp."""

    spot: float
    atr_1m: float
    ma_levels: dict[str, float]
    trend_regime: TrendRegime
    ribbon_spread_atr: float
    cross_count_recent: int
    nearest_ma_name: str | None
    nearest_ma_value: float | None
    nearest_ma_dist_atr: float
    is_chop: bool
    chop_score: float
    chop_reasons: tuple[str, ...]
    bounce_side: BounceSide | None
    bounce_kind: BounceKind | None
    bounce_strength: float
    touched_ma_name: str | None
    touched_ma_value: float | None
    prior_excursion_atr: float
    rejection_score: float
    target_ma_name: str | None
    target_dist_atr: float | None
    invalidation_breach_atr: float

    def to_extra_dict(self) -> dict[str, Any]:
        """Return a strictly JSON-serializable summary with no NaN or Inf values."""
        clean_levels = {
            str(k): _clean_float(v)
            for k, v in self.ma_levels.items()
            if math.isfinite(float(v))
        }
        return {
            "ma_spot": _clean_float(self.spot),
            "ma_atr_1m": _clean_float(self.atr_1m),
            "ma_levels": clean_levels,
            "ma_trend_regime": str(self.trend_regime),
            "ma_ribbon_spread_atr": _clean_float(self.ribbon_spread_atr),
            "ma_cross_count_recent": int(self.cross_count_recent),
            "ma_nearest_name": self.nearest_ma_name,
            "ma_nearest_value": (
                None if self.nearest_ma_value is None else _clean_float(self.nearest_ma_value)
            ),
            "ma_nearest_dist_atr": _clean_float(self.nearest_ma_dist_atr),
            "ma_is_chop": bool(self.is_chop),
            "ma_chop_score": _clean_float(self.chop_score),
            "ma_chop_reasons": [str(r) for r in self.chop_reasons],
            "ma_bounce_side": self.bounce_side,
            "ma_bounce_kind": self.bounce_kind,
            "ma_bounce_strength": _clean_float(self.bounce_strength),
            "ma_touched_name": self.touched_ma_name,
            "ma_touched_value": (
                None if self.touched_ma_value is None else _clean_float(self.touched_ma_value)
            ),
            "ma_prior_excursion_atr": _clean_float(self.prior_excursion_atr),
            "ma_rejection_score": _clean_float(self.rejection_score),
            "ma_target_name": self.target_ma_name,
            "ma_target_dist_atr": (
                None if self.target_dist_atr is None else _clean_float(self.target_dist_atr)
            ),
            "ma_invalidation_breach_atr": _clean_float(self.invalidation_breach_atr),
        }

    @classmethod
    def from_extra_dict(cls, extra: Mapping[str, Any] | None) -> MASnapshot | None:
        """Reconstruct a MASnapshot from ``to_extra_dict()`` payload in ``Input.extra``."""
        if not extra or "ma_spot" not in extra:
            return None
        raw_levels = extra.get("ma_levels")
        ma_levels: dict[str, float] = {}
        if isinstance(raw_levels, Mapping):
            for k, v in raw_levels.items():
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fv):
                    ma_levels[str(k)] = fv
        raw_trend = str(extra.get("ma_trend_regime") or "neutral")
        trend: TrendRegime = raw_trend if raw_trend in ("up", "down", "neutral") else "neutral"
        raw_side = extra.get("ma_bounce_side")
        side: BounceSide | None = raw_side if raw_side in ("UP", "DOWN") else None
        raw_kind = extra.get("ma_bounce_kind")
        kind: BounceKind | None = (
            raw_kind if raw_kind in ("support_pullback", "resistance_touch") else None
        )
        raw_reasons = extra.get("ma_chop_reasons")
        reasons = (
            tuple(str(r) for r in raw_reasons)
            if isinstance(raw_reasons, (list, tuple))
            else ()
        )

        def _opt_f(val: Any) -> float | None:
            if val is None:
                return None
            try:
                fv = float(val)
            except (TypeError, ValueError):
                return None
            return fv if math.isfinite(fv) else None

        spot = _clean_float(extra.get("ma_spot", 0.0))
        atr = _clean_float(extra.get("ma_atr_1m", 1e-9), 1e-9)
        return cls(
            spot=spot,
            atr_1m=atr if atr > 0.0 else 1e-9,
            ma_levels=ma_levels,
            trend_regime=trend,
            ribbon_spread_atr=_clean_float(extra.get("ma_ribbon_spread_atr", 0.0)),
            cross_count_recent=int(extra.get("ma_cross_count_recent", 0) or 0),
            nearest_ma_name=(
                None if extra.get("ma_nearest_name") is None else str(extra["ma_nearest_name"])
            ),
            nearest_ma_value=_opt_f(extra.get("ma_nearest_value")),
            nearest_ma_dist_atr=_clean_float(extra.get("ma_nearest_dist_atr", 0.0)),
            is_chop=bool(extra.get("ma_is_chop", False)),
            chop_score=_clean_float(extra.get("ma_chop_score", 0.0)),
            chop_reasons=reasons,
            bounce_side=side,
            bounce_kind=kind,
            bounce_strength=_clean_float(extra.get("ma_bounce_strength", 0.0)),
            touched_ma_name=(
                None if extra.get("ma_touched_name") is None else str(extra["ma_touched_name"])
            ),
            touched_ma_value=_opt_f(extra.get("ma_touched_value")),
            prior_excursion_atr=_clean_float(extra.get("ma_prior_excursion_atr", 0.0)),
            rejection_score=_clean_float(extra.get("ma_rejection_score", 0.0)),
            target_ma_name=(
                None if extra.get("ma_target_name") is None else str(extra["ma_target_name"])
            ),
            target_dist_atr=_opt_f(extra.get("ma_target_dist_atr")),
            invalidation_breach_atr=_clean_float(extra.get("ma_invalidation_breach_atr", 0.0)),
        )


def _extract_ohlc_and_timestamps(
    bars_1m: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Extract float64 OHLC arrays (non-positive -> NaN) and UTC epoch seconds if present."""
    required = ("open", "high", "low", "close")
    missing = [col for col in required if col not in bars_1m.columns]
    if missing:
        raise ValueError(f"bars_1m missing required OHLC columns: {', '.join(missing)}")

    def _clean_col(col: str) -> np.ndarray:
        arr = pd.to_numeric(bars_1m[col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
        arr[~np.isfinite(arr) | (arr <= 0.0)] = np.nan
        return arr

    open_ = _clean_col("open")
    high_ = _clean_col("high")
    low_ = _clean_col("low")
    close_ = _clean_col("close")

    ts_sec: np.ndarray | None = None
    if isinstance(bars_1m.index, pd.DatetimeIndex):
        dt_idx = bars_1m.index
        if dt_idx.tz is None:
            dt_idx = dt_idx.tz_localize("UTC")
        else:
            dt_idx = dt_idx.tz_convert("UTC")
        ts_sec = (dt_idx.as_unit("ns").asi8 // 1_000_000_000).astype(np.int64)
    elif "open_time" in bars_1m.columns:
        dt_ser = pd.to_datetime(bars_1m["open_time"], utc=True, errors="coerce")
        if dt_ser.notna().all():
            ts_sec = (dt_ser.dt.as_unit("ns").astype("int64").to_numpy() // 1_000_000_000).astype(
                np.int64
            )
    return open_, high_, low_, close_, ts_sec


def _compute_htf_closed_mas(
    open_: np.ndarray,
    high_: np.ndarray,
    low_: np.ndarray,
    close_: np.ndarray,
    ts_sec: np.ndarray | None,
    cutoff_sec: np.ndarray | None,
    htf_ma_specs: tuple[tuple[int, int, MAType], ...],
) -> dict[str, np.ndarray]:
    """Strictly causal completed-bar higher-TF MAs aligned to 1m ``cutoff_sec``.

    A higher-TF bar covering ``[B, B + tf_sec)`` is valid only when all ``tf_min``
    distinct 1m bars inside it exist with finite positive OHLC, and it becomes visible
    only at timestamps where ``B + tf_sec <= cutoff_sec``.
    """
    n_out = len(cutoff_sec) if cutoff_sec is not None else len(close_)
    out: dict[str, np.ndarray] = {
        _htf_ma_name(tf_min, period, kind): np.full(n_out, np.nan, dtype=np.float64)
        for tf_min, period, kind in htf_ma_specs
    }
    if ts_sec is None or cutoff_sec is None or len(ts_sec) == 0 or n_out == 0:
        return out

    # Ensure monotonic minute-deduplicated closed bars for resampling without mutating caller data
    ts_min = ts_sec // 60
    if len(ts_min) > 1 and np.any(ts_min[1:] <= ts_min[:-1]):
        order = np.argsort(ts_min, kind="mergesort")
        ts_s = ts_sec[order]
        tm_s = ts_min[order]
        o_s, h_s, l_s, c_s = open_[order], high_[order], low_[order], close_[order]
        keep = np.r_[tm_s[:-1] != tm_s[1:], True]
        ts_s = ts_s[keep]
        o_s, h_s, l_s, c_s = o_s[keep], h_s[keep], l_s[keep], c_s[keep]
    else:
        ts_s = ts_sec
        o_s, h_s, l_s, c_s = open_, high_, low_, close_

    bar_ok = (
        np.isfinite(o_s)
        & np.isfinite(h_s)
        & np.isfinite(l_s)
        & np.isfinite(c_s)
        & (o_s > 0.0)
        & (h_s > 0.0)
        & (l_s > 0.0)
        & (c_s > 0.0)
    ).astype(np.int64)

    # Group specs by timeframe so each timeframe is resampled once
    by_tf: dict[int, list[tuple[int, MAType]]] = {}
    for tf_min, period, kind in htf_ma_specs:
        by_tf.setdefault(tf_min, []).append((period, kind))

    n_src = len(ts_s)
    for tf_min, specs in by_tf.items():
        tf_sec = tf_min * 60
        bucket_open = (ts_s // tf_sec) * tf_sec
        change_idx = np.flatnonzero(np.r_[True, bucket_open[1:] != bucket_open[:-1]])
        counts = np.diff(np.r_[change_idx, n_src])
        last_idx = change_idx + counts - 1
        ok_counts = np.add.reduceat(bar_ok, change_idx)
        valid = (counts == tf_min) & (ok_counts == tf_min)
        if not np.any(valid):
            continue

        valid_close = c_s[last_idx[valid]]
        valid_close_sec = bucket_open[change_idx[valid]] + tf_sec
        pos = np.searchsorted(valid_close_sec, cutoff_sec, side="right") - 1
        has_bar = pos >= 0
        safe_pos = np.maximum(pos, 0)
        close_ser = pd.Series(valid_close, dtype=np.float64)

        for period, kind in specs:
            if len(valid_close) < period:
                continue
            if kind == "sma":
                ma_vals = close_ser.rolling(period, min_periods=period).mean().to_numpy(
                    dtype=np.float64
                )
            else:
                ma_vals = close_ser.ewm(
                    span=period, adjust=False, min_periods=period
                ).mean().to_numpy(dtype=np.float64)
            aligned = np.where(has_bar, ma_vals[safe_pos], np.nan)
            out[_htf_ma_name(tf_min, period, kind)] = aligned

    return out


def _shift1(arr: np.ndarray, fill: float = np.nan) -> np.ndarray:
    out = np.empty_like(arr, dtype=np.float64)
    if len(arr) == 0:
        return out
    out[0] = fill
    if len(arr) > 1:
        out[1:] = arr[:-1]
    return out


def _empty_snapshot(spot: float = 0.0, cfg: MASystemConfig | None = None) -> MASnapshot:
    cfg = cfg or MASystemConfig()
    clean_spot = _clean_float(spot, 0.0)
    atr_floor = max(clean_spot * cfg.min_atr_rel, 1e-9)
    return MASnapshot(
        spot=clean_spot,
        atr_1m=atr_floor,
        ma_levels={},
        trend_regime="neutral",
        ribbon_spread_atr=0.0,
        cross_count_recent=0,
        nearest_ma_name=None,
        nearest_ma_value=None,
        nearest_ma_dist_atr=0.0,
        is_chop=False,
        chop_score=0.0,
        chop_reasons=(),
        bounce_side=None,
        bounce_kind=None,
        bounce_strength=0.0,
        touched_ma_name=None,
        touched_ma_value=None,
        prior_excursion_atr=0.0,
        rejection_score=0.0,
        target_ma_name=None,
        target_dist_atr=None,
        invalidation_breach_atr=0.0,
    )


def _ma_structural_weight(name: str, cfg: MASystemConfig) -> float:
    """Preference weight when multiple MAs are touched simultaneously."""
    if name.endswith("_15m"):
        return 1.0
    if name.endswith("_5m"):
        return 0.85
    if cfg.ema_anchor is not None and name == f"ema{cfg.ema_anchor}_1m":
        return 0.80
    if name == f"ema{cfg.ema_slow}_1m":
        return 0.70
    return 0.50


def _compute_causal_core(
    bars_1m: pd.DataFrame,
    cfg: MASystemConfig,
    *,
    last_row_is_live: bool,
    tail_only: bool,
    spot_now: float | None = None,
    slope_5s: float = 0.0,
    ret3_bps: float = 0.0,
) -> dict[str, Any]:
    """Shared strictly causal vectorized engine for both snapshot and series computation."""
    open_, high_, low_, close_, ts_sec = _extract_ohlc_and_timestamps(bars_1m)
    n = len(close_)
    ma_names = cfg.all_ma_names()
    fast_name = f"ema{cfg.ema_fast}_1m"
    mid_name = f"ema{cfg.ema_mid}_1m"
    slow_name = f"ema{cfg.ema_slow}_1m"
    anchor_name = f"ema{cfg.ema_anchor}_1m" if cfg.ema_anchor is not None else None

    # Closed-bar source series: when tail_only & last_row_is_live, strictly exclude last row
    if tail_only and last_row_is_live:
        src_o, src_h, src_l, src_c = open_[:-1], high_[:-1], low_[:-1], close_[:-1]
        src_ts = None if ts_sec is None else ts_sec[:-1]
    else:
        src_o, src_h, src_l, src_c = open_, high_, low_, close_
        src_ts = ts_sec

    m = len(src_c)
    close_ser = pd.Series(src_c, dtype=np.float64)
    high_ser = pd.Series(src_h, dtype=np.float64)
    low_ser = pd.Series(src_l, dtype=np.float64)
    ffill_close = close_ser.ffill().to_numpy(dtype=np.float64)

    # 1. Causal 1m EMAs (computed strictly on closed bars)
    closed_mas: dict[str, np.ndarray] = {}
    for p, name in (
        (cfg.ema_fast, fast_name),
        (cfg.ema_mid, mid_name),
        (cfg.ema_slow, slow_name),
    ):
        closed_mas[name] = close_ser.ewm(
            span=p, adjust=False, min_periods=p
        ).mean().to_numpy(dtype=np.float64)
    if cfg.ema_anchor is not None and anchor_name is not None:
        closed_mas[anchor_name] = close_ser.ewm(
            span=cfg.ema_anchor, adjust=False, min_periods=cfg.ema_anchor
        ).mean().to_numpy(dtype=np.float64)

    # 2. Causal 1m Wilder ATR on closed bars
    prev_c = _shift1(src_c, np.nan)
    tr1 = src_h - src_l
    tr2 = np.abs(src_h - prev_c)
    tr3 = np.abs(src_l - prev_c)
    tr = np.fmax(tr1, np.fmax(tr2, tr3))
    raw_atr = pd.Series(tr, dtype=np.float64).ewm(
        alpha=1.0 / float(cfg.atr_window), adjust=False, min_periods=1
    ).mean().to_numpy(dtype=np.float64)
    atr_floor_closed = np.maximum(
        np.where(np.isfinite(ffill_close), ffill_close * cfg.min_atr_rel, 0.0),
        1e-9,
    )
    atr_closed = np.where(
        np.isfinite(raw_atr), np.maximum(raw_atr, atr_floor_closed), atr_floor_closed
    )

    # 3. Strictly causal higher-TF closed-bar MAs
    if src_ts is not None:
        if tail_only and last_row_is_live:
            # Closed bars end at n-2; cutoff for completed higher-TF bars is live bar open time
            cutoff_closed = src_ts + 60
            htf_for_closed = _compute_htf_closed_mas(
                src_o, src_h, src_l, src_c, src_ts, cutoff_closed, cfg.htf_ma_specs
            )
            assert ts_sec is not None
            cutoff_live = ts_sec[-1:]
            htf_for_live = _compute_htf_closed_mas(
                src_o, src_h, src_l, src_c, src_ts, cutoff_live, cfg.htf_ma_specs
            )
        else:
            cutoff_closed = src_ts + 60
            htf_for_closed = _compute_htf_closed_mas(
                src_o, src_h, src_l, src_c, src_ts, cutoff_closed, cfg.htf_ma_specs
            )
            if last_row_is_live:
                htf_for_live = _compute_htf_closed_mas(
                    src_o, src_h, src_l, src_c, src_ts, src_ts, cfg.htf_ma_specs
                )
            else:
                htf_for_live = htf_for_closed
    else:
        htf_for_closed = {
            _htf_ma_name(tf, p, k): np.full(m, np.nan, dtype=np.float64)
            for tf, p, k in cfg.htf_ma_specs
        }
        live_len = 1 if (tail_only and last_row_is_live) else m
        htf_for_live = {
            _htf_ma_name(tf, p, k): np.full(live_len, np.nan, dtype=np.float64)
            for tf, p, k in cfg.htf_ma_specs
        }

    for k, v in htf_for_closed.items():
        closed_mas[k] = v

    # 4. Closed-bar regime metrics (ribbon spread, slopes, trend, whipsaw crosses, deadzone, range)
    ema_f = closed_mas[fast_name]
    ema_m = closed_mas[mid_name]
    ema_s = closed_mas[slow_name]

    has_f = np.isfinite(ema_f)
    has_m = np.isfinite(ema_m)
    has_s = np.isfinite(ema_s)
    has_fms = has_f & has_m & has_s
    has_fm = has_f & has_m

    fms_hi = np.maximum(ema_f, np.maximum(ema_m, ema_s))
    fms_lo = np.minimum(ema_f, np.minimum(ema_m, ema_s))
    fm_spread = np.abs(ema_f - ema_m)
    ribbon_spread_closed = np.where(
        has_fms,
        (fms_hi - fms_lo) / atr_closed,
        np.where(has_fm, fm_spread / atr_closed, 0.0),
    )

    sl_lb = cfg.trend_slope_lookback
    ema_m_lag = pd.Series(ema_m, dtype=np.float64).shift(sl_lb).to_numpy(dtype=np.float64)
    ema_s_lag = pd.Series(ema_s, dtype=np.float64).shift(sl_lb).to_numpy(dtype=np.float64)
    mid_slope_atr = np.where(
        np.isfinite(ema_m) & np.isfinite(ema_m_lag),
        (ema_m - ema_m_lag) / atr_closed,
        0.0,
    )
    slow_slope_atr = np.where(
        np.isfinite(ema_s) & np.isfinite(ema_s_lag),
        (ema_s - ema_s_lag) / atr_closed,
        0.0,
    )

    # Trend regime: +1 = up, -1 = down, 0 = neutral
    full_up = (
        has_fms
        & (ema_f > ema_m)
        & (ema_m > ema_s)
        & (mid_slope_atr >= cfg.trend_min_slope_atr)
        & (ribbon_spread_closed >= cfg.trend_min_spread_atr)
    )
    pullback_up = (
        has_fms
        & (ema_m > ema_s)
        & (((ema_m - ema_s) / atr_closed) >= cfg.trend_min_spread_atr)
        & (slow_slope_atr >= 0.05)
    )
    short_up = (
        (~has_s)
        & has_fm
        & (ema_f > ema_m)
        & (mid_slope_atr >= cfg.trend_min_slope_atr)
        & (ribbon_spread_closed >= cfg.trend_min_spread_atr)
    )

    full_dn = (
        has_fms
        & (ema_f < ema_m)
        & (ema_m < ema_s)
        & (mid_slope_atr <= -cfg.trend_min_slope_atr)
        & (ribbon_spread_closed >= cfg.trend_min_spread_atr)
    )
    pullback_dn = (
        has_fms
        & (ema_m < ema_s)
        & (((ema_s - ema_m) / atr_closed) >= cfg.trend_min_spread_atr)
        & (slow_slope_atr <= -0.05)
    )
    short_dn = (
        (~has_s)
        & has_fm
        & (ema_f < ema_m)
        & (mid_slope_atr <= -cfg.trend_min_slope_atr)
        & (ribbon_spread_closed >= cfg.trend_min_spread_atr)
    )

    trend_code_closed = np.where(
        full_up | pullback_up | short_up,
        1,
        np.where(full_dn | pullback_dn | short_dn, -1, 0),
    ).astype(np.int8)

    # Recent whipsaw cross count across primary MA (ema_mid, fallback ema_fast)
    ref_ma = np.where(has_m, ema_m, ema_f)
    diff_ref = src_c - ref_ma
    raw_sign = np.where(
        np.isfinite(diff_ref) & (diff_ref > 0.0),
        1.0,
        np.where(np.isfinite(diff_ref) & (diff_ref < 0.0), -1.0, np.nan),
    )
    sign_filled = pd.Series(raw_sign, dtype=np.float64).ffill().fillna(0.0)
    crossed = ((sign_filled * sign_filled.shift(1)) < 0.0).astype(np.float64)
    cross_count_closed = (
        crossed.rolling(cfg.cross_lookback, min_periods=1)
        .sum()
        .fillna(0.0)
        .to_numpy(dtype=np.int64)
    )

    # Dead-zone hugging fraction over recent closed bars
    in_dz = np.where(
        np.isfinite(diff_ref),
        (np.abs(diff_ref) / atr_closed <= cfg.chop_deadzone_atr).astype(np.float64),
        np.nan,
    )
    deadzone_frac_closed = (
        pd.Series(in_dz, dtype=np.float64)
        .rolling(cfg.cross_lookback, min_periods=1)
        .mean()
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )

    # Swing range ratio over recent closed bars
    roll_hi = high_ser.rolling(cfg.swing_range_lookback, min_periods=1).max().to_numpy(
        dtype=np.float64
    )
    roll_lo = low_ser.rolling(cfg.swing_range_lookback, min_periods=1).min().to_numpy(
        dtype=np.float64
    )
    roll_cnt = high_ser.rolling(cfg.swing_range_lookback, min_periods=1).count().to_numpy(
        dtype=np.float64
    )
    denom_range = atr_closed * np.sqrt(np.maximum(roll_cnt, 1.0))
    swing_range_ratio_closed = np.where(
        np.isfinite(roll_hi) & np.isfinite(roll_lo),
        np.maximum(roll_hi - roll_lo, 0.0) / denom_range,
        0.0,
    )

    # 5. Per-candidate-MA prior excursion stats (computed over prior closed bars)
    cand_names = cfg.candidate_ma_names()
    exc_lb = cfg.excursion_lookback
    prior_exc_up: dict[str, np.ndarray] = {}
    prior_close_exc_up: dict[str, np.ndarray] = {}
    prior_above_frac: dict[str, np.ndarray] = {}
    prior_exc_dn: dict[str, np.ndarray] = {}
    prior_close_exc_dn: dict[str, np.ndarray] = {}
    prior_below_frac: dict[str, np.ndarray] = {}

    for name in cand_names:
        ma_c = closed_mas[name]
        # Shift by 1 when evaluating a closed bar against bars strictly before it;
        # when evaluating a live bar (tail_only & last_row_is_live), src_* is ALREADY bars 0..n-2!
        h_abv = pd.Series(src_h - ma_c, dtype=np.float64)
        c_abv = pd.Series(src_c - ma_c, dtype=np.float64)
        l_blw = pd.Series(ma_c - src_l, dtype=np.float64)
        c_blw = pd.Series(ma_c - src_c, dtype=np.float64)
        is_abv = pd.Series(
            np.where(
                np.isfinite(src_c) & np.isfinite(ma_c),
                (src_c >= ma_c - 0.25 * atr_closed).astype(np.float64),
                np.nan,
            ),
            dtype=np.float64,
        )
        is_blw = pd.Series(
            np.where(
                np.isfinite(src_c) & np.isfinite(ma_c),
                (src_c <= ma_c + 0.25 * atr_closed).astype(np.float64),
                np.nan,
            ),
            dtype=np.float64,
        )

        # Rolling over window of length exc_lb ending at each closed bar k
        r_h_abv = h_abv.rolling(exc_lb, min_periods=1).max().to_numpy(dtype=np.float64)
        r_c_abv = c_abv.rolling(exc_lb, min_periods=1).max().to_numpy(dtype=np.float64)
        r_abv_f = is_abv.rolling(exc_lb, min_periods=1).mean().to_numpy(dtype=np.float64)
        r_l_blw = l_blw.rolling(exc_lb, min_periods=1).max().to_numpy(dtype=np.float64)
        r_c_blw = c_blw.rolling(exc_lb, min_periods=1).max().to_numpy(dtype=np.float64)
        r_blw_f = is_blw.rolling(exc_lb, min_periods=1).mean().to_numpy(dtype=np.float64)

        if tail_only and last_row_is_live:
            # Index m-1 IS bar n-2, which is strictly prior to live bar n-1
            prior_exc_up[name] = r_h_abv[-1:] if m > 0 else np.array([np.nan])
            prior_close_exc_up[name] = r_c_abv[-1:] if m > 0 else np.array([np.nan])
            prior_above_frac[name] = r_abv_f[-1:] if m > 0 else np.array([np.nan])
            prior_exc_dn[name] = r_l_blw[-1:] if m > 0 else np.array([np.nan])
            prior_close_exc_dn[name] = r_c_blw[-1:] if m > 0 else np.array([np.nan])
            prior_below_frac[name] = r_blw_f[-1:] if m > 0 else np.array([np.nan])
        else:
            # For bar i (whether live or closed), prior bars are [i-exc_lb .. i-1], so shift by 1!
            s_h_abv = _shift1(r_h_abv, np.nan)
            s_c_abv = _shift1(r_c_abv, np.nan)
            s_abv_f = _shift1(r_abv_f, np.nan)
            s_l_blw = _shift1(r_l_blw, np.nan)
            s_c_blw = _shift1(r_c_blw, np.nan)
            s_blw_f = _shift1(r_blw_f, np.nan)
            if tail_only:
                prior_exc_up[name] = s_h_abv[-1:]
                prior_close_exc_up[name] = s_c_abv[-1:]
                prior_above_frac[name] = s_abv_f[-1:]
                prior_exc_dn[name] = s_l_blw[-1:]
                prior_close_exc_dn[name] = s_c_blw[-1:]
                prior_below_frac[name] = s_blw_f[-1:]
            else:
                prior_exc_up[name] = s_h_abv
                prior_close_exc_up[name] = s_c_abv
                prior_above_frac[name] = s_abv_f
                prior_exc_dn[name] = s_l_blw
                prior_close_exc_dn[name] = s_c_blw
                prior_below_frac[name] = s_blw_f

    # 6. Align evaluation-point arrays (length 1 if tail_only, else length n)
    if tail_only:
        eval_o = open_[-1:].copy()
        eval_h = high_[-1:].copy()
        eval_l = low_[-1:].copy()
        eval_c = close_[-1:].copy()
        prev_h = high_[-2:-1] if n >= 2 else np.array([np.nan])
        prev_l = low_[-2:-1] if n >= 2 else np.array([np.nan])
        prev_c_eval = close_[-2:-1] if n >= 2 else np.array([np.nan])
        ffill_spot_eval = (
            pd.Series(close_, dtype=np.float64).ffill().to_numpy(dtype=np.float64)[-1:]
        )

        if spot_now is not None and math.isfinite(float(spot_now)) and float(spot_now) > 0.0:
            sp = float(spot_now)
            eval_c[0] = sp
            eval_h[0] = sp if not np.isfinite(eval_h[0]) else max(eval_h[0], sp)
            eval_l[0] = sp if not np.isfinite(eval_l[0]) else min(eval_l[0], sp)
            if not np.isfinite(eval_o[0]):
                eval_o[0] = sp

        if last_row_is_live:
            if m == 0:
                eval_mas = {name: np.array([np.nan]) for name in ma_names}
                eval_atr = np.maximum(
                    np.where(np.isfinite(eval_c), eval_c * cfg.min_atr_rel, 0.0), 1e-9
                )
                eval_ribbon = np.array([0.0])
                eval_trend = np.array([0], dtype=np.int8)
                eval_cross = np.array([0], dtype=np.int64)
                eval_dz_frac = np.array([0.0])
                eval_swing_ratio = np.array([0.0])
            else:
                eval_mas = {}
                for name in ma_names:
                    if name in htf_for_live:
                        eval_mas[name] = htf_for_live[name][-1:]
                    else:
                        eval_mas[name] = closed_mas[name][-1:]
                eval_atr = atr_closed[-1:]
                eval_ribbon = ribbon_spread_closed[-1:]
                eval_trend = trend_code_closed[-1:]
                eval_cross = cross_count_closed[-1:]
                eval_dz_frac = deadzone_frac_closed[-1:]
                eval_swing_ratio = swing_range_ratio_closed[-1:]
        else:
            eval_mas = {name: closed_mas[name][-1:] for name in ma_names}
            eval_atr = atr_closed[-1:]
            eval_ribbon = ribbon_spread_closed[-1:]
            eval_trend = trend_code_closed[-1:]
            eval_cross = cross_count_closed[-1:]
            eval_dz_frac = deadzone_frac_closed[-1:]
            eval_swing_ratio = swing_range_ratio_closed[-1:]
    else:
        eval_o = open_
        eval_h = high_
        eval_l = low_
        eval_c = close_
        prev_h = _shift1(high_, np.nan)
        prev_l = _shift1(low_, np.nan)
        prev_c_eval = _shift1(close_, np.nan)
        ffill_spot_eval = ffill_close

        if last_row_is_live:
            eval_mas = {}
            for name in ma_names:
                if name in htf_for_live:
                    # htf_for_live is already aligned to cutoff=ts_sec (strictly prior closed)
                    eval_mas[name] = htf_for_live[name]
                else:
                    eval_mas[name] = _shift1(closed_mas[name], np.nan)
            eval_atr = _shift1(atr_closed, np.nan)
            fallback_atr = np.maximum(
                np.where(np.isfinite(ffill_spot_eval), ffill_spot_eval * cfg.min_atr_rel, 0.0),
                1e-9,
            )
            eval_atr = np.where(np.isfinite(eval_atr), eval_atr, fallback_atr)
            eval_ribbon = _shift1(ribbon_spread_closed, 0.0)
            eval_trend = (
                np.r_[np.int8(0), trend_code_closed[:-1]]
                if n > 0
                else np.empty(0, dtype=np.int8)
            )
            eval_cross = (
                np.r_[np.int64(0), cross_count_closed[:-1]]
                if n > 0
                else np.empty(0, dtype=np.int64)
            )
            eval_dz_frac = _shift1(deadzone_frac_closed, 0.0)
            eval_swing_ratio = _shift1(swing_range_ratio_closed, 0.0)
        else:
            eval_mas = {name: closed_mas[name] for name in ma_names}
            eval_atr = atr_closed
            eval_ribbon = ribbon_spread_closed
            eval_trend = trend_code_closed
            eval_cross = cross_count_closed
            eval_dz_frac = deadzone_frac_closed
            eval_swing_ratio = swing_range_ratio_closed

    spot = np.where(
        np.isfinite(eval_c),
        eval_c,
        np.where(np.isfinite(ffill_spot_eval), ffill_spot_eval, 0.0),
    )
    eval_o_safe = np.where(np.isfinite(eval_o), eval_o, spot)
    eval_h_safe = np.where(np.isfinite(eval_h), eval_h, spot)
    eval_l_safe = np.where(np.isfinite(eval_l), eval_l, spot)

    # 7. Nearest MA across all finite MAs
    k_len = len(spot)
    n_mas = len(ma_names)
    ma_mat = (
        np.column_stack([eval_mas[name] for name in ma_names])
        if k_len > 0
        else np.empty((0, n_mas))
    )
    finite_mask = np.isfinite(ma_mat)
    has_any_ma = np.any(finite_mask, axis=1)

    abs_diff_mat = np.where(finite_mask, np.abs(spot[:, None] - ma_mat), np.inf)
    nearest_idx = np.argmin(abs_diff_mat, axis=1) if k_len > 0 else np.empty(0, dtype=np.int64)
    row_idx = np.arange(k_len)
    nearest_val = np.where(
        has_any_ma,
        ma_mat[row_idx, nearest_idx] if k_len > 0 else np.empty(0),
        np.nan,
    )
    nearest_dist_atr = np.where(
        has_any_ma & (spot > 0.0),
        (spot - nearest_val) / eval_atr,
        0.0,
    )

    # 8. Chop detection (vectorized)
    # Only evaluate chop when we have at least 2 MAs (or mid MA warmed up)
    has_chop_ctx = np.isfinite(eval_mas[fast_name]) & (
        np.isfinite(eval_mas[mid_name]) | (eval_swing_ratio == 0.0)
    )
    whipsaw_flag = has_chop_ctx & (eval_cross >= cfg.chop_max_crosses)
    comp_flag = has_chop_ctx & np.isfinite(eval_mas[mid_name]) & (
        eval_ribbon <= cfg.chop_ribbon_spread_atr
    )
    deadzone_flag = (
        has_chop_ctx
        & has_any_ma
        & (np.abs(nearest_dist_atr) <= cfg.chop_deadzone_atr)
        & ((eval_dz_frac >= cfg.chop_deadzone_frac) | (eval_trend == 0))
    )
    low_range_flag = has_chop_ctx & (eval_swing_ratio < cfg.chop_min_swing_range_ratio)

    s_whipsaw = np.clip(eval_cross / max(float(cfg.chop_max_crosses), 1.0), 0.0, 1.0)
    s_comp = np.where(
        np.isfinite(eval_mas[mid_name]),
        np.clip(1.0 - eval_ribbon / max(cfg.chop_ribbon_spread_atr * 1.5, 1e-6), 0.0, 1.0),
        0.0,
    )
    hug_scale = np.where(np.abs(nearest_dist_atr) <= cfg.chop_deadzone_atr * 1.5, 1.0, 0.5)
    s_hug = np.clip(
        (eval_dz_frac / max(cfg.chop_deadzone_frac, 1e-6)) * hug_scale,
        0.0,
        1.0,
    )
    s_range = np.clip(
        1.0 - eval_swing_ratio / max(cfg.chop_min_swing_range_ratio * 1.25, 1e-6),
        0.0,
        1.0,
    )

    chop_score = np.where(
        has_chop_ctx,
        np.clip(0.35 * s_whipsaw + 0.25 * s_comp + 0.20 * s_hug + 0.20 * s_range, 0.0, 1.0),
        0.0,
    )
    reason_count = (
        whipsaw_flag.astype(np.int8)
        + comp_flag.astype(np.int8)
        + deadzone_flag.astype(np.int8)
        + low_range_flag.astype(np.int8)
    )
    is_chop = has_chop_ctx & (
        (chop_score >= cfg.chop_score_threshold)
        | (reason_count >= 2)
        | (eval_cross >= cfg.chop_max_crosses + 2)
    )

    # 9. Bounce detection across candidate MAs (skipped when is_chop or spot <= 0)
    if cfg.touch_lookback_bars == 2:
        touch_low = np.where(np.isfinite(prev_l), np.minimum(eval_l_safe, prev_l), eval_l_safe)
        touch_high = np.where(np.isfinite(prev_h), np.maximum(eval_h_safe, prev_h), eval_h_safe)
    else:
        touch_low = eval_l_safe
        touch_high = eval_h_safe

    bar_rng = np.maximum(eval_h_safe - eval_l_safe, eval_atr * 0.25)
    lower_wick = np.maximum(np.minimum(eval_o_safe, spot) - eval_l_safe, 0.0)
    upper_wick = np.maximum(eval_h_safe - np.maximum(eval_o_safe, spot), 0.0)
    lower_wick_ratio = lower_wick / bar_rng
    upper_wick_ratio = upper_wick / bar_rng
    clv_up = np.clip((spot - eval_l_safe) / bar_rng, 0.0, 1.0)
    clv_dn = np.clip((eval_h_safe - spot) / bar_rng, 0.0, 1.0)

    rebound_up_atr = np.maximum(spot - touch_low, 0.0) / eval_atr
    rebound_dn_atr = np.maximum(touch_high - spot, 0.0) / eval_atr
    close_turn_up = np.where(np.isfinite(prev_c_eval), (spot - prev_c_eval) / eval_atr, 0.0)
    close_turn_dn = np.where(np.isfinite(prev_c_eval), (prev_c_eval - spot) / eval_atr, 0.0)

    wick_cue_up = np.clip(
        0.60 * np.clip(lower_wick_ratio / 0.45, 0.0, 1.0)
        + 0.40 * np.clip((clv_up - 0.45) / 0.55, 0.0, 1.0),
        0.0,
        1.0,
    )
    # 2-bar rebound confirmation boost when current bar is strongly green off touch_low
    green_rebound = (spot > eval_o_safe) & (rebound_up_atr >= 0.35)
    wick_cue_up = np.where(
        green_rebound,
        np.maximum(wick_cue_up, np.clip(rebound_up_atr / 0.85, 0.0, 1.0)),
        wick_cue_up,
    )

    wick_cue_dn = np.clip(
        0.60 * np.clip(upper_wick_ratio / 0.45, 0.0, 1.0)
        + 0.40 * np.clip((clv_dn - 0.45) / 0.55, 0.0, 1.0),
        0.0,
        1.0,
    )
    red_rebound = (spot < eval_o_safe) & (rebound_dn_atr >= 0.35)
    wick_cue_dn = np.where(
        red_rebound,
        np.maximum(wick_cue_dn, np.clip(rebound_dn_atr / 0.85, 0.0, 1.0)),
        wick_cue_dn,
    )

    # Micro-slope & 3s return adjustment (0.0 when slope_5s==0 and ret3_bps==0)
    micro_up_adj = 0.0
    micro_dn_adj = 0.0
    if slope_5s != 0.0 or ret3_bps != 0.0:
        micro_up_adj = max(-0.35, min(0.25, 0.15 * float(slope_5s) + 0.03 * float(ret3_bps)))
        micro_dn_adj = max(-0.35, min(0.25, -0.15 * float(slope_5s) - 0.03 * float(ret3_bps)))

    turn_cue_up = np.clip(
        0.65 * np.clip(rebound_up_atr / 0.75, 0.0, 1.0)
        + 0.35 * np.clip(close_turn_up / 0.50, 0.0, 1.0)
        + micro_up_adj,
        0.0,
        1.0,
    )
    turn_cue_dn = np.clip(
        0.65 * np.clip(rebound_dn_atr / 0.75, 0.0, 1.0)
        + 0.35 * np.clip(close_turn_dn / 0.50, 0.0, 1.0)
        + micro_dn_adj,
        0.0,
        1.0,
    )

    tol = cfg.touch_tolerance_atr * eval_atr
    max_pierce = cfg.max_pierce_atr * eval_atr
    reclaim_tol = cfg.reclaim_tolerance_atr * eval_atr
    max_rebound = cfg.max_rebound_dist_atr * eval_atr

    n_cands = len(cand_names)
    up_ok_mat = np.zeros((k_len, n_cands), dtype=bool)
    dn_ok_mat = np.zeros((k_len, n_cands), dtype=bool)
    up_rej_mat = np.zeros((k_len, n_cands), dtype=np.float64)
    dn_rej_mat = np.zeros((k_len, n_cands), dtype=np.float64)
    up_exc_mat = np.zeros((k_len, n_cands), dtype=np.float64)
    dn_exc_mat = np.zeros((k_len, n_cands), dtype=np.float64)
    up_raw_str = np.zeros((k_len, n_cands), dtype=np.float64)
    dn_raw_str = np.zeros((k_len, n_cands), dtype=np.float64)
    cand_vals = np.full((k_len, n_cands), np.nan, dtype=np.float64)
    cand_weights = np.array([_ma_structural_weight(c, cfg) for c in cand_names], dtype=np.float64)

    allow_up = (~is_chop) & (spot > 0.0) & ((~cfg.block_counter_trend) | (eval_trend >= 0))
    allow_dn = (~is_chop) & (spot > 0.0) & ((~cfg.block_counter_trend) | (eval_trend <= 0))

    for j, name in enumerate(cand_names):
        ma_v = eval_mas[name]
        cand_vals[:, j] = ma_v
        ma_ok = np.isfinite(ma_v)

        # Support pullback (UP)
        exc_up_atr = np.where(np.isfinite(prior_exc_up[name]), prior_exc_up[name] / eval_atr, 0.0)
        cexc_up_atr = np.where(
            np.isfinite(prior_close_exc_up[name]), prior_close_exc_up[name] / eval_atr, 0.0
        )
        abv_f = np.where(np.isfinite(prior_above_frac[name]), prior_above_frac[name], 0.0)

        touched_up = (
            ma_ok
            & allow_up
            & (exc_up_atr >= cfg.min_prior_excursion_atr)
            & (cexc_up_atr >= 0.50 * cfg.min_prior_excursion_atr)
            & (abv_f >= cfg.min_prior_side_frac)
            & (touch_low <= ma_v + tol)
            & (touch_low >= ma_v - max_pierce)
            & (spot >= ma_v - reclaim_tol)
            & (spot <= ma_v + max_rebound)
        )

        # Reclaim cue for UP
        above_ma = spot > ma_v
        reclaim_up = np.where(
            above_ma,
            np.clip(0.55 + 0.45 * (spot - ma_v) / (0.50 * eval_atr), 0.55, 1.0),
            np.clip(
                0.45 * (1.0 - np.maximum(ma_v - spot, 0.0) / np.maximum(reclaim_tol, 1e-9)),
                0.0,
                0.45,
            ),
        )
        # Wick pierce & reclaim bonus
        reclaim_up = np.where(
            (touch_low < ma_v) & above_ma, np.maximum(reclaim_up, 0.80), reclaim_up
        )
        rej_up = np.clip(0.45 * wick_cue_up + 0.30 * reclaim_up + 0.25 * turn_cue_up, 0.0, 1.0)
        ok_up = touched_up & (rej_up >= cfg.min_rejection_score)

        exc_score_up = np.clip(exc_up_atr / (2.5 * cfg.min_prior_excursion_atr), 0.0, 1.0)
        trend_score_up = np.where(eval_trend == 1, 1.0, 0.5)
        raw_str_up = (
            0.45 * rej_up
            + 0.25 * exc_score_up
            + 0.15 * trend_score_up
            + 0.15 * cand_weights[j]
        )

        up_ok_mat[:, j] = ok_up
        up_rej_mat[:, j] = rej_up
        up_exc_mat[:, j] = exc_up_atr
        up_raw_str[:, j] = np.where(ok_up, raw_str_up, -1.0)

        # Resistance touch (DOWN)
        exc_dn_atr = np.where(np.isfinite(prior_exc_dn[name]), prior_exc_dn[name] / eval_atr, 0.0)
        cexc_dn_atr = np.where(
            np.isfinite(prior_close_exc_dn[name]), prior_close_exc_dn[name] / eval_atr, 0.0
        )
        blw_f = np.where(np.isfinite(prior_below_frac[name]), prior_below_frac[name], 0.0)

        touched_dn = (
            ma_ok
            & allow_dn
            & (exc_dn_atr >= cfg.min_prior_excursion_atr)
            & (cexc_dn_atr >= 0.50 * cfg.min_prior_excursion_atr)
            & (blw_f >= cfg.min_prior_side_frac)
            & (touch_high >= ma_v - tol)
            & (touch_high <= ma_v + max_pierce)
            & (spot <= ma_v + reclaim_tol)
            & (spot >= ma_v - max_rebound)
        )

        below_ma = spot < ma_v
        reclaim_dn = np.where(
            below_ma,
            np.clip(0.55 + 0.45 * (ma_v - spot) / (0.50 * eval_atr), 0.55, 1.0),
            np.clip(
                0.45 * (1.0 - np.maximum(spot - ma_v, 0.0) / np.maximum(reclaim_tol, 1e-9)),
                0.0,
                0.45,
            ),
        )
        reclaim_dn = np.where(
            (touch_high > ma_v) & below_ma, np.maximum(reclaim_dn, 0.80), reclaim_dn
        )
        rej_dn = np.clip(0.45 * wick_cue_dn + 0.30 * reclaim_dn + 0.25 * turn_cue_dn, 0.0, 1.0)
        ok_dn = touched_dn & (rej_dn >= cfg.min_rejection_score)

        exc_score_dn = np.clip(exc_dn_atr / (2.5 * cfg.min_prior_excursion_atr), 0.0, 1.0)
        trend_score_dn = np.where(eval_trend == -1, 1.0, 0.5)
        raw_str_dn = (
            0.45 * rej_dn
            + 0.25 * exc_score_dn
            + 0.15 * trend_score_dn
            + 0.15 * cand_weights[j]
        )

        dn_ok_mat[:, j] = ok_dn
        dn_rej_mat[:, j] = rej_dn
        dn_exc_mat[:, j] = exc_dn_atr
        dn_raw_str[:, j] = np.where(ok_dn, raw_str_dn, -1.0)

    # Pick best UP and best DOWN candidate per row, adding small multi-MA confluence bonus
    if n_cands > 0:
        up_cnt = np.sum(up_ok_mat, axis=1)
        dn_cnt = np.sum(dn_ok_mat, axis=1)
        best_up_j = np.argmax(up_raw_str, axis=1) if k_len > 0 else np.empty(0, dtype=np.int64)
        best_dn_j = np.argmax(dn_raw_str, axis=1) if k_len > 0 else np.empty(0, dtype=np.int64)

        best_up_str = np.where(
            up_cnt > 0,
            np.clip(
                (up_raw_str[row_idx, best_up_j] if k_len > 0 else np.empty(0))
                + 0.05 * np.minimum(up_cnt - 1, 3),
                0.0,
                1.0,
            ),
            0.0,
        )
        best_dn_str = np.where(
            dn_cnt > 0,
            np.clip(
                (dn_raw_str[row_idx, best_dn_j] if k_len > 0 else np.empty(0))
                + 0.05 * np.minimum(dn_cnt - 1, 3),
                0.0,
                1.0,
            ),
            0.0,
        )

        # Resolve side: +1 = UP, -1 = DOWN, 0 = None
        bounce_code = np.where(
            (up_cnt > 0) & ((dn_cnt == 0) | (best_up_str >= best_dn_str + 0.05)),
            1,
            np.where(
                (dn_cnt > 0) & ((up_cnt == 0) | (best_dn_str >= best_up_str + 0.05)),
                -1,
                0,
            ),
        ).astype(np.int8)

        chosen_j = np.where(bounce_code == 1, best_up_j, np.where(bounce_code == -1, best_dn_j, 0))
        bounce_strength = np.where(
            bounce_code == 1, best_up_str, np.where(bounce_code == -1, best_dn_str, 0.0)
        )
        touched_val = np.where(
            bounce_code != 0,
            cand_vals[row_idx, chosen_j] if k_len > 0 else np.empty(0),
            np.nan,
        )
        prior_exc_out = np.where(
            bounce_code == 1,
            up_exc_mat[row_idx, best_up_j] if k_len > 0 else np.empty(0),
            np.where(
                bounce_code == -1,
                dn_exc_mat[row_idx, best_dn_j] if k_len > 0 else np.empty(0),
                0.0,
            ),
        )
        rej_out = np.where(
            bounce_code == 1,
            up_rej_mat[row_idx, best_up_j] if k_len > 0 else np.empty(0),
            np.where(
                bounce_code == -1,
                dn_rej_mat[row_idx, best_dn_j] if k_len > 0 else np.empty(0),
                0.0,
            ),
        )
    else:
        bounce_code = np.zeros(k_len, dtype=np.int8)
        chosen_j = np.zeros(k_len, dtype=np.int64)
        bounce_strength = np.zeros(k_len, dtype=np.float64)
        touched_val = np.full(k_len, np.nan, dtype=np.float64)
        prior_exc_out = np.zeros(k_len, dtype=np.float64)
        rej_out = np.zeros(k_len, dtype=np.float64)
    inv_breach = np.where(
        bounce_code == 1,
        np.maximum(0.0, (touched_val - spot) / eval_atr),
        np.where(
            bounce_code == -1,
            np.maximum(0.0, (spot - touched_val) / eval_atr),
            0.0,
        ),
    )

    # 10. Next opposing MA in bounce direction (for early TP guidance)
    target_idx = np.full(k_len, -1, dtype=np.int64)
    target_dist = np.full(k_len, np.nan, dtype=np.float64)
    if k_len > 0 and n_cands > 0:
        cand_to_ma_pos = np.array([ma_names.index(name) for name in cand_names], dtype=np.int64)
        touched_ma_pos = cand_to_ma_pos[chosen_j]
        col_ids = np.arange(n_mas)[None, :]
        not_touched = col_ids != touched_ma_pos[:, None]
        # Exclude fast EMA from structural TP targets
        not_fast = col_ids != 0
        eligible_target = finite_mask & not_touched & not_fast

        # UP bounce -> nearest MA strictly above spot + 0.25 * atr
        up_dists = np.where(
            eligible_target & (ma_mat > (spot + 0.25 * eval_atr)[:, None]),
            (ma_mat - spot[:, None]) / eval_atr[:, None],
            np.inf,
        )
        up_t_idx = np.argmin(up_dists, axis=1)
        up_t_val = up_dists[row_idx, up_t_idx]

        # DOWN bounce -> nearest MA strictly below spot - 0.25 * atr
        dn_dists = np.where(
            eligible_target & (ma_mat < (spot - 0.25 * eval_atr)[:, None]),
            (spot[:, None] - ma_mat) / eval_atr[:, None],
            np.inf,
        )
        dn_t_idx = np.argmin(dn_dists, axis=1)
        dn_t_val = dn_dists[row_idx, dn_t_idx]

        has_up_t = (bounce_code == 1) & np.isfinite(up_t_val)
        has_dn_t = (bounce_code == -1) & np.isfinite(dn_t_val)
        target_idx = np.where(has_up_t, up_t_idx, np.where(has_dn_t, dn_t_idx, -1))
        target_dist = np.where(has_up_t, up_t_val, np.where(has_dn_t, dn_t_val, np.nan))

    return {
        "ma_names": ma_names,
        "cand_names": cand_names,
        "spot": spot,
        "atr_1m": eval_atr,
        "ma_mat": ma_mat,
        "eval_mas": eval_mas,
        "trend_code": eval_trend,
        "ribbon_spread_atr": eval_ribbon,
        "cross_count_recent": eval_cross,
        "has_any_ma": has_any_ma,
        "nearest_idx": nearest_idx,
        "nearest_val": nearest_val,
        "nearest_dist_atr": nearest_dist_atr,
        "is_chop": is_chop,
        "chop_score": chop_score,
        "whipsaw_flag": whipsaw_flag,
        "comp_flag": comp_flag,
        "deadzone_flag": deadzone_flag,
        "low_range_flag": low_range_flag,
        "bounce_code": bounce_code,
        "bounce_strength": bounce_strength,
        "chosen_j": chosen_j,
        "touched_val": touched_val,
        "prior_excursion_atr": prior_exc_out,
        "rejection_score": rej_out,
        "target_idx": target_idx,
        "target_dist_atr": target_dist,
        "invalidation_breach_atr": inv_breach,
    }


def _trend_str(code: int) -> TrendRegime:
    if code > 0:
        return "up"
    if code < 0:
        return "down"
    return "neutral"


def _chop_reasons_tuple(
    whipsaw: bool, comp: bool, deadzone: bool, low_range: bool
) -> tuple[str, ...]:
    reasons: list[str] = []
    if whipsaw:
        reasons.append("ma_whipsaw")
    if comp:
        reasons.append("ribbon_compressed")
    if deadzone:
        reasons.append("ma_deadzone_hug")
    if low_range:
        reasons.append("low_swing_range")
    return tuple(reasons)


def compute_ma_snapshot(
    bars_1m: pd.DataFrame,
    *,
    spot_now: float | None = None,
    slope_5s: float = 0.0,
    ret3_bps: float = 0.0,
    horizon_min: int = 15,
    config: MASystemConfig | None = None,
    last_row_is_live: bool = True,
) -> MASnapshot:
    """Compute a strictly causal multi-scale MA snapshot for the latest bar / live tick.

    When ``last_row_is_live=True`` (matching ``MarketFeedState.build_live_pair_frames``),
    all 1m EMAs, ATR, and higher-timeframe closed-bar MAs are computed exclusively from
    completed bars ``bars_1m.iloc[:-1]``, while ``bars_1m.iloc[-1]`` (and ``spot_now``)
    is tested for live touch, rejection, and bounce against those strictly causal levels.
    """
    cfg = config if config is not None else MASystemConfig.for_horizon(horizon_min)
    if bars_1m is None or len(bars_1m) == 0:
        sp = float(spot_now) if (spot_now is not None and math.isfinite(float(spot_now))) else 0.0
        return _empty_snapshot(sp, cfg)

    res = _compute_causal_core(
        bars_1m,
        cfg,
        last_row_is_live=last_row_is_live,
        tail_only=True,
        spot_now=spot_now,
        slope_5s=slope_5s,
        ret3_bps=ret3_bps,
    )

    ma_names: tuple[str, ...] = res["ma_names"]
    cand_names: tuple[str, ...] = res["cand_names"]
    ma_levels: dict[str, float] = {}
    for j, name in enumerate(ma_names):
        val = float(res["ma_mat"][0, j])
        if math.isfinite(val):
            ma_levels[name] = val

    has_any = bool(res["has_any_ma"][0])
    nearest_name = ma_names[int(res["nearest_idx"][0])] if has_any else None
    nearest_val = float(res["nearest_val"][0]) if has_any else None

    b_code = int(res["bounce_code"][0])
    bounce_side: BounceSide | None = "UP" if b_code > 0 else ("DOWN" if b_code < 0 else None)
    bounce_kind: BounceKind | None = (
        "support_pullback"
        if b_code > 0
        else ("resistance_touch" if b_code < 0 else None)
    )
    touched_name = cand_names[int(res["chosen_j"][0])] if b_code != 0 else None
    touched_val = float(res["touched_val"][0]) if b_code != 0 else None

    t_idx = int(res["target_idx"][0])
    target_name = ma_names[t_idx] if t_idx >= 0 else None
    target_dist = (
        float(res["target_dist_atr"][0])
        if (t_idx >= 0 and math.isfinite(float(res["target_dist_atr"][0])))
        else None
    )

    clean_spot = _clean_float(res["spot"][0])
    return MASnapshot(
        spot=clean_spot,
        atr_1m=_clean_float(res["atr_1m"][0], max(clean_spot * cfg.min_atr_rel, 1e-9)),
        ma_levels=ma_levels,
        trend_regime=_trend_str(int(res["trend_code"][0])),
        ribbon_spread_atr=_clean_float(res["ribbon_spread_atr"][0]),
        cross_count_recent=int(res["cross_count_recent"][0]),
        nearest_ma_name=nearest_name,
        nearest_ma_value=nearest_val,
        nearest_ma_dist_atr=_clean_float(res["nearest_dist_atr"][0]),
        is_chop=bool(res["is_chop"][0]),
        chop_score=_clean_float(res["chop_score"][0]),
        chop_reasons=_chop_reasons_tuple(
            bool(res["whipsaw_flag"][0]),
            bool(res["comp_flag"][0]),
            bool(res["deadzone_flag"][0]),
            bool(res["low_range_flag"][0]),
        ),
        bounce_side=bounce_side,
        bounce_kind=bounce_kind,
        bounce_strength=_clean_float(res["bounce_strength"][0]),
        touched_ma_name=touched_name,
        touched_ma_value=touched_val,
        prior_excursion_atr=_clean_float(res["prior_excursion_atr"][0]),
        rejection_score=_clean_float(res["rejection_score"][0]),
        target_ma_name=target_name,
        target_dist_atr=target_dist,
        invalidation_breach_atr=_clean_float(res["invalidation_breach_atr"][0]),
    )


def compute_ma_series(
    bars_1m: pd.DataFrame,
    *,
    horizon_min: int = 15,
    config: MASystemConfig | None = None,
    last_row_is_live: bool = False,
) -> pd.DataFrame:
    """Vectorized strictly causal historical MA computation over a 1m DataFrame.

    Guarantees exact numerical parity with ``compute_ma_snapshot`` evaluated bar-by-bar
    using the same ``last_row_is_live`` setting.
    """
    cfg = config if config is not None else MASystemConfig.for_horizon(horizon_min)
    ma_names = cfg.all_ma_names()
    if bars_1m is None or len(bars_1m) == 0:
        cols = [
            "spot",
            "atr_1m",
            *ma_names,
            "trend_regime",
            "ribbon_spread_atr",
            "cross_count_recent",
            "nearest_ma_name",
            "nearest_ma_value",
            "nearest_ma_dist_atr",
            "is_chop",
            "chop_score",
            "chop_reasons",
            "bounce_side",
            "bounce_kind",
            "bounce_strength",
            "touched_ma_name",
            "touched_ma_value",
            "prior_excursion_atr",
            "rejection_score",
            "target_ma_name",
            "target_dist_atr",
            "invalidation_breach_atr",
        ]
        return pd.DataFrame(columns=cols, index=None if bars_1m is None else bars_1m.index)

    res = _compute_causal_core(
        bars_1m,
        cfg,
        last_row_is_live=last_row_is_live,
        tail_only=False,
    )
    n = len(bars_1m)
    cand_names: tuple[str, ...] = res["cand_names"]

    data: dict[str, Any] = {
        "spot": res["spot"],
        "atr_1m": res["atr_1m"],
    }
    for j, name in enumerate(ma_names):
        data[name] = res["ma_mat"][:, j]

    trend_code = res["trend_code"]
    data["trend_regime"] = np.where(
        trend_code > 0, "up", np.where(trend_code < 0, "down", "neutral")
    )
    data["ribbon_spread_atr"] = res["ribbon_spread_atr"]
    data["cross_count_recent"] = res["cross_count_recent"]

    has_any = res["has_any_ma"]
    n_idx = res["nearest_idx"]
    data["nearest_ma_name"] = [ma_names[int(n_idx[i])] if has_any[i] else None for i in range(n)]
    data["nearest_ma_value"] = res["nearest_val"]
    data["nearest_ma_dist_atr"] = res["nearest_dist_atr"]

    data["is_chop"] = res["is_chop"]
    data["chop_score"] = res["chop_score"]
    wf = res["whipsaw_flag"]
    cf = res["comp_flag"]
    df_ = res["deadzone_flag"]
    lf = res["low_range_flag"]
    data["chop_reasons"] = [
        _chop_reasons_tuple(bool(wf[i]), bool(cf[i]), bool(df_[i]), bool(lf[i])) for i in range(n)
    ]

    b_code = res["bounce_code"]
    chosen_j = res["chosen_j"]
    data["bounce_side"] = [
        "UP" if b_code[i] > 0 else ("DOWN" if b_code[i] < 0 else None) for i in range(n)
    ]
    data["bounce_kind"] = [
        "support_pullback"
        if b_code[i] > 0
        else ("resistance_touch" if b_code[i] < 0 else None)
        for i in range(n)
    ]
    data["bounce_strength"] = res["bounce_strength"]
    data["touched_ma_name"] = [
        cand_names[int(chosen_j[i])] if b_code[i] != 0 else None for i in range(n)
    ]
    data["touched_ma_value"] = res["touched_val"]
    data["prior_excursion_atr"] = res["prior_excursion_atr"]
    data["rejection_score"] = res["rejection_score"]

    t_idx = res["target_idx"]
    data["target_ma_name"] = [ma_names[int(t_idx[i])] if t_idx[i] >= 0 else None for i in range(n)]
    data["target_dist_atr"] = res["target_dist_atr"]
    data["invalidation_breach_atr"] = res["invalidation_breach_atr"]

    return pd.DataFrame(data, index=bars_1m.index)


def compute_invalidation_breach_atr(
    snapshot: MASnapshot,
    side: BounceSide,
    entry_ma_value: float,
) -> float:
    """Signed breach distance (in 1m ATR units, >= 0) through a held bounce MA."""
    if not (
        math.isfinite(snapshot.spot)
        and math.isfinite(snapshot.atr_1m)
        and snapshot.atr_1m > 0.0
        and math.isfinite(entry_ma_value)
    ):
        return 0.0
    if side == "UP":
        return max(0.0, (entry_ma_value - snapshot.spot) / snapshot.atr_1m)
    return max(0.0, (snapshot.spot - entry_ma_value) / snapshot.atr_1m)


def _near_opposing_ma(
    snapshot: MASnapshot,
    side: BounceSide,
    entry_ma_value: float | None,
    cfg: MASystemConfig,
) -> bool:
    """Return True if spot has reached an overhead resistance (UP) or floor support (DOWN) MA."""
    if not (
        math.isfinite(snapshot.spot)
        and math.isfinite(snapshot.atr_1m)
        and snapshot.atr_1m > 0.0
    ):
        return False
    fast_name = f"ema{cfg.ema_fast}_1m"
    atr = snapshot.atr_1m
    for name, val in snapshot.ma_levels.items():
        if name == fast_name or not math.isfinite(val):
            continue
        if entry_ma_value is not None and math.isfinite(entry_ma_value):
            if side == "UP" and val <= entry_ma_value + 0.35 * atr:
                continue
            if side == "DOWN" and val >= entry_ma_value - 0.35 * atr:
                continue
        if side == "UP":
            dist_atr = (val - snapshot.spot) / atr
            if -0.25 <= dist_atr <= cfg.exit_opposing_ma_dist_atr:
                return True
        else:
            dist_atr = (snapshot.spot - val) / atr
            if -0.25 <= dist_atr <= cfg.exit_opposing_ma_dist_atr:
                return True
    return False


def evaluate_ma_swing_exit(
    snapshot: MASnapshot,
    *,
    side: BounceSide,
    horizon_min: int,
    held_s: float,
    secs_left: float,
    cost_px: float,
    net_bid: float,
    peak_net_bid: float | None = None,
    entry_ma_value: float | None = None,
    side_d_slp: float = 0.0,
    config: MASystemConfig | None = None,
) -> str | None:
    """Evaluate early swing take-profit, trailing profit lock, and MA-break invalidation SL.

    Returns one of:
      - ``"ma_swing_tp"``: reached target net_bid profit gain
      - ``"ma_trailing_tp"``: trailing profit pullback lock after arming peak gain
      - ``"ma_opposing_tp"``: in profit while tagging opposing MA or stalling momentum
      - ``"ma_break_sl"``: spot broke cleanly through the bounce MA (thesis invalidated)
      - ``None``: keep holding
    """
    if not (
        math.isfinite(cost_px)
        and math.isfinite(net_bid)
        and math.isfinite(held_s)
        and math.isfinite(secs_left)
    ):
        return None
    if side not in ("UP", "DOWN"):
        raise ValueError(f"invalid side: {side!r}")

    cfg = config if config is not None else MASystemConfig.for_horizon(horizon_min)
    profit = net_bid - cost_px

    # 1. Early Swing Take-Profit (hard target gain)
    if held_s >= cfg.exit_tp_min_hold_s and profit >= cfg.exit_tp_target_gain:
        return "ma_swing_tp"

    # 2. Trailing Profit Pullback Lock
    if (
        held_s >= cfg.exit_tp_min_hold_s
        and peak_net_bid is not None
        and math.isfinite(peak_net_bid)
    ):
        peak_profit = peak_net_bid - cost_px
        drawdown = peak_net_bid - net_bid
        if (
            peak_profit >= cfg.exit_trailing_arm_gain
            and profit >= cfg.exit_trailing_min_profit
            and drawdown >= cfg.exit_trailing_drawdown
        ):
            return "ma_trailing_tp"

    # 3. Opposing MA Touch or Momentum Stall while in profit
    if held_s >= cfg.exit_tp_min_hold_s and profit >= cfg.exit_opposing_ma_min_gain:
        stalled = math.isfinite(side_d_slp) and side_d_slp <= cfg.exit_stall_slope_5s
        if stalled or _near_opposing_ma(snapshot, side, entry_ma_value, cfg):
            return "ma_opposing_tp"

    # 4. MA-Break Invalidation Stop-Loss (disabled when invalidation_break_atr is None)
    if (
        cfg.invalidation_break_atr is not None
        and entry_ma_value is not None
        and math.isfinite(entry_ma_value)
        and held_s >= cfg.exit_sl_min_hold_s
        and secs_left >= cfg.exit_sl_min_secs_left
        and net_bid >= cfg.exit_sl_min_bid
        and net_bid < (cost_px + 0.01)
    ):
        breach_atr = compute_invalidation_breach_atr(snapshot, side, entry_ma_value)
        if breach_atr >= cfg.invalidation_break_atr:
            return "ma_break_sl"

    return None


check_ma_exit_signal = evaluate_ma_swing_exit

__all__ = [
    "BounceKind",
    "BounceSide",
    "DEFAULT_5M_BOUNCE_ANCHORS",
    "DEFAULT_15M_BOUNCE_ANCHORS",
    "DEFAULT_HTF_MA_SPECS",
    "MASnapshot",
    "MASystemConfig",
    "MAType",
    "TrendRegime",
    "check_ma_exit_signal",
    "compute_invalidation_breach_atr",
    "compute_ma_series",
    "compute_ma_snapshot",
    "evaluate_ma_swing_exit",
]
