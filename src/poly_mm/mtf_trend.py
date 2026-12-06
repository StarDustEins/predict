"""Strictly causal Multi-Timeframe (1m/5m/15m/1h) Return, Trend, and Settlement-Timing Engine.

Production invariants:
- Pure Python stdlib + ``poly_mm.ma_regime`` only (ZERO I/O, ZERO numpy/pandas).
- 100% strictly causal: closed-bar EMA9/EMA21 and EMA slope use exclusively closed bars
  (``bar.close_ns <= now_ns``); forming-bar ticks update only live returns and rolling returns.
- O(1) intra-bar hot path: closed-bar EMA/slope/fallback summaries are cached per timeframe
  keyed by ``(closed_bar_count, last_closed_close_ns)`` so intra-bar ticks perform zero bar scans.
- Bounded probit trend-drift fair-probability adjustment that smoothly collapses to pure
  60s TWAP Binary Black-Scholes physics as ``tau_sec -> 0``.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

from poly_mm.ma_regime import (
    ALL_TIMEFRAMES,
    NS_PER_SEC,
    MultiTimeframeMAEngine,
    OHLCBar,
    Outcome,
    Timeframe,
)

_STD_NORMAL = NormalDist(0.0, 1.0)
_SQRT_3 = math.sqrt(3.0)
_SQRT_5 = math.sqrt(5.0)

_TF_MINUTES: dict[Timeframe, float] = {
    "1m": 1.0,
    "5m": 5.0,
    "15m": 15.0,
    "1h": 60.0,
}

_TF_VOL_SCALE: dict[Timeframe, float] = {
    tf: math.sqrt(mins) for tf, mins in _TF_MINUTES.items()
}

_MACRO_WEIGHTS: tuple[tuple[Timeframe, float], ...] = (
    ("15m", 0.50),
    ("1h", 0.35),
    ("5m", 0.15),
)

_NS_5M = 300 * NS_PER_SEC
_NS_15M = 900 * NS_PER_SEC
_NS_1H = 3_600 * NS_PER_SEC

_TREND_DIR_THRESHOLD = 0.15
_MACRO_DIR_THRESHOLD = 0.20
_CHOP_MACRO_THRESHOLD = 0.15
_CHOP_HTF_DIFF_THRESHOLD = 0.70
_MIN_VOL_1M_BPS = 5.0


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _pct_bps(cur: float, ref: float) -> float | None:
    if ref <= 0.0 or not (math.isfinite(cur) and math.isfinite(ref)):
        return None
    return ((cur - ref) / ref) * 10_000.0


def _compute_ema_and_prev(
    closes: Sequence[float],
    period: int,
    slope_lookback: int = 3,
) -> tuple[float | None, float | None]:
    """Compute SMA-seeded EMA on closed bar closes and the EMA ``slope_lookback`` bars earlier."""
    n = len(closes)
    if n < period or period < 1:
        return (None, None)

    ema = math.fsum(closes[:period]) / period
    alpha = 2.0 / (period + 1.0)
    hist: deque[float] = deque([ema], maxlen=slope_lookback + 1)
    for idx in range(period, n):
        ema += alpha * (closes[idx] - ema)
        hist.append(ema)

    cur = hist[-1]
    prev = hist[0] if len(hist) >= 2 else None
    return (cur, prev)


@dataclass(frozen=True, slots=True)
class TimeframeMetrics:
    """Strictly causal return and trend summary for a single timeframe."""

    tf: Timeframe
    closed_bar_count: int
    live_return_bps: float | None
    last_closed_return_bps: float | None
    rolling_return_bps: float | None
    ema_fast: float | None
    ema_slow: float | None
    ema_slope_bps: float | None
    trend_score: float
    trend_dir: int
    ready: bool
    ema_ready: bool = False


@dataclass(frozen=True, slots=True)
class SettlementTiming:
    """Window settlement timing, Chainlink TWAP lock-in progress, and HTF boundary alignment."""

    elapsed_sec: float
    tau_sec: float
    duration_sec: float
    progress: float
    twap_locked_frac: float
    in_twap_lock_zone: bool
    aligns_15m_close: bool
    aligns_1h_close: bool
    htf_boundary_label: str

    def to_dict(self) -> dict[str, Any]:
        """Compact JSON-serializable timing dictionary."""
        return {
            "elapsed_sec": round(self.elapsed_sec, 3),
            "tau_sec": round(self.tau_sec, 3),
            "duration_sec": round(self.duration_sec, 3),
            "progress": round(self.progress, 4),
            "twap_locked_frac": round(self.twap_locked_frac, 4),
            "in_twap_lock_zone": self.in_twap_lock_zone,
            "aligns_15m_close": self.aligns_15m_close,
            "aligns_1h_close": self.aligns_1h_close,
            "htf_boundary_label": self.htf_boundary_label,
        }


@dataclass(frozen=True, slots=True)
class MultiTimeframeTrendSnapshot:
    """Point-in-time strictly causal multi-timeframe return, alignment, and dip snapshot."""

    spot: float
    ts_ns: int
    warm: bool
    macro_ready: bool
    atr_1m_bps: float
    by_tf: dict[Timeframe, TimeframeMetrics]
    macro_score: float
    macro_dir: int
    micro_return_1m_bps: float
    micro_return_5m_bps: float
    alignment_score: float
    aligned_up_count: int
    aligned_down_count: int
    dip_side: Outcome | None
    dip_z_score: float
    is_chop: bool

    def to_dict(self) -> dict[str, Any]:
        """Compact telemetry dictionary for heartbeats and JSONL logs."""

        def _r(val: float | None, digits: int = 4) -> float | None:
            return round(val, digits) if val is not None else None

        return {
            "spot": round(self.spot, 2),
            "ts_ns": self.ts_ns,
            "warm": self.warm,
            "macro_ready": self.macro_ready,
            "atr_1m_bps": round(self.atr_1m_bps, 2),
            "macro_score": round(self.macro_score, 4),
            "macro_dir": self.macro_dir,
            "micro_return_1m_bps": round(self.micro_return_1m_bps, 2),
            "micro_return_5m_bps": round(self.micro_return_5m_bps, 2),
            "alignment_score": round(self.alignment_score, 4),
            "aligned_up_count": self.aligned_up_count,
            "aligned_down_count": self.aligned_down_count,
            "dip_side": self.dip_side,
            "dip_z_score": round(self.dip_z_score, 3),
            "is_chop": self.is_chop,
            "by_tf": {
                tf: {
                    "bars": m.closed_bar_count,
                    "live_ret_bps": _r(m.live_return_bps, 2),
                    "last_ret_bps": _r(m.last_closed_return_bps, 2),
                    "roll_ret_bps": _r(m.rolling_return_bps, 2),
                    "ema_fast": _r(m.ema_fast, 2),
                    "ema_slow": _r(m.ema_slow, 2),
                    "ema_slope_bps": _r(m.ema_slope_bps, 2),
                    "trend_score": round(m.trend_score, 4),
                    "trend_dir": m.trend_dir,
                    "ready": m.ready,
                    "ema_ready": m.ema_ready,
                }
                for tf, m in self.by_tf.items()
            },
        }


def evaluate_settlement_timing(
    ts_ns: int,
    window_start_ns: int,
    window_end_ns: int,
    *,
    twap_window_sec: float = 60.0,
) -> SettlementTiming:
    """Evaluate window progress, Chainlink TWAP lock-in fraction, and HTF close alignment."""
    duration_sec = max(0.0, (window_end_ns - window_start_ns) / NS_PER_SEC)
    elapsed_sec = (ts_ns - window_start_ns) / NS_PER_SEC
    tau_sec = max(0.0, (window_end_ns - ts_ns) / NS_PER_SEC)

    if duration_sec > 0.0:
        progress = _clamp(elapsed_sec / duration_sec, 0.0, 1.0)
    else:
        progress = 1.0 if ts_ns >= window_end_ns else 0.0

    if twap_window_sec <= 0.0 or tau_sec >= twap_window_sec:
        twap_locked_frac = 0.0
    else:
        twap_locked_frac = _clamp((twap_window_sec - tau_sec) / twap_window_sec, 0.0, 1.0)

    in_twap_lock_zone = twap_window_sec > 0.0 and 0.0 < tau_sec < twap_window_sec

    aligns_1h_close = window_end_ns > 0 and (window_end_ns % _NS_1H == 0)
    aligns_15m_close = window_end_ns > 0 and (window_end_ns % _NS_15M == 0)
    aligns_5m_close = window_end_ns > 0 and (window_end_ns % _NS_5M == 0)

    if aligns_1h_close:
        htf_boundary_label = "1h"
    elif aligns_15m_close:
        htf_boundary_label = "15m"
    elif aligns_5m_close:
        htf_boundary_label = "5m"
    else:
        htf_boundary_label = "other"

    return SettlementTiming(
        elapsed_sec=elapsed_sec,
        tau_sec=tau_sec,
        duration_sec=duration_sec,
        progress=progress,
        twap_locked_frac=twap_locked_frac,
        in_twap_lock_zone=in_twap_lock_zone,
        aligns_15m_close=aligns_15m_close,
        aligns_1h_close=aligns_1h_close,
        htf_boundary_label=htf_boundary_label,
    )


def trend_adjusted_fair_prob_up(
    base_p_up: float,
    macro_score: float,
    tau_sec: float,
    duration_sec: float,
    *,
    twap_window_sec: float = 60.0,
    drift_z_scale: float = 0.22,
    max_prob_shift: float = 0.05,
) -> float:
    """Apply bounded probit trend drift that collapses to pure TWAP-BS physics as ``tau -> 0``.

    Effective remaining variance time ``eff_tau`` matches ``poly_mm.pricing`` TWAP physics:
    - ``tau_sec >= twap_window_sec``: ``max(0.0, tau_sec - (2/3) * twap_window_sec)``
    - ``0 < tau_sec < twap_window_sec``: ``tau_sec**3 / (3 * twap_window_sec**2)``
    - ``tau_sec <= 0.0``: returns ``base_p_up`` unmodified.
    """
    if not math.isfinite(tau_sec) or tau_sec <= 0.0:
        return base_p_up
    if not math.isfinite(base_p_up):
        return 0.5

    p_in = _clamp(base_p_up, 0.001, 0.999)
    if (
        not math.isfinite(macro_score)
        or macro_score == 0.0
        or drift_z_scale <= 0.0
        or max_prob_shift <= 0.0
    ):
        return p_in

    if twap_window_sec <= 0.0:
        eff_tau = tau_sec
    elif tau_sec >= twap_window_sec:
        eff_tau = max(0.0, tau_sec - (2.0 / 3.0) * twap_window_sec)
    else:
        eff_tau = (tau_sec**3) / (3.0 * (twap_window_sec**2))

    if eff_tau <= 0.0:
        return p_in

    clamped_macro = _clamp(macro_score, -1.0, 1.0)
    denom_dur = max(duration_sec, 1.0) if math.isfinite(duration_sec) else 1.0
    delta_z = clamped_macro * drift_z_scale * math.sqrt(eff_tau / denom_dur)

    z_base = _STD_NORMAL.inv_cdf(p_in)
    p_raw = _STD_NORMAL.cdf(z_base + delta_z)

    lo = max(0.001, base_p_up - max_prob_shift)
    hi = min(0.999, base_p_up + max_prob_shift)
    if lo > hi:
        return p_in
    return _clamp(p_raw, lo, hi)


@dataclass(frozen=True, slots=True)
class _ClosedTFCache:
    """Cached closed-bar derived metrics for one timeframe (recomputed only on bar close)."""

    cache_key: tuple[int, int]
    closed_bar_count: int
    last_closed_close: float | None
    last_closed_return_bps: float | None
    rolling_ref_close: float | None
    ema_fast: float | None
    ema_slow: float | None
    ema_ready: bool
    ema_slope_bps: float | None
    fallback_drift_bps: float | None
    fallback_window_bars: int
    ready: bool


class MultiTimeframeTrendEngine:
    """Strictly causal, O(1) intra-bar Multi-Timeframe (1m/5m/15m/1h) trend & dip engine."""

    def __init__(
        self,
        ma_engine: MultiTimeframeMAEngine | None = None,
        *,
        tf_weights: tuple[float, float, float, float] = (0.10, 0.20, 0.35, 0.35),
        ema_fast_period: int = 9,
        ema_slow_period: int = 21,
        min_ready_bars: int = 5,
    ) -> None:
        if len(tf_weights) != 4:
            msg = f"tf_weights must have 4 elements (1m, 5m, 15m, 1h), got {len(tf_weights)}"
            raise ValueError(msg)
        if any(not math.isfinite(w) or w < 0.0 for w in tf_weights):
            msg = f"tf_weights must be finite and non-negative, got {tf_weights!r}"
            raise ValueError(msg)
        if ema_fast_period < 2 or ema_slow_period <= ema_fast_period:
            msg = (
                "Require 2 <= ema_fast_period < ema_slow_period, "
                f"got fast={ema_fast_period}, slow={ema_slow_period}"
            )
            raise ValueError(msg)
        if min_ready_bars < 2:
            msg = f"min_ready_bars must be >= 2, got {min_ready_bars}"
            raise ValueError(msg)

        self._ma_engine = ma_engine if ma_engine is not None else MultiTimeframeMAEngine()
        self._has_latest_closed = hasattr(self._ma_engine, "latest_closed_bar")
        self._tf_weights: dict[Timeframe, float] = {
            "1m": float(tf_weights[0]),
            "5m": float(tf_weights[1]),
            "15m": float(tf_weights[2]),
            "1h": float(tf_weights[3]),
        }
        self._ema_fast_period = int(ema_fast_period)
        self._ema_slow_period = int(ema_slow_period)
        self._min_ready_bars = int(min_ready_bars)
        self._tf_cache: dict[Timeframe, _ClosedTFCache] = {}
        self._recompute_counts: dict[Timeframe, int] = {tf: 0 for tf in ALL_TIMEFRAMES}

    @property
    def ma_engine(self) -> MultiTimeframeMAEngine:
        """Underlying ``MultiTimeframeMAEngine`` instance."""
        return self._ma_engine

    def on_spot_tick(self, price: float, ts_ns: int) -> bool:
        """Forward one spot tick to the underlying MA engine."""
        return self._ma_engine.on_spot_tick(price, ts_ns)

    def clear_cache(self) -> None:
        """Clear cached closed-bar EMA/slope summaries."""
        self._tf_cache.clear()

    def _latest_closed(self, tf: Timeframe) -> OHLCBar | None:
        if self._has_latest_closed:
            return self._ma_engine.latest_closed_bar(tf)
        bars = self._ma_engine.closed_bars(tf)
        return bars[-1] if bars else None

    def _cache_key_for_tf(self, tf: Timeframe) -> tuple[int, int]:
        count = self._ma_engine.closed_bar_count(tf)
        if count == 0:
            return (0, 0)
        latest = self._latest_closed(tf)
        return (count, latest.close_ns if latest is not None else 0)

    def _get_or_compute_closed_cache(self, tf: Timeframe) -> _ClosedTFCache:
        key = self._cache_key_for_tf(tf)
        cached = self._tf_cache.get(tf)
        if cached is not None and cached.cache_key == key:
            return cached

        bars: tuple[OHLCBar, ...] = self._ma_engine.closed_bars(tf)
        n = len(bars)
        if n == 0:
            entry = _ClosedTFCache(
                cache_key=key,
                closed_bar_count=0,
                last_closed_close=None,
                last_closed_return_bps=None,
                rolling_ref_close=None,
                ema_fast=None,
                ema_slow=None,
                ema_ready=False,
                ema_slope_bps=None,
                fallback_drift_bps=None,
                fallback_window_bars=0,
                ready=False,
            )
            self._tf_cache[tf] = entry
            self._recompute_counts[tf] += 1
            return entry

        last_bar = bars[-1]
        last_closed_return_bps = _pct_bps(last_bar.close, last_bar.open)
        rolling_ref_close = bars[-min(n, 3)].close

        closes = [b.close for b in bars]
        ema_fast, ema_fast_prev = _compute_ema_and_prev(
            closes, self._ema_fast_period, slope_lookback=3
        )
        ema_slow, _ = _compute_ema_and_prev(closes, self._ema_slow_period, slope_lookback=1)
        ema_ready = ema_fast is not None and ema_slow is not None
        ema_slope_bps = (
            _pct_bps(ema_fast, ema_fast_prev)
            if (ema_fast is not None and ema_fast_prev is not None)
            else None
        )

        # Lightweight closed-bar drift over up to last 10 bars for graceful 5..20 bar warmup
        ready = n >= self._min_ready_bars
        fallback_drift_bps: float | None = None
        fallback_window_bars = 0
        if ready and not ema_ready:
            start_idx = max(0, n - 10)
            fallback_window_bars = (n - 1) - start_idx
            if fallback_window_bars >= 1:
                fallback_drift_bps = _pct_bps(closes[-1], closes[start_idx])

        entry = _ClosedTFCache(
            cache_key=key,
            closed_bar_count=n,
            last_closed_close=last_bar.close,
            last_closed_return_bps=last_closed_return_bps,
            rolling_ref_close=rolling_ref_close,
            ema_fast=ema_fast,
            ema_slow=ema_slow,
            ema_ready=ema_ready,
            ema_slope_bps=ema_slope_bps,
            fallback_drift_bps=fallback_drift_bps,
            fallback_window_bars=fallback_window_bars,
            ready=ready,
        )
        self._tf_cache[tf] = entry
        self._recompute_counts[tf] += 1
        return entry

    def _compute_tf_metrics(
        self,
        tf: Timeframe,
        spot: float,
        vol_1m_bps: float,
    ) -> TimeframeMetrics:
        c = self._get_or_compute_closed_cache(tf)

        live_return_bps: float | None = None
        if spot > 0.0 and math.isfinite(spot):
            live = self._ma_engine.live_bar_ohlc(tf)
            if live is not None and live[2] > 0.0:
                live_return_bps = _pct_bps(spot, live[2])
            elif c.last_closed_close is not None and c.last_closed_close > 0.0:
                live_return_bps = _pct_bps(spot, c.last_closed_close)

        rolling_return_bps: float | None = None
        if (
            spot > 0.0
            and math.isfinite(spot)
            and c.rolling_ref_close is not None
            and c.rolling_ref_close > 0.0
        ):
            rolling_return_bps = _pct_bps(spot, c.rolling_ref_close)

        vol_tf = vol_1m_bps * _TF_VOL_SCALE[tf]
        roll_z = (
            rolling_return_bps / (vol_tf * _SQRT_3)
            if (rolling_return_bps is not None and vol_tf > 0.0)
            else 0.0
        )

        trend_score = 0.0
        if c.ready and vol_tf > 0.0:
            if c.ema_ready and c.ema_fast is not None and c.ema_slow is not None:
                spread_bps = _pct_bps(c.ema_fast, c.ema_slow) or 0.0
                spread_z = spread_bps / (1.5 * vol_tf)
                slope_z = (
                    c.ema_slope_bps / (vol_tf * _SQRT_3)
                    if c.ema_slope_bps is not None
                    else 0.0
                )
                raw = 0.50 * spread_z + 0.30 * slope_z + 0.20 * roll_z
                trend_score = _clamp(math.tanh(raw), -1.0, 1.0)
            else:
                drift_z = (
                    c.fallback_drift_bps / (vol_tf * math.sqrt(c.fallback_window_bars))
                    if (c.fallback_drift_bps is not None and c.fallback_window_bars > 0)
                    else 0.0
                )
                if c.ema_slope_bps is not None:
                    slope_z = c.ema_slope_bps / (vol_tf * _SQRT_3)
                    raw = 0.45 * drift_z + 0.35 * slope_z + 0.20 * roll_z
                else:
                    raw = 0.70 * drift_z + 0.30 * roll_z
                trend_score = _clamp(0.85 * math.tanh(raw), -1.0, 1.0)

        if trend_score >= _TREND_DIR_THRESHOLD:
            trend_dir = 1
        elif trend_score <= -_TREND_DIR_THRESHOLD:
            trend_dir = -1
        else:
            trend_dir = 0

        return TimeframeMetrics(
            tf=tf,
            closed_bar_count=c.closed_bar_count,
            live_return_bps=live_return_bps,
            last_closed_return_bps=c.last_closed_return_bps,
            rolling_return_bps=rolling_return_bps,
            ema_fast=c.ema_fast,
            ema_slow=c.ema_slow,
            ema_slope_bps=c.ema_slope_bps,
            trend_score=trend_score,
            trend_dir=trend_dir,
            ready=c.ready,
            ema_ready=c.ema_ready,
        )

    def snapshot(
        self,
        spot: float | None = None,
        ts_ns: int | None = None,
        sigma_1m_bps: float | None = None,
    ) -> MultiTimeframeTrendSnapshot:
        """Build a strictly causal O(1) intra-bar ``MultiTimeframeTrendSnapshot``."""
        eff_spot = spot if (spot is not None and math.isfinite(spot) and spot > 0.0) else 0.0
        if eff_spot <= 0.0:
            live_1m = self._ma_engine.live_bar_ohlc("1m")
            if live_1m is not None and live_1m[5] > 0.0:
                eff_spot = live_1m[5]
            else:
                latest_1m = self._latest_closed("1m")
                if latest_1m is not None and latest_1m.close > 0.0:
                    eff_spot = latest_1m.close

        eff_ts_ns = ts_ns if ts_ns is not None else 0
        if eff_ts_ns <= 0:
            live_1m = self._ma_engine.live_bar_ohlc("1m")
            if live_1m is not None:
                eff_ts_ns = live_1m[0]
            else:
                latest_1m = self._latest_closed("1m")
                if latest_1m is not None:
                    eff_ts_ns = latest_1m.close_ns

        _, atr_1m_bps, _ = self._ma_engine.atr_1m_metrics(eff_spot)
        sigma_eff = (
            sigma_1m_bps
            if (sigma_1m_bps is not None and math.isfinite(sigma_1m_bps) and sigma_1m_bps > 0.0)
            else 0.0
        )
        vol_1m_bps = max(sigma_eff, atr_1m_bps, _MIN_VOL_1M_BPS)

        by_tf: dict[Timeframe, TimeframeMetrics] = {
            tf: self._compute_tf_metrics(tf, eff_spot, vol_1m_bps) for tf in ALL_TIMEFRAMES
        }

        warm = by_tf["1m"].ready and by_tf["5m"].ready
        macro_ready = by_tf["15m"].ready or by_tf["1h"].ready

        # Macro score: 15m (0.50), 1h (0.35), 5m confirmation (0.15), gated on macro_ready
        macro_score = 0.0
        if macro_ready:
            macro_num = 0.0
            macro_den = 0.0
            for tf, w in _MACRO_WEIGHTS:
                m = by_tf[tf]
                if m.ready:
                    macro_num += w * m.trend_score
                    macro_den += w
            if macro_den > 0.0:
                macro_score = _clamp(macro_num / macro_den, -1.0, 1.0)

        if macro_score >= _MACRO_DIR_THRESHOLD:
            macro_dir = 1
        elif macro_score <= -_MACRO_DIR_THRESHOLD:
            macro_dir = -1
        else:
            macro_dir = 0

        # Alignment score across 1m/5m/15m/1h using configurable weights, renormalized over ready
        align_num = 0.0
        align_den = 0.0
        for tf in ALL_TIMEFRAMES:
            m = by_tf[tf]
            w = self._tf_weights[tf]
            if m.ready and w > 0.0:
                align_num += w * m.trend_score
                align_den += w
        alignment_score = _clamp(align_num / align_den, -1.0, 1.0) if align_den > 0.0 else 0.0

        aligned_up_count = sum(1 for m in by_tf.values() if m.trend_dir == 1)
        aligned_down_count = sum(1 for m in by_tf.values() if m.trend_dir == -1)

        micro_ret_1m = by_tf["1m"].live_return_bps
        micro_ret_5m = by_tf["5m"].live_return_bps
        micro_return_1m_bps = micro_ret_1m if micro_ret_1m is not None else 0.0
        micro_return_5m_bps = micro_ret_5m if micro_ret_5m is not None else 0.0

        # Dip detection against macro direction
        dip_side: Outcome | None = None
        dip_z_score = 0.0
        vol_5m_bps = vol_1m_bps * _SQRT_5
        if macro_dir == 1:
            if micro_return_1m_bps < 0.0 or micro_return_5m_bps < 0.0:
                dip_side = "Up"
                dip_z_score = max(
                    0.0,
                    -micro_return_1m_bps / vol_1m_bps,
                    -micro_return_5m_bps / vol_5m_bps,
                )
        elif macro_dir == -1:
            if micro_return_1m_bps > 0.0 or micro_return_5m_bps > 0.0:
                dip_side = "Down"
                dip_z_score = max(
                    0.0,
                    micro_return_1m_bps / vol_1m_bps,
                    micro_return_5m_bps / vol_5m_bps,
                )

        m15 = by_tf["15m"]
        m1h = by_tf["1h"]
        htf_disagree = (
            m15.ready
            and m1h.ready
            and (m15.trend_score * m1h.trend_score < 0.0)
            and (abs(m15.trend_score - m1h.trend_score) > _CHOP_HTF_DIFF_THRESHOLD)
        )
        is_chop = abs(macro_score) < _CHOP_MACRO_THRESHOLD or htf_disagree

        return MultiTimeframeTrendSnapshot(
            spot=eff_spot,
            ts_ns=eff_ts_ns,
            warm=warm,
            macro_ready=macro_ready,
            atr_1m_bps=atr_1m_bps,
            by_tf=by_tf,
            macro_score=macro_score,
            macro_dir=macro_dir,
            micro_return_1m_bps=micro_return_1m_bps,
            micro_return_5m_bps=micro_return_5m_bps,
            alignment_score=alignment_score,
            aligned_up_count=aligned_up_count,
            aligned_down_count=aligned_down_count,
            dip_side=dip_side,
            dip_z_score=dip_z_score,
            is_chop=is_chop,
        )


__all__ = [
    "MultiTimeframeTrendEngine",
    "MultiTimeframeTrendSnapshot",
    "SettlementTiming",
    "TimeframeMetrics",
    "evaluate_settlement_timing",
    "trend_adjusted_fair_prob_up",
]
