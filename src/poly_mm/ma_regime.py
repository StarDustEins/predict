"""Strictly causal, zero-IO multi-timeframe Moving Average regime & ATR14 engine.

Production invariants:
- Pure Python stdlib + ``poly_mm.config`` only (zero numpy/pandas, zero IO).
- 100% strictly causal: all SMAs, EMAs, Wilder ATR14, wall levels, stretch, and
  chop metrics use exclusively closed bars (``bar.close_ns <= now_ns``).
- Bounded memory (< 0.5 MiB): ``deque(maxlen=max_bars)`` per timeframe.
- O(1) hot path on intra-bar ticks (zero allocations, idempotent duplicate ticks).
"""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import islice
from typing import Any, Literal, cast

from poly_mm.config import StrategyParams

Outcome = Literal["Up", "Down"]
Timeframe = Literal["1m", "5m", "15m", "1h"]
MAKind = Literal["sma", "ema"]

NS_PER_MS = 1_000_000
NS_PER_SEC = 1_000_000_000

ALL_TIMEFRAMES: tuple[Timeframe, ...] = ("1m", "5m", "15m", "1h")

TF_DURATION_NS: dict[Timeframe, int] = {
    "1m": 60 * NS_PER_SEC,
    "5m": 300 * NS_PER_SEC,
    "15m": 900 * NS_PER_SEC,
    "1h": 3_600 * NS_PER_SEC,
}

# Deterministic tie-break priority when two walls share identical price (higher TF wins)
TF_PRIORITY: dict[Timeframe, int] = {
    "1h": 0,
    "15m": 1,
    "5m": 2,
    "1m": 3,
}

_MA_SPEC_RE = re.compile(r"^(1m|5m|15m|1h)_(sma|ema)(\d+)$")
_SMA_RECOMPUTE_INTERVAL = 500


@dataclass(frozen=True, slots=True)
class OHLCBar:
    """Immutable closed OHLC bar covering half-open ``[open_ns, close_ns)``."""

    open_ns: int
    close_ns: int
    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True, slots=True)
class MASpec:
    """Declarative specification for one Moving Average series."""

    tf: Timeframe
    kind: MAKind
    period: int
    is_wall: bool = True

    @property
    def label(self) -> str:
        prefix = "MA" if self.kind == "sma" else "EMA"
        return f"{self.tf}_{prefix}{self.period}"


def parse_ma_spec(
    spec: str,
    *,
    is_wall: bool = True,
    max_period: int | None = None,
) -> MASpec:
    """Parse ``<tf>_<sma|ema><period>`` (e.g. ``5m_ema50``, ``15m_sma220``) into ``MASpec``."""
    match = _MA_SPEC_RE.fullmatch(spec)
    if match is None:
        msg = f"Invalid MA spec {spec!r}: expected '<1m|5m|15m|1h>_<sma|ema><period>'"
        raise ValueError(msg)
    tf = cast(Timeframe, match.group(1))
    kind = cast(MAKind, match.group(2))
    period = int(match.group(3))
    if period < 2:
        msg = f"MA period must be >= 2, got {period} in {spec!r}"
        raise ValueError(msg)
    if max_period is not None and period > max_period:
        msg = f"MA period {period} exceeds max_period ({max_period}) in {spec!r}"
        raise ValueError(msg)
    return MASpec(tf=tf, kind=kind, period=period, is_wall=is_wall)


@dataclass(frozen=True, slots=True)
class MADecision:
    """Structured BUILD/ADD entry gating and pricing adjustment decision."""

    allow: bool
    block_reason: str | None = None
    overpay_adjust: float = 0.0
    cap_single_clip: bool = False
    summary: str = ""


@dataclass(frozen=True, slots=True)
class MARegimeSnapshot:
    """Strictly causal point-in-time MA regime, wall distance, stretch, and chop snapshot."""

    spot: float
    ts_ns: int
    warm: bool

    # Volatility unit (closed 1m Wilder ATR14 with safety floor)
    atr_1m: float
    atr_1m_bps: float
    atr_ready: bool

    # Nearest structural resistance (wall >= spot)
    nearest_resistance_atr: float | None
    nearest_resistance_bps: float | None
    nearest_resistance_label: str | None
    nearest_resistance_price: float | None
    resistance_confluence_count: int

    # Nearest structural support (wall <= spot)
    nearest_support_atr: float | None
    nearest_support_bps: float | None
    nearest_support_label: str | None
    nearest_support_price: float | None
    support_confluence_count: int

    # Signed MA5 overextension: (spot - MA5) / atr_1m
    ma5_1m_stretch_atr: float | None
    ma5_5m_stretch_atr: float | None

    # Closed-bar 15m MA chop / hugging regime diagnostics
    is_ma_chop: bool
    ribbon_width_atr: float | None
    anchor_dist_atr: float | None
    cross_count_15m: int
    range_15m_ratio: float | None

    # Warmup / coverage telemetry
    bars_by_tf: dict[str, int]
    ready_wall_count: int
    total_wall_count: int

    # ------------------------------------------------------------------
    # Directional Helpers (Symmetric Up / Down Mirror)
    # ------------------------------------------------------------------

    def opposing_wall(
        self,
        favorite: Outcome,
    ) -> tuple[float | None, float | None, str | None, int]:
        """Return ``(dist_atr, dist_bps, label, confluence_count)`` for wall AHEAD of favorite."""
        if favorite == "Up":
            return (
                self.nearest_resistance_atr,
                self.nearest_resistance_bps,
                self.nearest_resistance_label,
                self.resistance_confluence_count,
            )
        return (
            self.nearest_support_atr,
            self.nearest_support_bps,
            self.nearest_support_label,
            self.support_confluence_count,
        )

    def tailwind_wall(
        self,
        favorite: Outcome,
    ) -> tuple[float | None, float | None, str | None, int]:
        """Return ``(dist_atr, dist_bps, label, confluence_count)`` for support BEHIND favorite."""
        if favorite == "Up":
            return (
                self.nearest_support_atr,
                self.nearest_support_bps,
                self.nearest_support_label,
                self.support_confluence_count,
            )
        return (
            self.nearest_resistance_atr,
            self.nearest_resistance_bps,
            self.nearest_resistance_label,
            self.resistance_confluence_count,
        )

    def has_open_air(self, favorite: Outcome, min_atr: float) -> bool:
        """Return True when there is no opposing structural wall within ``min_atr``."""
        opp_atr, _, _, _ = self.opposing_wall(favorite)
        return opp_atr is None or opp_atr >= min_atr - 1e-9

    def evaluate_entry(
        self,
        favorite: Outcome,
        spot: float,
        has_inventory: bool,
        params: StrategyParams,
        *,
        sigma_1m_bps: float | None = None,
        p_fair: float | None = None,
    ) -> MADecision:
        """Deterministic BUILD/ADD gating and pricing adjustment.

        Never called on TP_LOCK, SOFT_SL, HARD_SL, or Merge paths.
        """
        if not params.ma_enabled:
            return MADecision(allow=True, summary="ma=off")
        if not self.warm or spot <= 0.0:
            return MADecision(
                allow=True,
                summary=f"ma=cold({self.bars_by_tf.get('1m', 0)})",
            )

        # 1. Optional MA Chop / Hugging Filter (disabled by default)
        if params.ma_chop_enabled and self.is_ma_chop:
            rib_s = f"{self.ribbon_width_atr:.2f}A" if self.ribbon_width_atr is not None else "n/a"
            rng_s = f"{self.range_15m_ratio:.2f}" if self.range_15m_ratio is not None else "n/a"
            return MADecision(
                allow=False,
                block_reason="ma_chop_hugging",
                summary=f"chop(rib={rib_s},x15={self.cross_count_15m},rng={rng_s})",
            )

        # 1b. Causal 1m MA Ribbon Cross-Pinch No-Trade Zone (opt-in; 0.0 = off)
        if (
            params.ma_cross_pinch_ribbon_atr > 0.0
            and params.ma_cross_pinch_anchor_atr > 0.0
            and self.ribbon_width_atr is not None
            and self.anchor_dist_atr is not None
            and self.ribbon_width_atr <= params.ma_cross_pinch_ribbon_atr + 1e-9
            and self.anchor_dist_atr <= params.ma_cross_pinch_anchor_atr + 1e-9
            and (p_fair is None or p_fair < params.ma_cross_pinch_max_fair_prob - 1e-9)
        ):
            return MADecision(
                allow=False,
                block_reason="ma_cross_pinch",
                summary=f"pinch(rib={self.ribbon_width_atr:.2f}A,anc={self.anchor_dist_atr:.2f}A)",
            )

        # 2. Opposing Structural Wall Guard (Resistance for Up, Support for Down)
        opp_atr, _, opp_label, opp_conf = self.opposing_wall(favorite)
        wall_block_reason = "ma_wall_resistance" if favorite == "Up" else "ma_wall_support"
        hard_block_atr = params.ma_wall_block_atr
        if (
            opp_conf >= params.ma_wall_confluence_min_count
            and params.ma_wall_confluence_block_atr > hard_block_atr
        ):
            hard_block_atr = params.ma_wall_confluence_block_atr

        in_caution = False
        overpay_adjust = 0.0
        cap_single_clip = False

        if opp_atr is not None:
            if hard_block_atr > 0.0 and opp_atr <= hard_block_atr + 1e-9:
                return MADecision(
                    allow=False,
                    block_reason=wall_block_reason,
                    summary=f"wall={opp_label}@{opp_atr:.2f}A(c={opp_conf})",
                )
            if params.ma_wall_caution_atr > 0.0 and opp_atr <= params.ma_wall_caution_atr + 1e-9:
                in_caution = True
                if params.ma_wall_caution_cap_single_clip:
                    cap_single_clip = True
                    if has_inventory:
                        return MADecision(
                            allow=False,
                            block_reason="ma_wall_cap_add",
                            cap_single_clip=True,
                            summary=f"cap_add={opp_label}@{opp_atr:.2f}A",
                        )
                if params.ma_caution_overpay_penalty > 0.0:
                    overpay_adjust = -params.ma_caution_overpay_penalty

        # 3. Vol-Gated MA5 Overextension / Stretch Guard (signed in favorite direction)
        stretch_vol_ok = (
            params.ma5_stretch_min_sigma_1m_bps <= 0.0
            or sigma_1m_bps is None
            or sigma_1m_bps >= params.ma5_stretch_min_sigma_1m_bps - 1e-9
        )
        if stretch_vol_ok:
            dir_sign = 1.0 if favorite == "Up" else -1.0
            if (
                params.ma5_1m_max_stretch_atr > 0.0
                and self.ma5_1m_stretch_atr is not None
                and dir_sign * self.ma5_1m_stretch_atr >= params.ma5_1m_max_stretch_atr - 1e-9
            ):
                return MADecision(
                    allow=False,
                    block_reason="ma5_overextended",
                    summary=f"stretch1m={self.ma5_1m_stretch_atr:+.2f}A",
                )
            if (
                params.ma5_5m_max_stretch_atr > 0.0
                and self.ma5_5m_stretch_atr is not None
                and dir_sign * self.ma5_5m_stretch_atr >= params.ma5_5m_max_stretch_atr - 1e-9
            ):
                return MADecision(
                    allow=False,
                    block_reason="ma5_overextended",
                    summary=f"stretch5m={self.ma5_5m_stretch_atr:+.2f}A",
                )

        # 3b. Counter-Trend Parabolic Stretch Guard (independent of lagging vol):
        # never short a parabolic bull breakout (st5 >= +X) or long a crash (st5 <= -X)
        if (
            params.ma5_5m_max_counter_trend_atr > 0.0
            and self.ma5_5m_stretch_atr is not None
        ):
            dir_sign = 1.0 if favorite == "Up" else -1.0
            if (
                (-dir_sign * self.ma5_5m_stretch_atr)
                >= params.ma5_5m_max_counter_trend_atr - 1e-9
            ):
                return MADecision(
                    allow=False,
                    block_reason="ma5_counter_trend",
                    summary=f"ct5m={self.ma5_5m_stretch_atr:+.2f}A",
                )

        # 4. Open-Air + Behind-Price Support-Bounce Tailwind Bonus
        if not in_caution and params.ma_tailwind_overpay_bonus > 0.0:
            if self.has_open_air(favorite, params.ma_open_air_atr):
                tw_atr, _, tw_label, _ = self.tailwind_wall(favorite)
                if tw_atr is not None and tw_atr <= params.ma_tailwind_support_atr + 1e-9:
                    overpay_adjust = params.ma_tailwind_overpay_bonus
                    return MADecision(
                        allow=True,
                        overpay_adjust=overpay_adjust,
                        cap_single_clip=False,
                        summary=f"tailwind={tw_label}@{tw_atr:.2f}A(+{overpay_adjust:.2f})",
                    )

        tag = (
            f"caution({opp_label}@{opp_atr:.2f}A)"
            if in_caution and opp_atr is not None and (overpay_adjust != 0.0 or cap_single_clip)
            else "ok"
        )
        return MADecision(
            allow=True,
            block_reason=None,
            overpay_adjust=overpay_adjust,
            cap_single_clip=cap_single_clip,
            summary=tag,
        )

    def format_heartbeat(self) -> str:
        """Compact single-line telemetry token for [LIVE]/[PAPER] heartbeats."""
        if not self.warm:
            return (
                f"ma=cold(1m={self.bars_by_tf.get('1m', 0)},"
                f"w={self.ready_wall_count}/{self.total_wall_count})"
            )
        res_s = (
            f"{self.nearest_resistance_atr:.2f}A({self.nearest_resistance_label})"
            if self.nearest_resistance_atr is not None
            else "open"
        )
        sup_s = (
            f"{self.nearest_support_atr:.2f}A({self.nearest_support_label})"
            if self.nearest_support_atr is not None
            else "open"
        )
        st5 = (
            self.ma5_5m_stretch_atr
            if self.ma5_5m_stretch_atr is not None
            else self.ma5_1m_stretch_atr
        )
        st5_s = f"{st5:+.2f}A" if st5 is not None else "n/a"
        return (
            f"ma=warm atr={self.atr_1m_bps:.1f}bp res={res_s} "
            f"sup={sup_s} st5={st5_s} chop={int(self.is_ma_chop)}"
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable dict for ``paper_status.json`` and ``get_metrics()``."""

        def _r(val: float | None, digits: int = 4) -> float | None:
            return round(val, digits) if val is not None else None

        return {
            "warm": self.warm,
            "spot": round(self.spot, 2),
            "ts_ns": self.ts_ns,
            "atr_1m": round(self.atr_1m, 4),
            "atr_1m_bps": round(self.atr_1m_bps, 2),
            "atr_ready": self.atr_ready,
            "nearest_resistance_atr": _r(self.nearest_resistance_atr, 3),
            "nearest_resistance_bps": _r(self.nearest_resistance_bps, 2),
            "nearest_resistance_label": self.nearest_resistance_label,
            "nearest_resistance_price": _r(self.nearest_resistance_price, 2),
            "resistance_confluence_count": self.resistance_confluence_count,
            "nearest_support_atr": _r(self.nearest_support_atr, 3),
            "nearest_support_bps": _r(self.nearest_support_bps, 2),
            "nearest_support_label": self.nearest_support_label,
            "nearest_support_price": _r(self.nearest_support_price, 2),
            "support_confluence_count": self.support_confluence_count,
            "ma5_1m_stretch_atr": _r(self.ma5_1m_stretch_atr, 3),
            "ma5_5m_stretch_atr": _r(self.ma5_5m_stretch_atr, 3),
            "is_ma_chop": self.is_ma_chop,
            "ribbon_width_atr": _r(self.ribbon_width_atr, 3),
            "anchor_dist_atr": _r(self.anchor_dist_atr, 3),
            "cross_count_15m": self.cross_count_15m,
            "range_15m_ratio": _r(self.range_15m_ratio, 3),
            "bars_by_tf": dict(self.bars_by_tf),
            "ready_wall_count": self.ready_wall_count,
            "total_wall_count": self.total_wall_count,
        }


# ----------------------------------------------------------------------
# Internal Incremental Accumulators (O(1) per bar close, zero-alloc ticks)
# ----------------------------------------------------------------------


class _LiveBar:
    __slots__ = ("open_ns", "close_ns", "open", "high", "low", "close")

    def __init__(
        self,
        open_ns: int,
        close_ns: int,
        open_px: float,
        high_px: float,
        low_px: float,
        close_px: float,
    ) -> None:
        self.open_ns = open_ns
        self.close_ns = close_ns
        self.open = open_px
        self.high = high_px
        self.low = low_px
        self.close = close_px

    def copy(self) -> _LiveBar:
        return _LiveBar(
            self.open_ns,
            self.close_ns,
            self.open,
            self.high,
            self.low,
            self.close,
        )


class _SMAState:
    __slots__ = ("period", "running_sum", "updates_since_recompute")

    def __init__(self, period: int) -> None:
        self.period = period
        self.running_sum = 0.0
        self.updates_since_recompute = 0

    def update_before_append(self, closed_bars: deque[OHLCBar], new_close: float) -> None:
        n = len(closed_bars)
        if n < self.period:
            self.running_sum += new_close
        else:
            self.running_sum += new_close - closed_bars[-self.period].close

    def maybe_recompute(self, closed_bars: deque[OHLCBar]) -> None:
        self.updates_since_recompute += 1
        n = len(closed_bars)
        if n >= self.period and self.updates_since_recompute >= _SMA_RECOMPUTE_INTERVAL:
            self.running_sum = math.fsum(
                b.close for b in islice(closed_bars, n - self.period, n)
            )
            self.updates_since_recompute = 0

    def value(self, closed_bars: deque[OHLCBar]) -> float | None:
        if len(closed_bars) < self.period:
            return None
        return self.running_sum / self.period

    def copy(self) -> _SMAState:
        out = _SMAState(self.period)
        out.running_sum = self.running_sum
        out.updates_since_recompute = self.updates_since_recompute
        return out


class _EMAState:
    __slots__ = ("period", "alpha", "count", "seed_sum", "val")

    def __init__(self, period: int) -> None:
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self.count = 0
        self.seed_sum = 0.0
        self.val: float | None = None

    def update(self, new_close: float) -> None:
        self.count += 1
        if self.count < self.period:
            self.seed_sum += new_close
        elif self.count == self.period:
            self.seed_sum += new_close
            self.val = self.seed_sum / self.period
        else:
            assert self.val is not None
            self.val += self.alpha * (new_close - self.val)

    @property
    def ready(self) -> bool:
        return self.val is not None

    def copy(self) -> _EMAState:
        out = _EMAState(self.period)
        out.count = self.count
        out.seed_sum = self.seed_sum
        out.val = self.val
        return out


class _ATRState:
    __slots__ = ("period", "count", "seed_sum", "val", "prev_close")

    def __init__(self, period: int = 14) -> None:
        self.period = period
        self.count = 0
        self.seed_sum = 0.0
        self.val: float | None = None
        self.prev_close: float | None = None

    def update(self, bar: OHLCBar) -> None:
        if self.prev_close is None:
            tr = bar.high - bar.low
        else:
            tr = max(
                bar.high - bar.low,
                abs(bar.high - self.prev_close),
                abs(bar.low - self.prev_close),
            )
        self.prev_close = bar.close
        self.count += 1
        if self.count < self.period:
            self.seed_sum += tr
        elif self.count == self.period:
            self.seed_sum += tr
            self.val = self.seed_sum / self.period
        else:
            assert self.val is not None
            self.val = ((self.period - 1) * self.val + tr) / self.period

    @property
    def ready(self) -> bool:
        return self.val is not None

    def copy(self) -> _ATRState:
        out = _ATRState(self.period)
        out.count = self.count
        out.seed_sum = self.seed_sum
        out.val = self.val
        out.prev_close = self.prev_close
        return out


class _TimeframeState:
    __slots__ = ("tf", "tf_ns", "max_bars", "closed_bars", "live_bar", "sma_states", "ema_states")

    def __init__(self, tf: Timeframe, max_bars: int) -> None:
        self.tf = tf
        self.tf_ns = TF_DURATION_NS[tf]
        self.max_bars = max_bars
        self.closed_bars: deque[OHLCBar] = deque(maxlen=max_bars)
        self.live_bar: _LiveBar | None = None
        self.sma_states: dict[int, _SMAState] = {}
        self.ema_states: dict[int, _EMAState] = {}

    def register(self, kind: MAKind, period: int) -> None:
        if kind == "sma":
            if period not in self.sma_states:
                self.sma_states[period] = _SMAState(period)
        else:
            if period not in self.ema_states:
                self.ema_states[period] = _EMAState(period)

    def get_value(self, kind: MAKind, period: int) -> float | None:
        if kind == "sma":
            st = self.sma_states.get(period)
            return st.value(self.closed_bars) if st is not None else None
        st_e = self.ema_states.get(period)
        return st_e.val if st_e is not None else None

    def push_closed_bar(self, bar: OHLCBar) -> None:
        for sma in self.sma_states.values():
            sma.update_before_append(self.closed_bars, bar.close)
        self.closed_bars.append(bar)
        for sma in self.sma_states.values():
            sma.maybe_recompute(self.closed_bars)
        for ema in self.ema_states.values():
            ema.update(bar.close)

    def copy(self) -> _TimeframeState:
        out = _TimeframeState(self.tf, self.max_bars)
        out.closed_bars = deque(self.closed_bars, maxlen=self.max_bars)
        out.live_bar = self.live_bar.copy() if self.live_bar is not None else None
        out.sma_states = {p: s.copy() for p, s in self.sma_states.items()}
        out.ema_states = {p: e.copy() for p, e in self.ema_states.items()}
        return out


# ----------------------------------------------------------------------
# Multi-Timeframe Strictly Causal MA Engine
# ----------------------------------------------------------------------


class MultiTimeframeMAEngine:
    """Strictly causal, bounded-memory multi-timeframe MA & Wilder ATR14 engine."""

    def __init__(
        self,
        *,
        specs: Sequence[MASpec] | None = None,
        max_bars: int = 300,
        atr_period: int = 14,
        min_warmup_1m_bars: int = 20,
        stretch_period: int = 5,
        stretch_kind: MAKind = "sma",
        chop_lookback_bars: int = 15,
        chop_ribbon_width_atr: float = 0.75,
        chop_anchor_dist_atr: float = 0.50,
        chop_min_crosses: int = 3,
        chop_max_range_ratio: float = 1.10,
        confluence_band_atr: float = 0.50,
        min_atr_rel: float = 1e-4,
    ) -> None:
        if specs is None:
            default_params = StrategyParams()
            parsed = [
                parse_ma_spec(s, is_wall=True, max_period=max_bars)
                for s in default_params.ma_wall_specs
            ]
        else:
            parsed = list(specs)

        # Deduplicate specs preserving order (if duplicate with is_wall=True, keep wall)
        dedup: dict[tuple[Timeframe, MAKind, int], MASpec] = {}
        for sp in parsed:
            key = (sp.tf, sp.kind, sp.period)
            if key not in dedup or sp.is_wall:
                dedup[key] = sp
        self._specs: tuple[MASpec, ...] = tuple(dedup.values())
        self._wall_specs: tuple[MASpec, ...] = tuple(sp for sp in self._specs if sp.is_wall)

        max_spec_period = max(
            [stretch_period, 50, *(sp.period for sp in self._specs)],
        )
        self._max_bars = max(int(max_bars), max_spec_period)
        self._atr_period = int(atr_period)
        self._min_warmup_1m_bars = int(min_warmup_1m_bars)
        self._stretch_period = int(stretch_period)
        self._stretch_kind: MAKind = stretch_kind
        self._chop_lookback_bars = int(chop_lookback_bars)
        self._chop_ribbon_width_atr = float(chop_ribbon_width_atr)
        self._chop_anchor_dist_atr = float(chop_anchor_dist_atr)
        self._chop_min_crosses = int(chop_min_crosses)
        self._chop_max_range_ratio = float(chop_max_range_ratio)
        self._confluence_band_atr = float(confluence_band_atr)
        self._min_atr_rel = float(min_atr_rel)

        self._init_runtime_state()

    def _init_runtime_state(self) -> None:
        self._tf_states: dict[Timeframe, _TimeframeState] = {
            tf: _TimeframeState(tf, self._max_bars) for tf in ALL_TIMEFRAMES
        }
        # Register all wall & explicit specs
        for sp in self._specs:
            self._tf_states[sp.tf].register(sp.kind, sp.period)
        # Always register stretch gauges on 1m & 5m (not walls unless explicitly in _wall_specs)
        self._tf_states["1m"].register(self._stretch_kind, self._stretch_period)
        self._tf_states["5m"].register(self._stretch_kind, self._stretch_period)
        # Always register 1m chop ribbon & anchor (1m_MA5, 1m_EMA20, 1m_EMA50)
        self._tf_states["1m"].register("sma", 5)
        self._tf_states["1m"].register("ema", 20)
        self._tf_states["1m"].register("ema", 50)

        self._atr_state = _ATRState(self._atr_period)
        # Ring buffer of (high, low, close, anchor_1m_ema20) on each closed 1m bar
        self._chop_ring: deque[tuple[float, float, float, float | None]] = deque(
            maxlen=self._chop_lookback_bars
        )

        self._last_ts_ns: int = 0
        self._last_price: float = 0.0

        # Cached closed-bar summaries (recomputed only when a bar closes)
        self._closed_wall_levels: list[tuple[MASpec, float]] = []
        self._cached_ma5_1m: float | None = None
        self._cached_ma5_5m: float | None = None
        self._cached_anchor_1m: float | None = None
        self._cached_ribbon_width_px: float | None = None
        self._cached_cross_count_15m: int = 0
        self._cached_range_15m_px: float | None = None

    @classmethod
    def from_params(cls, params: StrategyParams) -> MultiTimeframeMAEngine:
        """Build engine with specs and thresholds derived directly from ``StrategyParams``."""
        wall_specs = [
            parse_ma_spec(s, is_wall=True, max_period=params.ma_max_bars)
            for s in params.ma_wall_specs
        ]
        return cls(
            specs=wall_specs,
            max_bars=params.ma_max_bars,
            atr_period=params.ma_atr_period,
            min_warmup_1m_bars=params.ma_min_warmup_1m_bars,
            stretch_period=params.ma_stretch_period,
            stretch_kind=params.ma_stretch_kind,
            chop_lookback_bars=params.ma_chop_lookback_bars,
            chop_ribbon_width_atr=params.ma_chop_ribbon_width_atr,
            chop_anchor_dist_atr=params.ma_chop_anchor_dist_atr,
            chop_min_crosses=params.ma_chop_min_crosses,
            chop_max_range_ratio=params.ma_chop_max_range_ratio,
            confluence_band_atr=params.ma_wall_confluence_band_atr,
        )

    def reset(self) -> None:
        """Clear all bar history and incremental indicator accumulators."""
        self._init_runtime_state()

    def clone_seeded(self) -> MultiTimeframeMAEngine:
        """Deep-copy current seeded bar/accumulator state for isolated backtest runs."""
        clone = MultiTimeframeMAEngine(
            specs=self._specs,
            max_bars=self._max_bars,
            atr_period=self._atr_period,
            min_warmup_1m_bars=self._min_warmup_1m_bars,
            stretch_period=self._stretch_period,
            stretch_kind=self._stretch_kind,
            chop_lookback_bars=self._chop_lookback_bars,
            chop_ribbon_width_atr=self._chop_ribbon_width_atr,
            chop_anchor_dist_atr=self._chop_anchor_dist_atr,
            chop_min_crosses=self._chop_min_crosses,
            chop_max_range_ratio=self._chop_max_range_ratio,
            confluence_band_atr=self._confluence_band_atr,
            min_atr_rel=self._min_atr_rel,
        )
        clone._tf_states = {tf: st.copy() for tf, st in self._tf_states.items()}
        clone._atr_state = self._atr_state.copy()
        clone._chop_ring = deque(self._chop_ring, maxlen=self._chop_lookback_bars)
        clone._last_ts_ns = self._last_ts_ns
        clone._last_price = self._last_price
        clone._closed_wall_levels = list(self._closed_wall_levels)
        clone._cached_ma5_1m = self._cached_ma5_1m
        clone._cached_ma5_5m = self._cached_ma5_5m
        clone._cached_anchor_1m = self._cached_anchor_1m
        clone._cached_ribbon_width_px = self._cached_ribbon_width_px
        clone._cached_cross_count_15m = self._cached_cross_count_15m
        clone._cached_range_15m_px = self._cached_range_15m_px
        return clone

    def closed_bars_by_tf(self) -> dict[Timeframe, list[OHLCBar]]:
        """Return shallow copies of closed bars per timeframe (useful for backtest seeding)."""
        return {tf: list(st.closed_bars) for tf, st in self._tf_states.items()}

    def closed_bars(self, tf: Timeframe) -> tuple[OHLCBar, ...]:
        """Return an immutable tuple of strictly closed bars for ``tf``."""
        tf_state = self._tf_states.get(tf)
        if tf_state is None:
            msg = f"Unsupported timeframe: {tf!r}"
            raise ValueError(msg)
        return tuple(tf_state.closed_bars)

    def closed_bar_count(self, tf: Timeframe) -> int:
        """O(1) count of strictly closed bars currently retained for ``tf``."""
        tf_state = self._tf_states.get(tf)
        if tf_state is None:
            msg = f"Unsupported timeframe: {tf!r}"
            raise ValueError(msg)
        return len(tf_state.closed_bars)

    def latest_closed_bar(self, tf: Timeframe) -> OHLCBar | None:
        """O(1) accessor for the most recently closed bar for ``tf``, or ``None``."""
        tf_state = self._tf_states.get(tf)
        if tf_state is None:
            msg = f"Unsupported timeframe: {tf!r}"
            raise ValueError(msg)
        return tf_state.closed_bars[-1] if tf_state.closed_bars else None

    def live_bar_ohlc(
        self, tf: Timeframe
    ) -> tuple[int, int, float, float, float, float] | None:
        """Return ``(open_ns, close_ns, open, high, low, close)`` of live bar, or ``None``."""
        tf_state = self._tf_states.get(tf)
        if tf_state is None:
            msg = f"Unsupported timeframe: {tf!r}"
            raise ValueError(msg)
        live = tf_state.live_bar
        if live is None:
            return None
        return (live.open_ns, live.close_ns, live.open, live.high, live.low, live.close)

    def atr_1m_metrics(self, spot: float) -> tuple[float, float, bool]:
        """Return ``(atr_px, atr_bps, ready)`` using the same safety floor as ``snapshot()``."""
        eff_spot = spot if (math.isfinite(spot) and spot > 0.0) else self._last_price
        if eff_spot <= 0.0 and self._tf_states["1m"].closed_bars:
            eff_spot = self._tf_states["1m"].closed_bars[-1].close
        atr_ready = self._atr_state.ready
        atr_floor = max(eff_spot * self._min_atr_rel, 1e-9) if eff_spot > 0.0 else 1e-9
        raw_atr = self._atr_state.val if self._atr_state.val is not None else 0.0
        atr_px = max(raw_atr, atr_floor)
        atr_bps = (atr_px / eff_spot) * 10_000.0 if eff_spot > 0.0 else 0.0
        return (atr_px, atr_bps, atr_ready)

    def _push_closed_bar(self, tf_state: _TimeframeState, bar: OHLCBar) -> None:
        tf_state.push_closed_bar(bar)
        if tf_state.tf == "1m":
            self._atr_state.update(bar)
            anchor = tf_state.get_value("ema", 20)
            self._chop_ring.append((bar.high, bar.low, bar.close, anchor))

    def _refresh_caches(self) -> None:
        levels: list[tuple[MASpec, float]] = []
        for sp in self._wall_specs:
            val = self._tf_states[sp.tf].get_value(sp.kind, sp.period)
            if val is not None:
                levels.append((sp, val))
        self._closed_wall_levels = levels

        st_1m = self._tf_states["1m"]
        st_5m = self._tf_states["5m"]
        self._cached_ma5_1m = st_1m.get_value(self._stretch_kind, self._stretch_period)
        self._cached_ma5_5m = st_5m.get_value(self._stretch_kind, self._stretch_period)

        # Recompute closed-bar chop diagnostics from 1m ribbon & ring buffer
        anchor = st_1m.get_value("ema", 20)
        self._cached_anchor_1m = anchor
        ribbon_vals = [
            v
            for v in (
                st_1m.get_value("sma", 5),
                anchor,
                st_1m.get_value("ema", 50),
            )
            if v is not None
        ]
        if len(ribbon_vals) >= 2:
            self._cached_ribbon_width_px = max(ribbon_vals) - min(ribbon_vals)
        else:
            self._cached_ribbon_width_px = None

        if self._chop_ring:
            crosses = 0
            prev_sign = 0
            hi = -math.inf
            lo = math.inf
            for b_high, b_low, b_close, b_anch in self._chop_ring:
                if b_high > hi:
                    hi = b_high
                if b_low < lo:
                    lo = b_low
                if b_anch is not None:
                    diff = b_close - b_anch
                    sign = 1 if diff > 0.0 else (-1 if diff < 0.0 else 0)
                    if sign != 0:
                        if prev_sign != 0 and sign != prev_sign:
                            crosses += 1
                        prev_sign = sign
            self._cached_cross_count_15m = crosses
            self._cached_range_15m_px = hi - lo
        else:
            self._cached_cross_count_15m = 0
            self._cached_range_15m_px = None

    def seed_klines(
        self,
        tf: Timeframe,
        bars: Sequence[OHLCBar],
        *,
        now_ns: int | None = None,
    ) -> int:
        """Seed strictly closed historical OHLC bars for one timeframe."""
        if tf not in self._tf_states:
            msg = f"Unsupported timeframe: {tf!r}"
            raise ValueError(msg)
        tf_state = self._tf_states[tf]
        tf_ns = tf_state.tf_ns
        accepted = 0
        for bar in bars:
            if not (
                math.isfinite(bar.open)
                and math.isfinite(bar.high)
                and math.isfinite(bar.low)
                and math.isfinite(bar.close)
                and bar.open > 0.0
                and bar.high > 0.0
                and bar.low > 0.0
                and bar.close > 0.0
            ):
                continue
            if bar.low > min(bar.open, bar.close) + 1e-12:
                continue
            if bar.high < max(bar.open, bar.close) - 1e-12:
                continue
            if bar.open_ns % tf_ns != 0 or bar.close_ns != bar.open_ns + tf_ns:
                continue
            # Strict causality gate: reject any bar not closed at or before now_ns
            if now_ns is not None and bar.close_ns > now_ns:
                continue
            # Strict monotonicity & deduplication gate
            if tf_state.closed_bars and bar.open_ns <= tf_state.closed_bars[-1].open_ns:
                continue
            # Also drop if live_bar already advanced past this bar
            if tf_state.live_bar is not None and bar.open_ns >= tf_state.live_bar.open_ns:
                continue
            self._push_closed_bar(tf_state, bar)
            accepted += 1

        if accepted > 0:
            self._refresh_caches()
        return accepted

    def seed_partial_htf_from_1m(self, now_ns: int) -> None:
        """Initialize open HTF live bars from already-closed 1m bars in the current bucket."""
        closed_1m = self._tf_states["1m"].closed_bars
        if not closed_1m:
            return
        for tf in ("5m", "15m", "1h"):
            tf_state = self._tf_states[cast(Timeframe, tf)]
            if tf_state.live_bar is not None:
                continue
            tf_ns = tf_state.tf_ns
            htf_open_ns = (now_ns // tf_ns) * tf_ns
            htf_close_ns = htf_open_ns + tf_ns
            if tf_state.closed_bars and htf_open_ns <= tf_state.closed_bars[-1].open_ns:
                continue
            bucket_1m = [
                b
                for b in closed_1m
                if htf_open_ns <= b.open_ns < htf_close_ns and b.close_ns <= now_ns
            ]
            if not bucket_1m:
                continue
            tf_state.live_bar = _LiveBar(
                open_ns=htf_open_ns,
                close_ns=htf_close_ns,
                open_px=bucket_1m[0].open,
                high_px=max(b.high for b in bucket_1m),
                low_px=min(b.low for b in bucket_1m),
                close_px=bucket_1m[-1].close,
            )

    def on_spot_tick(self, price: float, ts_ns: int) -> bool:
        """Ingest one spot price tick. Returns True iff >= 1 timeframe bar closed."""
        if not math.isfinite(price) or price <= 0.0:
            return False
        if self._last_ts_ns > 0:
            if ts_ns < self._last_ts_ns:
                return False
            if ts_ns == self._last_ts_ns and price == self._last_price:
                return False

        any_closed = False
        for tf_state in self._tf_states.values():
            tf_ns = tf_state.tf_ns
            bucket_open_ns = (ts_ns // tf_ns) * tf_ns
            bucket_close_ns = bucket_open_ns + tf_ns
            live = tf_state.live_bar
            if live is not None and bucket_open_ns > live.open_ns:
                closed_bar = OHLCBar(
                    open_ns=live.open_ns,
                    close_ns=live.close_ns,
                    open=live.open,
                    high=live.high,
                    low=live.low,
                    close=live.close,
                )
                self._push_closed_bar(tf_state, closed_bar)
                tf_state.live_bar = _LiveBar(
                    bucket_open_ns,
                    bucket_close_ns,
                    price,
                    price,
                    price,
                    price,
                )
                any_closed = True
            elif live is None:
                if tf_state.closed_bars and bucket_open_ns <= tf_state.closed_bars[-1].open_ns:
                    continue
                tf_state.live_bar = _LiveBar(
                    bucket_open_ns,
                    bucket_close_ns,
                    price,
                    price,
                    price,
                    price,
                )
            elif bucket_open_ns == live.open_ns:
                if price > live.high:
                    live.high = price
                if price < live.low:
                    live.low = price
                live.close = price

        self._last_ts_ns = ts_ns
        self._last_price = price

        if any_closed:
            self._refresh_caches()
        return any_closed

    def snapshot(
        self,
        spot: float | None = None,
        ts_ns: int | None = None,
    ) -> MARegimeSnapshot:
        """Build a strictly causal ``MARegimeSnapshot`` using closed-bar indicators."""
        st_1m = self._tf_states["1m"]
        eff_spot = spot if (spot is not None and spot > 0.0) else self._last_price
        if eff_spot <= 0.0 and st_1m.closed_bars:
            eff_spot = st_1m.closed_bars[-1].close
        eff_ts_ns = ts_ns if ts_ns is not None else self._last_ts_ns
        if eff_ts_ns <= 0 and st_1m.closed_bars:
            eff_ts_ns = st_1m.closed_bars[-1].close_ns

        bars_by_tf = {tf: len(st.closed_bars) for tf, st in self._tf_states.items()}
        ready_wall_count = len(self._closed_wall_levels)
        total_wall_count = len(self._wall_specs)
        atr_ready = self._atr_state.ready

        atr_floor = max(eff_spot * self._min_atr_rel, 1e-9) if eff_spot > 0.0 else 1e-9
        raw_atr = self._atr_state.val if self._atr_state.val is not None else 0.0
        atr_1m = max(raw_atr, atr_floor)
        atr_1m_bps = (atr_1m / eff_spot) * 10_000.0 if eff_spot > 0.0 else 0.0

        warm = (
            bars_by_tf["1m"] >= self._min_warmup_1m_bars
            and atr_ready
            and (ready_wall_count > 0 or total_wall_count == 0)
        )

        # Nearest structural resistance (val >= eff_spot) & support (val <= eff_spot)
        res_best_key: tuple[float, int, int, str] | None = None
        res_best: tuple[MASpec, float, float] | None = None
        sup_best_key: tuple[float, int, int, str] | None = None
        sup_best: tuple[MASpec, float, float] | None = None

        if eff_spot > 0.0 and self._closed_wall_levels:
            for sp, val in self._closed_wall_levels:
                if val >= eff_spot:
                    dist_px = val - eff_spot
                    key = (dist_px, TF_PRIORITY[sp.tf], -sp.period, sp.label)
                    if res_best_key is None or key < res_best_key:
                        res_best_key = key
                        res_best = (sp, val, dist_px)
                if val <= eff_spot:
                    dist_px = eff_spot - val
                    key = (dist_px, TF_PRIORITY[sp.tf], -sp.period, sp.label)
                    if sup_best_key is None or key < sup_best_key:
                        sup_best_key = key
                        sup_best = (sp, val, dist_px)

        band_px = self._confluence_band_atr * atr_1m

        nearest_res_atr: float | None = None
        nearest_res_bps: float | None = None
        nearest_res_label: str | None = None
        nearest_res_price: float | None = None
        res_conf = 0
        if res_best is not None:
            r_sp, r_val, r_dist = res_best
            nearest_res_atr = r_dist / atr_1m
            nearest_res_bps = (r_dist / eff_spot) * 10_000.0
            nearest_res_label = r_sp.label
            nearest_res_price = r_val
            upper_bound = r_val + band_px + 1e-12
            res_conf = sum(
                1 for _, val in self._closed_wall_levels if eff_spot <= val <= upper_bound
            )

        nearest_sup_atr: float | None = None
        nearest_sup_bps: float | None = None
        nearest_sup_label: str | None = None
        nearest_sup_price: float | None = None
        sup_conf = 0
        if sup_best is not None:
            s_sp, s_val, s_dist = sup_best
            nearest_sup_atr = s_dist / atr_1m
            nearest_sup_bps = (s_dist / eff_spot) * 10_000.0
            nearest_sup_label = s_sp.label
            nearest_sup_price = s_val
            lower_bound = s_val - band_px - 1e-12
            sup_conf = sum(
                1 for _, val in self._closed_wall_levels if lower_bound <= val <= eff_spot
            )

        # Signed MA5 stretch
        ma5_1m_stretch_atr = (
            (eff_spot - self._cached_ma5_1m) / atr_1m
            if (eff_spot > 0.0 and self._cached_ma5_1m is not None)
            else None
        )
        ma5_5m_stretch_atr = (
            (eff_spot - self._cached_ma5_5m) / atr_1m
            if (eff_spot > 0.0 and self._cached_ma5_5m is not None)
            else None
        )

        # Closed-bar 15m MA chop / hugging regime
        ribbon_width_atr = (
            self._cached_ribbon_width_px / atr_1m
            if (self._cached_ribbon_width_px is not None and atr_ready)
            else None
        )
        anchor_dist_atr = (
            abs(eff_spot - self._cached_anchor_1m) / atr_1m
            if (eff_spot > 0.0 and self._cached_anchor_1m is not None and atr_ready)
            else None
        )
        ring_n = len(self._chop_ring)
        range_15m_ratio = (
            self._cached_range_15m_px / (atr_1m * math.sqrt(ring_n))
            if (self._cached_range_15m_px is not None and ring_n > 0 and atr_ready)
            else None
        )

        is_ma_chop = False
        min_chop_bars = min(10, self._chop_lookback_bars)
        if (
            ring_n >= min_chop_bars
            and ribbon_width_atr is not None
            and anchor_dist_atr is not None
            and range_15m_ratio is not None
        ):
            c_ribbon = ribbon_width_atr <= self._chop_ribbon_width_atr + 1e-9
            c_anchor = anchor_dist_atr <= self._chop_anchor_dist_atr + 1e-9
            c_cross = self._cached_cross_count_15m >= self._chop_min_crosses
            c_range = range_15m_ratio <= self._chop_max_range_ratio + 1e-9
            is_ma_chop = (c_cross and (c_ribbon or c_range)) or (
                c_ribbon and c_anchor and c_range
            )

        return MARegimeSnapshot(
            spot=eff_spot,
            ts_ns=eff_ts_ns,
            warm=warm,
            atr_1m=atr_1m,
            atr_1m_bps=atr_1m_bps,
            atr_ready=atr_ready,
            nearest_resistance_atr=nearest_res_atr,
            nearest_resistance_bps=nearest_res_bps,
            nearest_resistance_label=nearest_res_label,
            nearest_resistance_price=nearest_res_price,
            resistance_confluence_count=res_conf,
            nearest_support_atr=nearest_sup_atr,
            nearest_support_bps=nearest_sup_bps,
            nearest_support_label=nearest_sup_label,
            nearest_support_price=nearest_sup_price,
            support_confluence_count=sup_conf,
            ma5_1m_stretch_atr=ma5_1m_stretch_atr,
            ma5_5m_stretch_atr=ma5_5m_stretch_atr,
            is_ma_chop=is_ma_chop,
            ribbon_width_atr=ribbon_width_atr,
            anchor_dist_atr=anchor_dist_atr,
            cross_count_15m=self._cached_cross_count_15m,
            range_15m_ratio=range_15m_ratio,
            bars_by_tf=bars_by_tf,
            ready_wall_count=ready_wall_count,
            total_wall_count=total_wall_count,
        )


__all__ = [
    "ALL_TIMEFRAMES",
    "MADecision",
    "MAKind",
    "MARegimeSnapshot",
    "MASpec",
    "MultiTimeframeMAEngine",
    "NS_PER_MS",
    "NS_PER_SEC",
    "OHLCBar",
    "Outcome",
    "TF_DURATION_NS",
    "TF_PRIORITY",
    "Timeframe",
    "parse_ma_spec",
]
