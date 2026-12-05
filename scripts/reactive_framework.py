"""Framework around one reactive paper process.

The process owns the feeds, the clock, persistence, and push. A strategy
subclasses :class:`Strategy` and only turns one :class:`Input` into an
:class:`Output`. Unknown config and decision fields travel in ``extra``.
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from predict.strategies.reactive_inplay import (
    MASnapshot,
    MASystemConfig,
    evaluate_ma_swing_exit,
    polymarket_fee,
)
from scripts.reactive_platform import StrategySpec

P_MODEL_MIN = 0.62
MAX_EV_THRESHOLD = 0.040
BLACKOUT_HOURS_UTC = {2, 3}

MA_EXIT_REASON_CN: dict[str, str] = {
    "ma_swing_tp": "均线波段止盈",
    "ma_trailing_tp": "均线移动止盈",
    "ma_opposing_tp": "均线遇阻止盈",
    "ma_break_sl": "均线破位止损",
}

_MA_TELEMETRY_KEYS: tuple[str, ...] = (
    "ma_is_chop",
    "ma_chop_score",
    "ma_trend_regime",
    "ma_bounce_side",
    "ma_touched_name",
    "ma_bounce_strength",
)

_REGISTRY: dict[str, type[Strategy]] = {}


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _compact_ma_telemetry(data: Input, *, chop_blocked: bool = False) -> dict[str, Any]:
    """Build compact JSON-serializable MA telemetry for Output.extra."""
    out: dict[str, Any] = {}
    for key in _MA_TELEMETRY_KEYS:
        if key in data.extra:
            val = data.extra[key]
            if isinstance(val, float) and not math.isfinite(val):
                continue
            out[key] = val
    if chop_blocked:
        out["ma_chop_blocked"] = True
    return out


def _empty_fallback_snapshot() -> MASnapshot:
    return MASnapshot(
        spot=0.0,
        atr_1m=1e-9,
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


def encode_extra(extra: Mapping[str, Any] | None) -> str | None:
    if not extra:
        return None
    return json.dumps(dict(extra), ensure_ascii=False, separators=(",", ":"), default=str)


def merge_extra(*parts: Mapping[str, Any] | None) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for part in parts:
        if part:
            merged.update(part)
    return merged


def ensure_extra_columns(con: sqlite3.Connection) -> None:
    for table in ("market_ticks", "taker_trades", "maker_orders"):
        cols = {row[1] for row in con.execute(f"PRAGMA table_info({table})")}
        if "extra_json" not in cols:
            con.execute(f"ALTER TABLE {table} ADD COLUMN extra_json TEXT")


def taker_threshold(symbol: str, reentry: bool, min_ev: float = 0.012) -> float:
    return min_ev + (0.005 if symbol == "BTC" else 0.0) + (0.010 if reentry else 0.0)


def taker_entry_signal(
    p_up: float,
    up_ask: float,
    down_ask: float,
    fee: float,
    threshold: float,
    ret3: float,
    dp_model_60s: float | None = None,
    ob_imb: float | None = None,
    p_model_min: float = P_MODEL_MIN,
    max_ev: float = MAX_EV_THRESHOLD,
) -> tuple[str, float, float] | None:
    """v3.7 gate. Missing momentum or book history leaves that check open."""
    up_ev = p_up - up_ask - polymarket_fee(up_ask, fee)
    down_ev = 1.0 - p_up - down_ask - polymarket_fee(down_ask, fee)
    momentum_ok = (dp_model_60s is None) or (dp_model_60s > -0.01)
    book_ok = (ob_imb is None) or (ob_imb > -0.1)
    if (
        up_ev >= down_ev
        and up_ev >= threshold
        and up_ev <= max_ev
        and p_up >= p_model_min
        and 0.25 <= up_ask <= 0.75
        and ret3 >= -8
        and momentum_ok
        and book_ok
    ):
        return "UP", up_ask, up_ev
    if (
        down_ev > up_ev
        and down_ev >= threshold
        and down_ev <= max_ev
        and (1.0 - p_up) >= p_model_min
        and 0.25 <= down_ask <= 0.75
        and ret3 <= 8
        and momentum_ok
        and book_ok
    ):
        return "DOWN", down_ask, down_ev
    return None


def evaluate_dyn_exit(
    *,
    horizon_min: int,
    held_s: float,
    secs_left: float,
    cost_px: float,
    net_bid: float,
    p_side: float,
    side_d_slp: float,
) -> str | None:
    """Return '止盈', '止损', or None for an open position."""
    tp_min_hold = 45.0 if horizon_min >= 15 else 20.0
    cl_min_hold = 60.0 if horizon_min >= 15 else 30.0
    cl_min_left = 120.0 if horizon_min >= 15 else 60.0
    take_profit = held_s >= tp_min_hold and net_bid >= (cost_px + 0.10) and (
        (net_bid > p_side + 0.030) or (net_bid > p_side + 0.020 and side_d_slp < -0.20)
    )
    if take_profit:
        return "止盈"
    cut_loss = (
        held_s >= cl_min_hold
        and secs_left >= cl_min_left
        and net_bid >= 0.35
        and net_bid < (cost_px + 0.01)
        and net_bid > (p_side + 0.025)
        and p_side < (cost_px - 0.065)
    )
    if cut_loss:
        return "止损"
    return None


@dataclass(frozen=True)
class Input:
    """One causal decision tick. Strategies read this and nothing later."""

    ts: float
    symbol: str
    horizon_min: int
    slug: str
    secs_left: float
    in_entry_window: bool
    p_entry: float
    p_model_raw: float
    taker_mm: float
    taker_p: float
    yes_bid: float | None
    yes_ask: float | None
    no_bid: float | None
    no_ask: float | None
    ret3_bps: float
    slope_5s: float
    fee_rate: float
    hour_utc: int
    taker_entries: int
    taker_stopped: bool
    last_close_ts: float
    pending_taker: bool
    open_taker_side: str | None
    open_taker_cost: float
    open_taker_held_s: float
    taker_net_bid: float | None
    pending_maker: bool
    open_maker_side: str | None
    open_maker_cost: float
    open_maker_held_s: float
    maker_net_bid: float | None
    maker_fills: int
    maker_last_side: str | None
    maker_last_px: float | None
    last_maker_ts: float
    maker_cooldown: float
    dp_up: float | None
    ob_up: float | None
    dp_down: float | None
    ob_down: float | None
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TakerIntent:
    side: str
    ask: float
    ev: float
    p_mm: float
    p_model: float
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MakerIntent:
    side: str
    limit_px: float
    ev: float
    p_model: float
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExitIntent:
    reason: str
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Output:
    """What the strategy wants. The framework confirms, fills, stores, and pushes."""

    taker: TakerIntent | None = None
    maker: MakerIntent | None = None
    exit_taker: ExitIntent | None = None
    exit_maker: ExitIntent | None = None
    halt: bool = False
    extra: Mapping[str, Any] = field(default_factory=dict)


class Push:
    """Outbound text. A strategy ``note`` in extra is appended; other keys stay in the DB."""

    def __init__(self, emit: Callable[[str], None]) -> None:
        self._emit = emit

    def send(self, text: str, extra: Mapping[str, Any] | None = None) -> None:
        note = None if extra is None else extra.get("note")
        if isinstance(note, str) and note.strip():
            text = f"{text} | {note.strip()}"
        self._emit(text)


class Strategy:
    """Derive a strategy by subclassing this and setting ``kind``.

    Register it with :func:`register`. A JSON row selects it with ``"kind"``.
    Keys the loader does not know are kept on ``spec.extra`` and merged into
    every output so they are stored with the tick and the order.
    """

    kind = ""

    def __init__(self, spec: StrategySpec) -> None:
        self.spec = spec

    def on_tick(self, data: Input) -> Output:
        return Output()

    def decide(self, data: Input) -> Output:
        out = self.on_tick(data)
        merged = merge_extra(self.spec.extra, out.extra)
        if merged == dict(out.extra):
            return out
        return replace(out, extra=merged)


def register(cls: type[Strategy]) -> type[Strategy]:
    if not cls.kind:
        raise ValueError("策略 kind 不能为空")
    _REGISTRY[cls.kind] = cls
    return cls


def strategy_kinds() -> frozenset[str]:
    return frozenset(_REGISTRY)


def build_strategy(spec: StrategySpec) -> Strategy:
    cls = _REGISTRY.get(spec.kind)
    if cls is None:
        raise ValueError(f"未知策略类型: {spec.kind}")
    return cls(spec)


@register
class V37Strategy(Strategy):
    """The live reactive taker/maker rules, without feeds, fills, or storage."""

    kind = "v37"

    def _chop_blocked(self, data: Input) -> bool:
        return bool(self.spec.extra.get("ma_chop_filter", False)) and bool(
            data.extra.get("ma_is_chop", False)
        )

    def on_tick(self, data: Input) -> Output:
        exit_taker = self._exit_taker(data)
        exit_maker = self._exit_maker(data)
        if self._blackout(data):
            return Output(exit_taker=exit_taker, halt=True)
        if self._chop_blocked(data):
            return Output(
                exit_taker=exit_taker,
                exit_maker=exit_maker,
                extra={"ma_chop_blocked": True},
            )
        return Output(
            taker=self._taker(data),
            maker=self._maker(data),
            exit_taker=exit_taker,
            exit_maker=exit_maker,
        )

    def _entry_limit(self) -> int:
        if self.spec.entry_policy == "baseline":
            return self.spec.max_taker_entries
        return 1

    def _flat_entry_slot(self, data: Input) -> bool:
        spec = self.spec
        return (
            spec.taker
            and data.open_taker_side is None
            and not data.pending_taker
            and data.in_entry_window
            and not data.taker_stopped
            and data.taker_entries < self._entry_limit()
            and data.secs_left >= 60.0
            and (data.taker_entries == 0 or data.secs_left >= 240.0)
            and (data.last_close_ts == 0.0 or data.ts - data.last_close_ts >= 90.0)
        )

    def _blackout(self, data: Input) -> bool:
        return self._flat_entry_slot(data) and data.hour_utc in BLACKOUT_HOURS_UTC

    def _exit_taker(self, data: Input) -> ExitIntent | None:
        if (
            not data.open_taker_side
            or self.spec.entry_policy == "first-hold"
            or data.taker_net_bid is None
        ):
            return None
        p_side = data.p_model_raw if data.open_taker_side == "UP" else 1.0 - data.p_model_raw
        slope = data.slope_5s if data.open_taker_side == "UP" else -data.slope_5s
        reason = evaluate_dyn_exit(
            horizon_min=data.horizon_min,
            held_s=data.open_taker_held_s,
            secs_left=data.secs_left,
            cost_px=data.open_taker_cost,
            net_bid=data.taker_net_bid,
            p_side=p_side,
            side_d_slp=slope,
        )
        return None if reason is None else ExitIntent(reason)

    def _exit_maker(self, data: Input) -> ExitIntent | None:
        if not data.open_maker_side or data.maker_net_bid is None:
            return None
        p_side = data.p_entry if data.open_maker_side == "UP" else 1.0 - data.p_entry
        slope = data.slope_5s if data.open_maker_side == "UP" else -data.slope_5s
        reason = evaluate_dyn_exit(
            horizon_min=data.horizon_min,
            held_s=data.open_maker_held_s,
            secs_left=data.secs_left,
            cost_px=data.open_maker_cost,
            net_bid=data.maker_net_bid,
            p_side=p_side,
            side_d_slp=slope,
        )
        return None if reason is None else ExitIntent(reason)

    def _taker(self, data: Input) -> TakerIntent | None:
        if not self._flat_entry_slot(data) or data.yes_ask is None or data.no_ask is None:
            return None
        threshold = taker_threshold(data.symbol, data.last_close_ts > 0, self.spec.taker_min_ev)
        dp = data.dp_up if data.taker_p >= 0.5 else data.dp_down
        ob = data.ob_up if data.taker_p >= 0.5 else data.ob_down
        signal = taker_entry_signal(
            data.taker_p,
            data.yes_ask,
            data.no_ask,
            data.fee_rate,
            threshold,
            data.ret3_bps,
            dp_model_60s=dp,
            ob_imb=ob,
            p_model_min=self.spec.p_model_min,
            max_ev=self.spec.max_ev,
        )
        if signal is None:
            return None
        side, ask, ev = signal
        return TakerIntent(
            side,
            ask,
            ev,
            data.taker_mm if side == "UP" else 1.0 - data.taker_mm,
            data.taker_p if side == "UP" else 1.0 - data.taker_p,
        )

    def _maker(self, data: Input) -> MakerIntent | None:
        spec = self.spec
        cutoff = 120.0 if data.horizon_min <= 5 else 240.0
        if not (
            spec.maker
            and data.in_entry_window
            and not data.pending_maker
            and data.open_maker_side is None
            and data.maker_fills < spec.max_maker_fills
            and data.secs_left >= cutoff
            and data.ts - data.last_maker_ts >= data.maker_cooldown
            and data.yes_bid is not None
            and data.no_bid is not None
        ):
            return None
        ev_up = data.p_entry - data.yes_bid
        ev_down = (1.0 - data.p_entry) - data.no_bid
        side = None
        limit_px = 0.0
        ev = 0.0
        p_model = data.p_entry
        if ev_up >= ev_down and ev_up >= spec.maker_min_ev and 0.25 <= data.yes_bid <= 0.75:
            side, limit_px, ev, p_model = "UP", data.yes_bid, ev_up, data.p_entry
        elif ev_down > ev_up and ev_down >= spec.maker_min_ev and 0.25 <= data.no_bid <= 0.75:
            side, limit_px, ev, p_model = "DOWN", data.no_bid, ev_down, 1.0 - data.p_entry
        if side == "UP" and (data.ret3_bps <= -2.5 or data.slope_5s <= -0.35):
            side = None
        elif side == "DOWN" and (data.ret3_bps >= 2.5 or data.slope_5s >= 0.35):
            side = None
        if side is not None and data.maker_fills >= 1:
            same = side == data.maker_last_side
            prev = data.maker_last_px if data.maker_last_px is not None else 1.0
            if not (same and limit_px <= prev - 0.03):
                side = None
        if side is None:
            return None
        return MakerIntent(side, limit_px, ev, p_model)


@register
class MABounceStrategy(Strategy):
    """Guarded HTF moving-average pullback/top-touch strategy with fee-aware early swing TP."""

    kind = "ma_bounce"

    def _entry_limit(self) -> int:
        raw = self.spec.extra.get("max_entries_per_window")
        if raw is not None:
            return max(1, int(raw))
        if self.spec.entry_policy == "baseline":
            return self.spec.max_taker_entries
        return 1

    def _min_secs_left(self, horizon_min: int) -> float:
        raw = self.spec.extra.get("min_secs_left")
        if raw is not None:
            return float(raw)
        return 60.0 if horizon_min <= 5 else 90.0

    def _blackout_hours(self) -> set[int]:
        raw = self.spec.extra.get("blackout_hours_utc")
        if isinstance(raw, (list, tuple, set)):
            return {int(h) for h in raw}
        return BLACKOUT_HOURS_UTC

    def _flat_entry_slot(self, data: Input) -> bool:
        spec = self.spec
        min_secs = self._min_secs_left(data.horizon_min)
        return (
            spec.taker
            and data.open_taker_side is None
            and not data.pending_taker
            and data.in_entry_window
            and not data.taker_stopped
            and data.taker_entries < self._entry_limit()
            and data.secs_left >= min_secs
            and (data.last_close_ts == 0.0 or data.ts - data.last_close_ts >= 90.0)
        )

    def _blackout(self, data: Input) -> bool:
        return self._flat_entry_slot(data) and data.hour_utc in self._blackout_hours()

    def _ask_bounds(self) -> tuple[float, float]:
        band = self.spec.extra.get("ask_band")
        if isinstance(band, (list, tuple)) and len(band) == 2:
            return float(band[0]), float(band[1])
        lo = float(self.spec.extra.get("ask_min", 0.25))
        hi = float(self.spec.extra.get("ask_max", 0.75))
        return lo, hi

    def _taker(self, data: Input) -> TakerIntent | None:
        if not self._flat_entry_slot(data) or data.yes_ask is None or data.no_ask is None:
            return None
        if bool(data.extra.get("ma_is_chop", False)):
            return None

        side = data.extra.get("ma_bounce_side")
        if side not in ("UP", "DOWN"):
            return None

        strength = _opt_float(data.extra.get("ma_bounce_strength"))
        min_strength = float(self.spec.extra.get("min_bounce_strength", 0.35))
        if strength is None or strength < min_strength:
            return None

        ask = data.yes_ask if side == "UP" else data.no_ask
        ask_lo, ask_hi = self._ask_bounds()
        if not (ask_lo <= ask <= ask_hi):
            return None

        p_side = data.taker_p if side == "UP" else (1.0 - data.taker_p)
        p_mm_side = data.taker_mm if side == "UP" else (1.0 - data.taker_mm)
        p_side_min = float(self.spec.extra.get("p_side_min", 0.45))
        if not math.isfinite(p_side) or p_side < p_side_min:
            return None

        ev_guard_min = float(self.spec.extra.get("ev_guard_min", -0.02))
        ev = p_side - ask - float(polymarket_fee(ask, data.fee_rate))
        if not math.isfinite(ev) or ev < ev_guard_min:
            return None

        raw_touched = data.extra.get("ma_touched_name")
        touched_name = str(raw_touched) if raw_touched is not None else None
        touched_value = _opt_float(data.extra.get("ma_touched_value"))
        raw_kind = data.extra.get("ma_bounce_kind")
        bounce_kind = (
            str(raw_kind)
            if raw_kind is not None
            else ("support_pullback" if side == "UP" else "resistance_touch")
        )
        label_cn = "均线回踩" if side == "UP" else "均线触顶"
        note = f"{label_cn}({touched_name})" if touched_name else label_cn

        return TakerIntent(
            side=side,
            ask=ask,
            ev=ev,
            p_mm=p_mm_side,
            p_model=p_side,
            extra={
                "entry_source": "ma_bounce",
                "ma_touched_name": touched_name,
                "ma_touched_value": touched_value,
                "ma_bounce_kind": bounce_kind,
                "ma_bounce_strength": strength,
                "ev_guard_min": ev_guard_min,
                "note": note,
            },
        )

    def _exit_taker(self, data: Input) -> ExitIntent | None:
        if not data.open_taker_side or data.taker_net_bid is None:
            return None
        if "exit_mode" in self.spec.extra:
            if str(self.spec.extra["exit_mode"]).strip().lower() == "hold":
                return None
        elif self.spec.entry_policy == "first-hold":
            return None

        snapshot = MASnapshot.from_extra_dict(data.extra) or _empty_fallback_snapshot()
        ma_cfg = MASystemConfig.from_extra(
            data.horizon_min, self.spec.extra, symbol=data.symbol
        )
        peak_net_bid = _opt_float(data.extra.get("open_taker_peak_net_bid"))
        entry_ma = _opt_float(data.extra.get("open_taker_entry_ma"))
        side_d_slp = data.slope_5s if data.open_taker_side == "UP" else -data.slope_5s
        side_lit = "UP" if data.open_taker_side == "UP" else "DOWN"
        code = evaluate_ma_swing_exit(
            snapshot,
            side=side_lit,
            horizon_min=data.horizon_min,
            held_s=data.open_taker_held_s,
            secs_left=data.secs_left,
            cost_px=data.open_taker_cost,
            net_bid=data.taker_net_bid,
            peak_net_bid=peak_net_bid,
            entry_ma_value=entry_ma,
            side_d_slp=side_d_slp,
            config=ma_cfg,
        )
        if code is None:
            return None
        reason = MA_EXIT_REASON_CN.get(code, code)
        return ExitIntent(reason, extra={"ma_exit_code": code})

    def on_tick(self, data: Input) -> Output:
        exit_taker = self._exit_taker(data)
        if self._blackout(data):
            return Output(exit_taker=exit_taker, halt=True)
        is_chop = bool(data.extra.get("ma_is_chop", False))
        taker = None if is_chop else self._taker(data)
        extra = _compact_ma_telemetry(data, chop_blocked=is_chop)
        return Output(taker=taker, exit_taker=exit_taker, extra=extra)


@register
class HybridMAStrategy(Strategy):
    """Combines chop-filtered v37 (priority 1) with guarded HTF MA bounce (priority 2)."""

    kind = "ma_hybrid"

    def __init__(self, spec: StrategySpec) -> None:
        super().__init__(spec)
        self._v37 = V37Strategy(spec)
        self._ma = MABounceStrategy(spec)

    def _chop_blocked(self, data: Input) -> bool:
        return bool(self.spec.extra.get("ma_chop_filter", True)) and bool(
            data.extra.get("ma_is_chop", False)
        )

    def _exit_taker(self, data: Input) -> ExitIntent | None:
        if not data.open_taker_side or data.taker_net_bid is None:
            return None
        source = str(data.extra.get("open_taker_entry_source") or "")
        if source == "ma_bounce":
            return self._ma._exit_taker(data)
        return self._v37._exit_taker(data)

    def on_tick(self, data: Input) -> Output:
        exit_taker = self._exit_taker(data)
        exit_maker = self._v37._exit_maker(data)
        if self._v37._blackout(data) or self._ma._blackout(data):
            return Output(exit_taker=exit_taker, halt=True)
        if self._chop_blocked(data):
            return Output(
                exit_taker=exit_taker,
                exit_maker=exit_maker,
                extra=_compact_ma_telemetry(data, chop_blocked=True),
            )
        v37_taker = self._v37._taker(data)
        if v37_taker is not None:
            taker: TakerIntent | None = replace(
                v37_taker, extra=merge_extra(v37_taker.extra, {"entry_source": "v37"})
            )
        else:
            taker = self._ma._taker(data)
        maker = self._v37._maker(data)
        extra = _compact_ma_telemetry(data, chop_blocked=False)
        return Output(
            taker=taker,
            maker=maker,
            exit_taker=exit_taker,
            exit_maker=exit_maker,
            extra=extra,
        )
